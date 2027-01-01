//! Exact samples of wide, shallow circuits from a sweep over the circuit.
//!
//! A qubit can be measured as soon as its last gate has run, and it need
//! not exist before its first. So a shot can be drawn by sweeping over the
//! circuit: pick a qubit, run only the gates it still depends on (and the
//! gates those depend on), measure it, drop it, pick the next. The state
//! then holds only the qubits that have started and not finished, a band
//! across the circuit, never all of them. Each bit is drawn from its exact
//! conditional distribution given the bits already drawn, so the samples
//! are exact: nothing is truncated, unlike a matrix product state.
//!
//! This is qubit reuse, as compilers do it for hardware with mid-circuit
//! measurement and reset (DeCross, Chertkov, Kohagen & Foss-Feig,
//! "Qubit-reuse compilation with mid-circuit measurement and reset",
//! arXiv:2210.08039, PRX 13, 041057 (2023)), applied to simulation: the
//! circuit on `n` qubits becomes a circuit on `band` slots in which a
//! finished qubit is measured and its slot reset for the next one, and
//! that circuit runs on a state vector of `2^band` amplitudes, one pass per
//! shot. On IBM's 127-qubit heavy-hex kicked Ising circuit the band is 1,
//! 7, 12, 17, 24, 29 qubits after 1-6 steps (the owner's prototype,
//! `benchmarks/ideas/sweep_sampling.py`).
//!
//! **The order.** The band depends on the order in which qubits are
//! finished. Finding the best is a path-width problem; this takes the
//! narrowest of the breadth-first orders of the interaction graph from
//! (up to [`MAX_STARTS`]) every qubit and, on circuits small enough for it,
//! of a greedy order that finishes next the qubit leaving the fewest
//! qubits alive.
//!
//! **What is left out.** Diagonal gates followed on their qubits only by
//! diagonal gates change no probability of a final measurement in the
//! computational basis, so they are dropped first (the last layer of
//! `RZZ`s of an Ising step: the band of the 127-qubit circuit at 3 steps
//! is 12 instead of 17). A qubit that is not measured is still swept: its
//! bit is drawn and thrown away, which traces it out. A qubit no gate
//! touches reads 0 and gets no slot.
//!
//! **Cost.** One pass over `2^band` amplitudes per fused gate, per shot,
//! plus a read of at most half of them per measurement (its probability).
//! The collapse and reset take no pass of their own: the next gate on the
//! slot runs as a variant that takes them in (see [`Plan::pass`]), and a
//! rare diagonal pass renormalises. Small bands run shots in parallel, one state per thread; larger
//! ones run one shot at a time on threaded kernels. Shots share nothing:
//! a circuit whose band is close to its width is cheaper on the state
//! vector, which samples every shot from one state.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::OnceLock;
use std::time::Instant;

use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg64;
use rayon::prelude::*;

use crate::circuit::{Circuit, Instruction};
use crate::fusion::{Op, fuse_indexed};
use crate::kernels::Plan as Kernel;
use crate::matrix::{C64, Matrix};
use crate::simd::Real;
use crate::simulator::{
    Options, RunResult, Stats, bitstring, counts_from_keys, gate_op, terminal_measurements,
};
use crate::state::StateVector;

/// Breadth-first orders tried, from this many starting qubits spread over
/// the circuit (every qubit up to this width).
pub const MAX_STARTS: usize = 128;

/// The greedy order runs when `qubits^2 * gates` is at most this (its cost:
/// about 0.1 s at the limit).
const GREEDY_WORK: usize = 40_000_000;

/// Shots run in parallel, one state per thread, while a state takes at
/// most this many bytes (a band of 20 qubits in single precision, 19 in
/// double); larger states run a shot at a time on threaded kernels. On the
/// 127-qubit kicked Ising circuit (4 threads), parallel shots took 16 ms a
/// shot at a band of 17 against 78 ms on threaded kernels, and 3.5-5.6 s
/// against 3.3-3.5 s at a band of 24, where four states no longer fit in
/// cache.
const PARALLEL_SHOTS_BYTES: usize = 8 << 20;

/// Parallel shots are handed out in jobs of at least this many shots: each
/// job makes its own state, which at small bands costs more than the
/// shots (band 1, 1,000 shots, 4 threads: 0.026 s in jobs of one shot,
/// 0.0027 s in jobs of a quarter). So a job covers at least `2^16`
/// amplitudes of states, but no more than its share of the shots, and
/// from a band of 16 up every shot is its own job, as before (band 17, 100
/// shots: jobs of 7 read 1.03 against jobs of 1, paired).
fn min_shots_per_job(band: usize, shots: usize) -> usize {
    let share = shots.div_ceil(rayon::current_num_threads());
    ((1usize << 16) >> band.min(16)).clamp(1, share.max(1))
}

/// The widest band [`run`] accepts: a state of `2^34` amplitudes.
pub const MAX_BAND: usize = 34;

/// One step of the sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    /// Run gate `i` (an index into [`Sweep::gates`]).
    Gate(usize),
    /// Measure qubit `q`, whose last gate has run, and drop it.
    Measure(usize),
}

/// The circuit's gates, indexed by the qubits they touch.
struct Sweep {
    num_qubits: usize,
    gates: Vec<Op>,
    /// `on[q]`: the gates on qubit `q`, in circuit order.
    on: Vec<Vec<usize>>,
    /// `place[i][j]`: where gate `i` sits in `on` of its `j`-th qubit.
    place: Vec<Vec<usize>>,
}

impl Sweep {
    fn new(num_qubits: usize, gates: Vec<Op>) -> Sweep {
        let mut on = vec![Vec::new(); num_qubits];
        let mut place = Vec::with_capacity(gates.len());
        for (i, gate) in gates.iter().enumerate() {
            place.push(
                gate.qubits()
                    .map(|q| {
                        on[q].push(i);
                        on[q].len() - 1
                    })
                    .collect(),
            );
        }
        Sweep {
            num_qubits,
            gates,
            on,
            place,
        }
    }

    /// The events that finish the qubits in `order`, and the most qubits
    /// alive at once. Finishing a qubit runs its remaining gates, each
    /// after the gates before it on every one of its qubits (a depth-first
    /// walk back through those).
    fn schedule(&self, order: &[usize]) -> (Vec<Event>, usize) {
        let mut done = vec![false; self.gates.len()];
        let mut position = vec![0usize; self.num_qubits];
        let mut alive = vec![false; self.num_qubits];
        let (mut count, mut peak) = (0usize, 0usize);
        let mut events = Vec::with_capacity(self.gates.len() + self.num_qubits);
        let mut stack = Vec::new();
        for &q in order {
            while position[q] < self.on[q].len() {
                stack.push(self.on[q][position[q]]);
                while let Some(&top) = stack.last() {
                    if done[top] {
                        stack.pop();
                        continue;
                    }
                    // Gate `top` is not done, so on each of its qubits the
                    // next gate to run is `top` itself or one before it.
                    let mut waiting = false;
                    for b in self.gates[top].qubits() {
                        let earlier = self.on[b][position[b]];
                        if earlier != top {
                            stack.push(earlier);
                            waiting = true;
                        }
                    }
                    if waiting {
                        continue;
                    }
                    done[top] = true;
                    for b in self.gates[top].qubits() {
                        position[b] += 1;
                        if !alive[b] {
                            alive[b] = true;
                            count += 1;
                        }
                    }
                    peak = peak.max(count);
                    events.push(Event::Gate(top));
                    stack.pop();
                }
            }
            if alive[q] {
                alive[q] = false;
                count -= 1;
                events.push(Event::Measure(q));
            }
        }
        (events, peak)
    }

    /// The qubits connected to each qubit by a gate.
    fn neighbours(&self) -> Vec<Vec<usize>> {
        let mut neighbours = vec![Vec::new(); self.num_qubits];
        for gate in &self.gates {
            let qubits: Vec<usize> = gate.qubits().collect();
            for &a in &qubits {
                for &b in &qubits {
                    if a != b && !neighbours[a].contains(&b) {
                        neighbours[a].push(b);
                    }
                }
            }
        }
        for list in &mut neighbours {
            list.sort_unstable();
        }
        neighbours
    }

    /// Qubits in breadth-first order from `start`, then the ones it does
    /// not reach (from the lowest, each the start of its own search).
    fn breadth_first(neighbours: &[Vec<usize>], start: usize) -> Vec<usize> {
        let n = neighbours.len();
        let mut seen = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for root in std::iter::once(start).chain(0..n) {
            if seen[root] {
                continue;
            }
            seen[root] = true;
            let mut head = order.len();
            order.push(root);
            while head < order.len() {
                let q = order[head];
                head += 1;
                for &b in &neighbours[q] {
                    if !seen[b] {
                        seen[b] = true;
                        order.push(b);
                    }
                }
            }
        }
        order
    }

    /// An order that finishes next, among the qubits alive (or, when none
    /// is, all unfinished ones), the one whose remaining gates leave the
    /// fewest qubits alive after it.
    fn greedy(&self, start: usize) -> Vec<usize> {
        let n = self.num_qubits;
        let mut position = vec![0usize; n];
        let mut alive = vec![false; n];
        let mut finished = vec![false; n];
        let mut order = Vec::with_capacity(n);
        let mut upto = vec![0usize; n];
        let mut stack = Vec::new();
        // How far each qubit's gates must run before `q` can be measured,
        // left in `upto`.
        let mut needed = |q: usize, position: &[usize], upto: &mut Vec<usize>| {
            upto.copy_from_slice(position);
            upto[q] = self.on[q].len();
            stack.push(q);
            while let Some(a) = stack.pop() {
                for &i in &self.on[a][position[a]..upto[a]] {
                    for (j, b) in self.gates[i].qubits().enumerate() {
                        let reach = self.place[i][j] + 1;
                        if reach > upto[b] {
                            upto[b] = reach;
                            stack.push(b);
                        }
                    }
                }
            }
        };
        let mut best_upto = vec![0usize; n];
        while order.len() < n {
            let choice = if order.is_empty() {
                needed(start, &position, &mut best_upto);
                start
            } else {
                let any_alive = (0..n).any(|q| alive[q] && !finished[q]);
                let mut best: Option<(usize, usize)> = None;
                for q in (0..n).filter(|&q| !finished[q] && (alive[q] || !any_alive)) {
                    needed(q, &position, &mut upto);
                    let size = (0..n)
                        .filter(|&b| b != q && (alive[b] || upto[b] > position[b]))
                        .count();
                    if best.is_none_or(|(s, _)| size < s) {
                        best = Some((size, q));
                        best_upto.copy_from_slice(&upto);
                    }
                }
                best.expect("an unfinished qubit").1
            };
            for b in 0..n {
                if best_upto[b] > position[b] {
                    position[b] = best_upto[b];
                    alive[b] = true;
                }
            }
            alive[choice] = false;
            finished[choice] = true;
            order.push(choice);
        }
        order
    }

    /// The narrowest order found, and its band.
    fn best_order(&self) -> (Vec<usize>, usize) {
        let n = self.num_qubits;
        let neighbours = self.neighbours();
        let starts = n.min(MAX_STARTS);
        let mut best: Option<(Vec<usize>, usize)> = None;
        let consider = |order: Vec<usize>, best: &mut Option<(Vec<usize>, usize)>| {
            let (_, band) = self.schedule(&order);
            if best.as_ref().is_none_or(|(_, b)| band < *b) {
                *best = Some((order, band));
            }
        };
        for s in 0..starts {
            let start = s * n / starts;
            consider(Self::breadth_first(&neighbours, start), &mut best);
        }
        if n * n * self.gates.len().max(1) <= GREEDY_WORK {
            let first = best.as_ref().map_or(0, |(order, _)| order[0]);
            let mut starts = vec![0, n / 2, n - 1, first];
            starts.sort_unstable();
            starts.dedup();
            for start in starts {
                consider(self.greedy(start), &mut best);
            }
        }
        best.unwrap_or((Vec::new(), 0))
    }
}

/// Gates followed on their qubits only by diagonal gates, which change no
/// probability of a final measurement in the computational basis, left
/// out; also returns how many were dropped.
fn without_diagonal_tail(gates: Vec<Op>, num_qubits: usize) -> (Vec<Op>, usize) {
    let mut blocked = vec![false; num_qubits];
    let mut keep = vec![true; gates.len()];
    for (i, gate) in gates.iter().enumerate().rev() {
        let free = gate.qubits().all(|q| !blocked[q]);
        if free && gate.full().1.is_diagonal() {
            keep[i] = false;
        } else {
            for q in gate.qubits() {
                blocked[q] = true;
            }
        }
    }
    let dropped = keep.iter().filter(|&&k| !k).count();
    let kept = gates
        .into_iter()
        .zip(keep)
        .filter_map(|(g, k)| k.then_some(g))
        .collect();
    (kept, dropped)
}

/// One step of the program a shot runs, on slots of the band.
#[derive(Clone, Debug)]
enum Step {
    /// A fused gate, as built for this band's state.
    Gate(usize),
    /// Measure the qubit in `slot` and record it as `qubit`. The collapse
    /// is left pending (see [`Plan::pass`]): the next gate on the slot, if
    /// any, takes it in.
    Measure { slot: usize, qubit: usize },
}

/// Renormalise the state once the weight of the outcomes drawn falls
/// below this (about 40 bits of outcomes at even odds). Until then nothing
/// is rescaled: amplitudes of `2^-20` of their size are far from any
/// underflow, in single precision too.
const RENORMALISE_BELOW: f64 = 1.0 / (1u64 << 40) as f64;

/// The fused gate `op` as the next gate on the slots in `folded`, which
/// have just been measured with outcomes `outcomes` (bit `j` the outcome
/// of `folded[j]`): the matrix that first takes each slot from the outcome
/// read to |0>, dropping the other half, then applies the gate. Returned
/// with the qubits it acts on (controls become targets).
fn with_folded_collapses(op: &Op, folded: &[usize], outcomes: usize) -> (Vec<usize>, Matrix) {
    let (qubits, matrix) = op.full();
    let dim = matrix.dim();
    let positions: Vec<usize> = folded
        .iter()
        .map(|s| {
            qubits
                .iter()
                .position(|q| q == s)
                .expect("a folded slot the gate touches")
        })
        .collect();
    let slot_bits: usize = positions.iter().map(|&p| 1 << p).sum();
    let read: usize = positions
        .iter()
        .enumerate()
        .map(|(j, &p)| ((outcomes >> j) & 1) << p)
        .sum();
    let mut entries = vec![C64::new(0.0, 0.0); dim * dim];
    // Column `c` of the product is the gate's column `c` with the folded
    // slots at 0, if `c` holds the outcomes read there, and zero otherwise.
    for c in (0..dim).filter(|&c| c & slot_bits == read) {
        for r in 0..dim {
            entries[r * dim + c] = matrix[(r, c & !slot_bits)];
        }
    }
    (qubits, Matrix::new(entries))
}

/// A plan's kernels for one state size (see [`Plan::kernels_for`]).
struct Kernels<'p, T: Real> {
    plan: &'p Plan,
    bits: u32,
    /// The kernel of each gate that takes in no collapse.
    plain: Vec<Option<Kernel<T>>>,
    /// For each gate that does, one per combination of outcomes, built on
    /// first use.
    variants: Vec<Vec<OnceLock<Kernel<T>>>>,
}

impl<T: Real> Kernels<'_, T> {
    /// The kernel of fused gate `i` for the outcomes `variant` of the
    /// slots it takes in.
    fn get(&self, i: usize, variant: usize) -> &Kernel<T> {
        if let Some(kernel) = &self.plain[i] {
            return kernel;
        }
        self.variants[i][variant].get_or_init(|| {
            let (qubits, matrix) =
                with_folded_collapses(&self.plan.ops[i], &self.plan.folded[i], variant);
            Kernel::new(&matrix, &qubits, &[], self.bits)
        })
    }
}

/// A circuit compiled for sweep sampling: its gates on the slots of the
/// band, in the order of the sweep, fused between measurements.
#[derive(Clone, Debug)]
pub struct Plan {
    num_qubits: usize,
    band: usize,
    order: Vec<usize>,
    ops: Vec<Op>,
    /// `folded[i]`: the slots whose collapses fused gate `i` takes in, in
    /// the order of the bits of its variants.
    folded: Vec<Vec<usize>>,
    steps: Vec<Step>,
    /// Gates in the circuit, and how many of them the diagonal tail took.
    pub gates: usize,
    pub dropped: usize,
}

impl Plan {
    /// The plan for `circuit` (gates, then measurements only), with gates
    /// fused to `max_fused_qubits`; `None` for noise, resets, feedback or
    /// mid-circuit measurements.
    pub fn for_circuit(circuit: &Circuit, max_fused_qubits: usize) -> Option<Plan> {
        if circuit.has_noise() || circuit.has_feedback() {
            return None;
        }
        let split = terminal_measurements(circuit)?;
        let n = circuit.num_qubits;
        let all: Vec<Op> = circuit.instructions[..split]
            .iter()
            .filter_map(|i| match i {
                Instruction::Gate { gate, qubits } => Some(gate_op(gate, qubits)),
                _ => None,
            })
            .collect();
        let gates = all.len();
        let (kept, dropped) = without_diagonal_tail(all, n);
        let sweep = Sweep::new(n, kept);
        let (order, band) = sweep.best_order();
        let (events, _) = sweep.schedule(&order);
        // Slots: the lowest free one for each qubit as it starts.
        let mut slot_of = vec![usize::MAX; n];
        let mut free: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        let mut fresh = 0;
        let mut ops = Vec::with_capacity(events.len());
        let mut measures: Vec<Option<(usize, usize)>> = Vec::with_capacity(events.len());
        for event in events {
            match event {
                Event::Gate(i) => {
                    let gate = &sweep.gates[i];
                    for q in gate.qubits() {
                        if slot_of[q] == usize::MAX {
                            slot_of[q] = match free.pop() {
                                Some(Reverse(s)) => s,
                                None => {
                                    fresh += 1;
                                    fresh - 1
                                }
                            };
                        }
                    }
                    ops.push(Op {
                        targets: gate.targets.iter().map(|&q| slot_of[q]).collect(),
                        controls: gate
                            .controls
                            .iter()
                            .map(|&(q, v)| (slot_of[q], v))
                            .collect(),
                        matrix: gate.matrix.clone(),
                    });
                    measures.push(None);
                }
                Event::Measure(q) => {
                    let slot = slot_of[q];
                    // A marker the fuser keeps alone, as a barrier on its
                    // slot: no gate on the slot's next qubit moves above it.
                    ops.push(Op {
                        targets: vec![slot],
                        controls: Vec::new(),
                        matrix: Matrix::identity(1),
                    });
                    measures.push(Some((slot, q)));
                    free.push(Reverse(slot));
                }
            }
        }
        debug_assert_eq!(fresh, band);
        let mut fused = Vec::new();
        let mut steps = Vec::new();
        for (seed, op) in fuse_indexed(&ops, max_fused_qubits.max(1), |i| measures[i].is_none()) {
            match measures[seed] {
                Some((slot, qubit)) => steps.push(Step::Measure { slot, qubit }),
                None => {
                    steps.push(Step::Gate(fused.len()));
                    fused.push(op);
                }
            }
        }
        // Each measurement's collapse goes into the next gate on its slot
        // (the first gate of the slot's next qubit). A slot no later gate
        // touches stays pending to the end of the pass.
        let mut folded = vec![Vec::new(); fused.len()];
        let mut waiting: Vec<usize> = Vec::new();
        for step in &steps {
            match *step {
                Step::Measure { slot, .. } => waiting.push(slot),
                Step::Gate(i) => waiting.retain(|&slot| {
                    let touches = fused[i].qubits().any(|q| q == slot);
                    if touches {
                        folded[i].push(slot);
                    }
                    !touches
                }),
            }
        }
        Some(Plan {
            num_qubits: n,
            band,
            order,
            ops: fused,
            folded,
            steps,
            gates,
            dropped,
        })
    }

    /// The most qubits alive at once: the shot's state has `2^band`
    /// amplitudes.
    pub fn band(&self) -> usize {
        self.band
    }

    /// The order in which qubits are finished (and measured).
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// Fused gates per shot.
    pub fn kernels(&self) -> usize {
        self.ops.len()
    }

    /// The fused gates as kernels for a state of the band's size. A gate
    /// that takes in collapses gets one kernel per combination of their
    /// outcomes, each built the first time a shot needs it: a run of a few
    /// shots would otherwise spend more on building kernels than on
    /// running them (2 steps of the kicked Ising circuit, one shot:
    /// 1.4 ms against 0.6 ms with every variant built up front).
    fn kernels_for<T: Real>(&self, state: &StateVector<T>) -> Kernels<'_, T> {
        let bits = state.block_bits();
        let plain = self
            .ops
            .iter()
            .zip(&self.folded)
            .map(|(op, folded)| {
                folded
                    .is_empty()
                    .then(|| Kernel::new(&op.matrix, &op.targets, &op.controls, bits))
            })
            .collect();
        let variants = self
            .folded
            .iter()
            .map(|folded| {
                if folded.is_empty() {
                    Vec::new()
                } else {
                    (0..1usize << folded.len())
                        .map(|_| OnceLock::new())
                        .collect()
                }
            })
            .collect();
        Kernels {
            plan: self,
            bits,
            plain,
            variants,
        }
    }

    /// One pass of the sweep on `state` (|0...0> of `band` qubits; left
    /// in no particular state, for [`Plan::clear`]), with
    /// `decide(qubit, p1)` choosing each bit given its probability of
    /// reading 1. Writes the bits into `bits` and returns the probability
    /// of the bits chosen (0 as soon as one had probability 0).
    ///
    /// A measurement costs one read of part of the state and no write.
    /// Its collapse stays pending: the slot's bit is held in
    /// `(pending, read)`, the probabilities that follow are read on the
    /// subspace where every pending slot holds its outcome (so the other
    /// halves, still in memory, are never seen), and the next gate on the
    /// slot runs as a variant that maps the outcome read to |0> and drops
    /// the rest ([`with_folded_collapses`]), which is the reset the next
    /// qubit needs. Nothing is renormalised: `weight` is the subspace's
    /// squared norm, the product of the probabilities drawn, and each
    /// probability is read relative to it. Once it falls below
    /// [`RENORMALISE_BELOW`], one diagonal pass zeroes everything outside
    /// the subspace and rescales the rest to norm 1 (the pending slots keep
    /// their outcomes, which their variants still expect).
    fn pass<T: Real>(
        &self,
        state: &mut StateVector<T>,
        kernels: &Kernels<'_, T>,
        parallel: bool,
        bits: &mut [bool],
        mut decide: impl FnMut(usize, f64) -> bool,
    ) -> f64 {
        let mut probability = 1.0;
        let mut weight = 1.0;
        let (mut pending, mut read) = (0usize, 0usize);
        let bits_of_state = state.block_bits();
        for step in &self.steps {
            match *step {
                Step::Gate(i) => {
                    let folded = &self.folded[i];
                    let variant = folded
                        .iter()
                        .enumerate()
                        .map(|(j, &slot)| ((read >> slot) & 1) << j)
                        .sum::<usize>();
                    // SAFETY: the kernel was built for this state's full
                    // block range, and the state's layout is the identity
                    // (nothing here relabels it).
                    unsafe {
                        kernels
                            .get(i, variant)
                            .apply(state.raw_mut().as_mut_ptr(), parallel)
                    };
                    for &slot in folded {
                        pending &= !(1 << slot);
                        read &= !(1 << slot);
                    }
                }
                Step::Measure { slot, qubit } => {
                    let bit_of_slot = 1 << slot;
                    let one =
                        state.weight_where(pending | bit_of_slot, read | bit_of_slot, parallel);
                    let p1 = (one / weight).clamp(0.0, 1.0);
                    let bit = decide(qubit, p1);
                    let p = if bit { p1 } else { 1.0 - p1 };
                    probability *= p;
                    if p == 0.0 {
                        return 0.0;
                    }
                    bits[qubit] = bit;
                    weight *= p;
                    pending |= bit_of_slot;
                    if bit {
                        read |= bit_of_slot;
                    }
                    if weight < RENORMALISE_BELOW {
                        Self::renormalise(state, pending, read, weight, bits_of_state, parallel);
                        weight = 1.0;
                    }
                }
            }
        }
        probability
    }

    /// Zero the amplitudes outside the subspace where the slots of
    /// `pending` read `read`, and scale the rest from squared norm `weight`
    /// to 1: diagonal passes on at most [`crate::kernels::MAX_GATE_QUBITS`]
    /// slots each, the scale in the first.
    fn renormalise<T: Real>(
        state: &mut StateVector<T>,
        pending: usize,
        read: usize,
        weight: f64,
        bits_of_state: u32,
        parallel: bool,
    ) {
        let slots: Vec<usize> = (0..usize::BITS as usize)
            .filter(|&s| (pending >> s) & 1 == 1)
            .collect();
        let mut scale = 1.0 / weight.sqrt();
        for group in slots.chunks(crate::kernels::MAX_GATE_QUBITS) {
            let wanted: usize = group
                .iter()
                .enumerate()
                .map(|(j, &s)| ((read >> s) & 1) << j)
                .sum();
            let entries: Vec<C64> = (0..1usize << group.len())
                .map(|k| C64::new(if k == wanted { scale } else { 0.0 }, 0.0))
                .collect();
            let kernel =
                crate::kernels::DiagonalPlan::<T>::new(&entries, group, &[], bits_of_state);
            // SAFETY: as in `pass`.
            unsafe { kernel.apply(state.raw_mut().as_mut_ptr(), parallel) };
            scale = 1.0;
        }
    }

    /// A fresh state for one pass.
    fn state<T: Real>(&self) -> std::io::Result<StateVector<T>> {
        StateVector::<T>::zero(self.band)
    }

    /// Put `state` back to exactly |0...0> after a pass.
    fn clear<T: Real>(state: &mut StateVector<T>) {
        state.raw_mut().fill(T::from_f64(0.0));
        state.set(0, C64::new(1.0, 0.0));
    }

    /// The exact probability that the circuit's qubits read `bits` (one
    /// per qubit), from one pass with every bit forced: the product of
    /// each bit's conditional probability given the bits before it. For
    /// tests and checks.
    pub fn probability<T: Real>(&self, bits: &[bool]) -> std::io::Result<f64> {
        let mut state = self.state::<T>()?;
        let kernels = self.kernels_for(&state);
        let mut out = vec![false; self.num_qubits];
        let p = self.pass(&mut state, &kernels, true, &mut out, |q, _| bits[q]);
        // Qubits no gate touches read 0.
        let untouched_ok = (0..self.num_qubits).all(|q| out[q] == bits[q]);
        Ok(if untouched_ok { p } else { 0.0 })
    }

    /// `shots` samples of every qubit, each a word list (qubit `q` is bit
    /// `q % 64` of word `q / 64`), drawn from `seed`.
    pub fn sample<T: Real>(&self, shots: usize, seed: u64) -> std::io::Result<Vec<Vec<u64>>> {
        let words = self.num_qubits.div_ceil(64).max(1);
        let mut rng = Pcg64::seed_from_u64(seed);
        // One stream per shot, so the samples do not depend on threads.
        let seeds: Vec<u64> = (0..shots).map(|_| rng.random()).collect();
        let one = |state: &mut StateVector<T>,
                   kernels: &Kernels<'_, T>,
                   parallel: bool,
                   bits: &mut Vec<bool>,
                   seed: u64| {
            let mut rng = Pcg64::seed_from_u64(seed);
            bits.fill(false);
            self.pass(state, kernels, parallel, bits, |_, p1| {
                rng.random::<f64>() < p1
            });
            Self::clear(state);
            let mut record = vec![0u64; words];
            for (q, _) in bits.iter().enumerate().filter(|(_, b)| **b) {
                record[q / 64] |= 1 << (q % 64);
            }
            record
        };
        let bytes = (2usize << self.band) * size_of::<T>();
        if bytes <= PARALLEL_SHOTS_BYTES && shots > 1 {
            let probe = self.state::<T>()?;
            let kernels = self.kernels_for(&probe);
            let kernels = &kernels;
            seeds
                .par_iter()
                .with_min_len(min_shots_per_job(self.band, shots))
                .map_init(
                    || (self.state::<T>(), vec![false; self.num_qubits]),
                    |(state, bits), &seed| match state {
                        Ok(state) => Ok(one(state, kernels, false, bits, seed)),
                        Err(e) => Err(std::io::Error::new(e.kind(), e.to_string())),
                    },
                )
                .collect()
        } else {
            let mut state = self.state::<T>()?;
            let kernels = self.kernels_for(&state);
            let mut bits = vec![false; self.num_qubits];
            Ok(seeds
                .iter()
                .map(|&seed| one(&mut state, &kernels, true, &mut bits, seed))
                .collect())
        }
    }
}

/// Run `circuit` by sweep sampling for `shots` shots.
pub fn run<T: Real>(
    circuit: &Circuit,
    shots: usize,
    options: &Options,
) -> Result<RunResult, String> {
    let start = Instant::now();
    let plan = Plan::for_circuit(circuit, options.max_fused_qubits).ok_or(
        "the sweep backend needs a circuit without noise, resets or feedback, with every \
         measurement at the end",
    )?;
    if plan.band > MAX_BAND {
        return Err(format!(
            "the sweep backend's band for this circuit is {} qubits, more than {MAX_BAND}",
            plan.band
        ));
    }
    let plan_seconds = start.elapsed().as_secs_f64();
    let seed = match options.seed {
        Some(seed) => seed,
        None => rand::rng().random(),
    };
    let start = Instant::now();
    let records = plan.sample::<T>(shots, seed).map_err(|e| e.to_string())?;
    let measures: Vec<(usize, usize)> = circuit
        .instructions
        .iter()
        .filter_map(|i| match i {
            Instruction::Measure { qubit, clbit } => Some((*qubit, *clbit)),
            _ => None,
        })
        .collect();
    let clbits = circuit.num_clbits;
    let counts = if clbits <= 128 {
        let keys: Vec<u128> = records
            .par_iter()
            .map(|record| {
                measures.iter().fold(0u128, |key, &(q, c)| {
                    key | (((record[q / 64] >> (q % 64)) & 1) as u128) << c
                })
            })
            .collect();
        counts_from_keys(keys, clbits)
    } else {
        let mut counts = BTreeMap::new();
        for record in &records {
            let mut bits = vec![false; clbits];
            for &(q, c) in &measures {
                bits[c] = (record[q / 64] >> (q % 64)) & 1 == 1;
            }
            *counts.entry(bitstring(&bits)).or_default() += 1;
        }
        counts
    };
    let stats = Stats {
        gates: plan.gates,
        kernels: plan.kernels(),
        passes: shots * plan.steps.len(),
        gate_seconds: plan_seconds + start.elapsed().as_secs_f64(),
        peak_active_qubits: Some(plan.band),
        ..Stats::default()
    };
    Ok(RunResult { counts, stats })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Gate;

    #[test]
    fn a_chain_of_two_qubit_gates_needs_two_qubits() {
        // CX ladders down a line: each qubit finishes once its right
        // neighbour has started.
        let mut c = Circuit::new(12);
        for q in 0..12 {
            c.h(q);
        }
        for q in 0..11 {
            c.gate(Gate::CX, &[q, q + 1]);
        }
        c.measure_all();
        let plan = Plan::for_circuit(&c, 4).unwrap();
        assert_eq!(plan.band(), 2);
    }

    #[test]
    fn diagonal_gates_at_the_end_are_dropped() {
        let mut c = Circuit::new(3);
        c.h(0).h(1).h(2);
        c.gate(Gate::CZ, &[0, 1]);
        c.gate(Gate::CZ, &[1, 2]);
        c.t(2);
        c.measure_all();
        let plan = Plan::for_circuit(&c, 4).unwrap();
        assert_eq!(plan.dropped, 3);
        assert_eq!(plan.band(), 1);
    }
}
