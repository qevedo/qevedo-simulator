//! Number sectors: circuits that never change the number of 1s.
//!
//! Many circuits never move amplitude between basis states with different
//! numbers of 1s: chemistry ansatzes built from Givens rotations, Heisenberg
//! and Fermi-Hubbard evolution in the Jordan-Wigner encoding, particle
//! hopping, quantum walks, anything made of `XX + YY` exchange and phases.
//! Started from a basis state with `k` ones, such a circuit's state lives on
//! the `C(n, k)` basis states with `k` ones, not on all `2^n`: 32 qubits
//! with 4 particles need 35,960 amplitudes instead of 4.3 billion. Fermionic
//! simulators keep a fixed particle number for the same reason (OpenFermion's
//! sparse operators restricted to a number sector; Fermionic Quantum
//! Emulator, Rubin et al., arXiv:2104.13944); this backend finds the
//! property in the gates of any circuit instead of asking for it.
//!
//! **Finding it.** The circuit is split in two, a gate at a time. A gate whose
//! qubits no gate of the second part has touched yet, and that maps the
//! current basis state to one basis state (its column has a single nonzero
//! entry: `X`, `CX` on a known control, phases), runs classically on the
//! starting basis state: it commutes with everything already in the second
//! part, because they share no qubit. Every other gate goes to the second
//! part, which is grouped into blocks and must conserve
//! the number: no block may have an entry between local patterns of
//! different weight. Blocks matter because `RXX` and `RYY` each change the
//! number and their product on a pair does not; the check runs on blocks
//! of two qubits, built as the gates arrive (`Pairs`), which hold a pair's
//! whole exchange, and the blocks are then fused wider for speed. A circuit that fails is
//! left to the other backends.
//!
//! **Indexing.** Amplitude `i` belongs to the `i`-th basis state with `k`
//! ones in increasing order, which is colexicographic order of the
//! positions of the ones: the rank of a state with ones at `p_0 < p_1 < ...`
//! is `Σ_j C(p_j, j + 1)` (the combinatorial number system). The next state
//! in order comes from Gosper's bit trick, so a pass over the sector walks
//! states and ranks together, and the rank of any other state is a sum of
//! one table entry per byte: the entry for byte `b` given `c` ones below
//! it, for `n / 8` lookups per rank, in tables of `(k + 1) * 256` entries a
//! byte.
//!
//! **Applying a block.** A block on `m` qubits mixes, for each setting of
//! the other qubits, only local patterns of equal weight `w`: the `C(m, w)`
//! states that agree outside the block and have `w` ones inside form a
//! group the block maps to itself. A pass visits the groups directly: for
//! each weight whose sub-block is not the identity, it walks the settings
//! of the other `n - m` qubits with `k - w` ones (Gosper's step on `n - m`
//! bits, a zero bit inserted at each of the block's qubits), ranks the
//! group's members, gathers their amplitudes, multiplies them by the
//! block's `w`-th diagonal sub-block and writes them back. The patterns
//! with no 1 and with every 1 are groups of one state, multiplied by a
//! phase; the phase of the larger of the two is divided out of the block
//! as a global phase, so its states (77% of the sector at 3 ones in 48
//! qubits, for a block of four) are not visited at all. Groups are
//! disjoint, so chunks of them run on separate threads with no locks.
//!
//! **Sampling.** Shots are drawn as sorted targets in `[0, total)` and read
//! off in one walk over the cumulative probabilities, as the state vector
//! samples.

use std::time::Instant;

use rand::{Rng, RngExt, SeedableRng};
use rand_pcg::Pcg64;
use rayon::prelude::*;

use crate::circuit::{Circuit, Instruction};
use crate::fusion::{Op, fuse};
use crate::matrix::{C64, Matrix};
use crate::simulator::{Options, RunResult, Stats, count_outcomes, gate_op, terminal_measurements};

/// Entries smaller than this are zero when deciding whether a gate maps a
/// basis state to one basis state, or whether a block keeps the number.
/// Products of gates that conserve it, such as `RXX(θ) RYY(θ)`, leave
/// rounding errors of about 1e-16 where the exact product has a zero.
const ZERO: f64 = 1e-12;

/// The widest circuit the backend takes: basis states are `u64` words, and
/// Gosper's step needs one spare bit.
pub const MAX_QUBITS: usize = 63;

/// `C(a, b)` for `a, b <= 64` (`C(64, 32)` is below `2^61`); 0 when `b > a`.
fn binomial(a: usize, b: usize) -> u64 {
    if b > a {
        return 0;
    }
    let b = b.min(a - b);
    let mut out: u64 = 1;
    for i in 0..b as u64 {
        // Exact at every step: out is C(a - b + i, i) times an integer
        // factor; the product fits in u128 for a <= 64.
        out = ((out as u128 * (a as u64 - b as u64 + i + 1) as u128) / (i + 1) as u128) as u64;
    }
    out
}

/// The number of basis states of `n` qubits with `k` ones, `C(n, k)`.
pub fn dimension(n: usize, k: usize) -> u64 {
    binomial(n, k)
}

/// The `rank`-th basis state of `n` qubits with `k` ones in increasing
/// order (`rank < C(n, k)`).
fn unrank(n: usize, k: usize, rank: u64) -> u64 {
    let mut rest = rank;
    let mut x = 0u64;
    // The highest one first: the largest p with C(p, j) <= rest.
    let mut p = n;
    for j in (1..=k).rev() {
        p -= 1;
        while binomial(p, j) > rest {
            p -= 1;
        }
        x |= 1 << p;
        rest -= binomial(p, j);
    }
    x
}

/// The basis states of `n` qubits with `k` ones, ranked in increasing
/// order.
#[derive(Clone, Debug)]
pub struct Sector {
    n: usize,
    k: usize,
    dim: usize,
    /// `table[(byte * (k + 1) + c) * 256 + b]`: what byte `byte` holding
    /// the bits `b`, with `c` ones below it, adds to the rank.
    table: Vec<u64>,
}

impl Sector {
    pub fn new(n: usize, k: usize) -> Sector {
        assert!(
            n <= MAX_QUBITS && k <= n,
            "sector of {k} ones in {n} qubits"
        );
        let bytes = n.div_ceil(8).max(1);
        let mut table = vec![0u64; bytes * (k + 1) * 256];
        for byte in 0..bytes {
            for c in 0..=k {
                for b in 0..256usize {
                    let mut rank = 0u64;
                    let mut j = 0;
                    for bit in 0..8 {
                        if b >> bit & 1 == 1 {
                            // The (c + j)-th one overall, at position
                            // 8 byte + bit. Entries that no state of the
                            // sector reaches (more than k ones) wrap
                            // harmlessly.
                            rank = rank.wrapping_add(binomial(8 * byte + bit, c + j + 1));
                            j += 1;
                        }
                    }
                    table[(byte * (k + 1) + c) * 256 + b] = rank;
                }
            }
        }
        Sector {
            n,
            k,
            dim: binomial(n, k) as usize,
            table,
        }
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    /// The number of ones.
    pub fn ones(&self) -> usize {
        self.k
    }

    pub fn len(&self) -> usize {
        self.dim
    }

    pub fn is_empty(&self) -> bool {
        self.dim == 0
    }

    /// The position of basis state `x` (which must have `k` ones of `n`).
    #[inline]
    pub fn rank(&self, x: u64) -> usize {
        debug_assert_eq!(x.count_ones() as usize, self.k);
        debug_assert!(self.n == 64 || x >> self.n == 0);
        let mut rank = 0u64;
        let mut c = 0usize;
        let mut rest = x;
        let mut row = 0usize;
        while rest != 0 {
            let b = (rest & 0xff) as usize;
            rank = rank.wrapping_add(self.table[(row + c) * 256 + b]);
            c += b.count_ones() as usize;
            rest >>= 8;
            row += self.k + 1;
        }
        rank as usize
    }

    /// What bytes `lo..=hi` of basis state `x` add to its rank. States that
    /// differ only in those bytes and have as many ones there share the
    /// rest of the sum, so ranking the members of a group (which differ
    /// only on a block's qubits) needs only the bytes the block spans.
    #[inline]
    fn span(&self, x: u64, lo: usize, hi: usize) -> u64 {
        let mut c = (x & ((1u64 << (8 * lo)) - 1)).count_ones() as usize;
        let mut rank = 0u64;
        for byte in lo..=hi {
            let b = ((x >> (8 * byte)) & 0xff) as usize;
            rank = rank.wrapping_add(self.table[(byte * (self.k + 1) + c) * 256 + b]);
            c += b.count_ones() as usize;
        }
        rank
    }

    /// The basis state at position `rank`.
    pub fn unrank(&self, rank: usize) -> u64 {
        debug_assert!(rank < self.dim);
        unrank(self.n, self.k, rank as u64)
    }

    /// The basis state after `x` in increasing order (Gosper's hack), for
    /// `x` with at least one 1 that is not the last state of the sector.
    #[inline]
    pub fn next(x: u64) -> u64 {
        let low = x & x.wrapping_neg();
        let ripple = x + low;
        // Gosper's `/ low` as a shift: `low` is a power of two.
        (((ripple ^ x) >> 2) >> low.trailing_zeros()) | ripple
    }
}

/// A number-conserving block: a fused gate, as a plain matrix on its
/// qubits, split into the groups of local patterns it mixes.
#[derive(Clone, Debug)]
struct Block {
    /// `deposit[p]`: local pattern `p` (bit j = `qubits[j]`) as bits of a
    /// basis state.
    deposit: Vec<u64>,
    qubits: Vec<usize>,
    /// The block's qubits in increasing order, where [`Block::expand`]
    /// opens a gap.
    sorted: Vec<usize>,
    /// For each weight `w`, the patterns of that weight in increasing order
    /// and the sub-block between them (row-major), or `None` if it is the
    /// identity exactly.
    classes: Vec<Option<(Vec<usize>, Vec<C64>)>>,
}

impl Block {
    /// The block for `matrix` on `qubits`, if it conserves the number, in a
    /// sector of `k` ones in `n` qubits, and the global phase taken out of
    /// it.
    ///
    /// The patterns with no 1 and with every 1 are classes of one state
    /// each, so the block multiplies their groups by a phase. Most passes
    /// would then touch every amplitude of the sector just for that phase:
    /// at 3 ones in 48 qubits, 77% of the states have no 1 on a given
    /// block of four. So the phase of whichever of the two classes has more
    /// states is divided out of the whole block (an exact global phase,
    /// returned for the caller to keep) and that class becomes the identity,
    /// which no pass visits.
    fn new(qubits: Vec<usize>, matrix: &Matrix, n: usize, k: usize) -> Option<(Block, C64)> {
        if !conserves(&qubits, matrix) {
            return None;
        }
        let m = qubits.len();
        let size = 1usize << m;
        let deposit: Vec<u64> = (0..size)
            .map(|p| {
                (0..m)
                    .filter(|j| p >> j & 1 == 1)
                    .map(|j| 1u64 << qubits[j])
                    .sum()
            })
            .collect();
        // States outside the block's qubits that complete each one-state
        // class: C(n - m, k) for no 1 here, C(n - m, k - m) for all 1s.
        let empty = binomial(n - m, k);
        let full = if k >= m { binomial(n - m, k - m) } else { 0 };
        let (one, pattern) = if empty >= full { (0, 0) } else { (m, size - 1) };
        let mut phase = matrix[(pattern, pattern)];
        // A conserving unitary has a phase there; anything else (a
        // non-unitary `Gate::Unitary`) is left as it is.
        if (phase.norm() - 1.0).abs() > 1e-9 {
            phase = C64::new(1.0, 0.0);
        }
        let scale = C64::new(1.0, 0.0) / phase;
        let classes = (0..=m)
            .map(|w| {
                if w == one {
                    return None;
                }
                let patterns: Vec<usize> =
                    (0..size).filter(|p| p.count_ones() as usize == w).collect();
                let entries: Vec<C64> = patterns
                    .iter()
                    .flat_map(|&r| patterns.iter().map(move |&c| matrix[(r, c)] * scale))
                    .collect();
                let identity = entries.iter().enumerate().all(|(e, &v)| {
                    let d = patterns.len();
                    v == C64::new((e / d == e % d) as u8 as f64, 0.0)
                });
                (!identity).then_some((patterns, entries))
            })
            .collect();
        let mut sorted = qubits.clone();
        sorted.sort_unstable();
        Some((
            Block {
                deposit,
                qubits,
                sorted,
                classes,
            },
            phase,
        ))
    }

    /// The basis state whose bits outside the block's qubits are those of
    /// `c` in order, with 0 on the block's qubits: a zero bit inserted at
    /// each of the block's positions, lowest first.
    #[inline]
    fn expand(&self, c: u64) -> u64 {
        let mut x = c;
        for &q in &self.sorted {
            let low = (1u64 << q) - 1;
            x = (x & low) | ((x & !low) << 1);
        }
        x
    }
}

/// The two parts of a circuit that conserves the number: the basis state
/// (and its phase) its classical gates prepare, and the fused blocks that
/// follow.
#[derive(Clone, Debug)]
pub struct Plan {
    num_qubits: usize,
    start: u64,
    phase: C64,
    blocks: Vec<Block>,
    gates: usize,
    /// Whether every gate on two or more qubits acts on neighbours `q`,
    /// `q + 1` (a chain, which suits a matrix product state).
    chain: bool,
}

impl Plan {
    /// The plan for `ops` on `n` qubits from `|0...0>`, fused to blocks of
    /// at most `max_fused` qubits, or `None` if the circuit is not one
    /// this backend can run (too wide, or the number is not conserved).
    /// `max_dimension` stops early, before fusing, if the sector would be
    /// larger.
    pub fn new(
        n: usize,
        ops: impl IntoIterator<Item = Op>,
        max_fused: usize,
        max_dimension: u64,
    ) -> Option<Plan> {
        Plan::build(n, ops, max_fused, max_dimension, false)
    }

    /// [`Plan::new`], refusing at once any one-qubit gate that is not
    /// diagonal after the preparations (when `quick` is set).
    ///
    /// `Backend::Auto` asks every circuit whether it keeps the number, so
    /// the answer must be cheap for the circuits that do not, which are
    /// most. Those almost always have a one-qubit gate that mixes 0 and 1
    /// (`H`, `RX`, `SX`, `U`) where the state is no longer a basis state,
    /// and a circuit built from exchange and phases has none: its mixing is
    /// in two-qubit gates (`RXX`, `RYY`, `XX+YY`, Givens rotations). Such a
    /// gate is refused before any product is formed. Circuits that keep the
    /// number only through one-qubit basis changes inside a pair's block
    /// (an `RXX` written as `H`, `CX`, `RZ`, `CX`, `H`) then run elsewhere
    /// under `auto`, and on this backend when asked for by name.
    fn build(
        n: usize,
        ops: impl IntoIterator<Item = Op>,
        max_fused: usize,
        max_dimension: u64,
        quick: bool,
    ) -> Option<Plan> {
        if n > MAX_QUBITS {
            return None;
        }
        let mut start = 0u64;
        let mut phase = C64::new(1.0, 0.0);
        let mut touched = vec![false; n];
        let mut pairs = Pairs::new(n);
        let mut gates = 0;
        for op in ops {
            gates += 1;
            let (qubits, matrix) = op.full();
            if qubits.iter().all(|&q| !touched[q]) {
                if let Some((image, factor)) = classical_image(&qubits, &matrix, start) {
                    start = image;
                    phase *= factor;
                    continue;
                }
            }
            if quick && qubits.len() == 1 && !matrix.is_diagonal() {
                return None;
            }
            for &q in &qubits {
                touched[q] = true;
            }
            if !pairs.push(qubits, &matrix) {
                return None;
            }
        }
        let pairs = pairs.finish()?;
        let chain = pairs.iter().all(|op| match op.targets[..] {
            [_] => true,
            [a, b] => a.abs_diff(b) == 1,
            _ => false,
        });
        if dimension(n, start.count_ones() as usize) > max_dimension {
            return None;
        }
        // The pair blocks all keep the number, so their products do too:
        // fuse them as wide as asked, for fewer passes.
        let k = start.count_ones() as usize;
        let mut blocks = Vec::new();
        for op in fuse(&pairs, max_fused.max(2)) {
            let (qubits, matrix) = op.full();
            let (block, factor) = Block::new(qubits, &matrix, n, k)?;
            // A global phase commutes with everything: it goes on the
            // starting amplitude.
            phase *= factor;
            blocks.push(block);
        }
        Some(Plan {
            num_qubits: n,
            start,
            phase,
            blocks,
            gates,
            chain,
        })
    }

    /// The plan for the unitary part of `circuit` (its gates before the
    /// final measurements), or `None` if it has noise, resets, feedback or
    /// measurements followed by gates, or does not conserve the number.
    ///
    /// With `quick` (as `Backend::Auto` asks), a one-qubit gate that is not
    /// diagonal after the preparations refuses the circuit at once (see
    /// [`Plan::build`]).
    pub fn for_circuit(
        circuit: &Circuit,
        max_fused: usize,
        max_dimension: u64,
        quick: bool,
    ) -> Option<Plan> {
        if circuit.num_qubits > MAX_QUBITS {
            return None;
        }
        let split = terminal_measurements(circuit)?;
        // Lowered one at a time: most circuits are refused after a few
        // gates.
        let ops = circuit.instructions[..split]
            .iter()
            .filter_map(|i| match i {
                Instruction::Gate { gate, qubits } => Some(gate_op(gate, qubits)),
                _ => None,
            });
        Plan::build(circuit.num_qubits, ops, max_fused, max_dimension, quick)
    }

    /// The number of ones the circuit keeps.
    pub fn ones(&self) -> usize {
        self.start.count_ones() as usize
    }

    /// The number of amplitudes the backend holds, `C(n, k)`.
    pub fn dimension(&self) -> u64 {
        dimension(self.num_qubits, self.ones())
    }

    /// Whether every gate on two or more qubits acts on a pair of
    /// neighbours `q`, `q + 1`: then a matrix product state is usually
    /// faster than the sector (`benchmarks/bench_sector.py`: Heisenberg
    /// chains of 40 and 48 qubits).
    pub fn is_chain(&self) -> bool {
        self.chain
    }

    /// The fused blocks, one pass over the sector each.
    pub fn passes(&self) -> usize {
        self.blocks.len()
    }

    /// Run the plan: the state in the sector.
    pub fn simulate(&self) -> SectorState {
        let sector = Sector::new(self.num_qubits, self.ones());
        let mut amplitudes = vec![C64::new(0.0, 0.0); sector.len()];
        amplitudes[sector.rank(self.start)] = self.phase;
        let mut state = SectorState { sector, amplitudes };
        for block in &self.blocks {
            state.apply(block);
        }
        state
    }
}

/// Gates grouped into blocks of at most two qubits, as they arrive, each
/// checked for the number as soon as it is complete.
///
/// Exchange is a product of gates on a pair that each change the number
/// (`RXX` and `RYY`, or the `H`, `CX` and `RZ` ladders Qiskit writes for
/// them), so the check must run on products. A pair's block takes every
/// later gate on the same two qubits and every gate on one of them, until a
/// gate couples one of them to a third qubit: then it is complete, and
/// checked. Gates on a lone qubit wait and join the next block on it. Wider
/// gates are blocks of their own. Blocks of two qubits hold a pair's whole
/// exchange and nothing else; blocks fused wider could take in half of the
/// next pair's ladder.
///
/// Most circuits that are not for this backend fail at their first
/// complete block, so `Backend::Auto` pays for a few small products, not
/// for fusing the whole circuit. Blocks are emitted as they complete, which
/// keeps every dependency: a block that shares a qubit with an earlier one
/// starts only after the earlier one is complete.
struct Pairs {
    /// The open block on each qubit, if any (an index into `open`).
    on: Vec<Option<usize>>,
    open: Vec<Option<(Vec<usize>, Matrix)>>,
    done: Vec<Op>,
}

impl Pairs {
    fn new(n: usize) -> Pairs {
        Pairs {
            on: vec![None; n],
            open: Vec::new(),
            done: Vec::new(),
        }
    }

    /// Complete open block `b`: false if it changes the number.
    fn close(&mut self, b: usize) -> bool {
        let (qubits, matrix) = self.open[b].take().expect("open block");
        for &q in &qubits {
            self.on[q] = None;
        }
        let keeps = conserves(&qubits, &matrix);
        self.done.push(Op {
            targets: qubits,
            controls: Vec::new(),
            matrix,
        });
        keeps
    }

    /// Add a gate: false as soon as a complete block changes the number.
    fn push(&mut self, qubits: Vec<usize>, matrix: &Matrix) -> bool {
        if let [q] = qubits[..] {
            match self.on[q] {
                Some(b) => {
                    let (on, block) = self.open[b].as_mut().expect("open block");
                    *block = matrix.embed(&qubits, on).mul(block);
                }
                None => {
                    self.on[q] = Some(self.open.len());
                    self.open.push(Some((qubits, matrix.clone())));
                }
            }
            return true;
        }
        if qubits.len() == 2 {
            if let (Some(a), Some(b)) = (self.on[qubits[0]], self.on[qubits[1]]) {
                if a == b {
                    // Both qubits already in one block, which is then this
                    // pair's.
                    let (on, block) = self.open[a].as_mut().expect("open block");
                    *block = matrix.embed(&qubits, on).mul(block);
                    return true;
                }
            }
        }
        // A new block: gates waiting on a lone qubit join it, blocks with
        // other qubits are complete.
        let mut block = Matrix::identity(qubits.len());
        for &q in &qubits {
            if let Some(b) = self.on[q] {
                if self.open[b].as_ref().expect("open block").0.len() == 1 {
                    let (on, single) = self.open[b].take().expect("open block");
                    block = single.embed(&on, &qubits).mul(&block);
                    self.on[q] = None;
                } else if !self.close(b) {
                    return false;
                }
            }
        }
        let block = matrix.mul(&block);
        let b = self.open.len();
        self.open.push(Some((qubits.clone(), block)));
        if qubits.len() > 2 {
            return self.close(b);
        }
        for &q in &qubits {
            self.on[q] = Some(b);
        }
        true
    }

    /// The blocks, in an order that keeps every dependency, if all keep the
    /// number.
    fn finish(mut self) -> Option<Vec<Op>> {
        for b in 0..self.open.len() {
            if self.open[b].is_some() && !self.close(b) {
                return None;
            }
        }
        Some(self.done)
    }
}

/// Whether `matrix` on `qubits` has no entry between local patterns with
/// different numbers of 1s.
fn conserves(qubits: &[usize], matrix: &Matrix) -> bool {
    let size = 1usize << qubits.len();
    (0..size).all(|row| {
        (0..size)
            .all(|col| row.count_ones() == col.count_ones() || matrix[(row, col)].norm() <= ZERO)
    })
}

/// The basis state and phase `matrix` (on `qubits`) maps basis state `x`
/// to, if it maps it to a single basis state.
fn classical_image(qubits: &[usize], matrix: &Matrix, x: u64) -> Option<(u64, C64)> {
    let col: usize = qubits
        .iter()
        .enumerate()
        .map(|(j, &q)| ((x >> q & 1) as usize) << j)
        .sum();
    let mut image = None;
    for row in 0..matrix.dim() {
        let entry = matrix[(row, col)];
        if entry.norm() > ZERO {
            if image.is_some() {
                return None;
            }
            image = Some((row, entry));
        }
    }
    let (row, factor) = image?;
    let cleared = qubits.iter().fold(x, |x, &q| x & !(1u64 << q));
    let set: u64 = qubits
        .iter()
        .enumerate()
        .filter(|(j, _)| row >> j & 1 == 1)
        .map(|(_, &q)| 1u64 << q)
        .sum();
    Some((cleared | set, factor))
}

/// A state in one number sector: amplitude `i` belongs to the sector's
/// `i`-th basis state.
#[derive(Clone, Debug)]
pub struct SectorState {
    sector: Sector,
    amplitudes: Vec<C64>,
}

/// A raw pointer to the amplitudes, shared by the threads of one pass.
/// Each writes only the groups it represents, and groups are disjoint.
#[derive(Clone, Copy)]
struct Shared(*mut C64);
// SAFETY: see above: no two threads touch the same amplitude in a pass.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// The pointer (a method, so closures capture the `Sync` wrapper and
    /// not its field).
    fn get(self) -> *mut C64 {
        self.0
    }
}

/// States per task in a pass: large enough that unranking the first one
/// costs nothing, small enough to balance the threads.
const CHUNK: usize = 1 << 14;

/// Passes over fewer chunks than this run on the calling thread.
const SERIAL_CHUNKS: usize = 4;

/// One weight class of a block, applied to a range of its groups.
struct Walk<'a> {
    sector: &'a Sector,
    block: &'a Block,
    patterns: &'a [usize],
    entries: &'a [C64],
    /// Ones outside the block's qubits.
    ones: usize,
    /// The bytes the block's qubits span (see `Sector::span`).
    lo: usize,
    hi: usize,
    amplitudes: Shared,
}

impl Walk<'_> {
    /// The ranks of the members of the group whose bits outside the block
    /// are `c` (compressed, see [`Block::expand`]), in pattern order.
    #[inline]
    fn ranks(&self, c: u64, ranks: &mut [usize]) {
        let rest = self.block.expand(c);
        let x = rest | self.block.deposit[self.patterns[0]];
        ranks[0] = self.sector.rank(x);
        // Members differ from `x` on the block's qubits only, with as many
        // ones there: their ranks share every byte outside the span.
        let common = (ranks[0] as u64).wrapping_sub(self.sector.span(x, self.lo, self.hi));
        for (r, &p) in ranks[1..].iter_mut().zip(&self.patterns[1..]) {
            let member = rest | self.block.deposit[p];
            *r = common.wrapping_add(self.sector.span(member, self.lo, self.hi)) as usize;
            debug_assert_eq!(*r, self.sector.rank(member));
        }
    }

    /// Groups `first..end` of a class of `S` states.
    fn run<const S: usize>(&self, first: u64, end: u64) {
        debug_assert_eq!(self.patterns.len(), S);
        let amplitudes = self.amplitudes.get();
        let entries: &[C64] = &self.entries[..S * S];
        let mut ranks = [0usize; S];
        let mut c = unrank(self.sector.n - self.block.qubits.len(), self.ones, first);
        for g in first..end {
            self.ranks(c, &mut ranks);
            // SAFETY: the ranks are this group's alone (module notes).
            unsafe {
                let input: [C64; S] = std::array::from_fn(|j| *amplitudes.add(ranks[j]));
                for (row, &r) in ranks.iter().enumerate() {
                    let mut acc = C64::new(0.0, 0.0);
                    for (j, v) in input.iter().enumerate() {
                        acc += entries[row * S + j] * v;
                    }
                    *amplitudes.add(r) = acc;
                }
            }
            if g + 1 < end {
                c = Sector::next(c);
            }
        }
    }

    /// [`Walk::run`] for any class size (blocks fused wider than four
    /// qubits).
    fn run_any(&self, first: u64, end: u64) {
        let amplitudes = self.amplitudes.get();
        let size = self.patterns.len();
        let mut ranks = vec![0usize; size];
        let mut input = vec![C64::new(0.0, 0.0); size];
        let mut c = unrank(self.sector.n - self.block.qubits.len(), self.ones, first);
        for g in first..end {
            self.ranks(c, &mut ranks);
            // SAFETY: the ranks are this group's alone (module notes).
            unsafe {
                for (v, &r) in input.iter_mut().zip(&ranks) {
                    *v = *amplitudes.add(r);
                }
                for (row, &r) in ranks.iter().enumerate() {
                    let line = &self.entries[row * size..(row + 1) * size];
                    let mut acc = C64::new(0.0, 0.0);
                    for (a, b) in line.iter().zip(&input) {
                        acc += a * b;
                    }
                    *amplitudes.add(r) = acc;
                }
            }
            if g + 1 < end {
                c = Sector::next(c);
            }
        }
    }
}

impl SectorState {
    pub fn sector(&self) -> &Sector {
        &self.sector
    }

    pub fn amplitudes(&self) -> &[C64] {
        &self.amplitudes
    }

    /// The amplitude of basis state `x` (zero outside the sector).
    pub fn amplitude(&self, x: u64) -> C64 {
        if x.count_ones() as usize != self.sector.k || (x >> self.sector.n) != 0 {
            return C64::new(0.0, 0.0);
        }
        self.amplitudes[self.sector.rank(x)]
    }

    /// The full `2^n` state vector (for tests and small circuits).
    pub fn to_dense(&self) -> Vec<C64> {
        let mut dense = vec![C64::new(0.0, 0.0); 1 << self.sector.n];
        self.for_each_state(|i, x| dense[x as usize] = self.amplitudes[i]);
        dense
    }

    /// Call `f(rank, state)` for every basis state of the sector in order.
    fn for_each_state(&self, mut f: impl FnMut(usize, u64)) {
        if self.sector.dim == 0 {
            return;
        }
        let mut x = self.sector.unrank(0);
        for i in 0..self.sector.dim {
            f(i, x);
            if i + 1 < self.sector.dim {
                x = Sector::next(x);
            }
        }
    }

    /// Apply `block`: every group it mixes, visited directly.
    ///
    /// The groups of weight `w` are the settings of the other `n - m`
    /// qubits with `k - w` ones, walked in increasing order (Gosper's step
    /// on `n - m` bits) and spread onto the full positions by
    /// [`Block::expand`]. Classes the block leaves alone (the one-state
    /// class whose phase [`Block::new`] took out, and any identity) are
    /// never visited, so neither are their states: an earlier kernel walked
    /// all `C(n, k)` states each pass and found each state's pattern on the
    /// block, which cost more than the arithmetic (callgrind, 2026-12-26).
    fn apply(&mut self, block: &Block) {
        let sector = &self.sector;
        let (n, k) = (sector.n, sector.k);
        let m = block.qubits.len();
        let shared = Shared(self.amplitudes.as_mut_ptr());
        // Tasks of about `CHUNK` states: (weight, first group, end).
        let mut tasks = Vec::new();
        let mut states = 0u64;
        for (w, class) in block.classes.iter().enumerate() {
            let Some((patterns, _)) = class else {
                continue;
            };
            if w > k || k - w > n - m {
                continue;
            }
            let groups = binomial(n - m, k - w);
            states += groups * patterns.len() as u64;
            let per = (CHUNK / patterns.len()).max(1) as u64;
            let mut first = 0;
            while first < groups {
                tasks.push((w, first, (first + per).min(groups)));
                first += per;
            }
        }
        if tasks.is_empty() {
            return;
        }
        // The bytes the block's qubits span (see `Sector::span`).
        let lo = block.sorted[0] / 8;
        let hi = block.sorted[m - 1] / 8;
        let work = |&(w, first, end): &(usize, u64, u64)| {
            let (patterns, entries) = block.classes[w].as_ref().expect("a class");
            let walk = Walk {
                sector,
                block,
                patterns,
                entries,
                ones: k - w,
                lo,
                hi,
                amplitudes: shared,
            };
            // Sizes with a fixed length unroll the product: the classes
            // of blocks of up to four qubits have 1, 2, 3, 4 or 6 states.
            match patterns.len() {
                1 => walk.run::<1>(first, end),
                2 => walk.run::<2>(first, end),
                3 => walk.run::<3>(first, end),
                4 => walk.run::<4>(first, end),
                6 => walk.run::<6>(first, end),
                _ => walk.run_any(first, end),
            }
        };
        // Small passes in one thread: a pass over 2^16 states takes about
        // as long as handing chunks to the pool.
        if states < (SERIAL_CHUNKS * CHUNK) as u64 {
            tasks.iter().for_each(work);
        } else {
            tasks.par_iter().for_each(work);
        }
    }

    /// `<ψ|O|ψ>` for a sum `O` of Pauli strings with real coefficients
    /// (factors `(qubit, 'X' | 'Y' | 'Z')`, at most one per qubit).
    ///
    /// A Pauli string is `i^y X^x Z^z` for its masks of qubits with an X
    /// part (`x`: X and Y) and a Z part (`z`: Z and Y) and its `y` Ys, so
    /// it maps basis state `b` to `i^y (-1)^|b & z| |b ^ x>`, and
    /// `<ψ|P|ψ> = Σ_b conj(ψ[b ^ x]) i^y (-1)^|b & z| ψ[b]`. The partner
    /// `b ^ x` has as many ones as `b` only when `b` holds exactly half of
    /// `x`'s qubits; for every other `b` it lies outside the sector, where
    /// the amplitude is zero. A string with an odd number of X and Y
    /// factors therefore has value 0 (it changes the number), and the
    /// others are a sum over the sector's states.
    ///
    /// Strings with the same `x` share their partners: they are summed in
    /// one walk over the sector, which ranks each partner once (so the
    /// `XX + YY` of a hopping term, and every diagonal term together, cost
    /// one walk). Chunks of the walk run on separate threads; their sums
    /// are added in a fixed order, so the value does not depend on the
    /// thread count.
    pub fn expectation(&self, observable: &[(f64, Vec<(usize, char)>)]) -> f64 {
        let n = self.sector.n;
        // (x, [(coefficient times i^y, z)]), in order of first appearance.
        let mut groups: Vec<(u64, Vec<(C64, u64)>)> = Vec::new();
        for (coefficient, factors) in observable {
            let (mut x, mut z, mut ys) = (0u64, 0u64, 0usize);
            let mut zero = false;
            for &(q, letter) in factors {
                if q >= n {
                    // A qubit the circuit does not reach stays in |0>: Z
                    // reads 1 there, X and Y read 0.
                    zero |= letter != 'Z';
                    continue;
                }
                match letter {
                    'X' => x |= 1 << q,
                    'Z' => z |= 1 << q,
                    _ => {
                        x |= 1 << q;
                        z |= 1 << q;
                        ys += 1;
                    }
                }
            }
            if zero || x.count_ones() % 2 == 1 {
                continue;
            }
            let phase = [
                C64::new(1.0, 0.0),
                C64::new(0.0, 1.0),
                C64::new(-1.0, 0.0),
                C64::new(0.0, -1.0),
            ][ys % 4];
            let term = (phase * *coefficient, z);
            match groups.iter_mut().find(|(gx, _)| *gx == x) {
                Some((_, terms)) => terms.push(term),
                None => groups.push((x, vec![term])),
            }
        }
        let dim = self.sector.dim;
        if dim == 0 {
            return 0.0;
        }
        let chunks = dim.div_ceil(CHUNK);
        let mut total = C64::new(0.0, 0.0);
        for (x, terms) in &groups {
            let half = x.count_ones() / 2;
            let chunk = |c: usize| -> C64 {
                let first = c * CHUNK;
                let end = (first + CHUNK).min(dim);
                let mut b = self.sector.unrank(first);
                let mut sum = C64::new(0.0, 0.0);
                for i in first..end {
                    let a = self.amplitudes[i];
                    if (b & x).count_ones() == half && a != C64::new(0.0, 0.0) {
                        let partner = if *x == 0 {
                            a
                        } else {
                            self.amplitudes[self.sector.rank(b ^ x)]
                        };
                        let weight: C64 = terms
                            .iter()
                            .map(|&(t, z)| if (b & z).count_ones() % 2 == 1 { -t } else { t })
                            .sum();
                        sum += partner.conj() * weight * a;
                    }
                    if i + 1 < end {
                        b = Sector::next(b);
                    }
                }
                sum
            };
            let sums: Vec<C64> = if chunks < SERIAL_CHUNKS {
                (0..chunks).map(chunk).collect()
            } else {
                (0..chunks).into_par_iter().map(chunk).collect()
            };
            total += sums.into_iter().sum::<C64>();
        }
        total.re
    }

    /// `shots` basis states drawn from the state's distribution, in
    /// increasing order.
    pub fn sample(&self, shots: usize, rng: &mut impl Rng) -> Vec<u64> {
        let total: f64 = self.amplitudes.par_iter().map(|a| a.norm_sqr()).sum();
        let mut targets: Vec<f64> = (0..shots).map(|_| rng.random::<f64>() * total).collect();
        targets.par_sort_unstable_by(f64::total_cmp);
        let mut out = Vec::with_capacity(shots);
        let mut next = 0;
        let mut cumulative = 0.0;
        let mut last = 0;
        self.for_each_state(|i, x| {
            cumulative += self.amplitudes[i].norm_sqr();
            if self.amplitudes[i].norm_sqr() > 0.0 {
                last = x;
            }
            while next < shots && targets[next] < cumulative {
                out.push(x);
                next += 1;
            }
        });
        // Rounding can leave the last targets just past the final sum:
        // they belong to the last state with any weight.
        out.resize(shots, last);
        out
    }
}

/// Run `circuit` on its number sector for `shots` shots.
pub fn run(circuit: &Circuit, shots: usize, options: &Options) -> Result<RunResult, String> {
    let start = Instant::now();
    let plan = Plan::for_circuit(circuit, options.max_fused_qubits, u64::MAX, false).ok_or(
        "the number_sector backend needs a circuit without noise, resets or feedback, with \
         every measurement at the end, at most 63 qubits, and gates that, after the ones \
         preparing a basis state, never change the number of 1s",
    )?;
    let state = plan.simulate();
    let mut stats = Stats {
        gates: plan.gates,
        kernels: plan.blocks.len(),
        passes: plan.blocks.len(),
        gate_seconds: start.elapsed().as_secs_f64(),
        ..Stats::default()
    };
    let start = Instant::now();
    let mut rng = match options.seed {
        Some(seed) => Pcg64::seed_from_u64(seed),
        None => Pcg64::from_rng(&mut rand::rng()),
    };
    let measures: Vec<(usize, usize)> = circuit
        .instructions
        .iter()
        .filter_map(|i| match i {
            Instruction::Measure { qubit, clbit } => Some((*qubit, *clbit)),
            _ => None,
        })
        .collect();
    let outcomes: Vec<usize> = state
        .sample(shots, &mut rng)
        .into_iter()
        .map(|x| x as usize)
        .collect();
    let counts = count_outcomes(&outcomes, &measures, circuit.num_clbits);
    stats.measure_seconds = start.elapsed().as_secs_f64();
    Ok(RunResult { counts, stats })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomials_match_pascal() {
        let mut row = vec![1u64];
        for a in 0..=64usize {
            for (b, &value) in row.iter().enumerate() {
                assert_eq!(binomial(a, b), value, "C({a}, {b})");
            }
            assert_eq!(binomial(a, a + 1), 0);
            let mut next = vec![1u64; a + 2];
            for b in 1..=a {
                next[b] = row[b - 1] + row[b];
            }
            row = next;
        }
    }

    #[test]
    fn ranks_count_states_in_increasing_order() {
        for (n, k) in [
            (1, 0),
            (1, 1),
            (5, 2),
            (9, 4),
            (12, 0),
            (12, 12),
            (17, 3),
            (20, 10),
        ] {
            let sector = Sector::new(n, k);
            let states: Vec<u64> = (0u64..1 << n)
                .filter(|x| x.count_ones() as usize == k)
                .collect();
            assert_eq!(sector.len(), states.len());
            let mut walked = sector.unrank(0);
            for (i, &x) in states.iter().enumerate() {
                assert_eq!(sector.rank(x), i, "n {n} k {k} x {x:b}");
                assert_eq!(sector.unrank(i), x);
                assert_eq!(walked, x);
                if i + 1 < states.len() {
                    walked = Sector::next(walked);
                }
            }
        }
    }

    #[test]
    fn ranks_hold_at_the_widest_sectors() {
        // Spot checks where the states fill 63 bits: the last state of each
        // sector has its ones at the top.
        for k in [1, 2, 7, 31, 32, 62, 63] {
            let sector = Sector::new(63, k);
            let last = ((1u64 << k) - 1) << (63 - k);
            assert_eq!(sector.rank(last), sector.len() - 1, "k {k}");
            assert_eq!(sector.unrank(sector.len() - 1), last);
            assert_eq!(sector.rank((1u64 << k) - 1), 0);
            let middle = sector.len() / 3;
            let x = sector.unrank(middle);
            assert_eq!(x.count_ones() as usize, k);
            assert_eq!(sector.rank(x), middle);
            if middle + 1 < sector.len() {
                assert_eq!(sector.rank(Sector::next(x)), middle + 1);
            }
        }
    }
}
