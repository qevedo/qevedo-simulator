//! Running circuits: lowering to unitary ops, fusion, measurement handling.

use std::collections::BTreeMap;
use std::time::Instant;

use rand::SeedableRng;
use rand_pcg::Pcg64;

use crate::blocking::{DEFAULT_REGION_BITS, apply_blocked};
use crate::circuit::{Circuit, Gate, Instruction};
use crate::fusion::{Op, fuse};
use crate::simd::Real;
use crate::state::StateVector;

/// Which simulation method [`run`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    /// The stabilizer backend for Clifford circuits; otherwise the state
    /// vector if it fits in memory, and a matrix product state if not.
    #[default]
    Auto,
    /// Dense state vector: any circuit, up to ~32 qubits.
    StateVector,
    /// Stabilizer tableau and Pauli frames: Clifford circuits only, any size.
    Stabilizer,
    /// Matrix product state: any circuit and size, exact while the
    /// entanglement fits in `max_bond_dimension`, approximate beyond.
    Mps,
    /// Clifford frame around a dense state of the "active" qubits: exact,
    /// any size, exponential only in the number of non-Clifford rotations
    /// whose effect is still active.
    NearClifford,
    /// The basis states with a fixed number of 1s (`crate::sector`): exact,
    /// for circuits whose gates, after those preparing a basis state, never
    /// change the number of 1s, on `C(n, k)` amplitudes instead of `2^n`.
    NumberSector,
    /// Shots drawn by sweeping over the circuit (`crate::sweep`): each qubit
    /// is measured once its last gate has run and its slot reused, so a
    /// shot needs a state of only the "band" of qubits alive at once:
    /// exact, for circuits measured at the end, one pass per shot. Never
    /// chosen by `Auto`.
    Sweep,
}

/// Simulator settings.
#[derive(Clone, Debug)]
pub struct Options {
    /// Simulation method for [`run`].
    pub backend: Backend,
    /// Largest fused gate, in qubits. 1 disables fusion. On AVX2 machines a
    /// fused gate on up to 4 qubits costs about one memory sweep.
    pub max_fused_qubits: usize,
    /// Seed for measurement randomness; `None` draws one from the OS.
    pub seed: Option<u64>,
    /// Cache blocking: apply runs of gates to cache-sized regions of
    /// `2^region_bits` blocks before moving on. `None` disables it.
    pub region_bits: Option<u32>,
    /// MPS: the largest bond dimension χ kept after each gate.
    pub max_bond_dimension: usize,
    /// MPS: drop the smallest singular values while the sum of their
    /// squares is at most this fraction of the total.
    pub truncation_threshold: f64,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            backend: Backend::Auto,
            max_fused_qubits: 4,
            seed: None,
            region_bits: Some(DEFAULT_REGION_BITS),
            max_bond_dimension: 256,
            truncation_threshold: 1e-16,
        }
    }
}

/// What a run did, for benchmarking.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Gates in the circuit.
    pub gates: usize,
    /// Gates after fusion.
    pub kernels: usize,
    /// Passes over the whole state in memory: one per fused gate without
    /// cache blocking; one per stage and per relabeling with it.
    pub passes: usize,
    /// Seconds spent applying gates.
    pub gate_seconds: f64,
    /// Seconds spent sampling and measuring.
    pub measure_seconds: f64,
    /// Approximate backends (MPS): the estimated fidelity with the exact
    /// state, the product of the weights kept at each truncation. The
    /// lowest over shots when shots are simulated separately.
    pub fidelity: Option<f64>,
    /// MPS: the largest bond dimension reached.
    pub max_bond_dimension: Option<usize>,
    /// Near-Clifford: the largest number of active qubits (the dense part's
    /// size is two to that power). Sweep: the band, the most qubits alive
    /// at once.
    pub peak_active_qubits: Option<usize>,
    /// The simulation method that ran (what [`Backend::Auto`] chose).
    pub backend: Option<Backend>,
}

/// The result of running a circuit with shots.
#[derive(Clone, Debug, Default)]
pub struct RunResult {
    /// Counts per classical bitstring, written with classical bit 0 on the
    /// right (Qiskit's convention).
    pub counts: BTreeMap<String, usize>,
    pub stats: Stats,
}

/// Lower a gate to a unitary op, keeping controls separate so the kernel can
/// skip the uncontrolled half of the state.
pub fn gate_op(gate: &Gate, qubits: &[usize]) -> Op {
    match gate.controlled_form() {
        Some((controls, target)) => Op {
            targets: qubits[controls..].to_vec(),
            controls: qubits[..controls].iter().map(|&q| (q, true)).collect(),
            matrix: target.matrix(),
        },
        None => Op {
            targets: qubits.to_vec(),
            controls: Vec::new(),
            matrix: gate.matrix(),
        },
    }
}

/// Apply ops to a state, fusing them first.
pub fn apply_ops<T: Real>(
    state: &mut StateVector<T>,
    ops: &[Op],
    options: &Options,
    stats: &mut Stats,
) {
    let start = Instant::now();
    let max_fused = options.max_fused_qubits.max(1);
    match options.region_bits {
        Some(region_bits) => {
            let blocked = apply_blocked(state, ops, region_bits, max_fused);
            stats.passes += blocked.stages + blocked.swaps;
            stats.kernels += blocked.kernels;
        }
        None => {
            let fused = fuse(ops, max_fused);
            for op in &fused {
                state.apply(&op.matrix, &op.targets, &op.controls);
            }
            stats.passes += fused.len();
            stats.kernels += fused.len();
        }
    }
    stats.gates += ops.len();
    stats.gate_seconds += start.elapsed().as_secs_f64();
}

/// The final state of a circuit with no measurements or resets.
pub fn statevector<T: Real>(
    circuit: &Circuit,
    options: &Options,
) -> std::io::Result<(StateVector<T>, Stats)> {
    let mut ops = Vec::new();
    for instruction in &circuit.instructions {
        match instruction {
            Instruction::Gate { gate, qubits } => ops.push(gate_op(gate, qubits)),
            Instruction::Barrier { .. } => {}
            other => panic!("statevector() needs a unitary circuit, found {other:?}"),
        }
    }
    let mut state = StateVector::<T>::zero(circuit.num_qubits)?;
    let mut stats = Stats::default();
    apply_ops(&mut state, &ops, options, &mut stats);
    Ok((state, stats))
}

/// Index of the first instruction after which only measurements (and
/// barriers) follow, if every measured qubit is untouched afterwards.
pub(crate) fn terminal_measurements(circuit: &Circuit) -> Option<usize> {
    let mut split = circuit.instructions.len();
    for (i, instruction) in circuit.instructions.iter().enumerate().rev() {
        match instruction {
            Instruction::Measure { .. } | Instruction::Barrier { .. } => split = i,
            _ => break,
        }
    }
    let unitary_tail_free = circuit.instructions[..split]
        .iter()
        .all(|i| matches!(i, Instruction::Gate { .. } | Instruction::Barrier { .. }));
    unitary_tail_free.then_some(split)
}

/// Count sampled basis states as classical bitstrings: map each outcome to
/// an integer key, sort and count runs in parallel, and format only the
/// distinct keys.
pub(crate) fn count_outcomes(
    outcomes: &[usize],
    measures: &[(usize, usize)],
    num_clbits: usize,
) -> BTreeMap<String, usize> {
    use rayon::prelude::*;
    let mut counts = BTreeMap::new();
    if num_clbits > 128 {
        for &index in outcomes {
            let mut clbits = vec![false; num_clbits];
            for &(qubit, clbit) in measures {
                clbits[clbit] = (index >> qubit) & 1 == 1;
            }
            *counts.entry(bitstring(&clbits)).or_default() += 1;
        }
        return counts;
    }
    let keys: Vec<u128> = outcomes
        .par_iter()
        .map(|&index| {
            measures.iter().fold(0u128, |key, &(q, c)| {
                key | (((index >> q) & 1) as u128) << c
            })
        })
        .collect();
    counts_from_keys(keys, num_clbits)
}

/// Counts from per-shot integer keys (bit `c` = classical bit `c`): sort in
/// parallel, count runs, and format only the distinct keys.
pub(crate) fn counts_from_keys(mut keys: Vec<u128>, num_clbits: usize) -> BTreeMap<String, usize> {
    use rayon::prelude::*;
    keys.par_sort_unstable();
    // The runs of equal keys, from the largest key down (see
    // `counts_from_sorted`).
    let mut end = keys.len();
    counts_from_sorted(std::iter::from_fn(|| {
        let key = *keys[..end].last()?;
        let start = keys[..end].partition_point(|&k| k < key);
        let count = end - start;
        end = start;
        Some((
            record_string(&[key as u64, (key >> 64) as u64], num_clbits),
            count,
        ))
    }))
}

/// A counts map from its distinct outcomes, given from the largest string
/// down (for strings of one length, as these are, the largest record
/// first).
///
/// The standard library's B-tree finds a key's place in each node by
/// comparing it with the node's keys from the left. A key larger than all
/// the others, as in a map filled in increasing order, is compared with
/// every key on its path: about 40 string comparisons for a map of 10,000
/// 24-bit outcomes, and 28% of a 10,000-shot near-Clifford run's
/// instructions, where most outcomes are distinct. Filled from the largest
/// down, each new key is smaller than all, and its place is found with one
/// comparison per level. `BTreeMap::from_iter` builds the tree with no
/// search at all, but collects and sorts its input in buffers of a few
/// hundred KB, whose mapping and unmapping moved glibc's mmap threshold and
/// made one circuit 4-10% slower (docs/experiments.md, 2026-12-14); this
/// allocates nothing but the map.
pub(crate) fn counts_from_sorted(
    descending: impl Iterator<Item = (String, usize)>,
) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for (outcome, count) in descending {
        debug_assert!(
            counts
                .first_key_value()
                .is_none_or(|(first, _)| outcome < *first)
        );
        counts.insert(outcome, count);
    }
    counts
}

/// The bitstring of a record of classical bits packed into words (bit `c`
/// is bit `c % 64` of word `c / 64`; bits past `clbits` are ignored),
/// classical bit 0 on the right. Written as bytes, ones by their set bits:
/// collecting `char`s cost about 750 instructions per 24-bit string.
pub(crate) fn record_string(record: &[u64], clbits: usize) -> String {
    let mut bytes = vec![b'0'; clbits];
    for (w, &word) in record.iter().enumerate().take(clbits.div_ceil(64)) {
        let mut bits = if clbits - 64 * w < 64 {
            word & ((1 << (clbits - 64 * w)) - 1)
        } else {
            word
        };
        while bits != 0 {
            bytes[clbits - 1 - (64 * w + bits.trailing_zeros() as usize)] = b'1';
            bits &= bits - 1;
        }
    }
    String::from_utf8(bytes).expect("ASCII")
}

pub(crate) fn bitstring(clbits: &[bool]) -> String {
    clbits
        .iter()
        .rev()
        .map(|&b| if b { '1' } else { '0' })
        .collect()
}

/// `Backend::Auto` uses the near-Clifford backend (for circuits too large for
/// the state vector) when at most this many qubits are ever active: 4 GiB
/// of amplitudes per state, and shots then run one at a time.
const MAX_ACTIVE_QUBITS: usize = 28;

/// `Backend::Auto` runs a circuit on its number sector when the sector has
/// at least this many times fewer amplitudes than the state the other
/// backend would hold: a pass over the sector costs more per amplitude
/// (ranks looked up for every group, one pass per fused block, no cache
/// blocking) than the state vector's AVX2 passes. Since the sector's kernel
/// visits its groups directly (0.1.32), it won every half-filled case of
/// 10 to 24 qubits against the state vector on 1 and 4 threads, the
/// closest at 4.06x (10 qubits, 5 ones: 1.4-1.9x faster) and 4.4x (12
/// qubits: 1.2-2.4x); with the earlier kernel the threshold was 8.
/// Measured in `benchmarks/bench_sector.py` (`results/sector.csv`).
pub(crate) const SECTOR_ADVANTAGE: f64 = 4.0;

/// `Backend::Auto` runs a circuit on its number sector instead of a matrix
/// product state up to this many amplitudes (16 GiB).
const MAX_AUTO_SECTOR: f64 = (1u64 << 30) as f64;

/// Whether the near-Clifford backend's dense work (about one pass over
/// `2^peak` amplitudes per non-Clifford rotation) is well below the state
/// vector's (about one pass over `2^n` per 8 gates, after fusion).
fn near_clifford_is_cheaper(circuit: &Circuit, peak: usize) -> bool {
    let rotations = crate::nearclifford::rotation_count(circuit).max(1) as f64;
    let gates = circuit.gate_count().max(1) as f64;
    rotations * 2f64.powi(peak as i32) * 8.0 * 4.0 <= gates * 2f64.powi(circuit.num_qubits as i32)
}

/// Whether a state vector of `n` qubits in precision `T` fits in 80% of
/// physical memory.
fn state_vector_fits<T: Real>(n: usize) -> bool {
    let bytes = 2f64.powi(n as i32) * 2.0 * size_of::<T>() as f64;
    bytes <= 0.8 * physical_memory()
}

/// Physical memory in bytes.
#[cfg(unix)]
fn physical_memory() -> f64 {
    // SAFETY: sysconf has no preconditions.
    let (pages, page) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    (pages.max(0) as f64) * (page.max(0) as f64)
}

/// Physical memory in bytes: a conservative 8 GiB where it is not queried.
#[cfg(not(unix))]
fn physical_memory() -> f64 {
    8.0 * (1u64 << 30) as f64
}

/// Run `circuit` for `shots` shots and count the classical outcomes.
///
/// With [`Backend::Auto`], Clifford circuits go to the stabilizer backend
/// (any number of qubits), and other circuits with noise channels to the
/// near-Clifford backend (the only other one that samples noise). Others go to the near-Clifford backend if at most
/// 28 qubits are ever active in it and either the state vector (precision
/// `T`, at most 80% of physical memory) does not fit or its estimated dense
/// work is four times the near-Clifford one; then to the state vector if it
/// fits, and to a matrix product state if not. On the state vector, circuits whose measurements all come at the
/// end are simulated once and sampled; mid-circuit measurements and resets
/// are simulated shot by shot.
pub fn run<T: Real>(
    circuit: &Circuit,
    shots: usize,
    options: &Options,
) -> std::io::Result<RunResult> {
    let backend = choose_backend::<T>(circuit, options);
    let mut result = run_on::<T>(backend, circuit, shots, options)?;
    result.stats.backend = Some(backend);
    Ok(result)
}

/// The backend [`run`] uses for `circuit` with `options` (`options.backend`
/// unless it is [`Backend::Auto`]).
pub fn choose_backend<T: Real>(circuit: &Circuit, options: &Options) -> Backend {
    match options.backend {
        Backend::Auto if crate::stabilizer::is_clifford(circuit) => Backend::Stabilizer,
        Backend::Auto => {
            let fits = state_vector_fits::<T>(circuit.num_qubits);
            let peak = crate::nearclifford::peak_active_qubits(circuit)
                .filter(|&p| p <= MAX_ACTIVE_QUBITS);
            let chosen = match peak {
                // Only the stabilizer and near-Clifford backends sample noise.
                Some(_) if circuit.has_noise() => return Backend::NearClifford,
                Some(peak) if !fits || near_clifford_is_cheaper(circuit, peak) => {
                    Backend::NearClifford
                }
                _ if fits => Backend::StateVector,
                _ => Backend::Mps,
            };
            // The number sector, where it is much smaller than what the
            // chosen backend would hold. The quick check refuses most
            // other circuits at their first one-qubit gate that mixes 0
            // and 1 (`sector::Plan::build`).
            let largest_sector = match chosen {
                Backend::StateVector => 2f64.powi(circuit.num_qubits as i32) / SECTOR_ADVANTAGE,
                Backend::NearClifford => 2f64.powi(peak.unwrap_or(0) as i32) / SECTOR_ADVANTAGE,
                // Exact, where the MPS may truncate, while it fits; but
                // not on chains (below).
                _ => MAX_AUTO_SECTOR.min(0.8 * physical_memory() / 16.0),
            };
            let plan = (!circuit.has_noise() && largest_sector >= 1.0)
                .then(|| {
                    crate::sector::Plan::for_circuit(
                        circuit,
                        options.max_fused_qubits,
                        largest_sector as u64,
                        true,
                    )
                })
                .flatten();
            match plan {
                // On a chain the MPS was faster (and exact at these
                // fillings) in `benchmarks/bench_sector.py`.
                Some(plan) if chosen == Backend::Mps && plan.is_chain() => chosen,
                Some(_) => Backend::NumberSector,
                None => chosen,
            }
        }
        chosen => chosen,
    }
}

/// The error for classical feedback on a backend that cannot run it.
pub(crate) const FEEDBACK_BACKENDS: &str =
    "classical feedback runs on the stabilizer and state-vector backends only";

fn run_on<T: Real>(
    backend: Backend,
    circuit: &Circuit,
    shots: usize,
    options: &Options,
) -> std::io::Result<RunResult> {
    match backend {
        Backend::Stabilizer => {
            return crate::stabilizer::run(circuit, shots, options.seed)
                .map_err(std::io::Error::other);
        }
        Backend::NearClifford => {
            return crate::nearclifford::run(circuit, shots, options.seed)
                .map_err(std::io::Error::other);
        }
        Backend::Mps if circuit.has_feedback() => {
            return Err(std::io::Error::other(FEEDBACK_BACKENDS));
        }
        _ if circuit.has_noise() => {
            return Err(std::io::Error::other(format!(
                "noise channels run on the stabilizer and near-Clifford backends only, not {backend:?}"
            )));
        }
        Backend::Mps => return Ok(crate::mps::run(circuit, shots, options)),
        Backend::NumberSector => {
            return crate::sector::run(circuit, shots, options).map_err(std::io::Error::other);
        }
        Backend::Sweep if circuit.has_feedback() => {
            return Err(std::io::Error::other(FEEDBACK_BACKENDS));
        }
        Backend::Sweep => {
            return crate::sweep::run::<T>(circuit, shots, options).map_err(std::io::Error::other);
        }
        _ => {}
    }
    let mut rng = match options.seed {
        Some(seed) => Pcg64::seed_from_u64(seed),
        None => Pcg64::from_rng(&mut rand::rng()),
    };
    let mut result = RunResult::default();
    if let Some(split) = terminal_measurements(circuit) {
        let ops: Vec<Op> = circuit.instructions[..split]
            .iter()
            .filter_map(|i| match i {
                Instruction::Gate { gate, qubits } => Some(gate_op(gate, qubits)),
                _ => None,
            })
            .collect();
        let mut state = StateVector::<T>::zero(circuit.num_qubits)?;
        apply_ops(&mut state, &ops, options, &mut result.stats);
        let start = Instant::now();
        let measures: Vec<(usize, usize)> = circuit.instructions[split..]
            .iter()
            .filter_map(|i| match i {
                Instruction::Measure { qubit, clbit } => Some((*qubit, *clbit)),
                _ => None,
            })
            .collect();
        let outcomes = state.sample_unordered(shots, &mut rng);
        result.counts = count_outcomes(&outcomes, &measures, circuit.num_clbits);
        result.stats.measure_seconds = start.elapsed().as_secs_f64();
        return Ok(result);
    }
    for _ in 0..shots {
        let mut state = StateVector::<T>::zero(circuit.num_qubits)?;
        let mut clbits = vec![false; circuit.num_clbits];
        let mut pending: Vec<Op> = Vec::new();
        for instruction in &circuit.instructions {
            match instruction {
                Instruction::Gate { gate, qubits } => pending.push(gate_op(gate, qubits)),
                Instruction::Barrier { .. } => {}
                Instruction::Measure { qubit, clbit } => {
                    apply_ops(
                        &mut state,
                        &std::mem::take(&mut pending),
                        options,
                        &mut result.stats,
                    );
                    let start = Instant::now();
                    clbits[*clbit] = state.measure(*qubit, &mut rng);
                    result.stats.measure_seconds += start.elapsed().as_secs_f64();
                }
                Instruction::Reset { qubit } => {
                    apply_ops(
                        &mut state,
                        &std::mem::take(&mut pending),
                        options,
                        &mut result.stats,
                    );
                    state.reset(*qubit, &mut rng);
                }
                &Instruction::Feedback {
                    pauli,
                    qubit,
                    clbit,
                } => {
                    if clbits[clbit] {
                        pending.push(gate_op(&pauli.gate(), &[qubit]));
                    }
                }
                Instruction::Noise { .. } => unreachable!("rejected by run_on"),
            }
        }
        apply_ops(&mut state, &pending, options, &mut result.stats);
        *result.counts.entry(bitstring(&clbits)).or_default() += 1;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;

    /// The bits of `key` as `bitstring` writes them, one `bool` at a time.
    fn naive(key: u128, clbits: usize) -> String {
        bitstring(&(0..clbits).map(|c| key >> c & 1 == 1).collect::<Vec<_>>())
    }

    #[test]
    fn record_strings_match_bit_by_bit_strings_and_ignore_bits_past_the_end() {
        let mut rng = Pcg64::seed_from_u64(7);
        for clbits in [0, 1, 5, 24, 63, 64, 65, 100, 127, 128] {
            for _ in 0..50 {
                let key: u128 = rng.random();
                let kept = if clbits == 128 {
                    key
                } else {
                    key & ((1u128 << clbits) - 1)
                };
                // Bits past `clbits` set in the record are not written.
                let record = [key as u64, (key >> 64) as u64];
                assert_eq!(record_string(&record, clbits), naive(kept, clbits));
            }
        }
        // Records longer than two words.
        let record = [1u64 << 63, 0, 0b101];
        let mut expected = vec![b'0'; 131];
        for c in [63, 128, 130] {
            expected[130 - c] = b'1';
        }
        assert_eq!(
            record_string(&record, 131),
            String::from_utf8(expected).unwrap()
        );
    }

    #[test]
    fn counts_from_keys_match_counts_inserted_one_shot_at_a_time() {
        let mut rng = Pcg64::seed_from_u64(11);
        for clbits in [1, 3, 24, 64, 65, 128] {
            for distinct in [1, 2, 13, 1000] {
                let pool: Vec<u128> = (0..distinct)
                    .map(|_| {
                        let key: u128 = rng.random();
                        if clbits == 128 {
                            key
                        } else {
                            key & ((1u128 << clbits) - 1)
                        }
                    })
                    .collect();
                // Shots drawn from the pool, so that keys repeat.
                let keys: Vec<u128> = (0..3000)
                    .map(|_| pool[rng.random_range(0..distinct)])
                    .collect();
                let mut expected = BTreeMap::new();
                for &key in &keys {
                    *expected.entry(naive(key, clbits)).or_insert(0usize) += 1;
                }
                let counts = counts_from_keys(keys, clbits);
                assert_eq!(counts, expected, "{clbits} bits, {distinct} distinct");
                assert_eq!(counts.values().sum::<usize>(), 3000);
            }
        }
    }

    #[test]
    fn counts_from_sorted_keeps_every_outcome_given_largest_first() {
        let outcomes: Vec<String> = (0..2000u32).map(|i| format!("{i:011b}")).collect();
        let counts = counts_from_sorted(outcomes.iter().rev().map(|s| (s.clone(), s.len())));
        assert_eq!(counts.len(), 2000);
        assert!(counts.keys().eq(outcomes.iter()));
        assert!(counts.values().all(|&c| c == 11));
    }
}
