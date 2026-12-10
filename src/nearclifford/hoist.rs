//! Measuring early: a copy of each measurement placed where it stops
//! commuting with what comes before it, so the dense part shrinks sooner.
//!
//! The dense part grows by a qubit at most rotations and shrinks only at
//! measurements of it. A circuit that measures every qubit at the end
//! (most benchmark and application circuits) keeps every active qubit to
//! the end: on the noisy benchmark's 24-qubit circuit with 24 T gates the
//! dense part reaches 21 qubits, where Clifft's compiler, which also
//! measures early, peaks at 13 (Chase & Labib, arXiv:2604.27058; widths
//! read from `clifft.compile(...).inspect()`). With noise, where errors
//! give groups of shots dense parts of their own, every group then works
//! on up to 2^21 amplitudes.
//!
//! Measuring `Z_q` at the end is the same as measuring, at an earlier
//! point, the Pauli `Q` that `Z_q` is when carried back to that point
//! through the Clifford gates in between (`Q = U† Z_q U`), as long as `Q`
//! commutes with every rotation on the way (`exp(-iθ/2 P)` with `P`
//! commuting with `Q` leaves `Q` alone). Instead of moving the
//! measurement, [`copies`] adds a measurement of `Q` there, into a scratch
//! bit that the caller drops, and keeps the original. That is exact:
//! measuring `Q` and dropping the result is the channel
//! `ρ -> (ρ + QρQ)/2`, which moves forward through every instruction the
//! walk passed (Clifford gates turn `Q` into the next Pauli of the walk;
//! commuting rotations and commuting measurements leave it alone; Pauli
//! noise commutes with any Pauli conjugation) and arrives just before the
//! original measurement as `(ρ + Z_q ρ Z_q)/2`, which a Z measurement
//! cannot see. The original then finds the state already in an
//! eigenstate: it becomes a fixed measurement (its outcome comes from the
//! shots' frames: the copy's outcome as an X, and every error after the
//! copy), so the dense qubit the copy retired is not needed again.
//!
//! The walk stops at a rotation or measurement that does not commute with
//! `Q`, at a reset of a qubit where `Q` has X or Y (with I or Z there, the
//! channel passes the reset: tracing the qubit out leaves the channel of
//! `Q` without that factor, the same as `Q`'s on the fresh `|0>`), at the
//! start of the instructions, or when its budget runs out.
//! The copy goes just before the earliest rotation the walk passed, or
//! nowhere if it passed none (then it could not retire a qubit sooner).
//! The copies of different measurements commute with each other where
//! they meet (each passed the other's original, or both walked through the
//! same instructions from one that did), so they are found independently.
//!
//! The noisy compile measures a copy directly, as a pulled-back physical
//! Pauli ([`NearClifford::collapse_symbolic`] and the measurement kinds),
//! instead of as Stim's `MPP` gates (basis changes and a CX ladder): built
//! from gates, the copies of the 100-qubit benchmark circuit added 5,000
//! Clifford gates per run to compile and link.
//!
//! Copies are not free: shots split by a copy's outcome mid-circuit, and
//! every group then runs the rest of the program (mostly noise sites) on
//! its own. On the benchmark circuits that peak at 10-14 active qubits,
//! copies everywhere made runs 1.9-3.6 times slower (10,000 shots, one
//! thread: the dense work fell 15-fold, while the program steps run by
//! groups rose 17-fold); from 16 they were faster (0.85-0.90 at 16, 0.03
//! at 21). So the noisy path adds them only where the dense part would
//! otherwise reach [`MIN_PEAK`] qubits, and only in runs with enough shots
//! to repay a second compile ([`MIN_WORK`]). The noiseless path never does:
//! there one group of all shots runs each rotation once, and early splits
//! multiplied the branches of its measurement tree (with copies built as
//! gates, the noiseless 100-qubit benchmark circuit took 124 s instead of
//! 0.06 s at 10,000 shots).

use super::{NearClifford, Step, decompose};
use crate::circuit::Instruction;
use crate::stabilizer::Clifford;

/// The noisy path makes copies only where the dense part would otherwise
/// reach this many qubits (1 MiB of amplitudes; see the module
/// documentation).
pub(super) const MIN_PEAK: usize = 16;

/// Nor for runs with fewer than this many amplitudes' worth of dense work
/// (shots times `2^peak`): finding the copies and compiling again cost
/// about 0.7 ms on the 24-qubit, 16-T benchmark circuit, more than one
/// shot of it gains (1.3 ms without copies, 2.0 with), while 4 shots broke
/// even and 16 took half the time.
pub(super) const MIN_WORK: f64 = (1u64 << 18) as f64;

/// At most this many instruction steps over all walks (each step costs a
/// few word operations per 64 qubits): keeps the pass linear in practice
/// on circuits with many measurements far apart.
const BUDGET: usize = 1 << 24;

/// A Pauli without its sign, as x and z bit words over the physical
/// qubits. Signs do not matter: measuring `Q` or `-Q` and dropping the
/// result is the same channel.
#[derive(Clone, Debug, PartialEq)]
struct Pauli {
    x: Vec<u64>,
    z: Vec<u64>,
}

impl Pauli {
    fn z(n: usize, q: usize) -> Pauli {
        let mut p = Pauli {
            x: vec![0; n.div_ceil(64)],
            z: vec![0; n.div_ceil(64)],
        };
        p.z[q / 64] |= 1 << (q % 64);
        p
    }

    fn get(&self, q: usize) -> (bool, bool) {
        (
            self.x[q / 64] >> (q % 64) & 1 == 1,
            self.z[q / 64] >> (q % 64) & 1 == 1,
        )
    }

    fn set(&mut self, q: usize, (x, z): (bool, bool)) {
        let bit = 1u64 << (q % 64);
        self.x[q / 64] = self.x[q / 64] & !bit | (x as u64) << (q % 64);
        self.z[q / 64] = self.z[q / 64] & !bit | (z as u64) << (q % 64);
    }

    /// `Q -> G† Q G`, without signs. Every gate here is its own inverse up
    /// to a Pauli (S and S† differ by Z), so this is also `G Q G†`.
    fn conjugate(&mut self, g: Clifford) {
        match g {
            Clifford::H(j) => {
                let (x, z) = self.get(j);
                self.set(j, (z, x));
            }
            Clifford::S(j) | Clifford::Sdg(j) => {
                let (x, z) = self.get(j);
                self.set(j, (x, z ^ x));
            }
            Clifford::X(_) | Clifford::Y(_) | Clifford::Z(_) => {}
            Clifford::CX(c, t) => {
                let ((xc, zc), (xt, zt)) = (self.get(c), self.get(t));
                self.set(c, (xc, zc ^ zt));
                self.set(t, (xt ^ xc, zt));
            }
            Clifford::CZ(a, b) => {
                let ((xa, za), (xb, zb)) = (self.get(a), self.get(b));
                self.set(a, (xa, za ^ xb));
                self.set(b, (xb, zb ^ xa));
            }
            Clifford::Swap(a, b) => {
                let (pa, pb) = (self.get(a), self.get(b));
                self.set(a, pb);
                self.set(b, pa);
            }
        }
    }

    /// Whether `Q` anticommutes with the Pauli of these factors.
    fn anticommutes(&self, factors: &[(usize, char)]) -> bool {
        factors.iter().fold(false, |odd, &(q, letter)| {
            let (x, z) = self.get(q);
            let (fx, fz) = match letter {
                'X' => (true, false),
                'Y' => (true, true),
                _ => (false, true),
            };
            odd ^ ((x && fz) != (z && fx))
        })
    }

    fn support(&self, n: usize) -> impl Iterator<Item = (usize, (bool, bool))> + '_ {
        (0..n)
            .map(|q| (q, self.get(q)))
            .filter(|&(_, (x, z))| x || z)
    }
}

/// Where the copy of one measurement goes: before instruction `at`, a
/// measurement of `pauli`.
struct Early {
    at: usize,
    pauli: Pauli,
}

/// Carry `Z_q`, measured by instruction `index`, back through the
/// circuit; the copy, if the walk passed a rotation. `budget` counts the
/// steps left over all walks.
fn walk(
    n: usize,
    instructions: &[Instruction],
    lowered: &[Option<Vec<Step>>],
    index: usize,
    q: usize,
    budget: &mut usize,
) -> Option<Early> {
    let mut pauli = Pauli::z(n, q);
    // The point just before the earliest rotation passed, and the Pauli
    // there.
    let mut best: Option<Early> = None;
    for at in (0..index).rev() {
        if *budget == 0 {
            break;
        }
        *budget -= 1;
        match &instructions[at] {
            Instruction::Gate { .. } => {
                // Supported circuits only (see `run`), so this lowered.
                let Some(steps) = &lowered[at] else { break };
                // If a rotation inside the gate blocks, the copy goes after
                // the whole gate (and `pauli`, half carried, is dropped).
                let mut rotation = false;
                let mut blocked = false;
                for step in steps.iter().rev() {
                    match step {
                        Step::Clifford(g) => pauli.conjugate(*g),
                        Step::Rotation(factors, _) => {
                            if pauli.anticommutes(factors) {
                                blocked = true;
                                break;
                            }
                            rotation = true;
                        }
                    }
                }
                if blocked {
                    break;
                }
                if rotation {
                    // Before this gate: past one more rotation. Further
                    // back, past Cliffords only, would retire nothing sooner.
                    best = Some(Early {
                        at,
                        pauli: pauli.clone(),
                    });
                }
            }
            Instruction::Measure { qubit, .. } => {
                if pauli.get(*qubit).0 {
                    break;
                }
            }
            Instruction::Reset { qubit } => {
                // Dropping the reset qubit takes the channel of `Q` to that
                // of `Q` without its factor there, which on the fresh |0>
                // is the same as with I or Z there: the walk goes on if
                // that is what `Q` has.
                if pauli.get(*qubit).0 {
                    break;
                }
            }
            Instruction::Barrier { .. } | Instruction::Noise { .. } => {}
            // Not supported on this backend (see `run`).
            Instruction::Feedback { .. } => break,
        }
    }
    best
}

/// The early copies of `circuit`'s measurements (see the module
/// documentation): pairs of an instruction index and the Pauli (as
/// `(qubit, 'X' | 'Y' | 'Z')` factors) to measure just before it, in
/// order of position, and among copies at one position in the order of
/// their originals (any order would do: they commute). Copy `k` writes
/// scratch bit `k` after the circuit's own, which the caller drops.
pub(super) fn copies(n: usize, instructions: &[Instruction]) -> Vec<(usize, Vec<(usize, char)>)> {
    // Lowered once: a walk passes most gates many times.
    let lowered: Vec<Option<Vec<Step>>> = instructions
        .iter()
        .map(|i| match i {
            Instruction::Gate { gate, qubits } => decompose(gate, qubits),
            _ => None,
        })
        .collect();
    let mut budget = BUDGET;
    let mut copies: Vec<Early> = Vec::new();
    for (index, instruction) in instructions.iter().enumerate() {
        if let Instruction::Measure { qubit, .. } = instruction
            && let Some(copy) = walk(n, instructions, &lowered, index, *qubit, &mut budget)
        {
            copies.push(copy);
        }
    }
    copies.sort_by_key(|c| c.at);
    copies
        .into_iter()
        .map(|c| {
            let factors = c
                .pauli
                .support(n)
                .map(|(q, xz)| match xz {
                    (true, false) => (q, 'X'),
                    (true, true) => (q, 'Y'),
                    _ => (q, 'Z'),
                })
                .collect();
            (c.at, factors)
        })
        .collect()
}

impl NearClifford {
    /// On a symbolic state (no dense amplitudes), the collapse of a
    /// measurement of the physical Pauli with these factors onto effective
    /// outcome 0, as [`NearClifford::collapse`] does for `Z_q`.
    #[cold]
    #[inline(never)]
    pub(super) fn collapse_symbolic(&mut self, factors: &[(usize, char)]) {
        debug_assert!(self.symbolic);
        let (dormant, pulled) = self.gather_dormant(factors);
        if let Some(d) = dormant {
            return self.collapse_dormant(factors, d, pulled, false);
        }
        let p = self.on_positions(&pulled);
        if !p.is_identity() {
            self.retire(p, 1.0, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_copy_carries_forward_to_its_measurement() {
        // Forwards from each copy to its original measurement, the copy's
        // Pauli commutes with every rotation and measurement on the way, has
        // no X or Y on a reset qubit, and the Cliffords take it to Z_q; and
        // the copy sits just before a gate with a rotation.
        let mut made = 0;
        for seed in 0..60u64 {
            let n = 2 + seed as usize % 5;
            let mut circuit = crate::library::random_gate_circuit(n, 12, seed);
            circuit.measure(0, 0);
            circuit.reset(n - 1);
            let more = crate::library::random_gate_circuit(n, 6, seed + 1000);
            circuit.instructions.extend(more.instructions);
            for q in 0..n {
                circuit.gate(crate::circuit::Gate::T, &[q]);
                circuit.measure(q, q + 1);
            }
            let lowered: Vec<Option<Vec<Step>>> = circuit
                .instructions
                .iter()
                .map(|i| match i {
                    Instruction::Gate { gate, qubits } => decompose(gate, qubits),
                    _ => None,
                })
                .collect();
            let instructions = &circuit.instructions;
            for (index, instruction) in instructions.iter().enumerate() {
                let &Instruction::Measure { qubit, .. } = instruction else {
                    continue;
                };
                let mut budget = BUDGET;
                let Some(Early { at, mut pauli }) =
                    walk(n, instructions, &lowered, index, qubit, &mut budget)
                else {
                    continue;
                };
                made += 1;
                let starts_with_rotation = lowered[at]
                    .as_ref()
                    .is_some_and(|steps| steps.iter().any(|s| matches!(s, Step::Rotation(..))));
                assert!(starts_with_rotation, "seed {seed}: copy at {at}");
                for (i, instruction) in instructions[at..index].iter().enumerate() {
                    match instruction {
                        Instruction::Gate { .. } => {
                            for step in lowered[at + i].as_ref().unwrap() {
                                match step {
                                    Step::Clifford(g) => pauli.conjugate(*g),
                                    Step::Rotation(factors, _) => {
                                        assert!(!pauli.anticommutes(factors), "seed {seed}")
                                    }
                                }
                            }
                        }
                        Instruction::Measure { qubit, .. } => {
                            assert!(!pauli.get(*qubit).0, "seed {seed}")
                        }
                        Instruction::Reset { qubit } => {
                            assert!(!pauli.get(*qubit).0, "seed {seed}")
                        }
                        _ => {}
                    }
                }
                assert_eq!(
                    pauli,
                    Pauli::z(n, qubit),
                    "seed {seed}: measurement {index}"
                );
            }
        }
        assert!(made >= 60, "only {made} copies");
    }
}
