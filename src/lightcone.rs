//! Exact expectation values on the observable's light cone.
//!
//! `<0|U† O U|0>` depends only on the gates that can change the observable
//! as it is carried backwards through the circuit. A gate outside the
//! observable's backward light cone commutes with it and can be removed; so
//! can a gate inside it that commutes with everything the observable can be
//! at that point. What is left often acts on far fewer qubits than the
//! circuit, and a state vector on those qubits gives the value exactly,
//! with no truncation, however wide the circuit is. Light-cone reduction is
//! standard practice for local observables (the classical checks of
//! IBM's utility experiment and of later hardware experiments run on the
//! reduced circuit; e.g. arXiv:2612.10163 removes "provably irrelevant"
//! gates the same way); this module makes it typed and automatic.
//!
//! Two passes, both exact:
//!
//! - **Backward, typed.** Each qubit carries the set of Paulis (a subset of
//!   X, Y, Z) the propagated observable can have on it; the observable lies
//!   in the span of the products of those sets (with I). Walking from the
//!   last gate, a gate on qubits whose sets are all empty is dropped; for
//!   any other gate `G` on up to three qubits, every product `P` of its
//!   qubits' sets is conjugated, `G† P G`, from the gate's matrix and
//!   expanded in Paulis. If `G† P G = P` for every product, `G` commutes with
//!   the whole span and is dropped; otherwise the qubits' new sets are the
//!   letters that appear. So a diagonal gate (RZ, RZZ, CZ, CP) where only Z
//!   can be is dropped, an X rotation where only X can be is dropped, a
//!   Clifford maps the sets exactly (H turns {Z} into {X}), and a kept RZZ
//!   between {X} and nothing leaves {X, Y} and {Z}, not "anything". Gates on
//!   more qubits make all their qubits "anything".
//! - **Forward, from |0...0>.** A qubit still in `|0>` (touched only by
//!   diagonal gates so far) makes a controlled gate on it act as the
//!   identity, and a diagonal gate on qubits all in `|0>` only adds a
//!   global phase: both are dropped.
//!
//! On the 127-qubit kicked Ising circuit (IBM's utility circuit), `<Z62>`
//! has a geometric light cone of 81 qubits after 5 steps but a typed one of
//! 19 (`benchmarks/ideas/lightcone.py` measured the same cones in Python).
//!
//! [`expectation`] runs a state vector on the cone when it has at most
//! `max_cone_qubits` qubits and holds a non-Clifford rotation, first for
//! the whole observable, then term by term; what is left goes to Pauli
//! propagation on its own (smaller) cone. A Clifford cone stays with Pauli
//! propagation, which keeps one string per term there.

use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;
use std::time::Instant;

use crate::adjoint;
use crate::circuit::{Circuit, Gate, Instruction};
use crate::matrix::{C64, Matrix};
use crate::nearclifford::{Step, decompose};
use crate::pauliprop::{self, Expectation, Observable, PropagationOptions};
use crate::reference;
use crate::sector;

/// Pauli letter sets, one bit per letter.
const X: u8 = 1;
const Y: u8 = 2;
const Z: u8 = 4;
const ANY: u8 = X | Y | Z;

/// A Pauli coefficient of `G† P G` below this is zero, and `G` commutes
/// with `P` when the expansion is `P` to within it: gate matrices have
/// entries of order 1, so rounding stays near 1e-16. A rotation by an angle
/// under about 1e-12 is treated as the identity where it would only act on
/// the observable through that angle.
const TOL: f64 = 1e-12;

/// Gates on more qubits than this make all their qubits "anything".
const MAX_TRANSFER_QUBITS: usize = 3;

/// The largest cone [`expectation`] will run on a state vector.
pub const MAX_STATE_VECTOR_QUBITS: usize = 30;

/// Cones up to this size run gate by gate on a plain dense vector
/// ([`reference::statevector`]): the fused state vector's fixed costs (a
/// 7-qubit cone of 21 gates: 0.2 ms against 0.02 ms) dominate there, and a
/// sum of many local terms runs one cone per term.
const SMALL_CONE_QUBITS: usize = 10;

/// `<ψ|O|ψ>` on a dense vector: `P|i> = i^{#Y} (-1)^{|i & z|} |i ^ x>`.
fn dense_value(state: &[C64], observable: &Observable) -> f64 {
    let mut total = 0.0;
    for (coefficient, factors) in observable {
        let (mut x, mut z, mut ys) = (0usize, 0usize, 0u32);
        for &(q, letter) in factors {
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
        let phase = [
            C64::new(1.0, 0.0),
            C64::new(0.0, 1.0),
            C64::new(-1.0, 0.0),
            C64::new(0.0, -1.0),
        ][(ys % 4) as usize];
        let sum: f64 = state
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let sign = if (i & z).count_ones() % 2 == 1 {
                    -1.0
                } else {
                    1.0
                };
                (state[i ^ x].conj() * phase * a).re * sign
            })
            .sum();
        total += coefficient * sum;
    }
    total
}

fn letter_bit(letter: char) -> Result<u8, String> {
    match letter {
        'X' => Ok(X),
        'Y' => Ok(Y),
        'Z' => Ok(Z),
        other => Err(format!("unknown Pauli letter {other:?}")),
    }
}

/// `<r|σ|c>` for a one-qubit Pauli coded 0..3 as I, X, Y, Z.
fn pauli_entry(code: usize, r: usize, c: usize) -> C64 {
    let zero = C64::new(0.0, 0.0);
    match code {
        0 if r == c => C64::new(1.0, 0.0),
        1 if r != c => C64::new(1.0, 0.0),
        // Y = [[0, -i], [i, 0]].
        2 if r != c => C64::new(0.0, if r == 1 { 1.0 } else { -1.0 }),
        3 if r == c => C64::new(if r == 0 { 1.0 } else { -1.0 }, 0.0),
        _ => zero,
    }
}

/// The Pauli product with `codes[j]` on gate qubit `j` (index bit `j`), as
/// the matrix convention of [`Matrix`] has it.
fn pauli_matrix(codes: &[usize]) -> Matrix {
    let dim = 1 << codes.len();
    let mut entries = vec![C64::new(0.0, 0.0); dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            entries[r * dim + c] = codes
                .iter()
                .enumerate()
                .map(|(j, &code)| pauli_entry(code, r >> j & 1, c >> j & 1))
                .product();
        }
    }
    Matrix::new(entries)
}

/// Pauli products on `k` qubits, coded in base 4 (digit `j` for qubit `j`).
fn codes(index: usize, k: usize) -> Vec<usize> {
    (0..k).map(|j| index >> (2 * j) & 3).collect()
}

/// What `G` does to its qubits' letter sets in the Heisenberg picture:
/// `None` if `G† P G = P` for every product `P` of the sets (the gate can be
/// dropped), else the qubits' new sets.
fn transfer(m: &Matrix, sets: &[u8]) -> Option<Vec<u8>> {
    let k = sets.len();
    let dim = 1 << k;
    let adjoint = m.adjoint();
    // Every Pauli on the gate's qubits, for the expansion.
    let basis: Vec<Matrix> = (0..1 << (2 * k))
        .map(|t| pauli_matrix(&codes(t, k)))
        .collect();
    let mut new = vec![0u8; k];
    let mut commutes = true;
    for p in 1..1usize << (2 * k) {
        let pc = codes(p, k);
        // Products of the sets only: each letter in its qubit's set, or I.
        if pc
            .iter()
            .zip(sets)
            .any(|(&code, &set)| code != 0 && set & (1 << (code - 1)) == 0)
        {
            continue;
        }
        let image = adjoint.mul(&basis[p].mul(m));
        for (t, pauli) in basis.iter().enumerate() {
            // Coefficient of T in G† P G: Tr(T A) / dim (T is Hermitian).
            let mut c = C64::new(0.0, 0.0);
            for r in 0..dim {
                for s in 0..dim {
                    c += pauli[(r, s)] * image[(s, r)];
                }
            }
            let c = c / dim as f64;
            let expected = if t == p { 1.0 } else { 0.0 };
            if (c - expected).norm() > TOL {
                commutes = false;
            }
            if c.norm() > TOL {
                for (j, &code) in codes(t, k).iter().enumerate() {
                    if code != 0 {
                        new[j] |= 1 << (code - 1);
                    }
                }
            }
        }
    }
    if commutes { None } else { Some(new) }
}

/// Transfers already worked out: (gate name, parameter bits, sets before)
/// to the sets after, or `None` for a gate that commutes.
type Memo = HashMap<(&'static str, Vec<u64>, Vec<u8>), Option<Vec<u8>>>;

/// The part of a circuit an observable depends on.
#[derive(Clone, Debug)]
pub struct Cone {
    /// The kept gates, in order, on qubits `0..qubits.len()`.
    pub circuit: Circuit,
    /// The original index of each of the cone's qubits (ascending).
    pub qubits: Vec<usize>,
    /// Non-Clifford Pauli rotations in the kept gates (gates Pauli
    /// propagation cannot decompose count as one).
    pub rotations: usize,
}

impl Cone {
    /// The observable on the cone's qubits.
    pub fn observable(&self, observable: &Observable) -> Observable {
        observable
            .iter()
            .map(|(c, factors)| {
                let factors = factors
                    .iter()
                    .map(|&(q, letter)| {
                        let i = self
                            .qubits
                            .binary_search(&q)
                            .expect("observable qubits are in the cone");
                        (i, letter)
                    })
                    .collect();
                (*c, factors)
            })
            .collect()
    }
}

/// Whether a gate is Clifford up to rotations by multiples of π/2, the test
/// Pauli propagation applies; returns the number of other rotations.
fn rotations(gate: &Gate, qubits: &[usize]) -> usize {
    use Gate::*;
    // The named Cliffords without building their steps.
    if matches!(
        gate,
        I | H | X | Y | Z | S | Sdg | SX | SXdg | CX | CY | CZ | SWAP
    ) {
        return 0;
    }
    match decompose(gate, qubits) {
        None => 1,
        Some(steps) => steps
            .iter()
            .filter(|step| match step {
                Step::Clifford(_) => false,
                Step::Rotation(_, theta) => {
                    let turns = (theta / FRAC_PI_2).round();
                    (theta - turns * FRAC_PI_2).abs() >= 1e-12
                }
            })
            .count(),
    }
}

/// The light cone of `observable` in a unitary `circuit` (gates and
/// barriers only): the gates that can change `<0|U† O U|0>`, on the qubits
/// they and the observable touch. `<0|U† O U|0>` on the returned circuit,
/// with [`Cone::observable`], equals the original value.
pub fn cone(circuit: &Circuit, observable: &Observable) -> Result<Cone, String> {
    let n = circuit.num_qubits;
    let mut sets = vec![0u8; n];
    let mut used = vec![false; n];
    for (_, factors) in observable {
        for &(q, letter) in factors {
            if q >= n {
                return Err(format!(
                    "observable acts on qubit {q} of a {n}-qubit circuit"
                ));
            }
            sets[q] |= letter_bit(letter)?;
            used[q] = true;
        }
    }

    // Forward: which gates act trivially on |0...0>.
    let mut keep = vec![false; circuit.instructions.len()];
    let mut fresh = vec![true; n];
    for (i, instruction) in circuit.instructions.iter().enumerate() {
        match instruction {
            Instruction::Gate { gate, qubits } => {
                if let Some((controls, _)) = gate.controlled_form()
                    && qubits[..controls].iter().any(|&q| fresh[q])
                {
                    continue;
                }
                if gate.is_diagonal() {
                    // A diagonal gate leaves a qubit in |0> there: D (|0> ⊗ ψ)
                    // = |0> ⊗ D_0 ψ. On qubits all in |0> it is a phase.
                    keep[i] = qubits.iter().any(|&q| !fresh[q]);
                    continue;
                }
                keep[i] = true;
                for &q in qubits {
                    fresh[q] = false;
                }
            }
            Instruction::Barrier { .. } => {}
            other => {
                return Err(format!(
                    "a light cone needs a circuit of gates, found {other:?}"
                ));
            }
        }
    }

    // Backward: the typed cone.
    let mut memo: Memo = HashMap::new();
    for (i, instruction) in circuit.instructions.iter().enumerate().rev() {
        if !keep[i] {
            continue;
        }
        let Instruction::Gate { gate, qubits } = instruction else {
            unreachable!("only gates are kept")
        };
        let before: Vec<u8> = qubits.iter().map(|&q| sets[q]).collect();
        if before.iter().all(|&s| s == 0) {
            keep[i] = false;
            continue;
        }
        let after = if qubits.len() > MAX_TRANSFER_QUBITS {
            Some(vec![ANY; qubits.len()])
        } else if let Some((name, params)) = gate.qasm_name() {
            // Circuits repeat a few gates many times (two in the kicked Ising
            // circuit), so each named gate's transfer is worked out once per
            // pattern of sets.
            let key = (name, params.iter().map(|p| p.to_bits()).collect(), before);
            if let Some(after) = memo.get(&key) {
                after.clone()
            } else {
                let after = transfer(&gate.matrix(), &key.2);
                memo.insert(key, after.clone());
                after
            }
        } else {
            transfer(&gate.matrix(), &before)
        };
        match after {
            None => keep[i] = false,
            Some(after) => {
                for (&q, s) in qubits.iter().zip(after) {
                    sets[q] = s;
                    used[q] = true;
                }
            }
        }
    }

    let qubits: Vec<usize> = (0..n).filter(|&q| used[q]).collect();
    let mut place = vec![usize::MAX; n];
    for (i, &q) in qubits.iter().enumerate() {
        place[q] = i;
    }
    let mut reduced = Circuit::new(qubits.len());
    let mut count = 0;
    for (i, instruction) in circuit.instructions.iter().enumerate() {
        if let (true, Instruction::Gate { gate, qubits }) = (keep[i], instruction) {
            let mapped: Vec<usize> = qubits.iter().map(|&q| place[q]).collect();
            count += rotations(gate, qubits);
            reduced.gate(gate.clone(), &mapped);
        }
    }
    Ok(Cone {
        circuit: reduced,
        qubits,
        rotations: count,
    })
}

/// The value on the number sector ([`crate::sector`]), when the cone's
/// circuit (or else the whole circuit) keeps the number of 1s and its
/// sector is small enough: `(value, amplitudes)`.
///
/// A circuit of exchange and phases from a basis state (hopping,
/// Heisenberg and Fermi-Hubbard evolution, Givens-rotation ansatzes) keeps
/// its state on the `C(n, k)` basis states with its `k` ones, and every
/// term of the observable is then read off that one state, exactly.
/// Light cones of such circuits grow by a qubit per layer and soon span
/// the circuit. The sector is taken when its amplitudes fit within a state
/// vector of `limit` qubits (the memory `max_cone_qubits` allows) and the
/// cone does not fit there, or when it is at least
/// `SECTOR_ADVANTAGE` times smaller than the cone's state vector, the
/// rule `Backend::Auto` uses for sampling. Small and Clifford cones are
/// left to the routes below.
///
/// The check is the full one, not `Backend::Auto`'s quick refusal at the
/// first one-qubit gate that mixes 0 and 1: the Qiskit estimator converts
/// circuits for Pauli propagation, which writes `RYY` as `SXdg`, `CX`,
/// `RZ`, `CX`, `SX` on the pair, and those conserve the number only as a
/// block. The check stops at the first block that changes the number, and
/// costs little next to the cone this replaces.
fn sector_value(
    circuit: &Circuit,
    whole: &Cone,
    observable: &Observable,
    limit: usize,
    fits: bool,
) -> Option<(f64, usize)> {
    let width = whole.qubits.len();
    if whole.rotations == 0 || width <= SMALL_CONE_QUBITS {
        return None;
    }
    let largest = if fits {
        ((width as f64).exp2() / crate::simulator::SECTOR_ADVANTAGE) as u64
    } else {
        1u64 << limit
    };
    if largest == 0 {
        return None;
    }
    // The cone's circuit first: fewer qubits, so a smaller sector. Gates
    // the cone dropped can leave it changing the number where the whole
    // circuit does not (an RXX kept without its RYY), so then the whole
    // circuit, on the observable as given.
    let fused = crate::simulator::Options::default().max_fused_qubits;
    if let Some(plan) = sector::Plan::for_circuit(&whole.circuit, fused, largest, false) {
        let state = plan.simulate();
        return Some((
            state.expectation(&whole.observable(observable)),
            state.amplitudes().len(),
        ));
    }
    let reduced =
        width < circuit.num_qubits || whole.circuit.instructions.len() < circuit.instructions.len();
    if reduced {
        if let Some(plan) = sector::Plan::for_circuit(circuit, fused, largest, false) {
            let state = plan.simulate();
            return Some((state.expectation(observable), state.amplitudes().len()));
        }
    }
    None
}

/// `<0|U† O U|0>` with each part of the observable on its light cone: on a
/// double-precision state vector where the cone has at most
/// `max_cone_qubits` qubits (capped at [`MAX_STATE_VECTOR_QUBITS`]) and a
/// non-Clifford rotation, exactly; the rest by Pauli propagation with
/// `options` on its own cone. `max_cone_qubits = 0` is Pauli propagation
/// on the whole circuit, as is any circuit with noise channels.
///
/// The observable as a whole is tried first (one state vector for every
/// term), then each term on its own cone, cheapest first, while the cones'
/// work (gates times amplitudes) stays within that of one state vector of
/// `max_cone_qubits` qubits over the whole circuit. The result's `cone_terms` and
/// `cone_qubits` say how many terms took the state vector and the widest
/// cone it ran; the propagation fields describe the rest.
///
/// Circuits that keep the number of 1s are first offered to the number
/// sector (`sector_value`); the result's `sector_states` says when one
/// was used, and then every term is exact.
pub fn expectation(
    circuit: &Circuit,
    observable: &Observable,
    options: &PropagationOptions,
    max_cone_qubits: usize,
) -> Result<Expectation, String> {
    let start = Instant::now();
    let limit = max_cone_qubits.min(MAX_STATE_VECTOR_QUBITS);
    let unitary = circuit
        .instructions
        .iter()
        .all(|i| matches!(i, Instruction::Gate { .. } | Instruction::Barrier { .. }));
    // A Clifford circuit keeps one string per term in Pauli propagation:
    // nothing to gain, and no cone walk to pay for.
    let clifford = || {
        circuit.instructions.iter().all(|i| match i {
            Instruction::Gate { gate, qubits } => rotations(gate, qubits) == 0,
            _ => true,
        })
    };
    if limit == 0 || !unitary || observable.is_empty() || clifford() {
        return pauliprop::expectation(circuit, observable, options);
    }
    let fits = |c: &Cone| c.qubits.len() <= limit && c.rotations > 0;
    let on_state_vector = |c: &Cone, part: &Observable| -> Result<f64, String> {
        if c.qubits.len() <= SMALL_CONE_QUBITS {
            return Ok(dense_value(
                &reference::statevector(&c.circuit),
                &c.observable(part),
            ));
        }
        let values = adjoint::gradient(&c.circuit, &[], &[c.observable(part)])?.values;
        Ok(values[0])
    };

    let whole = cone(circuit, observable)?;
    let mut result = Expectation::default();
    if let Some((value, states)) = sector_value(circuit, &whole, observable, limit, fits(&whole)) {
        result.value = value;
        result.sector_states = states;
        result.seconds = start.elapsed().as_secs_f64();
        return Ok(result);
    }
    let mut rest: Observable = Vec::new();
    if fits(&whole) {
        result.value = on_state_vector(&whole, observable)?;
        result.cone_terms = observable.len();
        result.cone_qubits = whole.qubits.len();
    } else if whole.rotations == 0 || observable.len() == 1 {
        rest = observable.clone();
    } else {
        // Term by term, cheapest cones first, while their state-vector work
        // (gates times amplitudes) stays within one state vector of
        // `limit` qubits over the whole circuit: a Hamiltonian of thousands
        // of terms should not cost thousands of wide state vectors when
        // Pauli propagation might take them together.
        let budget = circuit.gate_count().max(1) as f64 * (limit as f64).exp2();
        let mut cones = Vec::new();
        for (i, term) in observable.iter().enumerate() {
            let c = cone(circuit, &vec![term.clone()])?;
            if fits(&c) {
                let work =
                    c.circuit.instructions.len().max(1) as f64 * (c.qubits.len() as f64).exp2();
                cones.push((work, i, c));
            } else {
                rest.push(term.clone());
            }
        }
        cones.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut spent = 0.0;
        for (work, i, c) in cones {
            let part = vec![observable[i].clone()];
            spent += work;
            if spent <= budget {
                result.value += on_state_vector(&c, &part)?;
                result.cone_terms += 1;
                result.cone_qubits = result.cone_qubits.max(c.qubits.len());
            } else {
                rest.extend(part);
            }
        }
    }
    if !rest.is_empty() {
        let c = if rest.len() == observable.len() {
            whole
        } else {
            cone(circuit, &rest)?
        };
        let propagated = pauliprop::expectation(&c.circuit, &c.observable(&rest), options)?;
        result.value += propagated.value;
        result.truncated_one_norm = propagated.truncated_one_norm;
        result.rotations = propagated.rotations;
        result.peak_terms = propagated.peak_terms;
        result.final_terms = propagated.final_terms;
    }
    result.seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_types() {
        // RZ where only Z can be: dropped. Where X can be: X, Y.
        let rz = Gate::RZ(0.3).matrix();
        assert_eq!(transfer(&rz, &[Z]), None);
        assert_eq!(transfer(&rz, &[X]), Some(vec![X | Y]));
        // H maps Z to X exactly.
        assert_eq!(transfer(&Gate::H.matrix(), &[Z]), Some(vec![X]));
        // RZZ between X and nothing: X, Y on the first, Z on the second.
        let rzz = Gate::RZZ(0.7).matrix();
        assert_eq!(transfer(&rzz, &[X, 0]), Some(vec![X | Y, Z]));
        assert_eq!(transfer(&rzz, &[Z, Z]), None);
        // CX: Z on the target spreads to the control, Z on the control stays.
        assert_eq!(transfer(&Gate::CX.matrix(), &[Z, 0]), None);
        assert_eq!(transfer(&Gate::CX.matrix(), &[0, Z]), Some(vec![Z, Z]));
        // RX at a tiny angle is a rotation all the same.
        assert_eq!(transfer(&Gate::RX(1e-6).matrix(), &[Z]), Some(vec![Y | Z]));
    }
}
