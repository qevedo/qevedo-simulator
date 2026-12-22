//! Light-cone expectation values against the dense reference simulator on
//! the whole circuit, and against exact Pauli propagation at 127 qubits.

mod common;

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use qvd::library::{eagle_heavy_hex, kicked_ising};
use qvd::lightcone::{cone, expectation};
use qvd::pauliprop::{self, Observable, PropagationOptions};
use qvd::{C64, Circuit, Gate, reference};
use rand::{Rng, RngExt};

fn exact() -> PropagationOptions {
    PropagationOptions {
        min_abs_coefficient: 0.0,
        max_terms: None,
    }
}

/// `<ψ|O|ψ>` on a dense state.
fn dense_expectation(state: &[C64], observable: &Observable) -> f64 {
    let mut total = 0.0;
    for (coefficient, pauli) in observable {
        let mut out = state.to_vec();
        for &(q, p) in pauli {
            let gate = match p {
                'X' => Gate::X,
                'Y' => Gate::Y,
                _ => Gate::Z,
            };
            reference::apply(&mut out, &gate.matrix(), &[q]);
        }
        total += coefficient
            * state
                .iter()
                .zip(&out)
                .map(|(a, b)| (a.conj() * b).re)
                .sum::<f64>();
    }
    total
}

/// A local Pauli string: one to three factors on random qubits.
fn local_pauli(rng: &mut impl Rng, n: usize) -> Vec<(usize, char)> {
    let k = rng.random_range(1..=3);
    let mut qubits = common::random_qubits(rng, n, k);
    qubits.sort();
    qubits
        .into_iter()
        .map(|q| (q, ['X', 'Y', 'Z'][rng.random_range(0..3)]))
        .collect()
}

/// Sparse random circuits, so that cones are smaller than the circuit:
/// every native gate, with angles at and near multiples of π/2 (where
/// gates turn Clifford, diagonal or the identity), random one- to
/// four-qubit unitaries and diagonal unitaries. `matrices` false leaves
/// out the gates Pauli propagation cannot take.
fn random_circuit(rng: &mut impl Rng, n: usize, gates: usize, matrices: bool) -> Circuit {
    let mut c = Circuit::new(n);
    let angles = [FRAC_PI_2, -FRAC_PI_2, FRAC_PI_4, 0.0, 2.0 * FRAC_PI_2];
    for _ in 0..gates {
        let a = if rng.random::<bool>() {
            angles[rng.random_range(0..angles.len())]
        } else {
            rng.random::<f64>() * 6.0 - 3.0
        };
        let kinds = if matrices { 33 } else { 29 };
        let gate = match rng.random_range(0..kinds) {
            0 => Gate::I,
            1 => Gate::H,
            2 => Gate::X,
            3 => Gate::Y,
            4 => Gate::Z,
            5 => Gate::S,
            6 => Gate::Sdg,
            7 => Gate::T,
            8 => Gate::Tdg,
            9 => Gate::SX,
            10 => Gate::SXdg,
            11 => Gate::RX(a),
            12 => Gate::RY(a),
            13 => Gate::RZ(a),
            14 => Gate::P(a),
            15 => Gate::U(a, 0.7 * a, -1.3 * a),
            16 => Gate::CX,
            17 => Gate::CY,
            18 => Gate::CZ,
            19 => Gate::CH,
            20 => Gate::CP(a),
            21 => Gate::CRX(a),
            22 => Gate::CRY(a),
            23 => Gate::CRZ(a),
            24 => Gate::SWAP,
            25 => Gate::RZZ(a),
            26 => Gate::RXX(a),
            27 => Gate::CCX,
            28 => Gate::CSWAP,
            29 => Gate::Unitary(common::random_unitary(rng, 2)),
            30 => Gate::Unitary(common::random_diagonal(rng, 2)),
            31 => Gate::Unitary(common::random_unitary(rng, 3)),
            _ => Gate::Unitary(common::random_unitary(rng, 4)),
        };
        let qubits = common::random_qubits(rng, n, gate.arity());
        c.gate(gate, &qubits);
        if rng.random_range(0..10) == 0 {
            c.barrier();
        }
    }
    c
}

#[test]
fn cones_keep_the_value_of_random_circuits() {
    let mut rng = common::rng(41);
    let mut smaller = 0;
    for case in 0..300 {
        let n = 4 + case % 7;
        let circuit = random_circuit(&mut rng, n, 4 + case % 25, true);
        let observable: Observable = (0..1 + case % 3)
            .map(|_| (rng.random::<f64>() - 0.5, local_pauli(&mut rng, n)))
            .collect();
        let want = dense_expectation(&reference::statevector(&circuit), &observable);

        // The reduced circuit alone, by the reference simulator.
        let c = cone(&circuit, &observable).unwrap();
        let got = dense_expectation(
            &reference::statevector(&c.circuit),
            &c.observable(&observable),
        );
        assert!(
            (got - want).abs() < 1e-10,
            "case {case}: cone {got} != {want}"
        );
        if c.qubits.len() < n || c.circuit.instructions.len() < circuit.gate_count() {
            smaller += 1;
        }

        // And through `expectation`, whatever route it takes.
        let result = expectation(&circuit, &observable, &exact(), 30).unwrap();
        assert!(
            (result.value - want).abs() < 1e-10,
            "case {case}: expectation {} != {want}",
            result.value
        );
    }
    // The cones do cut something in most cases.
    assert!(smaller > 200, "only {smaller} of 300 cones were smaller");
}

#[test]
fn every_route_matches_the_reference() {
    // Small limits force the per-term cones and Pauli propagation of the
    // rest; Clifford cones go to Pauli propagation.
    let mut rng = common::rng(7);
    let mut routes = [0usize; 3];
    for case in 0..200 {
        let n = 6 + case % 5;
        let circuit = random_circuit(&mut rng, n, 10 + case % 20, false);
        let observable: Observable = (0..2 + case % 4)
            .map(|_| (rng.random::<f64>() - 0.5, local_pauli(&mut rng, n)))
            .collect();
        let want = dense_expectation(&reference::statevector(&circuit), &observable);
        for limit in [0, 2, 4, 6, 30] {
            let result = expectation(&circuit, &observable, &exact(), limit).unwrap();
            assert!(
                (result.value - want).abs() < 1e-10,
                "case {case} limit {limit}: {} != {want}",
                result.value
            );
            assert!(result.cone_qubits <= limit);
            assert!(result.cone_terms <= observable.len());
            match result.cone_terms {
                0 => routes[0] += 1,
                t if t < observable.len() => routes[1] += 1,
                _ => routes[2] += 1,
            }
        }
    }
    // Pauli propagation only, a mix, and cones only were all exercised.
    assert!(routes.iter().all(|&r| r > 20), "routes {routes:?}");
}

#[test]
fn front_gates_on_zero_qubits_are_dropped() {
    // CX controlled by a qubit still in |0>, and diagonal gates there, do
    // nothing; the H after them keeps qubit 0 in the cone.
    let mut c = Circuit::new(3);
    c.rz(0.3, 0)
        .cp(0.5, 0, 1)
        .cx(0, 2)
        .h(1)
        .rz(0.4, 1)
        .cx(1, 2)
        .h(0);
    let observable: Observable = vec![(1.0, vec![(2, 'X')]), (0.5, vec![(0, 'Z'), (2, 'Z')])];
    let k = cone(&c, &observable).unwrap();
    // rz(0.3, 0), cp and cx(0, 2) act on |0>: three of the seven go.
    assert!(
        k.circuit.instructions.len() <= 4,
        "{:?}",
        k.circuit.instructions
    );
    let want = dense_expectation(&reference::statevector(&c), &observable);
    let got = dense_expectation(
        &reference::statevector(&k.circuit),
        &k.observable(&observable),
    );
    assert!((got - want).abs() < 1e-12);
}

#[test]
fn utility_circuit_cones_are_typed_and_exact() {
    // IBM's 127-qubit kicked Ising circuit: the typed cone of Z62 has 1, 4,
    // 7, 13 qubits after 1 to 4 steps (the geometric one 25, 43, 62, 73),
    // and its state-vector value equals exact Pauli propagation.
    let edges = eagle_heavy_hex();
    for (steps, width) in [(1, 1), (2, 4), (3, 7), (4, 13)] {
        let circuit = kicked_ising(127, &edges, steps, 0.7);
        let observable: Observable = vec![(1.0, vec![(62, 'Z')])];
        let c = cone(&circuit, &observable).unwrap();
        assert_eq!(c.qubits.len(), width, "{steps} steps");
        let result = expectation(&circuit, &observable, &exact(), 24).unwrap();
        assert_eq!(result.cone_qubits, width);
        let propagated = pauliprop::expectation(&circuit, &observable, &exact()).unwrap();
        assert!(
            (result.value - propagated.value).abs() < 1e-12,
            "{steps} steps: {} != {}",
            result.value,
            propagated.value
        );
    }
    // A sum of neighbouring ZZ terms: one cone too wide for 12 qubits, each
    // term on its own.
    let circuit = kicked_ising(127, &edges, 3, 0.4);
    let observable: Observable = edges
        .iter()
        .take(20)
        .map(|&(a, b)| (0.05, vec![(a.min(b), 'Z'), (a.max(b), 'Z')]))
        .collect();
    let result = expectation(&circuit, &observable, &exact(), 12).unwrap();
    assert_eq!(result.cone_terms, 20);
    let propagated = pauliprop::expectation(&circuit, &observable, &exact()).unwrap();
    assert!((result.value - propagated.value).abs() < 1e-12);
}

#[test]
fn noisy_circuits_and_clifford_cones_use_pauli_propagation() {
    let mut c = Circuit::new(4);
    c.h(0).cx(0, 1).rx(0.3, 2).depolarize1(1, 0.01);
    let observable: Observable = vec![(1.0, vec![(1, 'Z')])];
    let result = expectation(&c, &observable, &exact(), 24).unwrap();
    let propagated = pauliprop::expectation(&c, &observable, &exact()).unwrap();
    assert_eq!(result.cone_terms, 0);
    assert_eq!(result.value, propagated.value);

    let mut c = Circuit::new(4);
    c.h(0).cx(0, 1).s(1).cx(1, 2).rx(0.3, 3);
    let observable: Observable = vec![(1.0, vec![(0, 'X'), (1, 'Y'), (2, 'X')])];
    let result = expectation(&c, &observable, &exact(), 24).unwrap();
    assert_eq!(result.cone_terms, 0);
    let want = dense_expectation(&reference::statevector(&c), &observable);
    assert!((result.value - want).abs() < 1e-12);
}

#[test]
fn wider_cones_run_on_the_fused_state_vector() {
    // Cones above the small-cone size (10 qubits) take the fused,
    // multi-threaded state vector; the values still match the reference.
    let mut rng = common::rng(99);
    let mut wide = 0;
    for case in 0..12 {
        let n = 13 + case % 3;
        let circuit = random_circuit(&mut rng, n, 60, false);
        let observable: Observable = (0..1 + case % 3)
            .map(|_| (rng.random::<f64>() - 0.5, local_pauli(&mut rng, n)))
            .collect();
        let want = dense_expectation(&reference::statevector(&circuit), &observable);
        let result = expectation(&circuit, &observable, &exact(), 30).unwrap();
        assert!(
            (result.value - want).abs() < 1e-10,
            "case {case}: {} != {want}",
            result.value
        );
        if result.cone_qubits > 10 {
            wide += 1;
        }
    }
    assert!(wide >= 6, "only {wide} wide cones");
}

#[test]
fn term_cones_stay_within_one_state_vector_of_work() {
    // A chain with every qubit's Z measured: each term's cone has up to
    // three qubits, the union all eight. With a 3-qubit limit the cones'
    // work (gates times amplitudes) overlaps past one 3-qubit state vector
    // of the whole circuit, so some terms go to Pauli propagation.
    let n = 8;
    let mut circuit = Circuit::new(n);
    for q in 0..n {
        circuit.ry(0.3 + 0.1 * q as f64, q);
    }
    for q in 0..n - 1 {
        circuit.gate(Gate::RZZ(0.7), &[q, q + 1]);
    }
    for q in 0..n {
        circuit.rx(0.4, q);
    }
    let observable: Observable = (0..n).map(|q| (1.0, vec![(q, 'Z')])).collect();
    let want = dense_expectation(&reference::statevector(&circuit), &observable);
    let result = expectation(&circuit, &observable, &exact(), 3).unwrap();
    assert!(result.cone_terms > 0 && result.cone_terms < n, "{result:?}");
    assert!((result.value - want).abs() < 1e-12);
}
