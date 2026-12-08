//! Adjoint differentiation against the dense reference simulator: values
//! exactly, derivatives against central finite differences of the
//! reference's expectation values, and each gate's derivative matrix against
//! finite differences of its matrix.

mod common;

use qvd::adjoint::{derivative, gradient, parameters};
use qvd::pauliprop::Observable;
use qvd::{C64, Circuit, Gate, Instruction, Matrix, reference};
use rand::{Rng, RngExt};

/// `<psi| O |psi>` on the reference simulator's state.
fn reference_value(circuit: &Circuit, observable: &Observable) -> f64 {
    let psi = reference::statevector(circuit);
    let mut total = 0.0;
    for (c, factors) in observable {
        let mut phi = psi.clone();
        for &(q, letter) in factors {
            let gate = match letter {
                'X' => Gate::X,
                'Y' => Gate::Y,
                _ => Gate::Z,
            };
            reference::apply(&mut phi, &gate.matrix(), &[q]);
        }
        let dot: C64 = psi.iter().zip(&phi).map(|(a, b)| a.conj() * b).sum();
        total += c * dot.re;
    }
    total
}

/// The circuit with parameter `k` of instruction `index` moved by `delta`.
fn shifted(circuit: &Circuit, index: usize, k: usize, delta: f64) -> Circuit {
    let mut out = circuit.clone();
    let Instruction::Gate { gate, .. } = &mut out.instructions[index] else {
        panic!("not a gate");
    };
    let mut values = parameters(gate);
    values[k] += delta;
    use Gate::*;
    *gate = match gate {
        RX(_) => RX(values[0]),
        RY(_) => RY(values[0]),
        RZ(_) => RZ(values[0]),
        P(_) => P(values[0]),
        CP(_) => CP(values[0]),
        CRX(_) => CRX(values[0]),
        CRY(_) => CRY(values[0]),
        CRZ(_) => CRZ(values[0]),
        RZZ(_) => RZZ(values[0]),
        RXX(_) => RXX(values[0]),
        U(..) => U(values[0], values[1], values[2]),
        other => panic!("{other:?} has no parameters"),
    };
    out
}

fn random_pauli(rng: &mut impl Rng, n: usize) -> Vec<(usize, char)> {
    (0..n)
        .filter_map(|q| match rng.random_range(0..4) {
            0 => None,
            1 => Some((q, 'X')),
            2 => Some((q, 'Y')),
            _ => Some((q, 'Z')),
        })
        .collect()
}

fn random_observable(rng: &mut impl Rng, n: usize) -> Observable {
    let terms = rng.random_range(1..5);
    (0..terms)
        .map(|_| (rng.random::<f64>() * 2.0 - 1.0, random_pauli(rng, n)))
        .collect()
}

/// Every parameterized gate kind, fixed gates (including controlled ones and
/// a dense unitary), and barriers, on random qubits.
fn random_circuit(rng: &mut impl Rng, n: usize, gates: usize) -> Circuit {
    let mut circuit = Circuit::new(n);
    let angle = |rng: &mut dyn rand::Rng| (rng.random::<f64>() * 2.0 - 1.0) * 3.5;
    for _ in 0..gates {
        let qs = common::random_qubits(rng, n, 3);
        let (a, b, c) = (qs[0], qs[1], qs[2]);
        match rng.random_range(0..19) {
            0 => circuit.gate(Gate::RX(angle(rng)), &[a]),
            1 => circuit.gate(Gate::RY(angle(rng)), &[a]),
            2 => circuit.gate(Gate::RZ(angle(rng)), &[a]),
            3 => circuit.gate(Gate::P(angle(rng)), &[a]),
            4 => circuit.gate(Gate::U(angle(rng), angle(rng), angle(rng)), &[a]),
            5 => circuit.gate(Gate::CP(angle(rng)), &[a, b]),
            6 => circuit.gate(Gate::CRX(angle(rng)), &[a, b]),
            7 => circuit.gate(Gate::CRY(angle(rng)), &[a, b]),
            8 => circuit.gate(Gate::CRZ(angle(rng)), &[a, b]),
            9 => circuit.gate(Gate::RZZ(angle(rng)), &[a, b]),
            10 => circuit.gate(Gate::RXX(angle(rng)), &[a, b]),
            11 => circuit.gate(Gate::H, &[a]),
            12 => circuit.gate(Gate::SX, &[a]),
            13 => circuit.gate(Gate::T, &[a]),
            14 => circuit.gate(Gate::CX, &[a, b]),
            15 => circuit.gate(Gate::CH, &[a, b]),
            16 => circuit.gate(Gate::CCX, &[a, b, c]),
            17 => circuit.gate(Gate::Unitary(common::random_unitary(rng, 2)), &[a, b]),
            _ => circuit.barrier(),
        };
    }
    circuit
}

/// Every parameter of every gate, in instruction order.
fn all_parameters(circuit: &Circuit) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (i, instruction) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { gate, .. } = instruction {
            for k in 0..parameters(gate).len() {
                out.push((i, k));
            }
        }
    }
    out
}

#[test]
fn derivative_matrices_match_finite_differences() {
    let t = 0.737;
    let gates = [
        Gate::RX(t),
        Gate::RY(t),
        Gate::RZ(t),
        Gate::P(t),
        Gate::CP(t),
        Gate::CRX(t),
        Gate::CRY(t),
        Gate::CRZ(t),
        Gate::RZZ(t),
        Gate::RXX(t),
        Gate::U(t, -1.3, 2.1),
    ];
    let h = 1e-6;
    for gate in &gates {
        for k in 0..parameters(gate).len() {
            let d = derivative(gate, k).unwrap();
            let mut values = parameters(gate);
            let matrix_at = |values: &[f64]| -> Matrix {
                use Gate::*;
                match gate {
                    RX(_) => RX(values[0]),
                    RY(_) => RY(values[0]),
                    RZ(_) => RZ(values[0]),
                    P(_) => P(values[0]),
                    CP(_) => CP(values[0]),
                    CRX(_) => CRX(values[0]),
                    CRY(_) => CRY(values[0]),
                    CRZ(_) => CRZ(values[0]),
                    RZZ(_) => RZZ(values[0]),
                    RXX(_) => RXX(values[0]),
                    U(..) => U(values[0], values[1], values[2]),
                    _ => unreachable!(),
                }
                .matrix()
            };
            values[k] += h;
            let plus = matrix_at(&values);
            values[k] -= 2.0 * h;
            let minus = matrix_at(&values);
            for (i, entry) in d.entries().iter().enumerate() {
                let fd = (plus.entries()[i] - minus.entries()[i]) / (2.0 * h);
                assert!(
                    (entry - fd).norm() < 1e-8,
                    "{gate:?} parameter {k} entry {i}: {entry} against {fd}"
                );
            }
        }
        assert!(derivative(gate, parameters(gate).len()).is_none());
    }
    assert!(derivative(&Gate::H, 0).is_none());
}

#[test]
fn random_circuits_match_finite_differences() {
    let mut rng = common::rng(20261206);
    for case in 0..40 {
        let n = rng.random_range(3..8);
        let gates = rng.random_range(1..30);
        let circuit = random_circuit(&mut rng, n, gates);
        let observables: Vec<Observable> = (0..rng.random_range(1..4))
            .map(|_| random_observable(&mut rng, n))
            .collect();
        let requested = all_parameters(&circuit);
        let result = gradient(&circuit, &requested, &observables).unwrap();
        let h = 1e-5;
        for (m, observable) in observables.iter().enumerate() {
            let value = reference_value(&circuit, observable);
            assert!(
                (result.values[m] - value).abs() < 1e-12,
                "case {case}: value {} against {value}",
                result.values[m]
            );
            for (column, &(index, k)) in requested.iter().enumerate() {
                let plus = reference_value(&shifted(&circuit, index, k, h), observable);
                let minus = reference_value(&shifted(&circuit, index, k, -h), observable);
                let fd = (plus - minus) / (2.0 * h);
                let got = result.jacobian[m][column];
                assert!(
                    (got - fd).abs() < 1e-7,
                    "case {case} observable {m} instruction {index} parameter {k}: {got} against {fd}"
                );
            }
        }
    }
}

#[test]
fn larger_circuit_with_threads_matches_finite_differences() {
    // 15 qubits spans many blocks and chunks of the parallel passes.
    let mut rng = common::rng(7);
    let n = 15;
    let circuit = random_circuit(&mut rng, n, 60);
    let observable: Observable = (0..n)
        .map(|q| (0.5 + q as f64 / 10.0, vec![(q, 'Z'), ((q + 1) % n, 'X')]))
        .collect();
    let requested = all_parameters(&circuit);
    assert!(requested.len() > 10);
    let result = gradient(&circuit, &requested, std::slice::from_ref(&observable)).unwrap();
    let h = 1e-5;
    for (column, &(index, k)) in requested.iter().enumerate().step_by(3) {
        let plus = reference_value(&shifted(&circuit, index, k, h), &observable);
        let minus = reference_value(&shifted(&circuit, index, k, -h), &observable);
        let fd = (plus - minus) / (2.0 * h);
        assert!((result.jacobian[0][column] - fd).abs() < 1e-6);
    }
}

#[test]
fn subsets_repeats_and_order_of_parameters() {
    let mut rng = common::rng(11);
    let circuit = random_circuit(&mut rng, 4, 25);
    let observables = vec![
        random_observable(&mut rng, 4),
        random_observable(&mut rng, 4),
    ];
    let all = all_parameters(&circuit);
    let full = gradient(&circuit, &all, &observables).unwrap();
    // Reversed, with the first one twice: each column is its own pair's.
    let mut picked: Vec<usize> = (0..all.len()).rev().collect();
    picked.push(0);
    let pairs: Vec<(usize, usize)> = picked.iter().map(|&i| all[i]).collect();
    let part = gradient(&circuit, &pairs, &observables).unwrap();
    for m in 0..2 {
        assert_eq!(part.values[m], full.values[m]);
        for (column, &i) in picked.iter().enumerate() {
            assert!((part.jacobian[m][column] - full.jacobian[m][i]).abs() < 1e-13);
        }
    }
    // No parameters: values only.
    let none = gradient(&circuit, &[], &observables).unwrap();
    assert_eq!(none.values, full.values);
    assert_eq!(none.jacobian, vec![Vec::<f64>::new(); 2]);
}

#[test]
fn errors() {
    let mut circuit = Circuit::new(2);
    circuit.h(0).rx(0.3, 1);
    let z: Observable = vec![(1.0, vec![(0, 'Z')])];
    assert!(gradient(&circuit, &[(0, 0)], std::slice::from_ref(&z)).is_err());
    assert!(gradient(&circuit, &[(1, 1)], std::slice::from_ref(&z)).is_err());
    assert!(gradient(&circuit, &[(5, 0)], std::slice::from_ref(&z)).is_err());
    let outside: Observable = vec![(1.0, vec![(2, 'Z')])];
    assert!(gradient(&circuit, &[(1, 0)], &[outside]).is_err());
    circuit.measure(0, 0);
    assert!(gradient(&circuit, &[(1, 0)], &[z]).is_err());
}

#[test]
fn one_and_two_qubits() {
    // Fewer amplitudes than one SIMD block of the state.
    let mut one = Circuit::new(1);
    one.rx(0.4, 0)
        .gate(Gate::U(0.9, -0.2, 1.4), &[0])
        .rz(-0.7, 0)
        .p(0.3, 0);
    let mut two = Circuit::new(2);
    two.ry(1.1, 0)
        .h(1)
        .gate(Gate::RZZ(0.6), &[0, 1])
        .gate(Gate::CRX(-0.8), &[1, 0])
        .gate(Gate::RXX(0.25), &[1, 0]);
    let h = 1e-5;
    for circuit in [one, two] {
        let n = circuit.num_qubits;
        let observables: Vec<Observable> = ['X', 'Y', 'Z']
            .iter()
            .map(|&letter| vec![(1.0, vec![(n - 1, letter)]), (-0.5, vec![(0, 'Y')])])
            .collect();
        let requested = all_parameters(&circuit);
        let result = gradient(&circuit, &requested, &observables).unwrap();
        for (m, observable) in observables.iter().enumerate() {
            assert!((result.values[m] - reference_value(&circuit, observable)).abs() < 1e-12);
            for (column, &(index, k)) in requested.iter().enumerate() {
                let plus = reference_value(&shifted(&circuit, index, k, h), observable);
                let minus = reference_value(&shifted(&circuit, index, k, -h), observable);
                assert!((result.jacobian[m][column] - (plus - minus) / (2.0 * h)).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn observable_and_derivative_passes_on_lane_and_block_qubits() {
    // 15 qubits is 8192 blocks of four amplitudes, so the expectation,
    // `O psi` and one-qubit derivative passes each split into several
    // parallel chunks. Qubits 0 and 1 are lane bits, the rest block bits;
    // every qubit carries RX, RY, RZ, P and U parameters, and the
    // observables mix all-Z strings (the diagonal part) with X and Y on
    // lane and block bits, so every `x & 3` group of strings is used.
    let n = 15;
    let mut rng = common::rng(20261208);
    let angle = |rng: &mut dyn rand::Rng| (rng.random::<f64>() * 2.0 - 1.0) * 3.0;
    let mut circuit = Circuit::new(n);
    for q in 0..n {
        circuit.h(q);
    }
    for layer in 0..2 {
        for q in 0..n {
            match (q + layer) % 5 {
                0 => circuit.rx(angle(&mut rng), q),
                1 => circuit.ry(angle(&mut rng), q),
                2 => circuit.rz(angle(&mut rng), q),
                3 => circuit.p(angle(&mut rng), q),
                _ => circuit.gate(
                    Gate::U(angle(&mut rng), angle(&mut rng), angle(&mut rng)),
                    &[q],
                ),
            };
        }
        for q in 0..n - 1 {
            circuit.cx(q, q + 1);
        }
    }
    let mut ising: Observable = (0..n - 1)
        .map(|q| (1.0, vec![(q, 'Z'), (q + 1, 'Z')]))
        .collect();
    ising.extend((0..n).map(|q| (0.7, vec![(q, 'X')])));
    let mixed: Observable = vec![
        (0.7, vec![(0, 'Y'), (1, 'X'), (14, 'Z')]),
        (-1.3, vec![(1, 'Y'), (9, 'Y')]),
        (0.4, vec![(0, 'Z'), (5, 'Z'), (13, 'Z')]),
        (0.9, vec![(2, 'X'), (3, 'Y')]),
        (-0.2, vec![(1, 'Z'), (3, 'X'), (0, 'X')]),
        (0.3, vec![(0, 'Y'), (1, 'Y'), (7, 'Y'), (12, 'X')]),
        (0.5, vec![]),
    ];
    let observables = vec![ising, mixed];
    let requested = all_parameters(&circuit);
    assert_eq!(requested.len(), 2 * n + 2 * 3 * 2);
    let values_only = gradient(&circuit, &[], &observables).unwrap();
    let full = gradient(&circuit, &requested, &observables).unwrap();
    let h = 1e-5;
    for (m, observable) in observables.iter().enumerate() {
        let value = reference_value(&circuit, observable);
        assert!(
            (full.values[m] - value).abs() < 1e-12,
            "observable {m}: {} against {value}",
            full.values[m]
        );
        assert_eq!(values_only.values[m], full.values[m]);
        let mut largest = 0.0f64;
        for (column, &(index, k)) in requested.iter().enumerate() {
            let plus = reference_value(&shifted(&circuit, index, k, h), observable);
            let minus = reference_value(&shifted(&circuit, index, k, -h), observable);
            let fd = (plus - minus) / (2.0 * h);
            let got = full.jacobian[m][column];
            largest = largest.max(fd.abs());
            assert!(
                (got - fd).abs() < 1e-7,
                "observable {m} instruction {index} parameter {k}: {got} against {fd}"
            );
        }
        // The derivatives are not all (near) zero, so the check has teeth.
        assert!(
            largest > 1e-3,
            "observable {m}: largest derivative {largest}"
        );
    }
}
