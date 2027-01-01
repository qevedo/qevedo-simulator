//! The sweep sampler (`qvd::sweep`) against the reference state vector:
//! every outcome's probability exactly, sampled distributions, refusals
//! and bands.

mod common;

use std::collections::BTreeMap;

use qvd::sweep::Plan;
use qvd::{Backend, Circuit, Gate, Instruction, Noise, Options, reference};
use rand::{Rng, RngExt};

/// A random circuit of 1-3-qubit gates: dense unitaries, diagonal ones
/// (some at the end, where the plan drops them), controlled gates and
/// fixed gates, on qubits chosen to be near each other more often than
/// not, so the band stays below the width.
fn near(rng: &mut impl Rng, n: usize, k: usize) -> Vec<usize> {
    if rng.random::<f64>() < 0.3 || n < k + 2 {
        return common::random_qubits(rng, n, k);
    }
    let start = rng.random_range(0..=n - k - 1);
    let mut qubits: Vec<usize> = (start..start + k + 1).collect();
    let drop = rng.random_range(0..qubits.len());
    qubits.remove(drop);
    if rng.random::<bool>() {
        qubits.reverse();
    }
    qubits
}

fn random_circuit(rng: &mut impl Rng, n: usize, gates: usize) -> Circuit {
    let mut c = Circuit::new(n);
    for _ in 0..gates {
        let kind = rng.random_range(0..7);
        let k = match kind {
            0 | 1 => 1,
            2..=4 => 2,
            _ => 3.min(n),
        };
        let qubits = near(rng, n, k);
        match kind {
            0 => {
                c.gate(Gate::Unitary(common::random_unitary(rng, 1)), &qubits);
            }
            1 => {
                c.gate(Gate::RZ(rng.random::<f64>() * 3.0), &qubits);
            }
            2 => {
                c.gate(Gate::Unitary(common::random_unitary(rng, 2)), &qubits);
            }
            3 => {
                c.gate(Gate::CX, &qubits);
            }
            4 => {
                c.gate(Gate::Unitary(common::random_diagonal(rng, 2)), &qubits);
            }
            5 => {
                c.gate(Gate::Unitary(common::random_unitary(rng, k)), &qubits);
            }
            _ if k == 3 => {
                c.gate(Gate::CCX, &qubits);
            }
            _ => {
                c.gate(Gate::H, &qubits[..1]);
            }
        }
    }
    // A diagonal layer at the end, which changes no probability.
    for q in 0..n.saturating_sub(1) {
        if rng.random::<bool>() {
            c.gate(Gate::RZZ(rng.random::<f64>()), &[q, q + 1]);
        }
    }
    c
}

/// The probabilities of every basis state, from the reference.
fn exact(circuit: &Circuit) -> Vec<f64> {
    let mut unitary = circuit.clone();
    unitary
        .instructions
        .retain(|i| matches!(i, Instruction::Gate { .. }));
    reference::statevector(&unitary)
        .iter()
        .map(|a| a.norm_sqr())
        .collect()
}

#[test]
fn every_outcome_has_its_exact_probability() {
    let mut rng = common::rng(5);
    let mut checked = 0;
    for seed in 0..60u64 {
        let n = 2 + seed as usize % 9;
        let mut circuit = random_circuit(&mut rng, n, 4 + 3 * (seed as usize % 7));
        // Some qubits no gate touches: they read 0.
        if seed % 5 == 0 {
            circuit.num_qubits += 1;
        }
        let probabilities = exact(&circuit);
        circuit.measure_all();
        for fused in [1, 2, 4] {
            let plan = Plan::for_circuit(&circuit, fused).expect("a plan");
            assert!(plan.band() <= circuit.num_qubits);
            let mut total = 0.0;
            for (x, &p) in probabilities.iter().enumerate() {
                let bits: Vec<bool> = (0..circuit.num_qubits).map(|q| x >> q & 1 == 1).collect();
                let got = plan.probability::<f64>(&bits).expect("runs");
                assert!(
                    (got - p).abs() < 1e-12,
                    "seed {seed}, fusion {fused}, outcome {x:b}: {got} vs {p}"
                );
                total += got;
                checked += 1;
            }
            assert!((total - 1.0).abs() < 1e-10, "seed {seed}: total {total}");
        }
    }
    assert!(checked > 10_000);
}

#[test]
fn single_precision_probabilities_are_close() {
    let mut rng = common::rng(8);
    for seed in 0..10u64 {
        let n = 4 + seed as usize % 5;
        let mut circuit = random_circuit(&mut rng, n, 20);
        let probabilities = exact(&circuit);
        circuit.measure_all();
        let plan = Plan::for_circuit(&circuit, 4).expect("a plan");
        for (x, &p) in probabilities.iter().enumerate() {
            let bits: Vec<bool> = (0..n).map(|q| x >> q & 1 == 1).collect();
            let got = plan.probability::<f32>(&bits).expect("runs");
            assert!((got - p).abs() < 1e-5, "seed {seed} {x:b}: {got} vs {p}");
        }
    }
}

#[test]
fn long_runs_of_outcomes_are_renormalised() {
    // RY on each of 300 qubits, then a CX ladder: qubit k reads the parity
    // of the first k + 1 rotated bits, so an outcome y has probability
    // the product over k of the rotated bit x_k = y_k ^ y_(k-1). At
    // probabilities near 2^-300 the amplitudes of a state never
    // renormalised would underflow in single precision.
    let n = 300;
    let mut rng = common::rng(13);
    let angles: Vec<f64> = (0..n).map(|_| 0.4 + 2.0 * rng.random::<f64>()).collect();
    let mut circuit = Circuit::new(n);
    for (q, &t) in angles.iter().enumerate() {
        circuit.gate(Gate::RY(t), &[q]);
    }
    for q in 0..n - 1 {
        circuit.gate(Gate::CX, &[q, q + 1]);
    }
    circuit.measure_all();
    for fused in [1, 4] {
        let plan = Plan::for_circuit(&circuit, fused).expect("a plan");
        assert!(plan.band() <= 3, "band {}", plan.band());
        for case in 0..20 {
            let bits: Vec<bool> = (0..n).map(|_| rng.random::<bool>()).collect();
            let want: f64 = (0..n)
                .map(|k| {
                    let x = bits[k] ^ (k > 0 && bits[k - 1]);
                    let (c, s) = ((angles[k] / 2.0).cos(), (angles[k] / 2.0).sin());
                    if x { s * s } else { c * c }
                })
                .product();
            assert!(want < 1e-60);
            let got = plan.probability::<f64>(&bits).expect("runs");
            assert!(
                (got / want - 1.0).abs() < 1e-10,
                "fusion {fused} case {case}: {got} vs {want}"
            );
            let got = plan.probability::<f32>(&bits).expect("runs");
            assert!(
                (got / want - 1.0).abs() < 1e-3,
                "f32, fusion {fused} case {case}: {got} vs {want}"
            );
        }
    }
}

/// The exact distribution over classical bitstrings of `circuit` with
/// `measures` at the end.
fn exact_counts(
    probabilities: &[f64],
    clbits: usize,
    measures: &[(usize, usize)],
) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for (x, &p) in probabilities.iter().enumerate() {
        let mut bits = vec![b'0'; clbits];
        for &(q, c) in measures {
            if x >> q & 1 == 1 {
                bits[clbits - 1 - c] = b'1';
            }
        }
        *out.entry(String::from_utf8(bits).unwrap()).or_insert(0.0) += p;
    }
    out.retain(|_, p| *p > 1e-14);
    out
}

#[test]
fn samples_follow_the_exact_distribution() {
    let mut rng = common::rng(13);
    for seed in 0..12u64 {
        let n = 3 + seed as usize % 6;
        let mut circuit = random_circuit(&mut rng, n, 25);
        let probabilities = exact(&circuit);
        // A random subset measured into shuffled classical bits: the other
        // qubits are traced out.
        let measured = common::random_qubits(&mut rng, n, 1 + seed as usize % n);
        circuit.num_clbits = measured.len();
        let measures: Vec<(usize, usize)> = measured
            .iter()
            .copied()
            .zip((0..measured.len()).rev())
            .collect();
        for &(q, c) in &measures {
            circuit.measure(q, c);
        }
        let expected = exact_counts(&probabilities, circuit.num_clbits, &measures);
        for precision_single in [false, true] {
            let options = Options {
                backend: Backend::Sweep,
                seed: Some(seed),
                ..Options::default()
            };
            let shots = 100_000;
            let result = if precision_single {
                qvd::run::<f32>(&circuit, shots, &options)
            } else {
                qvd::run::<f64>(&circuit, shots, &options)
            }
            .expect("runs");
            assert_eq!(result.stats.backend, Some(Backend::Sweep));
            assert_eq!(result.counts.values().sum::<usize>(), shots);
            for outcome in result.counts.keys() {
                assert!(
                    expected.contains_key(outcome),
                    "seed {seed}: impossible {outcome}"
                );
            }
            for (outcome, &p) in &expected {
                let got = *result.counts.get(outcome).unwrap_or(&0) as f64 / shots as f64;
                let sigma = (p * (1.0 - p) / shots as f64).sqrt();
                assert!(
                    (got - p).abs() < 5.0 * sigma + 1e-6,
                    "seed {seed} {outcome}: {got} vs {p}"
                );
            }
        }
    }
}

#[test]
fn counts_do_not_depend_on_the_thread_count() {
    let mut rng = common::rng(17);
    // Bands on both sides of the parallel-shots limit.
    for (n, gates) in [(8, 30), (20, 60)] {
        let mut circuit = Circuit::new(n);
        for q in 0..n {
            circuit.gate(Gate::Unitary(common::random_unitary(&mut rng, 1)), &[q]);
        }
        for _ in 0..gates {
            let q = rng.random_range(0..n - 1);
            circuit.gate(
                Gate::Unitary(common::random_unitary(&mut rng, 2)),
                &[q, q + 1],
            );
        }
        circuit.measure_all();
        let options = Options {
            backend: Backend::Sweep,
            seed: Some(3),
            ..Options::default()
        };
        let counts = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| qvd::run::<f64>(&circuit, 300, &options).unwrap().counts)
        };
        assert_eq!(counts(1), counts(4), "{n} qubits");
    }
}

#[test]
fn wide_shallow_circuits_need_a_narrow_band() {
    // Kicked Ising on a 10 x 10 grid, two steps: 100 qubits, which no
    // state vector holds, and a band of a few rows.
    let (rows, cols) = (10, 10);
    let n = rows * cols;
    let mut circuit = Circuit::new(n);
    for _ in 0..2 {
        for q in 0..n {
            circuit.gate(Gate::RX(0.7), &[q]);
        }
        for r in 0..rows {
            for c in 0..cols {
                let q = r * cols + c;
                if c + 1 < cols {
                    circuit.gate(Gate::RZZ(-std::f64::consts::FRAC_PI_2), &[q, q + 1]);
                }
                if r + 1 < rows {
                    circuit.gate(Gate::RZZ(-std::f64::consts::FRAC_PI_2), &[q, q + cols]);
                }
            }
        }
    }
    circuit.measure_all();
    let plan = Plan::for_circuit(&circuit, 4).expect("a plan");
    // The last layer of RZZs is diagonal and goes.
    assert_eq!(plan.dropped, 2 * rows * (cols - 1));
    assert!(plan.band() <= 2 * cols + 2, "band {}", plan.band());
    let options = Options {
        backend: Backend::Sweep,
        seed: Some(1),
        ..Options::default()
    };
    let result = qvd::run::<f32>(&circuit, 50, &options).expect("runs");
    assert_eq!(result.counts.values().sum::<usize>(), 50);
    assert_eq!(result.stats.peak_active_qubits, Some(plan.band()));
    assert!(result.counts.keys().all(|k| k.len() == n));
}

#[test]
fn circuits_it_cannot_sweep_are_refused() {
    let options = Options {
        backend: Backend::Sweep,
        seed: Some(1),
        ..Options::default()
    };
    let mut mid = Circuit::new(2);
    mid.h(0);
    mid.num_clbits = 2;
    mid.measure(0, 0);
    mid.gate(Gate::CX, &[0, 1]);
    mid.measure(1, 1);
    let mut reset = Circuit::new(2);
    reset.h(0).reset(0).h(1);
    reset.measure_all();
    let mut noisy = Circuit::new(2);
    noisy.h(0);
    noisy.noise(
        Noise::Pauli1 {
            px: 0.1,
            py: 0.0,
            pz: 0.0,
        },
        &[0],
    );
    noisy.measure_all();
    for circuit in [mid, reset, noisy] {
        assert!(Plan::for_circuit(&circuit, 4).is_none());
        assert!(qvd::run::<f64>(&circuit, 10, &options).is_err());
    }
}
