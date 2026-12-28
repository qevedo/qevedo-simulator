//! The number-sector backend against the dense reference simulator.

mod common;

use std::collections::BTreeMap;

use common::max_distance;
use qvd::fusion::Op;
use qvd::lightcone::expectation;
use qvd::pauliprop::{Observable, PropagationOptions};
use qvd::sector::{Plan, dimension};
use qvd::simulator::gate_op;
use qvd::{Backend, C64, Circuit, Gate, Instruction, Matrix, Options, reference};
use rand::{Rng, RngExt};

/// A random `d x d` unitary (Gram-Schmidt on random columns), row-major.
fn random_unitary_of(rng: &mut impl Rng, d: usize) -> Vec<C64> {
    let mut columns: Vec<Vec<C64>> = Vec::new();
    while columns.len() < d {
        let mut v: Vec<C64> = (0..d)
            .map(|_| C64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect();
        for u in &columns {
            let dot: C64 = u.iter().zip(&v).map(|(a, b)| a.conj() * b).sum();
            for (x, y) in v.iter_mut().zip(u) {
                *x -= dot * y;
            }
        }
        let norm = v.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        if norm > 1e-6 {
            columns.push(v.into_iter().map(|x| x / norm).collect());
        }
    }
    (0..d * d).map(|e| columns[e % d][e / d]).collect()
}

/// A random unitary on `qubits` qubits that keeps the number of 1s: a
/// random unitary on each weight's patterns.
fn random_conserving(rng: &mut impl Rng, qubits: usize) -> Matrix {
    let size = 1 << qubits;
    let mut entries = vec![C64::new(0.0, 0.0); size * size];
    for w in 0..=qubits {
        let patterns: Vec<usize> = (0..size)
            .filter(|p: &usize| p.count_ones() as usize == w)
            .collect();
        let d = patterns.len();
        let block = random_unitary_of(rng, d);
        for (i, &r) in patterns.iter().enumerate() {
            for (j, &c) in patterns.iter().enumerate() {
                entries[r * size + c] = block[i * d + j];
            }
        }
    }
    Matrix::new(entries)
}

/// `exp(-i θ/2 Y⊗Y)`.
fn ryy(theta: f64) -> Matrix {
    let (c, s) = ((theta / 2.0).cos(), (theta / 2.0).sin());
    let z = C64::new(0.0, 0.0);
    let (cc, is) = (C64::new(c, 0.0), C64::new(0.0, s));
    Matrix::new(vec![
        cc, z, z, is, z, cc, -is, z, z, -is, cc, z, is, z, z, cc,
    ])
}

/// X on `particles` random qubits (some after other gates, on qubits no
/// gate has touched), then `gates` random number-conserving gates.
fn random_conserving_circuit(
    rng: &mut impl Rng,
    n: usize,
    particles: usize,
    gates: usize,
) -> Circuit {
    let occupied = common::random_qubits(rng, n, particles);
    let mut circuit = Circuit::new(n);
    let (early, late) = occupied.split_at(particles / 2);
    for &q in early {
        circuit.x(q);
    }
    let late_set: Vec<usize> = late.to_vec();
    let mut placed_late = false;
    for g in 0..gates {
        if !placed_late && g == gates / 3 {
            // Late preparations, on qubits nothing has touched (the
            // circuit avoids them until here).
            for &q in &late_set {
                circuit.x(q);
            }
            placed_late = true;
        }
        let free: Vec<usize> = (0..n)
            .filter(|q| placed_late || !late_set.contains(q))
            .collect();
        if free.len() < 2 {
            continue;
        }
        let pick = |rng: &mut _, k: usize| -> Vec<usize> {
            common::random_qubits(rng, free.len(), k)
                .into_iter()
                .map(|i| free[i])
                .collect()
        };
        match rng.random_range(0..9) {
            0 => {
                let q = pick(rng, 2);
                let theta = rng.random::<f64>() * 3.0;
                circuit.gate(Gate::RXX(theta), &q).unitary(ryy(theta), &q);
            }
            1 => {
                let q = pick(rng, 2);
                circuit.gate(Gate::RZZ(rng.random::<f64>() * 3.0), &q);
            }
            2 => {
                let q = pick(rng, 2);
                circuit.unitary(random_conserving(rng, 2), &q);
            }
            3 if free.len() >= 3 => {
                let q = pick(rng, 3);
                circuit.unitary(random_conserving(rng, 3), &q);
            }
            4 => {
                let q = pick(rng, 1);
                circuit.rz(rng.random::<f64>() * 3.0, q[0]).t(q[0]);
            }
            5 => {
                let q = pick(rng, 2);
                circuit.swap(q[0], q[1]).cz(q[1], q[0]);
            }
            6 if free.len() >= 3 => {
                let q = pick(rng, 3);
                circuit.gate(Gate::CSWAP, &q);
            }
            7 => {
                let q = pick(rng, 2);
                circuit.cp(rng.random::<f64>() * 3.0, q[0], q[1]);
            }
            _ => {
                let q = pick(rng, 2);
                circuit.unitary(random_conserving(rng, 2), &q);
            }
        }
    }
    if !placed_late {
        for &q in &late_set {
            circuit.x(q);
        }
    }
    circuit
}

fn ops(circuit: &Circuit) -> Vec<Op> {
    circuit
        .instructions
        .iter()
        .filter_map(|i| match i {
            Instruction::Gate { gate, qubits } => Some(gate_op(gate, qubits)),
            _ => None,
        })
        .collect()
}

#[test]
fn states_match_the_dense_reference_amplitude_by_amplitude() {
    let mut rng = common::rng(5);
    for seed in 0..120usize {
        let n = 2 + seed % 9;
        let particles = rng.random_range(0..=n);
        let circuit = random_conserving_circuit(&mut rng, n, particles, 10 + seed % 30);
        for max_fused in [1, 2, 4, 6] {
            let plan = Plan::new(n, ops(&circuit), max_fused, u64::MAX)
                .unwrap_or_else(|| panic!("seed {seed}: not taken"));
            assert_eq!(plan.ones(), particles, "seed {seed}");
            let state = plan.simulate();
            assert_eq!(state.amplitudes().len() as u64, dimension(n, particles));
            let expected = reference::statevector(&circuit);
            let distance = max_distance(&state.to_dense(), &expected);
            assert!(
                distance < 1e-10,
                "seed {seed} width {max_fused}: {distance}"
            );
        }
    }
}

#[test]
fn circuits_that_change_the_number_are_refused() {
    let mut rng = common::rng(9);
    for seed in 0..40usize {
        let n = 3 + seed % 6;
        let mut circuit = random_conserving_circuit(&mut rng, n, 1 + seed % (n - 1), 20);
        let q = rng.random_range(0..n);
        match seed % 5 {
            0 => circuit.h(q),
            1 => circuit.rx(0.3, q),
            2 => circuit.gate(Gate::RXX(0.4), &[q, (q + 1) % n]),
            // X on a qubit a conserving gate has touched: a basis state
            // only at the start.
            3 => circuit.swap(q, (q + 1) % n).x(q),
            _ => circuit.cx(q, (q + 1) % n),
        };
        assert!(
            Plan::new(n, ops(&circuit), 4, u64::MAX).is_none(),
            "seed {seed} taken"
        );
    }
    // So is a single RXX, and the plan stops before fusing when the
    // sector is too large.
    let mut circuit = Circuit::new(4);
    circuit.x(0).gate(Gate::RXX(0.5), &[0, 1]);
    assert!(Plan::new(4, ops(&circuit), 4, u64::MAX).is_none());
    let mut circuit = Circuit::new(6);
    circuit
        .x(0)
        .x(1)
        .x(2)
        .swap(2, 3)
        .unitary(ryy(0.2), &[0, 4])
        .gate(Gate::RXX(0.2), &[0, 4]);
    assert!(Plan::new(6, ops(&circuit), 4, 20).is_some());
    assert!(Plan::new(6, ops(&circuit), 4, 19).is_none());
}

#[test]
fn classical_preparations_keep_their_phases() {
    // Y, a CX on a known control and S on a 1 prepare |0110> with phase
    // i * i; then exchange on (1, 3).
    let mut circuit = Circuit::new(4);
    circuit.gate(Gate::Y, &[1]).cx(1, 2).s(2).h(3).h(3);
    circuit
        .gate(Gate::RXX(0.7), &[1, 3])
        .unitary(ryy(0.7), &[1, 3]);
    let plan = Plan::new(4, ops(&circuit), 4, u64::MAX).expect("taken");
    assert_eq!(plan.ones(), 2);
    let distance = max_distance(
        &plan.simulate().to_dense(),
        &reference::statevector(&circuit),
    );
    assert!(distance < 1e-12, "{distance}");
}

/// The exact distribution over classical bitstrings of a circuit measured
/// at the end.
fn exact_counts(circuit: &Circuit, measures: &[(usize, usize)]) -> BTreeMap<String, f64> {
    let mut unitary = circuit.clone();
    unitary
        .instructions
        .retain(|i| matches!(i, Instruction::Gate { .. }));
    let state = reference::statevector(&unitary);
    let mut out = BTreeMap::new();
    for (x, a) in state.iter().enumerate() {
        let mut bits = vec![b'0'; circuit.num_clbits];
        for &(q, c) in measures {
            if x >> q & 1 == 1 {
                bits[circuit.num_clbits - 1 - c] = b'1';
            }
        }
        *out.entry(String::from_utf8(bits).unwrap()).or_insert(0.0) += a.norm_sqr();
    }
    out.retain(|_, p| *p > 1e-14);
    out
}

#[test]
fn samples_follow_the_exact_distribution() {
    let mut rng = common::rng(21);
    for seed in 0..12u64 {
        let n = 4 + seed as usize % 5;
        let mut circuit = random_conserving_circuit(&mut rng, n, 1 + seed as usize % (n - 1), 25);
        // Measure a random subset into shuffled classical bits.
        let measured = common::random_qubits(&mut rng, n, 2 + seed as usize % (n - 1));
        circuit.num_clbits = measured.len();
        let measures: Vec<(usize, usize)> = measured
            .iter()
            .copied()
            .zip((0..measured.len()).rev())
            .collect();
        for &(q, c) in &measures {
            circuit.measure(q, c);
        }
        let options = Options {
            backend: Backend::NumberSector,
            seed: Some(seed),
            ..Options::default()
        };
        let shots = 200_000;
        let result = qvd::run::<f64>(&circuit, shots, &options).expect("runs");
        assert_eq!(result.stats.backend, Some(Backend::NumberSector));
        let exact = exact_counts(&circuit, &measures);
        assert!(
            result.counts.keys().all(|k| exact.contains_key(k)),
            "seed {seed}: impossible outcome"
        );
        for (outcome, &p) in &exact {
            let got = *result.counts.get(outcome).unwrap_or(&0) as f64 / shots as f64;
            let sigma = (p * (1.0 - p) / shots as f64).sqrt();
            assert!(
                (got - p).abs() < 5.0 * sigma + 1e-9,
                "seed {seed} {outcome}: {got} vs {p}"
            );
        }
        // The same seed gives the same counts.
        let again = qvd::run::<f64>(&circuit, shots, &options).expect("runs");
        assert_eq!(again.counts, result.counts);
    }
}

/// Hopping on random pairs from `particles` ones: the circuits the
/// backend is for.
fn hopping(n: usize, particles: usize, layers: usize, rng: &mut impl Rng) -> Circuit {
    let mut circuit = Circuit::new(n);
    for q in common::random_qubits(rng, n, particles) {
        circuit.x(q);
    }
    for _ in 0..layers {
        let order = common::random_qubits(rng, n, n);
        for pair in order.chunks_exact(2) {
            let theta = rng.random::<f64>();
            circuit
                .gate(Gate::RXX(theta), pair)
                .unitary(ryy(theta), pair)
                .gate(Gate::RZZ(rng.random::<f64>()), pair);
        }
    }
    circuit
}

#[test]
fn auto_takes_small_sectors_only() {
    let mut rng = common::rng(4);
    let auto = Options::default();
    // 40 qubits with 3 particles: 9,880 amplitudes; no state vector fits.
    let mut circuit = hopping(40, 3, 6, &mut rng);
    circuit.measure_all();
    assert_eq!(
        qvd::choose_backend::<f32>(&circuit, &auto),
        Backend::NumberSector
    );
    let result = qvd::run::<f32>(&circuit, 1000, &auto).expect("runs");
    assert_eq!(result.counts.values().sum::<usize>(), 1000);
    assert!(
        result
            .counts
            .keys()
            .all(|k| k.bytes().filter(|&b| b == b'1').count() == 3)
    );
    // A chain with the same few ones stays on the MPS, which was faster
    // there; the state vector's alternative does not look at geometry.
    let mut chain = Circuit::new(40);
    chain.x(3).x(20);
    for _ in 0..4 {
        for q in 0..39 {
            chain
                .gate(Gate::RXX(0.3), &[q, q + 1])
                .unitary(ryy(0.3), &[q, q + 1]);
        }
    }
    chain.measure_all();
    assert_eq!(qvd::choose_backend::<f32>(&chain, &auto), Backend::Mps);
    let mut chain = Circuit::new(20);
    chain
        .x(3)
        .gate(Gate::RXX(0.3), &[3, 4])
        .unitary(ryy(0.3), &[3, 4])
        .measure_all();
    assert_eq!(
        qvd::choose_backend::<f32>(&chain, &auto),
        Backend::NumberSector
    );
    // Half filling at 16 qubits (12,870 of 65,536 amplitudes, 5.1x fewer)
    // takes the sector since 0.1.32 (threshold 4x); at 8 qubits (70 of 256,
    // 3.7x) it stays on the state vector, as do circuits that change the
    // number.
    let mut circuit = hopping(16, 8, 6, &mut rng);
    circuit.measure_all();
    assert_eq!(
        qvd::choose_backend::<f32>(&circuit, &auto),
        Backend::NumberSector
    );
    let mut circuit = hopping(8, 4, 6, &mut rng);
    circuit.measure_all();
    assert_eq!(
        qvd::choose_backend::<f32>(&circuit, &auto),
        Backend::StateVector
    );
    let mut circuit = hopping(20, 2, 6, &mut rng);
    circuit.h(3).measure_all();
    assert_eq!(
        qvd::choose_backend::<f32>(&circuit, &auto),
        Backend::StateVector
    );
    // A pair's exchange written with one-qubit basis changes keeps the
    // number, but `auto` refuses one-qubit gates that mix 0 and 1, to
    // answer quickly for the circuits that do not; asked for by name, the
    // backend runs it.
    let mut circuit = Circuit::new(40);
    circuit
        .x(0)
        .x(5)
        .h(0)
        .h(1)
        .cx(0, 1)
        .rz(0.3, 1)
        .cx(0, 1)
        .h(0)
        .h(1);
    circuit
        .gate(Gate::RXX(-0.3), &[0, 1])
        .swap(1, 7)
        .measure_all();
    assert_ne!(
        qvd::choose_backend::<f32>(&circuit, &auto),
        Backend::NumberSector
    );
    let forced = Options {
        backend: Backend::NumberSector,
        ..Options::default()
    };
    let result = qvd::run::<f32>(&circuit, 100, &forced).expect("runs");
    assert!(
        result
            .counts
            .keys()
            .all(|k| k.bytes().filter(|&b| b == b'1').count() == 2)
    );
    // Mid-circuit measurements are left to the other backends.
    let mut circuit = hopping(40, 3, 2, &mut rng);
    circuit.measure(0, 0).swap(0, 1).measure_all();
    assert_ne!(
        qvd::choose_backend::<f32>(&circuit, &auto),
        Backend::NumberSector
    );
    let forced = Options {
        backend: Backend::NumberSector,
        ..Options::default()
    };
    assert!(qvd::run::<f32>(&circuit, 10, &forced).is_err());
}

#[test]
fn wide_sectors_match_sums_over_the_same_states() {
    // 48 qubits, 2 particles: no dense reference, so check what is exact
    // without one: the norm, the number on every sample, and agreement
    // between fusion widths.
    let mut rng = common::rng(8);
    let circuit = hopping(48, 2, 8, &mut rng);
    let a = Plan::new(48, ops(&circuit), 4, u64::MAX)
        .unwrap()
        .simulate();
    let b = Plan::new(48, ops(&circuit), 1, u64::MAX)
        .unwrap()
        .simulate();
    assert_eq!(a.amplitudes().len(), 1128);
    let norm: f64 = a.amplitudes().iter().map(|x| x.norm_sqr()).sum();
    assert!((norm - 1.0).abs() < 1e-12);
    assert!(max_distance(a.amplitudes(), b.amplitudes()) < 1e-12);
    for x in a.sample(1000, &mut rng) {
        assert_eq!(x.count_ones(), 2);
        assert!(a.amplitude(x).norm() > 0.0);
    }
}

/// `<ψ|O|ψ>` on a dense state, one Pauli factor at a time.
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
        let overlap: C64 = state.iter().zip(&out).map(|(a, b)| a.conj() * b).sum();
        total += coefficient * overlap.re;
    }
    total
}

/// A random Pauli string of one to four factors on distinct qubits.
fn random_pauli(rng: &mut impl Rng, n: usize) -> Vec<(usize, char)> {
    let k = rng.random_range(1..=4.min(n));
    common::random_qubits(rng, n, k)
        .into_iter()
        .map(|q| (q, ['X', 'Y', 'Z'][rng.random_range(0..3)]))
        .collect()
}

#[test]
fn sector_expectations_match_the_dense_reference() {
    // Random strings (odd numbers of X and Y included, whose value is 0),
    // repeated flip masks with different Z parts (summed in one walk), and
    // a factor on a qubit the circuit does not have.
    let mut rng = common::rng(31);
    for seed in 0..60u64 {
        let n = 3 + seed as usize % 8;
        let circuit = random_conserving_circuit(&mut rng, n, 1 + seed as usize % (n - 1), 30);
        let plan = Plan::new(n, ops(&circuit), 1 + seed as usize % 4, u64::MAX).expect("taken");
        let state = plan.simulate();
        let dense = reference::statevector(&circuit);
        let mut observable: Observable = (0..12)
            .map(|_| (rng.random::<f64>() - 0.5, random_pauli(&mut rng, n)))
            .collect();
        observable.push((0.7, vec![(0, 'X'), (1, 'X')]));
        observable.push((-0.4, vec![(0, 'Y'), (1, 'Y')]));
        observable.push((0.3, vec![(0, 'X'), (1, 'Y'), (2.min(n - 1), 'Z')]));
        let got = state.expectation(&observable);
        let want = dense_expectation(&dense, &observable);
        assert!((got - want).abs() < 1e-11, "seed {seed}: {got} vs {want}");
        // Beyond the circuit's qubits the state is |0>: Z reads 1, X 0.
        let outside = vec![
            (1.0, vec![(n, 'Z'), (0, 'Z')]),
            (1.0, vec![(n + 2, 'X'), (0, 'Z')]),
        ];
        let want = dense_expectation(&dense, &vec![(1.0, vec![(0, 'Z')])]);
        let got = state.expectation(&outside);
        assert!((got - want).abs() < 1e-11, "seed {seed}: {got} vs {want}");
    }
}

#[test]
fn expectation_reads_conserving_circuits_off_the_sector() {
    let mut rng = common::rng(32);
    let exact = PropagationOptions {
        min_abs_coefficient: 0.0,
        max_terms: None,
    };
    // A hopping Hamiltonian's energy and the occupations: every pair's
    // XX + YY and ZZ, and every Z.
    let energy = |n: usize| -> Observable {
        let mut o: Observable = Vec::new();
        for q in 0..n {
            o.push((0.1 * q as f64, vec![(q, 'Z')]));
            for (letter, c) in [('X', 0.5), ('Y', 0.5), ('Z', 0.25)] {
                o.push((c, vec![(q, letter), ((q + 1) % n, letter)]));
            }
        }
        o
    };
    for (n, k, limit, layers) in [
        // The cone (all 16 qubits) is wider than the limit; the sector
        // (560 amplitudes) fits within it.
        (16, 3, 12, 4),
        // The cone fits (14 qubits), and the sector is 4.8x smaller.
        (14, 7, 24, 4),
        (12, 2, 11, 3),
    ] {
        let circuit = hopping(n, k, layers, &mut rng);
        let observable = energy(n);
        let result = expectation(&circuit, &observable, &exact, limit).expect("runs");
        assert_eq!(
            result.sector_states as u64,
            dimension(n, k),
            "{n} q {k} ones"
        );
        assert_eq!(result.truncated_one_norm, 0.0);
        let want = dense_expectation(&reference::statevector(&circuit), &observable);
        assert!(
            (result.value - want).abs() < 1e-10,
            "{n} q {k} ones: {} vs {want}",
            result.value
        );
    }
    // One gate that mixes 0 and 1 on a qubit: not on the sector, the same
    // value.
    let mut mixed = hopping(16, 3, 4, &mut rng);
    mixed.gate(Gate::RX(0.3), &[5]);
    let observable = energy(16);
    let result = expectation(&mixed, &observable, &exact, 16).expect("runs");
    assert_eq!(result.sector_states, 0);
    let want = dense_expectation(&reference::statevector(&mixed), &observable);
    assert!(
        (result.value - want).abs() < 1e-10,
        "{} vs {want}",
        result.value
    );
}

#[test]
fn expectation_falls_back_to_the_whole_circuit_when_the_cone_breaks_the_number() {
    // The last exchange on (0, 1) ends with an RXX, which commutes with
    // X0 X1 and leaves the cone; the RYY and RZZ before it stay, and on
    // their own they change the number. The whole circuit keeps it.
    let mut rng = common::rng(33);
    let mut circuit = hopping(12, 3, 6, &mut rng);
    circuit
        .gate(Gate::RZZ(0.4), &[0, 1])
        .unitary(ryy(0.9), &[0, 1])
        .gate(Gate::RXX(0.9), &[0, 1]);
    let observable: Observable = vec![(1.0, vec![(0, 'X'), (1, 'X')])];
    let cone = qvd::lightcone::cone(&circuit, &observable).expect("cone");
    assert!(
        Plan::for_circuit(&cone.circuit, 4, u64::MAX, false).is_none(),
        "the cone should change the number"
    );
    let exact = PropagationOptions {
        min_abs_coefficient: 0.0,
        max_terms: None,
    };
    // Wider than the cones left to the plain state vector (10 qubits).
    assert!(cone.qubits.len() > 10, "{}", cone.qubits.len());
    let result = expectation(&circuit, &observable, &exact, 11).expect("runs");
    assert_eq!(result.sector_states as u64, dimension(12, 3));
    let want = dense_expectation(&reference::statevector(&circuit), &observable);
    assert!(
        (result.value - want).abs() < 1e-10,
        "{} vs {want}",
        result.value
    );
}
