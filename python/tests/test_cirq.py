"""The Cirq sampler and converter (qevedo.simulator.cirq)."""

import math

import numpy as np
import pytest

cirq = pytest.importorskip("cirq")
sympy = pytest.importorskip("sympy")

from qevedo.simulator.cirq import QevedoSampler, final_state_vector, from_cirq  # noqa: E402

ONE_QUBIT = [
    cirq.I, cirq.H, cirq.X, cirq.Y, cirq.Z, cirq.S, cirq.S**-1, cirq.T, cirq.T**-1,
    cirq.X**0.5, cirq.X**-0.5, cirq.Y**0.5, cirq.Y**-0.5, cirq.Z**0.25, cirq.X**0.37,
    cirq.rx(0.3), cirq.ry(1.1), cirq.rz(-0.7), cirq.rx(np.pi / 2), cirq.ry(np.pi), cirq.rz(np.pi / 2),
    cirq.PhasedXPowGate(phase_exponent=0.3, exponent=0.7), cirq.PhasedXPowGate(phase_exponent=0.25, exponent=0.5),
    cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.25),
    cirq.HPowGate(exponent=0.4), cirq.ZPowGate(exponent=0.3, global_shift=0.2),
    cirq.XPowGate(exponent=1, global_shift=-0.5), cirq.MatrixGate(cirq.testing.random_unitary(2, random_state=1)),
]  # fmt: skip
TWO_QUBIT = [
    cirq.CNOT, cirq.CZ, cirq.SWAP, cirq.ISWAP, cirq.ISWAP**-1, cirq.ISWAP**0.5, cirq.SQRT_ISWAP_INV,
    cirq.CZ**0.3, cirq.CZ**0.5, cirq.CNOT**0.6, cirq.CXPowGate(exponent=1, global_shift=0.3),
    cirq.FSimGate(0.4, 0.9), cirq.FSimGate(np.pi / 2, 0), cirq.ZZ**0.3, cirq.XX**0.7, cirq.YY**0.2,
    cirq.ZZ**0.5, cirq.XX, cirq.SWAP**0.5, cirq.SWAP**-1, cirq.ControlledGate(cirq.ry(0.4)),
    cirq.ControlledGate(cirq.Y), cirq.ControlledGate(cirq.H), cirq.PhasedISwapPowGate(phase_exponent=0.2, exponent=0.6),
    cirq.MatrixGate(cirq.testing.random_unitary(4, random_state=3)),
    cirq.MatrixGate(cirq.unitary(cirq.Circuit(cirq.H(cirq.q(0)), cirq.CZ(cirq.q(0), cirq.q(1)), cirq.S(cirq.q(1))))),
]  # fmt: skip
THREE_QUBIT = [
    cirq.CCX, cirq.CCZ, cirq.CSWAP, cirq.CCZ**0.5, cirq.ControlledGate(cirq.ControlledGate(cirq.Y)),
    cirq.MatrixGate(cirq.testing.random_unitary(8, random_state=4)),
]  # fmt: skip
# Non-Clifford two-qubit gates the near-Clifford backend reads (as Pauli
# rotations), so noisy circuits with them run; general two-qubit matrices
# run on the state vector, which takes no noise.
NEAR_CLIFFORD_2Q = [cirq.CZ**0.3, cirq.CNOT**0.6, cirq.ZZ**0.3, cirq.XX**0.7, cirq.ControlledGate(cirq.ry(0.4))]
CLIFFORD_1Q = [g for g in ONE_QUBIT if cirq.has_stabilizer_effect(g)]
CLIFFORD_2Q = [g for g in TWO_QUBIT if cirq.has_stabilizer_effect(g(*cirq.LineQubit.range(2)))]


def random_unitary_circuit(qubits, depth, rng, pools=(ONE_QUBIT, TWO_QUBIT, THREE_QUBIT), weights=(0.5, 0.4, 0.1)):
    ops = []
    for _ in range(depth):
        pool = pools[rng.choice(len(pools), p=weights)]
        gate = pool[int(rng.integers(len(pool)))]
        k = cirq.num_qubits(gate)
        ops.append(gate(*[qubits[i] for i in rng.choice(len(qubits), k, replace=False)]))
    return cirq.Circuit(ops)


def generic_input(qubits, rng):
    """A product of random one-qubit states, so a gate acts on every
    amplitude."""
    return [cirq.MatrixGate(cirq.testing.random_unitary(2, random_state=int(rng.integers(2**31))))(q) for q in qubits]


@pytest.mark.parametrize("gate", ONE_QUBIT + TWO_QUBIT + THREE_QUBIT, ids=str)
def test_every_gate_matches_cirq_with_phase(gate):
    rng = np.random.default_rng(abs(hash(str(gate))) % 2**32)
    k = cirq.num_qubits(gate)
    qubits = cirq.LineQubit.range(k + 1)
    for _ in range(3):
        order = [qubits[i] for i in rng.permutation(k + 1)[:k]]
        circuit = cirq.Circuit(generic_input(qubits, rng), gate(*order))
        expected = cirq.final_state_vector(circuit, qubit_order=qubits, dtype=np.complex128)
        np.testing.assert_allclose(final_state_vector(circuit, qubit_order=qubits), expected, atol=1e-12)


def test_random_circuits_match_cirq_with_phase():
    rng = np.random.default_rng(7)
    qubits = cirq.LineQubit.range(5)
    for _ in range(60):
        circuit = random_unitary_circuit(qubits, 30, rng)
        expected = cirq.final_state_vector(circuit, qubit_order=qubits, dtype=np.complex128)
        np.testing.assert_allclose(final_state_vector(circuit, qubit_order=qubits), expected, atol=1e-10)


def test_qubit_types_order_and_global_phase():
    a, b, c = cirq.GridQubit(1, 0), cirq.GridQubit(0, 3), cirq.NamedQubit("z")
    circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.rx(0.4)(c), cirq.global_phase_operation(1j))
    for order in (cirq.QubitOrder.DEFAULT, [c, a, b], [b, c, a]):
        expected = cirq.final_state_vector(circuit, qubit_order=order, dtype=np.complex128)
        np.testing.assert_allclose(final_state_vector(circuit, qubit_order=order), expected, atol=1e-12)
    # A circuit operation (with repetitions) is unrolled.
    sub = cirq.FrozenCircuit(cirq.T(a), cirq.CZ(a, b) ** 0.3)
    looped = cirq.Circuit(cirq.H(a), cirq.H(b), cirq.CircuitOperation(sub, repetitions=3))
    expected = cirq.final_state_vector(looped, qubit_order=[a, b], dtype=np.complex128)
    np.testing.assert_allclose(final_state_vector(looped, qubit_order=[a, b]), expected, atol=1e-12)


def test_parameters_are_resolved():
    t = sympy.Symbol("t")
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.rx(t)(a), cirq.CZ(a, b) ** (t / 3), cirq.H(b))
    for value in (0.0, 0.7, 2.5):
        resolver = {"t": value}
        expected = cirq.final_state_vector(cirq.resolve_parameters(circuit, resolver), qubit_order=[a, b], dtype=np.complex128)
        np.testing.assert_allclose(final_state_vector(circuit, param_resolver=resolver), expected, atol=1e-12)
    with pytest.raises(ValueError, match="unresolved parameters"):
        final_state_vector(circuit)


@pytest.mark.parametrize("seed", range(4))
def test_clifford_circuits_in_any_spelling_run_on_the_stabilizer_backend(seed):
    rng = np.random.default_rng(seed)
    qubits = cirq.LineQubit.range(200)
    circuit = random_unitary_circuit(qubits, 600, rng, pools=(CLIFFORD_1Q, CLIFFORD_2Q), weights=(0.5, 0.5))
    circuit.append(cirq.measure(*qubits, key="m"))
    sampler = QevedoSampler(seed=1)
    result = sampler.run(circuit, repetitions=100)
    assert sampler.last_methods == ["stabilizer"]
    assert result.measurements["m"].shape == (100, 200)
    # The same small circuits against Cirq's exact state.
    small = cirq.LineQubit.range(5)
    circuit = random_unitary_circuit(small, 60, rng, pools=(CLIFFORD_1Q, CLIFFORD_2Q), weights=(0.5, 0.5))
    exact = np.abs(cirq.final_state_vector(circuit, qubit_order=small, dtype=np.complex128)) ** 2
    circuit.append(cirq.measure(*small, key="m"))
    result = sampler.run(circuit, repetitions=20_000)
    assert sampler.last_methods == ["stabilizer"]
    assert_matches({(int(k),): v for k, v in result.histogram(key="m").items()}, {(i,): p for i, p in enumerate(exact)}, 20_000)


def test_clifford_matrices_are_read_through_their_tableau():
    # Matrices of random Clifford circuits, signs included (X, Y, S† make
    # negative images), on two and three qubits: Cirq's own decompositions of
    # such matrices go through non-Clifford angles.
    rng = np.random.default_rng(5)
    qubits = cirq.LineQubit.range(4)
    for k in (2, 2, 2, 3, 3):
        local = cirq.LineQubit.range(k)
        clifford = random_unitary_circuit(local, 12, rng, pools=(CLIFFORD_1Q, [cirq.CNOT, cirq.CZ]), weights=(0.6, 0.4))
        gate = cirq.MatrixGate(cirq.unitary(clifford))
        on = [qubits[i] for i in rng.permutation(4)[:k]]
        circuit = cirq.Circuit(cirq.H.on_each(*qubits), cirq.S(qubits[1]), gate(*on), cirq.CZ(qubits[0], qubits[3]))
        expected = cirq.final_state_vector(circuit, qubit_order=qubits, dtype=np.complex128)
        np.testing.assert_allclose(final_state_vector(circuit, qubit_order=qubits), expected, atol=1e-10)
        circuit.append(cirq.measure(*qubits, key="m"))
        sampler = QevedoSampler(seed=1)
        sampler.run(circuit, repetitions=10)
        assert sampler.last_methods == ["stabilizer"]


def test_clifford_plus_t_runs_on_the_near_clifford_backend():
    qubits = cirq.LineQubit.range(60)
    ops = [cirq.H(qubits[0])] + [cirq.CNOT(qubits[i], qubits[i + 1]) for i in range(59)]
    ops += [cirq.T(qubits[0]), cirq.H(qubits[0]), cirq.measure(*qubits, key="m")]
    sampler = QevedoSampler(seed=3)
    bits = sampler.run(cirq.Circuit(ops), repetitions=20_000).measurements["m"]
    assert sampler.last_methods == ["near_clifford"]
    # The GHZ qubits stay equal; qubit 0 is then H T on half of a Bell pair:
    # P(1) = 1/2 exactly whatever the T.
    assert (bits[:, 1:] == bits[:, 1:2]).all()
    assert abs(bits[:, 0].mean() - 0.5) < 5 * math.sqrt(0.25 / 20_000)


# An exact reference: branching density matrices -------------------------


def apply_kraus(rho, kraus, axes, n):
    out = 0
    for k in kraus:
        k = np.asarray(k, dtype=complex).reshape([2] * (2 * len(axes)))
        term = cirq.targeted_left_multiply(k, rho, axes)
        out = out + cirq.targeted_left_multiply(k.conj(), term, [n + a for a in axes])
    return out


def exact_distribution(circuit, qubits):
    """``{record bits: probability}`` of a circuit with mid-circuit
    measurements, resets, classical control and noise, by carrying one
    unnormalised density matrix per record so far. Records are flattened in
    the sampler's order: key by key in order of first measurement, then
    instance, then bit."""
    n = len(qubits)
    index = {q: i for i, q in enumerate(qubits)}
    rho = np.zeros([2] * (2 * n), dtype=complex)
    rho[(0,) * (2 * n)] = 1
    branches = {(): rho}  # records as a tuple of (key, bits) pairs
    for op in circuit.all_operations():
        new = {}
        for record, rho in branches.items():
            axes = [index[q] for q in op.qubits]
            gate = op.gate
            if isinstance(gate, cirq.MeasurementGate):
                invert = gate.full_invert_mask()
                for outcome in np.ndindex(*[2] * len(axes)):
                    projectors = [np.diag([1 - b, b]) for b in outcome]
                    p = projectors[0]
                    for q in projectors[1:]:
                        p = np.kron(p, q)
                    branch = apply_kraus(rho, [p], axes, n)
                    weight = np.einsum(branch.reshape(2**n, 2**n), [0, 0]).real if n else 1
                    if weight > 1e-14:
                        bits = tuple(b ^ int(f) for b, f in zip(outcome, invert))
                        key = record + ((str(gate.mkey), bits),)
                        new[key] = new.get(key, 0) + branch
                continue
            if isinstance(op, cirq.ClassicallyControlledOperation):
                condition = list(op.classical_controls)[0]
                values = [bits for key, bits in record if key == str(condition.key)]
                if any(values[condition.index]):
                    rho = apply_kraus(rho, [cirq.unitary(op.without_classical_controls())], axes, n)
            else:
                rho = apply_kraus(rho, cirq.kraus(op), axes, n)
            new[record] = new.get(record, 0) + rho
        branches = new
    out = {}
    for record, rho in branches.items():
        order = []
        for key, _ in record:
            if key not in order:
                order.append(key)
        flat = tuple(b for key in order for k, bits in record if k == key for b in bits)
        p = np.einsum(rho.reshape(2**n, 2**n), [0, 0]).real
        out[flat] = out.get(flat, 0) + p
    return out


def sampled_distribution(result, keys):
    counts = {}
    shots = len(next(iter(result.records.values())))
    for s in range(shots):
        row = tuple(int(b) for key in keys for instance in result.records[key][s] for b in instance)
        counts[row] = counts.get(row, 0) + 1
    return counts


def assert_matches(counts, probabilities, shots):
    """Every outcome's frequency within 5 standard deviations (plus 3
    counts) of its exact probability, and nothing impossible sampled."""
    for outcome in set(counts) | set(probabilities):
        p = probabilities.get(outcome, 0.0)
        f = counts.get(outcome, 0) / shots
        assert abs(f - p) <= 5 * math.sqrt(p * (1 - p) / shots) + 3 / shots, (outcome, f, p)


NOISE = [
    cirq.depolarize(0.1), cirq.bit_flip(0.07), cirq.phase_flip(0.2), cirq.asymmetric_depolarize(0.05, 0.1, 0.15),
    cirq.phase_damp(0.3), cirq.depolarize(0.15, n_qubits=2), cirq.depolarize(0.2, n_qubits=3),
    cirq.asymmetric_depolarize(error_probabilities={"XZ": 0.1, "YY": 0.05, "IZ": 0.1}),
    # Kraus operators only (no mixture): read through the chi matrix.
    cirq.KrausChannel([math.sqrt(0.7) * np.eye(4), math.sqrt(0.2) * np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Z)),
                       math.sqrt(0.1) * np.kron(np.eye(2), cirq.unitary(cirq.Y))]),
]  # fmt: skip


def random_dynamic_circuit(qubits, rng, clifford=True):
    """Gates, noise, mid-circuit measurements (some inverted, some keys
    repeated), resets and Pauli bodies under a condition on a one-qubit key."""
    n = len(qubits)
    one = CLIFFORD_1Q if clifford else ONE_QUBIT
    two = CLIFFORD_2Q if clifford else CLIFFORD_2Q + NEAR_CLIFFORD_2Q
    ops, measured = [], []
    for step in range(int(rng.integers(10, 22))):
        kind = int(rng.integers(0, 12))
        if kind <= 3:
            ops.append(one[int(rng.integers(len(one)))](qubits[int(rng.integers(n))]))
        elif kind <= 5:
            a, b = rng.choice(n, 2, replace=False)
            ops.append(two[int(rng.integers(len(two)))](qubits[a], qubits[b]))
        elif kind == 6:
            channel = NOISE[int(rng.integers(len(NOISE)))]
            k = cirq.num_qubits(channel)
            ops.append(channel(*[qubits[i] for i in rng.choice(n, k, replace=False)]))
        elif kind == 7:
            ops.append(cirq.reset(qubits[int(rng.integers(n))]))
        elif kind <= 9:
            key = f"k{int(rng.integers(3))}"
            q = qubits[int(rng.integers(n))]
            ops.append(cirq.measure(q, key=key, invert_mask=(bool(rng.integers(2)),)))
            measured.append(key)
        elif measured:
            key = measured[int(rng.integers(len(measured)))]
            pauli = [cirq.X, cirq.Y, cirq.Z][int(rng.integers(3))]
            ops.append(pauli(qubits[int(rng.integers(n))]).with_classical_controls(key))
    ops.append(cirq.measure(*qubits[:2], key="final", invert_mask=(False, True)))
    return cirq.Circuit(ops)


@pytest.mark.parametrize("clifford", [True, False], ids=["clifford", "general"])
def test_noisy_dynamic_circuits_match_the_exact_distribution(clifford):
    rng = np.random.default_rng(21 if clifford else 22)
    qubits = cirq.LineQubit.range(3)
    sampler = QevedoSampler(seed=4)
    methods = set()
    for _ in range(12):
        circuit = random_dynamic_circuit(qubits, rng, clifford)
        has_feedback = any(isinstance(op, cirq.ClassicallyControlledOperation) for op in circuit.all_operations())
        if not clifford and has_feedback:
            # Feedback runs on the stabilizer and state-vector backends,
            # noise on the stabilizer and near-Clifford ones.
            circuit = cirq.Circuit(op for op in circuit.all_operations() if not isinstance(op, cirq.ClassicallyControlledOperation))
        shots = 20_000
        result = sampler.run(circuit, repetitions=shots)
        methods.update(sampler.last_methods)
        keys = list(result.records)
        _, converted_keys, _ = from_cirq(circuit, qubit_order=qubits)
        assert keys == list(converted_keys)
        assert_matches(sampled_distribution(result, keys), exact_distribution(circuit, qubits), shots)
    assert methods <= {"stabilizer", "near_clifford", "statevector"}


def test_teleportation_by_classical_control():
    a, b, m = cirq.LineQubit.range(3)
    ops = [cirq.H(m), cirq.CNOT(m, b), cirq.CNOT(a, m), cirq.H(a), cirq.measure(a, key="x"), cirq.measure(m, key="z")]
    ops += [cirq.X(b).with_classical_controls("z"), cirq.Z(b).with_classical_controls("x")]
    for prepare, expected in ((cirq.I(a), 0.0), (cirq.X(a), 1.0), (cirq.ry(0.9)(a), math.sin(0.45) ** 2)):
        circuit = cirq.Circuit(prepare, *ops, cirq.measure(b, key="out"))
        sampler = QevedoSampler(seed=9)
        bits = sampler.run(circuit, repetitions=20_000).measurements["out"]
        assert abs(bits.mean() - expected) <= 5 * math.sqrt(expected * (1 - expected) / 20_000) + 1e-9
    # Clifford teleportation of 100 qubits stays on the stabilizer backend.
    qs = cirq.LineQubit.range(300)
    ops = []
    for i in range(100):
        a, m, b = qs[3 * i : 3 * i + 3]
        ops += [cirq.X(a) if i % 2 else cirq.I(a), cirq.H(m), cirq.CNOT(m, b), cirq.CNOT(a, m), cirq.H(a)]
        ops += [cirq.measure(a, key=f"x{i}"), cirq.measure(m, key=f"z{i}")]
        ops += [cirq.X(b).with_classical_controls(f"z{i}"), cirq.Z(b).with_classical_controls(f"x{i}")]
        ops += [cirq.measure(b, key=f"out{i}")]
    sampler = QevedoSampler(seed=2)
    result = sampler.run(cirq.Circuit(ops), repetitions=1000)
    assert sampler.last_methods == ["stabilizer"]
    for i in range(100):
        assert (result.measurements[f"out{i}"] == i % 2).all()


def test_noise_model_sweeps_seeds_and_sampler_api():
    t = sympy.Symbol("t")
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.rx(t)(a), cirq.CNOT(a, b), cirq.measure(a, b, key="m"))
    p = 0.05
    sampler = QevedoSampler(noise=cirq.depolarize(p), seed=12)
    results = sampler.run_sweep(circuit, cirq.Linspace("t", 0, np.pi, 3), repetitions=20_000)
    assert [r.params["t"] for r in results] == [0, np.pi / 2, np.pi]
    for r in results:
        dm = cirq.DensityMatrixSimulator(noise=cirq.depolarize(p))
        rho = dm.simulate(cirq.resolve_parameters(circuit[:-1], r.params), qubit_order=[a, b]).final_density_matrix
        exact = {(i >> 1, i & 1): float(rho[i, i].real) for i in range(4)}
        counts = {}
        for row in r.measurements["m"]:
            counts[tuple(int(x) for x in row)] = counts.get(tuple(int(x) for x in row), 0) + 1
        assert_matches(counts, exact, 20_000)
    # Same seed, same shots; the rest of cirq.Sampler works.
    first = QevedoSampler(seed=5).run(circuit, {"t": 1.0}, repetitions=50)
    second = QevedoSampler(seed=5).run(circuit, {"t": 1.0}, repetitions=50)
    np.testing.assert_array_equal(first.measurements["m"], second.measurements["m"])
    frame = QevedoSampler(seed=1).sample(circuit, repetitions=10, params={"t": 0.5})
    assert len(frame) == 10 and "m" in frame
    batch = QevedoSampler(seed=1).run_batch([circuit, circuit], [{"t": 0.0}, {"t": np.pi}], repetitions=5)
    assert (batch[0][0].measurements["m"] == 0).all() and (batch[1][0].measurements["m"] == 1).all()
    (value,) = QevedoSampler(seed=1).sample_expectation_values(
        circuit[:-1], [cirq.Z(a) * cirq.Z(b)], num_samples=2000, params={"t": 0.0}
    )
    assert value[0] == pytest.approx(1.0)
    for method in ("statevector", "mps", "stabilizer"):
        s = QevedoSampler(method=method, seed=1)
        s.run(cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.measure(a, b, key="m")), repetitions=10)
        assert s.last_methods == [method]


def test_repeated_keys_become_records():
    a = cirq.LineQubit(0)
    sub = cirq.FrozenCircuit(cirq.X(a), cirq.measure(a, key="r"))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub, repetitions=3, use_repetition_ids=False))
    result = QevedoSampler(seed=1).run(circuit, repetitions=4)
    assert result.records["r"].shape == (4, 3, 1)
    assert (result.records["r"][:, :, 0] == [1, 0, 1]).all()
    # With repetition ids, each repetition is its own key, as in Cirq.
    circuit = cirq.Circuit(cirq.CircuitOperation(sub, repetitions=2, use_repetition_ids=True))
    ours = QevedoSampler(seed=1).run(circuit, repetitions=2).records
    theirs = cirq.Simulator().run(circuit, repetitions=2).records
    assert sorted(ours) == sorted(theirs) == ["0:r", "1:r"]
    assert all(ours[k].shape == theirs[k].shape for k in ours)


def test_rejections_name_the_operation():
    a, b = cirq.LineQubit.range(2)
    sampler = QevedoSampler()
    cases = [
        (cirq.Circuit(cirq.amplitude_damp(0.1)(a), cirq.measure(a)), "not a Pauli channel"),
        (cirq.Circuit(cirq.generalized_amplitude_damp(0.3, 0.1)(a), cirq.measure(a)), "not a Pauli channel"),
        (cirq.Circuit(cirq.MeasurementGate(1, "m", confusion_map={(0,): np.array([[0.9, 0.1], [0.2, 0.8]])})(a)), "confusion"),
        (cirq.Circuit(cirq.measure(a, b, key="m"), cirq.X(a).with_classical_controls("m")), "one measured qubit"),
        (cirq.Circuit(cirq.measure(a, key="m"), cirq.H(b).with_classical_controls("m"), cirq.measure(b)), "must be a Pauli"),
        (cirq.Circuit(cirq.X(a).with_classical_controls("m"), cirq.measure(a, key="m")), "not measured before"),
        (cirq.Circuit(cirq.measure_single_paulistring(cirq.X(a) * cirq.X(b), key="p")), "computational-basis"),
        (cirq.Circuit(cirq.rx(sympy.Symbol("t"))(a), cirq.measure(a)), "unresolved parameters"),
        (cirq.Circuit(cirq.H(a)), "no measurements"),
    ]
    for circuit, message in cases:
        with pytest.raises(ValueError, match=message):
            sampler.run(circuit, repetitions=1)
    with pytest.raises(ValueError, match="unknown method"):
        QevedoSampler(method="tensor")
    with pytest.raises(ValueError, match="without measurements or noise"):
        final_state_vector(cirq.Circuit(cirq.H(a), cirq.measure(a)))


def test_noisy_repetition_code_on_many_qubits():
    d, p, shots = 51, 0.02, 20_000
    data = cirq.LineQubit.range(d)
    ancilla = [cirq.LineQubit(d + i) for i in range(d - 1)]
    ops = [cirq.bit_flip(p).on_each(*data)]
    for i, q in enumerate(ancilla):
        ops += [cirq.CNOT(data[i], q), cirq.CNOT(data[i + 1], q)]
    ops += [cirq.measure(*ancilla, key="syndrome"), cirq.measure(*data, key="data")]
    sampler = QevedoSampler(seed=8)
    result = sampler.run(cirq.Circuit(ops), repetitions=shots)
    assert sampler.last_methods == ["stabilizer"]
    syndrome, bits = result.measurements["syndrome"], result.measurements["data"]
    # Each check fires when exactly one of its two data qubits flipped, and
    # agrees with the data qubits in every shot.
    assert (syndrome == bits[:, :-1] ^ bits[:, 1:]).all()
    rate = syndrome.mean()
    expected = 2 * p * (1 - p)
    assert abs(rate - expected) < 5 * math.sqrt(expected / (shots * (d - 1)))
