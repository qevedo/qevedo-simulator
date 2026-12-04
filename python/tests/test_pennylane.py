"""The PennyLane device (qevedo.simulator.pennylane)."""

import numpy as np
import pytest

qml = pytest.importorskip("pennylane")

from qevedo.simulator.pennylane import QevedoDevice  # noqa: E402

# Every gate family the device reads natively, plus gates it reaches through
# PennyLane's decompositions or as matrices.
GATES = [
    (qml.Identity, 1, 0), (qml.PauliX, 1, 0), (qml.PauliY, 1, 0), (qml.PauliZ, 1, 0), (qml.Hadamard, 1, 0),
    (qml.S, 1, 0), (lambda wires: qml.adjoint(qml.S(wires)), 1, 0), (qml.T, 1, 0),
    (lambda wires: qml.adjoint(qml.T(wires)), 1, 0), (qml.SX, 1, 0), (lambda wires: qml.adjoint(qml.SX(wires)), 1, 0),
    (qml.RX, 1, 1), (qml.RY, 1, 1), (qml.RZ, 1, 1), (qml.PhaseShift, 1, 1), (qml.U3, 1, 3), (qml.U2, 1, 2),
    (qml.Rot, 1, 3), (qml.U1, 1, 1),
    (qml.CNOT, 2, 0), (qml.CY, 2, 0), (qml.CZ, 2, 0), (qml.CH, 2, 0), (qml.SWAP, 2, 0), (qml.ISWAP, 2, 0),
    (qml.SISWAP, 2, 0), (qml.ECR, 2, 0), (qml.ControlledPhaseShift, 2, 1), (qml.CRX, 2, 1), (qml.CRY, 2, 1),
    (qml.CRZ, 2, 1), (qml.CRot, 2, 3), (qml.IsingXX, 2, 1), (qml.IsingYY, 2, 1), (qml.IsingZZ, 2, 1),
    (qml.IsingXY, 2, 1), (qml.PSWAP, 2, 1), (qml.SingleExcitation, 2, 1), (qml.MultiRZ, 3, 1),
    (qml.Toffoli, 3, 0), (qml.CSWAP, 3, 0), (qml.CCZ, 3, 0), (qml.DoubleExcitation, 4, 1),
    (lambda wires: qml.MultiControlledX(wires=wires), 4, 0),
    (lambda wires: qml.ctrl(qml.RY(0.3, wires[-1]), wires[:-1]), 3, 0),
    (lambda wires: qml.QubitUnitary(_haar(4, 5), wires), 2, 0),
    (lambda wires: qml.QubitUnitary(_haar(8, 6), wires), 3, 0),
    (lambda wires: qml.GlobalPhase(0.7, wires), 1, 0),
]  # fmt: skip


def _haar(dim, seed):
    rng = np.random.default_rng(seed)
    z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def _apply(gate, arity, nparams, wires, rng):
    params = list(rng.uniform(-np.pi, np.pi, nparams))
    w = wires if arity > 1 else wires[0]
    return gate(*params, wires=w) if nparams else gate(wires=w)


def _generic_input(wires, rng):
    # A product of random one-qubit states, so every gate acts on every
    # amplitude.
    for w in wires:
        qml.Rot(*rng.uniform(-np.pi, np.pi, 3), wires=w)


def _both(qfunc, wires, shots=None, **options):
    ours = qml.QNode(qfunc, QevedoDevice(wires=wires, seed=7, **options))
    ref = qml.QNode(qfunc, qml.device("default.qubit", wires=wires))
    if shots:
        ours = qml.set_shots(ours, shots)
    return ours, ref


@pytest.mark.parametrize("index", range(len(GATES)))
def test_every_gate_matches_default_qubit_with_phase(index):
    gate, arity, nparams = GATES[index]
    wires = ["a", 3, "q", 0]

    def circuit(seed):
        rng = np.random.default_rng(seed)
        _generic_input(wires, rng)
        _apply(gate, arity, nparams, wires[:arity], rng)
        return qml.state()

    ours, ref = _both(circuit, wires)
    for seed in range(3):
        np.testing.assert_allclose(ours(seed), ref(seed), atol=1e-12)


def test_random_circuits_match_default_qubit_with_phase():
    rng = np.random.default_rng(11)
    for trial in range(40):
        n = int(rng.integers(1, 7))
        wires = list(rng.permutation(10))[:n]
        ops = []
        for _ in range(int(rng.integers(1, 30))):
            gate, arity, nparams = GATES[int(rng.integers(len(GATES)))]
            if arity > n:
                continue
            chosen = [wires[i] for i in rng.choice(n, arity, replace=False)]
            ops.append((gate, arity, nparams, chosen, int(rng.integers(2**31))))

        def circuit():
            for gate, arity, nparams, chosen, seed in ops:
                _apply(gate, arity, nparams, chosen, np.random.default_rng(seed))
            return qml.state()

        ours, ref = _both(circuit, wires)
        np.testing.assert_allclose(ours(), ref(), atol=1e-11, err_msg=f"trial {trial}")


def _layered(wires, rng, depth=4, clifford=False):
    """Random layers of one-qubit gates and CNOT/CZ/IsingZZ on random
    pairs; with ``clifford`` all angles are multiples of pi/2."""
    n = len(wires)
    for _ in range(depth):
        for w in wires:
            if clifford:
                qml.RX(np.pi / 2 * rng.integers(4), w)
                qml.RZ(np.pi / 2 * rng.integers(4), w)
            else:
                qml.RY(rng.uniform(-np.pi, np.pi), w)
                qml.RZ(rng.uniform(-np.pi, np.pi), w)
        order = rng.permutation(n)
        for i in range(0, n - 1, 2):
            a, b = wires[order[i]], wires[order[i + 1]]
            choice = rng.integers(3)
            if choice == 0:
                qml.CNOT([a, b])
            elif choice == 1:
                qml.CZ([a, b])
            else:
                qml.IsingZZ(np.pi / 2 * rng.integers(4) if clifford else rng.uniform(-np.pi, np.pi), [a, b])


def test_exact_measurements_match_default_qubit():
    wires = [0, "b", 2, 5]
    H = 0.4 * qml.X(0) @ qml.Y("b") - 1.3 * qml.Z(2) + 0.25 * qml.Z(0) @ qml.Z(5) + 0.1 * qml.Identity(2)
    herm = qml.Hermitian(_haar(4, 9) + _haar(4, 9).conj().T, wires=[2, 5])

    def circuit(seed):
        _layered(wires, np.random.default_rng(seed))
        return (
            qml.expval(H),
            qml.var(qml.X("b") @ qml.Z(5)),
            qml.var(H),
            qml.expval(herm),
            qml.probs(wires=[5, 0]),
            qml.probs(),
            qml.density_matrix(wires=["b", 2]),
            qml.expval(qml.Y(2)),
        )

    ours, ref = _both(circuit, wires)
    for seed in range(5):
        for a, b in zip(ours(seed), ref(seed)):
            np.testing.assert_allclose(a, b, atol=1e-11)


@pytest.mark.parametrize("clifford", [True, False])
def test_pauli_propagation_matches_the_state_vector(clifford):
    # 18 wires: above propagation_above, so Clifford circuits use Pauli
    # propagation; max_statevector_qubits=10 sends the non-Clifford ones
    # there too.
    wires = list(range(18))
    H = 0.7 * qml.Z(0) @ qml.Z(17) + qml.X(3) @ qml.Y(8) @ qml.Z(11) - 0.2 * qml.Y(5) + 0.3 * qml.Identity(0)

    def circuit(seed):
        rng = np.random.default_rng(seed)
        _layered(wires, rng, depth=2, clifford=True)
        if not clifford:
            # A few rotations between Clifford layers: exact propagation
            # doubles the strings at most once per rotation.
            for w in rng.choice(18, 6, replace=False):
                qml.RY(rng.uniform(-np.pi, np.pi), int(w))
                qml.T(int(w))
        _layered(wires, rng, depth=2, clifford=True)
        return qml.expval(H), qml.var(H), qml.var(qml.X(3) @ qml.Y(8)), qml.expval(qml.Z(4))

    options = {} if clifford else {"max_statevector_qubits": 10}
    dev = QevedoDevice(wires=wires, **options)
    ours = qml.QNode(circuit, dev)
    ref = qml.QNode(circuit, qml.device("default.qubit", wires=wires))
    for seed in range(4):
        for a, b in zip(ours(seed), ref(seed)):
            np.testing.assert_allclose(a, b, atol=1e-9)
        assert dev.last_methods == ["pauli_propagation"]


def test_exact_expectation_values_of_a_large_clifford_circuit():
    n = 300
    dev = QevedoDevice(wires=n)

    @qml.qnode(dev)
    def ghz():
        qml.Hadamard(0)
        for i in range(n - 1):
            qml.CNOT([i, i + 1])
        return (
            qml.expval(qml.Z(0) @ qml.Z(n - 1)),
            qml.expval(qml.prod(*[qml.X(i) for i in range(n)])),
            qml.expval(qml.Z(17)),
            qml.var(qml.Z(17)),
            qml.expval(2.0 * qml.Z(5) @ qml.Z(250) - 0.5 * qml.Y(0) @ qml.Y(1)),
        )

    np.testing.assert_allclose(ghz(), [1.0, 1.0, 0.0, 1.0, 2.0], atol=1e-12)
    assert dev.last_methods == ["pauli_propagation"]
    with pytest.raises(ValueError, match="Pauli propagation"):


        @qml.qnode(dev)
        def probs():
            for i in range(n - 1):
                qml.CNOT([i, i + 1])
            return qml.probs(wires=[0])

        probs()


def _check_rates(samples_probs, exact, shots):
    # Each outcome's rate within 5 sigma (plus a little for rare outcomes).
    sigma = np.sqrt(exact * (1 - exact) / shots)
    assert np.all(abs(samples_probs - exact) <= 5 * sigma + 2 / shots), (samples_probs, exact)


@pytest.mark.parametrize("clifford", [True, False])
def test_sampled_measurements_match_exact_values(clifford):
    wires = ["x", 1, 2, 3, 4]
    shots = 20000

    def circuit():
        _layered(wires, np.random.default_rng(3), depth=3, clifford=clifford)
        return qml.probs(wires=wires), qml.expval(qml.X(1) @ qml.Y(2)), qml.var(qml.Z("x"))

    dev = QevedoDevice(wires=wires, seed=5)
    ours = qml.set_shots(qml.QNode(circuit, dev), shots)
    ref = qml.QNode(circuit, qml.device("default.qubit", wires=wires))
    p, e, v = ours()
    p0, e0, v0 = ref()
    _check_rates(p, p0, shots)
    assert abs(e - e0) <= 5 * np.sqrt(max(1 - e0**2, 1e-3) / shots)
    assert abs(v - v0) <= 5 * 2 / np.sqrt(shots) + 1e-12
    # Two groups of commuting observables, two runs; Clifford circuits run on
    # the stabilizer backend.
    expected = "stabilizer" if clifford else "statevector"
    assert dev.last_methods == [expected, expected]


def test_samples_counts_shot_vectors_and_seeds():
    def circuit():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.PauliX(2)
        return qml.sample(), qml.counts(wires=[0, 1]), qml.sample(qml.Z(2))

    a = qml.set_shots(qml.QNode(circuit, QevedoDevice(wires=3, seed=1)), 500)()
    b = qml.set_shots(qml.QNode(circuit, QevedoDevice(wires=3, seed=1)), 500)()
    samples, counts, z2 = a
    assert samples.shape == (500, 3) and samples.dtype.kind == "i"
    assert np.all(samples[:, 0] == samples[:, 1]) and np.all(samples[:, 2] == 1)
    assert set(counts) == {"00", "11"} and sum(counts.values()) == 500
    assert np.all(z2 == -1)
    np.testing.assert_array_equal(samples, b[0])
    assert 150 < samples[:, 0].sum() < 350

    vector = qml.set_shots(qml.QNode(circuit, QevedoDevice(wires=3, seed=2)), (100, (10, 3), 50))()
    assert len(vector) == 5
    assert [r[0].shape[0] for r in vector] == [100, 10, 10, 10, 50]


def test_noise_is_sampled_exactly_against_default_mixed():
    wires = [0, 1, 2]
    shots = 40000

    def circuit():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.BitFlip(0.1, wires=1)
        qml.T(1)
        qml.DepolarizingChannel(0.2, wires=0)
        qml.CNOT([1, 2])
        qml.PhaseFlip(0.3, wires=2)
        qml.PauliError("XY", 0.15, wires=[2, 0])
        qml.Hadamard(2)
        qml.RX(0.4, wires=0)
        return qml.probs(wires=wires)

    dev = QevedoDevice(wires=wires, seed=3)
    ours = qml.set_shots(qml.QNode(circuit, dev), shots)()
    exact = qml.QNode(circuit, qml.device("default.mixed", wires=wires))()
    _check_rates(ours, exact, shots)
    assert dev.last_methods == ["near_clifford"]
    with pytest.raises(ValueError, match="shots"):
        qml.QNode(circuit, QevedoDevice(wires=wires))()

    # PauliError's letters go to its wires in order.
    def letters():
        qml.PauliError("XIZ", 0.3, wires=[1, 0, 2])
        return qml.probs(wires=[0, 1, 2])

    letters = qml.set_shots(qml.QNode(letters, QevedoDevice(wires=3, seed=4)), shots)
    _check_rates(letters(), np.array([0.7, 0, 0.3, 0, 0, 0, 0, 0]), shots)


def test_mid_circuit_measurements_and_conditions():
    # Teleportation: the corrections are Pauli gates under qml.cond, so the
    # deferred circuit is Clifford when the teleported state is.
    def teleport(angle):
        def circuit():
            qml.RY(angle, 0)
            qml.Hadamard(1)
            qml.CNOT([1, 2])
            qml.CNOT([0, 1])
            qml.Hadamard(0)
            m0 = qml.measure(0)
            m1 = qml.measure(1, reset=True)
            qml.cond(m1, qml.PauliX)(2)
            qml.cond(m0, qml.PauliZ)(2)
            return qml.probs(wires=[2]), qml.expval(m0), qml.probs(op=m1)

        return circuit

    for angle in (np.pi / 2, 0.7):
        # No fixed wires: deferring the measurements adds two.
        ours, ref = _both(teleport(angle), None)
        for a, b in zip(ours(), ref()):
            np.testing.assert_allclose(a, b, atol=1e-12)
    dev = QevedoDevice(seed=4)
    probs = qml.set_shots(qml.QNode(teleport(np.pi), dev), 1000)()[0]
    np.testing.assert_array_equal(probs, [0.0, 1.0])
    assert dev.last_methods == ["stabilizer"]


def test_gradients_match_default_qubit():
    wires = [0, 1, 2]

    def circuit(x):
        qml.RX(x[0], 0)
        qml.CRY(x[1], [0, 1])
        qml.IsingZZ(x[2], [1, 2])
        qml.U3(x[0], x[1], x[2], 2)
        return qml.expval(qml.X(0) @ qml.Z(2) + 0.3 * qml.Y(1))

    x = qml.numpy.array([0.3, -1.1, 0.8], requires_grad=True)
    ours = qml.QNode(circuit, QevedoDevice(wires=wires))
    ref = qml.QNode(circuit, qml.device("default.qubit", wires=wires))
    np.testing.assert_allclose(qml.grad(ours)(x), qml.grad(ref)(x), atol=1e-10)
    np.testing.assert_allclose(qml.jacobian(ours)(x), qml.jacobian(ref)(x), atol=1e-10)


def test_broadcasting_and_device_by_name():
    dev = qml.device("qevedo.simulator", wires=2)
    assert isinstance(dev, QevedoDevice)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, 0)
        qml.CNOT([0, 1])
        return qml.expval(qml.Z(1))

    xs = np.array([0.0, 0.5, np.pi])
    np.testing.assert_allclose(circuit(xs), np.cos(xs), atol=1e-12)


def test_state_preparation_and_device_wires():
    dev = QevedoDevice(wires=["a", "b", "c"])
    ref = qml.device("default.qubit", wires=["a", "b", "c"])
    vec = _haar(4, 2)[:, 0]

    def circuit():
        qml.StatePrep(vec, wires=["c", "a"])
        qml.BasisState(np.array([1]), wires=["b"])
        return qml.state()

    np.testing.assert_allclose(qml.QNode(circuit, dev)(), qml.QNode(circuit, ref)(), atol=1e-12)


def test_counts_equal_pennylanes_own_processing():
    from qevedo.simulator.pennylane import _Outcomes, _plain_counts

    rng = np.random.default_rng(8)
    wire_order = qml.wires.Wires(["a", 1, 2, "z"])
    bits = (rng.random((3000, 4)) < [0.5, 0.1, 0.9, 0.3]).astype(int)
    # The simulator's counts: classical bit q (wire_order[q]) is character
    # 3 - q of the key.
    tally = {}
    for row in bits:
        key = "".join(str(b) for b in row[::-1])
        tally[key] = tally.get(key, 0) + 1
    outcomes = _Outcomes(tally, 4, rng)
    samples = outcomes.samples()
    assert samples.shape == (3000, 4) and samples.dtype == np.int64
    np.testing.assert_array_equal(samples.sum(axis=0), bits.sum(axis=0))
    for lower, upper in [(0, 3000), (100, 1100)]:
        for mp in [qml.counts(), qml.counts(wires=[2, "a"]), qml.counts(wires=["z"]), qml.counts(wires=[1, 2, "z", "a"])]:
            assert _plain_counts(mp)
            ours = outcomes.counts(lower, upper, mp, wire_order)
            theirs = mp.process_samples(samples[lower:upper], wire_order)
            assert list(ours) == list(theirs) and ours == theirs
    for mp in [qml.counts(all_outcomes=True), qml.counts(qml.Z(1))]:
        assert not _plain_counts(mp)
