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


# -- adjoint differentiation -------------------------------------------------

PARAMETERIZED = [g for g in GATES if g[2] > 0]


def _adjoint_and_backprop(qfunc, wires, diff_method="adjoint"):
    dev = QevedoDevice(wires=wires)
    ours = qml.QNode(qfunc, dev, diff_method=diff_method)
    ref = qml.QNode(qfunc, qml.device("default.qubit", wires=wires), diff_method="backprop")
    return dev, ours, ref


@pytest.mark.parametrize("index", range(len(PARAMETERIZED)))
def test_adjoint_every_parameterized_gate_matches_backprop(index):
    # Native gates are differentiated in Rust, the rest (Rot, U2, CRot,
    # IsingYY, PSWAP, MultiRZ, excitations, ...) through PennyLane's
    # decompositions; the observable mixes Pauli words with a Hadamard and a
    # Hermitian matrix, which the device decomposes into Pauli strings.
    gate, arity, nparams = PARAMETERIZED[index]
    wires = ["a", 1, "c", 3]
    rng = np.random.default_rng(index)
    herm = _haar(4, index) + _haar(4, index).conj().T
    first = rng.uniform(-np.pi, np.pi, (4, 3))

    def circuit(x):
        for w, angles in zip(wires, first):
            qml.Rot(*angles, wires=w)
        gate(*x, wires=wires[:arity] if arity > 1 else wires[0])
        qml.CNOT([wires[0], wires[2]])
        gate(*(2 * x), wires=wires[-arity:] if arity > 1 else wires[3])
        return (
            qml.expval(0.4 * qml.X("a") @ qml.Y(1) - 1.3 * qml.Z("c") + 0.2),
            qml.expval(qml.Hadamard(3)),
            qml.expval(qml.Hermitian(herm, wires=[1, "c"])),
        )

    x = qml.numpy.array(rng.uniform(-np.pi, np.pi, nparams), requires_grad=True)
    dev, ours, ref = _adjoint_and_backprop(circuit, wires)

    def stacked(f):
        return lambda x: qml.math.stack(f(x))

    expected = qml.jacobian(stacked(ref))(x)
    assert np.abs(expected).max() > 1e-3
    np.testing.assert_allclose(qml.jacobian(stacked(ours))(x), expected, atol=1e-10)
    assert dev.last_methods == ["statevector", "adjoint"]
    np.testing.assert_allclose(qml.math.stack(ours(x)), qml.math.stack(ref(x)), atol=1e-12)
    # Values and derivatives from one adjoint call when the QNode asks.
    dev = QevedoDevice(wires=wires)
    once = qml.QNode(circuit, dev, diff_method="adjoint", grad_on_execution=True)
    np.testing.assert_allclose(qml.jacobian(stacked(once))(x), expected, atol=1e-10)
    assert dev.last_methods == ["adjoint"]
    np.testing.assert_allclose(qml.math.stack(once(x)), qml.math.stack(ref(x)), atol=1e-12)
    assert dev.last_methods == ["adjoint"]


def test_adjoint_random_circuits_and_result_shapes():
    rng = np.random.default_rng(3)
    wires = [5, "x", 0, "q", 2]
    H = qml.Hamiltonian(rng.normal(size=4), [qml.Z(5) @ qml.Z("x"), qml.X(0), qml.Y("q") @ qml.X(2), qml.Z(2)])

    for case in range(12):
        layers = rng.uniform(-np.pi, np.pi, (3, 5, 2))
        pairs = [tuple(rng.choice(len(wires), 2, replace=False)) for _ in range(6)]
        nparams = [1, 1, 4, 4][case % 4]
        nmeas = [1, 3, 1, 3][case % 4]

        def circuit(x):
            for layer in range(3):
                for i, w in enumerate(wires):
                    qml.RY(layers[layer, i, 0] + x[(i + layer) % nparams], w)
                    qml.RZ(layers[layer, i, 1] * x[i % nparams], w)
                for a, b in pairs[2 * layer : 2 * layer + 2]:
                    qml.CRX(x[(a + b) % nparams], [wires[a], wires[b]])
                    qml.CNOT([wires[a], wires[b]])
            if nmeas == 1:
                return qml.expval(H)
            return qml.expval(H), qml.expval(qml.Z("q")), qml.expval(qml.X(5) @ qml.Hadamard(0))

        x = qml.numpy.array(rng.uniform(-1, 1, nparams), requires_grad=True)
        dev, ours, ref = _adjoint_and_backprop(circuit, wires, diff_method="best")
        def flat(f):
            def g(x):
                r = f(x)
                return qml.math.stack(r) if isinstance(r, tuple) else r

            return g

        ours_jac = qml.jacobian(flat(ours))(x)
        ref_jac = qml.jacobian(flat(ref))(x)
        assert np.abs(ref_jac).max() > 0.01
        np.testing.assert_allclose(ours_jac, ref_jac, atol=1e-10)
        assert dev.last_methods[-1] == "adjoint"
        tape = qml.workflow.construct_tape(ours)(x)
        config = dev.setup_execution_config(qml.devices.ExecutionConfig(gradient_method="best"), tape)
        program = dev.preprocess_transforms(config)
        tapes, _ = program([tape])
        tapes = [t.copy() for t in tapes]
        for t in tapes:
            t.trainable_params = list(range(len(t.get_parameters(trainable_only=False, operations_only=True))))
        dq = qml.device("default.qubit")
        mine = dev.compute_derivatives(tapes, config)
        theirs = dq.compute_derivatives(tapes, qml.devices.ExecutionConfig(gradient_method="adjoint"))
        assert type(mine[0]) is type(theirs[0])
        assert np.shape(mine[0]) == np.shape(theirs[0])
        np.testing.assert_allclose(np.array(mine[0], dtype=float), np.array(theirs[0], dtype=float), atol=1e-10)


def test_device_vjp_matches_backprop_and_default_qubit():
    # device_vjp=True: PennyLane asks the device for vector-Jacobian
    # products, which the device computes with one backward state for all
    # observables (sum_m dy_m O_m) instead of one per observable.
    rng = np.random.default_rng(12)
    wires = [3, "b", 0, "d", 7, 1]
    layers = rng.uniform(-np.pi, np.pi, (2, 6, 3))

    def circuit(x):
        for layer in range(2):
            for i, w in enumerate(wires):
                qml.RX(layers[layer, i, 0] + x[i], w)
                qml.RY(layers[layer, i, 1] * x[(i + 1) % 6], w)
                qml.RZ(layers[layer, i, 2], w)
            for a, b in zip(wires, wires[1:]):
                qml.CNOT([a, b])
            qml.CRY(x[layer], [wires[1], wires[4]])
            qml.IsingZZ(x[2 + layer], [wires[0], wires[5]])
        return (
            qml.expval(0.6 * qml.Z(3) @ qml.Z("b") - 1.1 * qml.X(0) + 0.3 * qml.Y("d") @ qml.X(7) + 0.5),
            *[qml.expval(qml.Z(w)) for w in wires],
            qml.expval(qml.Hadamard(1)),
        )

    x = qml.numpy.array(rng.uniform(-1, 1, 6), requires_grad=True)
    dev = QevedoDevice(wires=wires)
    ours = qml.QNode(circuit, dev, diff_method="adjoint", device_vjp=True)
    ref = qml.QNode(circuit, qml.device("default.qubit", wires=wires), diff_method="backprop")
    weights = rng.normal(size=8)

    def cost(f):
        return lambda x: qml.math.sum(qml.math.stack(f(x)) * weights)

    expected = qml.grad(cost(ref))(x)
    assert np.abs(expected).max() > 1e-2
    calls = []
    compute_vjp = dev.compute_vjp
    dev.compute_vjp = lambda *args, **kwargs: calls.append(1) or compute_vjp(*args, **kwargs)
    np.testing.assert_allclose(qml.grad(cost(ours))(x), expected, atol=1e-10)
    assert calls and dev.last_methods == ["statevector", "adjoint"]
    np.testing.assert_allclose(qml.jacobian(lambda x: qml.math.stack(ours(x)))(x),
                               qml.jacobian(lambda x: qml.math.stack(ref(x)))(x), atol=1e-10)

    # The device method itself, against default.qubit's adjoint VJP: plain
    # cotangents, zero ones, one measurement, and batched cotangents.
    tape = qml.workflow.construct_tape(ours)(x)
    config = dev.setup_execution_config(qml.devices.ExecutionConfig(gradient_method="adjoint"), tape)
    assert dev.supports_vjp(config, tape)
    tapes, _ = dev.preprocess_transforms(config)([tape])
    tapes = [t.copy() for t in tapes]
    for t in tapes:
        t.trainable_params = list(range(len(t.get_parameters(trainable_only=False, operations_only=True))))
    single = tapes[0].copy(measurements=tapes[0].measurements[:1])
    # The copy makes the observable's coefficients trainable again, where
    # default.qubit's adjoint misassigns columns: operations only.
    single.trainable_params = list(tapes[0].trainable_params)
    dq = qml.device("default.qubit")
    dq_config = qml.devices.ExecutionConfig(gradient_method="adjoint")
    for batch, dys in [
        ([tapes[0]], [tuple(weights)]),
        ([tapes[0]], [tuple(np.zeros(8))]),
        ([single], [np.float64(-0.8)]),
        ([tapes[0], single], [tuple(rng.normal(size=8)), np.float64(1.7)]),
        ([tapes[0]], [tuple(rng.normal(size=(8, 3)))]),
        ([single], [rng.normal(size=4)]),
    ]:
        dev.last_methods = []
        mine = dev.compute_vjp(batch, dys, config)
        theirs = dq.compute_vjp(batch, dys, dq_config)
        assert len(mine) == len(theirs)
        for a, b in zip(mine, theirs):
            assert np.shape(a) == np.shape(b)
            np.testing.assert_allclose(np.array(a, dtype=float), np.array(b, dtype=float), atol=1e-10)
        assert all(m == "adjoint" for m in dev.last_methods)
    results, vjps = dev.execute_and_compute_vjp([tapes[0]], [tuple(weights)], config)
    np.testing.assert_allclose(np.array(results[0], dtype=float), np.array(dq.execute([tapes[0]])[0], dtype=float), atol=1e-12)
    np.testing.assert_allclose(np.array(vjps[0], dtype=float),
                               np.array(dq.compute_vjp([tapes[0]], [tuple(weights)], dq_config)[0], dtype=float), atol=1e-10)


def test_adjoint_values_equal_the_forward_values():
    wires = 6
    rng = np.random.default_rng(8)

    def circuit(x):
        _layered(range(wires), rng=np.random.default_rng(1))
        for w in range(wires):
            qml.RX(x[w], w)
        return qml.expval(sum(qml.Z(w) @ qml.Z((w + 1) % wires) for w in range(wires)))

    x = rng.uniform(-np.pi, np.pi, wires)
    dev = QevedoDevice(wires=wires)
    tape = qml.workflow.construct_tape(qml.QNode(circuit, dev))(x)
    tape.trainable_params = list(range(wires))
    (value,), (jac,) = dev.execute_and_compute_derivatives([tape])
    assert value == pytest.approx(dev.execute([tape])[0], abs=1e-12)
    assert len(jac) == wires


def test_best_falls_back_to_parameter_shift():
    wires = [0, 1]

    def probs(x):
        qml.RX(x[0], 0)
        qml.CRY(x[1], [0, 1])
        return qml.probs(wires=[0, 1])

    def variance(x):
        qml.RX(x[0], 0)
        qml.CRY(x[1], [0, 1])
        return qml.var(qml.Z(1))

    x = qml.numpy.array([0.4, -0.9], requires_grad=True)
    for qfunc in (probs, variance):
        dev, ours, ref = _adjoint_and_backprop(qfunc, wires, diff_method="best")
        np.testing.assert_allclose(qml.jacobian(ours)(x), qml.jacobian(ref)(x), atol=1e-10)
        assert "adjoint" not in dev.last_methods
        # Explicit adjoint refuses these measurements.
        with pytest.raises((qml.exceptions.QuantumFunctionError, qml.exceptions.DeviceError)):
            qml.jacobian(qml.QNode(qfunc, QevedoDevice(wires=wires), diff_method="adjoint"))(x)

    # Shots: parameter shift on samples.
    dev = QevedoDevice(wires=wires, seed=3)

    def energy(x):
        qml.RX(x[0], 0)
        qml.CRY(x[1], [0, 1])
        return qml.expval(qml.Z(0) @ qml.Z(1))

    sampled = qml.set_shots(qml.QNode(energy, dev, diff_method="best"), 20000)
    exact = qml.QNode(energy, qml.device("default.qubit", wires=wires))
    np.testing.assert_allclose(qml.grad(sampled)(x), qml.grad(exact)(x), atol=0.05)
    assert "adjoint" not in dev.last_methods
    assert not dev.supports_derivatives(
        qml.devices.ExecutionConfig(gradient_method="adjoint"),
        qml.tape.QuantumScript([qml.RX(0.1, 0)], [qml.expval(qml.Z(0))], shots=10),
    )
    # Too many qubits for a state vector.
    small = QevedoDevice(wires=3, max_statevector_qubits=2)
    assert not small.supports_derivatives(qml.devices.ExecutionConfig(gradient_method="adjoint"))


def test_adjoint_trainable_observables_and_global_phase():
    # Observable parameters are not differentiated by PennyLane's adjoint
    # rule: a warning and zero columns, as on Lightning; the circuit's
    # derivative is still exact. GlobalPhase changes no expectation value.
    dev = QevedoDevice(wires=2)

    @qml.qnode(dev, diff_method="adjoint")
    def f(x, c):
        qml.RX(x, 0)
        qml.GlobalPhase(x, wires=0)
        qml.CNOT([0, 1])
        return qml.expval(qml.Hamiltonian(c, [qml.Z(0), qml.X(1)]))

    x = qml.numpy.array(0.4, requires_grad=True)
    c = qml.numpy.array([0.5, 0.2], requires_grad=True)
    with pytest.warns(UserWarning, match="not supported with the adjoint"):
        dx, dc = qml.grad(f)(x, c)
    assert dx == pytest.approx(-0.5 * np.sin(0.4), abs=1e-12)
    np.testing.assert_array_equal(dc, [0.0, 0.0])

    @qml.qnode(dev, diff_method="adjoint")
    def g(x):
        qml.RY(x, 0)
        qml.GlobalPhase(3 * x, wires=0)
        return qml.expval(qml.Identity(0)), qml.expval(qml.Z(0))

    np.testing.assert_allclose(qml.jacobian(lambda x: qml.math.stack(g(x)))(x), [0.0, -np.sin(0.4)], atol=1e-12)


def test_adjoint_large_register_matches_lightning_formula():
    # 16 qubits: many blocks and parallel chunks in the Rust passes; checked
    # against parameter shift on the same device (exact state vector).
    n = 16
    wires = list(range(n))
    H = qml.Hamiltonian([1.0] * (n - 1) + [0.7] * n, [qml.Z(a) @ qml.Z(a + 1) for a in range(n - 1)] + [qml.X(a) for a in range(n)])
    rng = np.random.default_rng(16)

    def circuit(p):
        for w in wires:
            qml.RY(p[w, 0], w)
            qml.RZ(p[w, 1], w)
        for a in range(n - 1):
            qml.CNOT([a, a + 1])
        for w in wires:
            qml.RX(p[w, 0] * 0.5, w)
        return qml.expval(H)

    p = qml.numpy.array(rng.uniform(-np.pi, np.pi, (n, 2)), requires_grad=True)
    adjoint = qml.grad(qml.QNode(circuit, QevedoDevice(wires=n), diff_method="adjoint"))(p)
    shift = qml.grad(qml.QNode(circuit, QevedoDevice(wires=n), diff_method="parameter-shift"))(p)
    np.testing.assert_allclose(adjoint, shift, atol=1e-10)


def test_adjoint_decomposes_trainable_matrices():
    # A trainable QubitUnitary has no generator: it is decomposed into
    # rotations before the adjoint pass, and PennyLane carries the
    # derivative through the decomposition.
    def circuit(x):
        qml.Hadamard(0)
        qml.RY(0.3, 1)
        qml.CNOT([0, 1])
        qml.QubitUnitary(qml.RX.compute_matrix(x[0]) @ qml.RZ.compute_matrix(x[1]), wires=[1])
        return qml.expval(qml.X(0) @ qml.Y(1) + qml.Z(1))

    x = qml.numpy.array([0.7, -0.4], requires_grad=True)
    dev, ours, ref = _adjoint_and_backprop(circuit, [0, 1])
    np.testing.assert_allclose(qml.grad(ours)(x), qml.grad(ref)(x), atol=1e-10)
    assert dev.last_methods[-1] == "adjoint"

    # A trainable two-wire QubitUnitary goes through PennyLane's KAK
    # decomposition, whose derivative is nan at this point on default.qubit's
    # and Lightning's adjoint too; the device must give the same, not refuse.
    def two_wire(x):
        qml.Hadamard(0)
        qml.RY(0.3, 1)
        qml.QubitUnitary(qml.IsingXY.compute_matrix(x[0]), wires=[0, 1])
        qml.RX(x[1], 1)
        return qml.expval(qml.X(0) @ qml.Y(1) + qml.Z(1))

    with np.errstate(all="ignore"):
        ours = qml.grad(qml.QNode(two_wire, QevedoDevice(wires=2), diff_method="adjoint"))(x)
        ref = qml.grad(qml.QNode(two_wire, qml.device("default.qubit", wires=2), diff_method="adjoint"))(x)
    np.testing.assert_allclose(ours, ref, atol=1e-10, equal_nan=True)
