"""The Qiskit backend and primitives (qevedo.simulator.qiskit)."""

import itertools
import math

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile  # noqa: E402
from qiskit import qasm3  # noqa: E402
from qiskit.circuit import Clbit, Parameter  # noqa: E402
from qiskit.circuit.classical import expr  # noqa: E402
from qiskit.circuit.library import (  # noqa: E402
    MCXGate,
    PauliEvolutionGate,
    QFTGate,
    UnitaryGate,
    get_standard_gate_name_mapping,
)
from qiskit.primitives import (  # noqa: E402
    BackendEstimatorV2,
    BackendSamplerV2,
    StatevectorEstimator,
)
from qiskit.quantum_info import Kraus, SparsePauliOp, Statevector, random_unitary  # noqa: E402

from qevedo.simulator import expectation, run, statevector  # noqa: E402
from qevedo.simulator.qiskit import QevedoSimulator, QevedoEstimator, QevedoSampler, from_qiskit  # noqa: E402

GATES = {n: g for n, g in get_standard_gate_name_mapping().items() if n not in ("measure", "reset", "delay")}


def random_circuit(num_qubits, depth, rng, names=None):
    names = sorted(names or GATES)
    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        gate = GATES[str(rng.choice(names))]
        if gate.num_qubits > num_qubits:
            continue
        params = list(rng.uniform(-math.pi, math.pi, len(gate.params)))
        op = gate.base_class(*params) if params else gate.base_class()
        qubits = [int(q) for q in rng.choice(num_qubits, gate.num_qubits, replace=False)]
        qc.append(op, qubits)
    return qc


@pytest.mark.parametrize("name", sorted(GATES))
def test_every_standard_gate_matches_qiskit_with_phase(name):
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    gate = GATES[name]
    n = max(gate.num_qubits, 1) + 1
    for _ in range(3):
        qc = QuantumCircuit(n)
        for q in range(n):  # a generic input state
            qc.u(*rng.uniform(-math.pi, math.pi, 3), q)
        params = list(rng.uniform(-math.pi, math.pi, len(gate.params)))
        op = gate.base_class(*params) if params else gate.base_class()
        qubits = [int(q) for q in rng.permutation(n)[: gate.num_qubits]]
        qc.append(op, qubits)
        expected = Statevector(qc).data
        np.testing.assert_allclose(statevector(qc), expected, atol=1e-10)



@pytest.mark.parametrize("name", sorted(GATES))
def test_every_standard_gate_by_pauli_propagation(name):
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    gate = GATES[name]
    n = max(gate.num_qubits, 1) + 1
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.u(*rng.uniform(-math.pi, math.pi, 3), q)
    params = list(rng.uniform(-math.pi, math.pi, len(gate.params)))
    qc.append(gate.base_class(*params) if params else gate.base_class(), list(range(gate.num_qubits)))
    labels = ["".join(rng.choice(list("IXYZ"), n)) for _ in range(6)]
    observable = SparsePauliOp(labels, rng.uniform(-1, 1, 6))
    exact = float(np.real(Statevector(qc).expectation_value(observable)))
    assert expectation(qc, observable, min_abs_coefficient=0).value == pytest.approx(exact, abs=1e-9)

def test_composite_gates_through_definitions():
    rng = np.random.default_rng(7)
    qc = QuantumCircuit(6, global_phase=0.3)
    qc.h(range(6))
    qc.append(QFTGate(5), [5, 0, 2, 1, 3])
    qc.append(MCXGate(5), [0, 1, 2, 3, 4, 5])
    qc.append(UnitaryGate(random_unitary(8, seed=1)), [4, 1, 3])
    qc.append(PauliEvolutionGate(SparsePauliOp(["XXYZI", "ZZIIX"], [0.4, -0.7]), time=0.9), range(5))
    sub = random_circuit(3, 12, rng)
    qc.append(sub.to_gate(label="block"), [2, 5, 0])
    np.testing.assert_allclose(statevector(qc), Statevector(qc).data, atol=1e-9)


def test_random_circuits_match_qiskit():
    rng = np.random.default_rng(11)
    for n in (3, 5, 7):
        qc = random_circuit(n, 60, rng)
        np.testing.assert_allclose(statevector(qc), Statevector(qc).data, atol=1e-9)


def test_rejects_unbound_parameters_and_control_flow():
    qc = QuantumCircuit(1)
    qc.rx(Parameter("theta"), 0)
    with pytest.raises(ValueError, match="unbound parameters"):
        from_qiskit(qc)
    # `if_test` with Pauli bodies is feedback (below); other bodies, other
    # conditions and other control flow are rejected.
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.h(0)
    with pytest.raises(ValueError, match="`h` inside `if_test`"):
        from_qiskit(qc)
    qc = QuantumCircuit(1, 2)
    with qc.if_test((qc.cregs[0], 3)):
        qc.x(0)
    with pytest.raises(ValueError, match="one classical bit"):
        from_qiskit(qc)
    qc = QuantumCircuit(1, 1)
    with qc.for_loop(range(2)):
        qc.x(0)
    with pytest.raises(ValueError, match="control flow"):
        from_qiskit(qc)


def test_box_is_inlined():
    qc = QuantumCircuit(2)
    with qc.box():
        qc.h(0)
        qc.cx(0, 1)
    expected = QuantumCircuit(2)
    expected.h(0)
    expected.cx(0, 1)
    np.testing.assert_allclose(statevector(qc), Statevector(expected).data, atol=1e-12)


def total_variation(counts, probabilities):
    shots = sum(counts.values())
    keys = set(counts) | set(probabilities)
    return 0.5 * sum(abs(counts.get(k, 0) / shots - probabilities.get(k, 0.0)) for k in keys)


def test_backend_counts_follow_the_distribution():
    rng = np.random.default_rng(3)
    qc = random_circuit(5, 40, rng)
    exact = Statevector(qc).probabilities_dict()
    qc.measure_all()
    backend = QevedoSimulator()
    compiled = transpile(qc, backend, optimization_level=0)
    assert compiled.num_qubits == 5
    counts = backend.run(compiled, shots=40_000, seed_simulator=5).result().get_counts()
    assert total_variation(counts, exact) < 0.02


def test_backend_registers_memory_seeds_and_metadata():
    q = QuantumRegister(3)
    a = ClassicalRegister(1, "a")
    c = ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, a, c, name="mid")
    qc.x(0)
    qc.measure(0, a[0])
    qc.reset(0)  # mid-circuit measurement and reset
    qc.h(1)
    qc.measure([0, 1], c)
    backend = QevedoSimulator(seed_simulator=9)
    result = backend.run(qc, shots=500, memory=True).result()
    counts = result.get_counts("mid")
    assert set(counts) <= {"00 1", "10 1"}
    assert sum(counts.values()) == 500
    memory = result.get_memory()
    assert len(memory) == 500
    assert {k: memory.count(k) for k in set(memory)} == counts
    assert result.results[0].metadata["method"] == "stabilizer"
    again = backend.run(qc, shots=500, memory=True).result()
    assert again.get_memory() == memory  # the same seed
    assert backend.run(qc, shots=500, seed_simulator=10).result().get_counts() != counts


def test_backend_several_circuits_methods_and_options():
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    bell.measure_all()
    t = QuantumCircuit(2)
    t.h(0)
    t.t(0)
    t.h(0)
    t.measure_all()
    backend = QevedoSimulator()
    result = backend.run([bell, t], shots=2000, seed_simulator=1, method="matrix_product_state").result()
    assert set(result.get_counts(0)) == {"00", "11"}
    assert abs(result.get_counts(1).get("00", 0) / 2000 - math.cos(math.pi / 8) ** 2) < 0.04
    assert all(r.metadata["method"] == "mps" for r in result.results)
    with pytest.raises(ValueError, match="unknown options"):
        backend.run(bell, shot=10)
    with pytest.raises(ValueError, match="unknown method"):
        backend.run(bell, method="density_matrix")


def test_backend_no_measurements():
    qc = QuantumCircuit(2)
    qc.h(0)
    assert QevedoSimulator().run(qc, shots=10).result().get_counts() == {}  # as BasicSimulator


def test_backend_large_clifford_circuit():
    n = 300
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    qc.measure_all()
    counts = QevedoSimulator().run(qc, shots=200, seed_simulator=2).result().get_counts()
    assert set(counts) <= {"0" * n, "1" * n} and len(counts) == 2


def test_qiskit_backend_primitives_run_on_the_backend():
    backend = QevedoSimulator(seed_simulator=4)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    measured = qc.measure_all(inplace=False)
    bits = BackendSamplerV2(backend=backend).run([measured], shots=1000).result()[0].data.meas
    assert set(bits.get_counts()) == {"00", "11"}
    ev = BackendEstimatorV2(backend=backend).run([(qc, "ZZ")]).result()[0].data.evs
    assert abs(float(ev) - 1.0) < 1e-12


def test_sampler_parameters_registers_and_seed():
    theta = Parameter("theta")
    qc = QuantumCircuit(QuantumRegister(2), ClassicalRegister(1, "x"), ClassicalRegister(1, "y"))
    qc.ry(theta, 0)
    qc.measure(0, 0)
    qc.reset(0)
    qc.x(1)
    qc.measure(1, 1)
    values = np.array([[0.0], [math.pi], [math.pi / 2]])
    sampler = QevedoSampler(seed=1)
    result = sampler.run([(qc, values)], shots=4000).result()[0]
    assert result.data.x.shape == (3,) and result.data.x.num_shots == 4000
    ones = [result.data.x[i].get_counts().get("1", 0) / 4000 for i in range(3)]
    assert ones[0] == 0 and ones[1] == 1 and abs(ones[2] - 0.5) < 0.04
    assert all(result.data.y[i].get_counts() == {"1": 4000} for i in range(3))
    again = QevedoSampler(seed=1).run([(qc, values)], shots=4000).result()[0]
    assert np.array_equal(again.data.x.array, result.data.x.array)


def test_sampler_matches_distribution_and_shuffles_shots():
    rng = np.random.default_rng(8)
    qc = random_circuit(4, 30, rng)
    exact = Statevector(qc).probabilities_dict()
    qc.measure_all()
    bits = QevedoSampler(seed=2).run([qc], shots=20_000).result()[0].data.meas
    assert total_variation(bits.get_counts(), exact) < 0.03
    strings = bits.get_bitstrings()
    assert strings[:50] != sorted(strings[:50])  # not grouped by outcome


def test_estimator_matches_qiskit_reference():
    a, b = Parameter("a"), Parameter("b")
    qc = QuantumCircuit(4)
    qc.h(range(4))
    qc.rzz(a, 0, 1)
    qc.rx(b, 2)
    qc.cx(2, 3)
    qc.ryy(a + b, 1, 3)
    qc.append(QFTGate(3), [0, 2, 3])
    observables = [[SparsePauliOp(["ZZII", "XIXI"], [0.5, -1.5])], [SparsePauliOp("YIZX")]]
    values = np.random.default_rng(1).uniform(-2, 2, (3, 2))
    expected = StatevectorEstimator().run([(qc, observables, values)]).result()[0].data.evs
    for method in ("statevector", "pauli_propagation"):
        estimator = QevedoEstimator(method=method, min_abs_coefficient=0)
        result = estimator.run([(qc, observables, values)]).result()[0]
        assert result.data.evs.shape == (2, 3)
        np.testing.assert_allclose(result.data.evs, expected, atol=1e-9)
        assert result.metadata["method"] == method
        assert not result.data.truncated_one_norm.any()


def test_estimator_large_circuit_uses_pauli_propagation():
    n = 80
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    qc.ry(0.3, n - 1)
    result = QevedoEstimator().run([(qc, ["Z" * n, "X" * n])]).result()[0]
    assert result.metadata["method"] == "pauli_propagation"
    np.testing.assert_allclose(result.data.evs, [math.cos(0.3)] * 2, atol=1e-12)


def test_estimator_precision_and_final_measurements():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.measure_all()
    exact = QevedoEstimator().run([(qc, "X")]).result()[0].data.evs
    assert float(exact) == pytest.approx(1.0)
    noisy = QevedoEstimator(seed=3).run([(qc, ["X"] * 2000)], precision=0.1).result()[0].data.evs
    assert abs(noisy.mean() - 1.0) < 0.01 and abs(noisy.std() - 0.1) < 0.01


def test_core_functions_accept_qiskit_circuits():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    assert expectation(qc, "ZZI").value == pytest.approx(1.0)
    measured = qc.measure_all(inplace=False)
    assert set(run(measured, shots=200, seed=1).counts) == {"000", "111"}


def evaluate_condition(qc, condition, bits):
    """An ``if_test`` condition on the classical bits ``bits`` (a tuple of
    bools, bit 0 first)."""

    def bit_value(target):
        if isinstance(target, Clbit):
            return int(bits[qc.find_bit(target).index])
        return sum(int(bits[qc.find_bit(c).index]) << i for i, c in enumerate(target))

    def ev(e):
        if isinstance(e, expr.Var):
            return bit_value(e.var)
        if isinstance(e, expr.Value):
            return int(e.value)
        if isinstance(e, expr.Cast):
            return ev(e.operand)
        if isinstance(e, expr.Unary):
            return int(not ev(e.operand))
        assert isinstance(e, expr.Binary)
        equal = ev(e.left) == ev(e.right)
        return int(equal if e.op == expr.Binary.Op.EQUAL else not equal)

    if isinstance(condition, tuple):
        return bit_value(condition[0]) == int(condition[1])
    return bool(ev(condition))


def literal_distribution(qc):
    """The exact distribution of a dynamic circuit's classical bits,
    branching on every measurement and evaluating each ``if_test`` as
    written: its condition on the bits so far, then the chosen body."""
    out = {}

    def evaluate(condition, bits):
        return evaluate_condition(qc, condition, bits)

    def walk(data, state, bits, weight):
        for i, instruction in enumerate(data):
            op = instruction.operation
            qargs = [qc.find_bit(q).index for q in instruction.qubits]
            if op.name == "measure":
                c = qc.find_bit(instruction.clbits[0]).index
                for outcome in (0, 1):
                    p = state.probabilities([qargs[0]])[outcome]
                    if p < 1e-12:
                        continue
                    projector = np.diag([1 - outcome, outcome])
                    branch = state.evolve(projector, [qargs[0]]) / math.sqrt(p)
                    walk(data[i + 1 :], branch, bits[:c] + (bool(outcome),) + bits[c + 1 :], weight * p)
                return
            if op.name == "if_else":
                taken = evaluate(op.condition, bits)
                block = op.blocks[0] if taken else (op.blocks[1] if len(op.blocks) > 1 else None)
                if block is not None:
                    state = state.evolve(block, qargs)
            elif op.name != "barrier":
                state = state.evolve(op, qargs)
        key = "".join("1" if b else "0" for b in reversed(bits))
        out[key] = out.get(key, 0.0) + weight

    walk(list(qc.data), Statevector.from_label("0" * qc.num_qubits), (False,) * qc.num_clbits, 1.0)
    return out


def random_dynamic_circuit(n, rng):
    """Clifford gates, mid-circuit measurements and ``if_test``s with Pauli
    bodies (some with ``else``), conditions in every form Qiskit writes."""
    qr = QuantumRegister(n, "q")
    flags = ClassicalRegister(1, "flag")
    c = ClassicalRegister(2, "c")
    qc = QuantumCircuit(qr, c, flags)
    clbits = list(c) + list(flags)
    paulis = ["x", "y", "z", "id"]
    for _ in range(int(rng.integers(8, 18))):
        kind = int(rng.integers(0, 10))
        if kind <= 3:
            getattr(qc, str(rng.choice(["h", "s", "sdg", "sx"])))(int(rng.integers(n)))
        elif kind <= 5 and n > 1:
            a, b = (int(x) for x in rng.choice(n, 2, replace=False))
            getattr(qc, str(rng.choice(["cx", "cz"])))(a, b)
        elif kind <= 7:
            qc.measure(int(rng.integers(n)), clbits[int(rng.integers(3))])
        else:
            bit = clbits[int(rng.integers(3))]
            form = int(rng.integers(0, 6))
            if form == 0:
                condition = (bit, int(rng.integers(2)))
            elif form == 1:
                condition = (flags, int(rng.integers(2)))
            elif form == 2:
                condition = expr.lift(bit)
            elif form == 3:
                condition = expr.logic_not(bit)
            elif form == 4:
                condition = expr.equal(flags, int(rng.integers(2)))
            else:
                condition = expr.not_equal(bit, bool(rng.integers(2)))

            def body():
                for _ in range(int(rng.integers(1, 4))):
                    getattr(qc, str(rng.choice(paulis)))(int(rng.integers(n)))

            if rng.random() < 0.5:
                with qc.if_test(condition) as else_:
                    body()
                with else_:
                    body()
            else:
                with qc.if_test(condition):
                    body()
    for q in range(n):
        qc.measure(q, clbits[q % 3])
    return qc


def test_dynamic_circuits_with_pauli_feedback_match_their_meaning():
    rng = np.random.default_rng(11)
    backend = QevedoSimulator()
    for case in range(30):
        qc = random_dynamic_circuit(1 + case % 4, rng)
        exact = literal_distribution(qc)
        result = backend.run(qc, shots=20_000, seed_simulator=case).result()
        assert result.results[0].metadata["method"] == "stabilizer"
        counts = {k.replace(" ", ""): v for k, v in result.get_counts().items()}
        assert set(counts) <= {k for k, p in exact.items() if p > 1e-12}, case
        assert total_variation(counts, exact) < 0.02, case
        # The same through the state vector, shot by shot.
        counts = backend.run(qc, shots=4000, seed_simulator=case, method="statevector").result().get_counts()
        counts = {k.replace(" ", ""): v for k, v in counts.items()}
        assert total_variation(counts, exact) < 0.05, case


def test_teleportation_and_reset_by_feedback():
    # Teleport |+i>, undo its preparation: the target reads 0 every time.
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.s(0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    with qc.if_test((qc.clbits[1], 1)):
        qc.x(2)
    with qc.if_test((qc.clbits[0], 1)):
        qc.z(2)
    qc.sdg(2)
    qc.h(2)
    qc.measure(2, 2)
    backend = QevedoSimulator()
    counts = backend.run(transpile(qc, backend), shots=2000, seed_simulator=1).result().get_counts()
    assert len(counts) == 4 and all(k[0] == "0" for k in counts)
    # A reset by measurement and feedback, on 200 qubits of a GHZ state.
    n = 200
    qc = QuantumCircuit(n, n + 1)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    for q in range(n):
        qc.measure(q, q)
        with qc.if_test((qc.clbits[q], 1)):
            qc.x(q)
    qc.measure(n - 1, n)
    out = backend.run(qc, shots=1000, seed_simulator=2).result()
    assert out.results[0].metadata["method"] == "stabilizer"
    counts = out.get_counts()
    assert set(counts) == {"0" + "0" * n, "0" + "1" * n}


def test_feedback_through_transpile_sampler_and_openqasm_3():
    rng = np.random.default_rng(5)
    backend = QevedoSimulator()
    for case in range(6):
        qc = random_dynamic_circuit(3, rng)
        exact = literal_distribution(qc)
        compiled = transpile(qc, backend, optimization_level=3, seed_transpiler=case)
        counts = backend.run(compiled, shots=20_000, seed_simulator=case).result().get_counts()
        assert total_variation({k.replace(" ", ""): v for k, v in counts.items()}, exact) < 0.02, case
        # Qiskit's OpenQASM 3 export, read by the simulator's own parser.
        text = qasm3.dumps(qc)
        counts = run(text, 20_000, seed=case).counts
        assert total_variation(counts, exact) < 0.02, (case, text)
        # The sampler, register by register.
        result = QevedoSampler(seed=case).run([qc], shots=20_000).result()[0]
        joined = result.join_data().get_counts()
        assert total_variation(joined, exact) < 0.02, case


# Qiskit Aer noise models (`noise_model=`).


def noisy_literal_distribution(qc, model):
    """The exact distribution of a circuit's classical bits under an Aer
    noise model, written out from Aer's documented behaviour on density
    matrices: each gate's (or reset's) error channel after it, a
    measurement's error before it, a qubit's local error instead of the
    all-qubit one, every measurement outcome and every recorded value (the
    readout matrix's row for the outcome), and ``if_test`` bodies evaluated
    on the recorded bits, without errors.

    The state is a sum over the classical bits so far of unnormalised
    density matrices, ``rho_bits`` with trace the probability of ``bits``:
    branches that record the same bits add, so it holds at most
    ``2^num_clbits`` matrices."""
    from qiskit.quantum_info import DensityMatrix

    def error(name, qargs):
        local = model._local_quantum_errors.get(name, {}).get(tuple(qargs))
        return local if local is not None else model._default_quantum_errors.get(name)

    def noisy(state, name, qargs):
        e = error(name, qargs)
        return state if e is None else state.evolve(e.to_quantumchannel(), qargs)

    def readout(q):
        e = model._local_readout_errors.get((q,), model._default_readout_error)
        return np.eye(2) if e is None else np.asarray(e.probabilities)

    reset = Kraus([np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)])
    ensemble = {(False,) * qc.num_clbits: DensityMatrix.from_label("0" * qc.num_qubits)}
    for instruction in qc.data:
        op = instruction.operation
        qargs = [qc.find_bit(q).index for q in instruction.qubits]
        if op.name == "barrier":
            continue
        after = {}
        for bits, state in ensemble.items():
            if op.name == "measure":
                state = noisy(state, "measure", qargs)
                c = qc.find_bit(instruction.clbits[0]).index
                matrix = readout(qargs[0])
                for outcome in (0, 1):
                    projected = state.evolve(np.diag([1 - outcome, outcome]).astype(complex), qargs)
                    for record in (0, 1):
                        if matrix[outcome][record] > 0:
                            key = bits[:c] + (bool(record),) + bits[c + 1 :]
                            term = projected.data * matrix[outcome][record]
                            after[key] = after[key] + term if key in after else term
                continue
            if op.name == "if_else":
                taken = evaluate_condition(qc, op.condition, bits)
                block = op.blocks[0] if taken else (op.blocks[1] if len(op.blocks) > 1 else None)
                if block is not None:
                    state = state.evolve(block, qargs)
            else:
                state = state.evolve(reset if op.name == "reset" else op, qargs)
                state = noisy(state, op.name, qargs)
            after[bits] = state.data
        ensemble = {bits: DensityMatrix(rho) for bits, rho in after.items()}
    out = {}
    for bits, state in ensemble.items():
        key = "".join("1" if b else "0" for b in reversed(bits))
        out[key] = out.get(key, 0.0) + float(np.real(np.trace(state.data)))
    return out


def random_pauli_error(noise, k, rng, scale):
    """A random Pauli mixture on ``k`` qubits, written as Aer's labels."""
    labels = ["".join(t) for t in itertools.product("IXYZ", repeat=k)][1:]
    chosen = rng.choice(len(labels), int(rng.integers(1, 4)), replace=False)
    weights = rng.uniform(0, scale, len(chosen))
    return noise.pauli_error([(labels[j], float(w)) for j, w in zip(chosen, weights)] + [("I" * k, 1 - weights.sum())])


def random_noise_model(n, rng, gates_1q, gates_2q, symmetric_readout):
    """All-qubit errors on every gate, some local ones overriding them,
    errors on measurements, and readout errors (symmetric or not)."""
    noise = pytest.importorskip("qiskit_aer.noise")
    model = noise.NoiseModel()
    for name in gates_1q:
        kind = int(rng.integers(3))
        if kind == 0:
            error = noise.depolarizing_error(float(rng.uniform(0, 0.15)), 1)
        elif kind == 1:
            error = random_pauli_error(noise, 1, rng, 0.1)
        else:
            error = noise.phase_damping_error(float(rng.uniform(0, 0.4)))
        model.add_all_qubit_quantum_error(error, name)
    for name in gates_2q:
        if rng.random() < 0.5:
            error = noise.depolarizing_error(float(rng.uniform(0, 0.2)), 2)
        else:
            error = random_pauli_error(noise, 2, rng, 0.08)
        model.add_all_qubit_quantum_error(error, name)
    if n > 1 and gates_2q:
        # A local error on one ordered pair, and on one qubit.
        a, b = (int(x) for x in rng.choice(n, 2, replace=False))
        model.add_quantum_error(random_pauli_error(noise, 2, rng, 0.2), gates_2q[0], [a, b])
    model.add_quantum_error(random_pauli_error(noise, 1, rng, 0.2), gates_1q[0], [int(rng.integers(n))])
    model.add_all_qubit_quantum_error(random_pauli_error(noise, 1, rng, 0.1), "measure")
    for q in range(n):
        p0 = float(rng.uniform(0, 0.1))
        p1 = p0 if symmetric_readout else float(rng.uniform(0, 0.1))
        if q == 0 or rng.random() < 0.6:
            model.add_readout_error(noise.ReadoutError([[1 - p0, p0], [p1, 1 - p1]]), [q])
    return model


def test_noise_model_on_dynamic_clifford_circuits_matches_its_meaning():
    rng = np.random.default_rng(23)
    backend = QevedoSimulator()
    for case in range(24):
        n = 1 + case % 4
        qc = random_dynamic_circuit(n, rng)
        model = random_noise_model(n, rng, ["h", "s", "sdg", "sx"], ["cx", "cz"], symmetric_readout=True)
        exact = noisy_literal_distribution(qc, model)
        result = backend.run(qc, shots=20_000, seed_simulator=case, noise_model=model).result()
        assert result.results[0].metadata["method"] == "stabilizer"
        counts = {k.replace(" ", ""): v for k, v in result.get_counts().items()}
        assert set(counts) <= {k for k, p in exact.items() if p > 1e-12}, case
        assert total_variation(counts, exact) < 0.02, case


def test_noise_model_with_asymmetric_readout_and_t_gates():
    rng = np.random.default_rng(29)
    names = ["h", "s", "sx", "t", "tdg", "cx", "cz", "swap"]
    for case in range(16):
        n = 2 + case % 3
        qc = random_circuit(n, 12, rng, names)
        qc.measure_all()
        model = random_noise_model(n, rng, ["h", "t", "sx"], ["cx", "swap"], symmetric_readout=False)
        exact = noisy_literal_distribution(qc, model)
        result = QevedoSimulator(noise_model=model).run(qc, shots=20_000, seed_simulator=case).result()
        assert result.results[0].metadata["method"] in ("near_clifford", "stabilizer")
        counts = {k.replace(" ", ""): v for k, v in result.get_counts().items()}
        assert total_variation(counts, exact) < 0.02, case
        # The sampler and per-shot memory see the same readout errors.
        bits = QevedoSampler(seed=case, options={"noise_model": model}).run([qc], shots=20_000).result()[0]
        assert total_variation(bits.join_data().get_counts(), exact) < 0.02, case
        memory = (
            QevedoSimulator(noise_model=model, memory=True)
            .run(qc, shots=2000, seed_simulator=case)
            .result()
            .get_memory()
        )
        assert len(memory) == 2000


def test_noise_model_against_aer():
    aer = pytest.importorskip("qiskit_aer")
    rng = np.random.default_rng(31)
    for case in range(6):
        n = 3
        qc = random_dynamic_circuit(n, rng)
        model = random_noise_model(n, rng, ["h", "s", "sdg", "sx"], ["cx", "cz"], symmetric_readout=True)
        ours = QevedoSimulator(noise_model=model).run(qc, shots=40_000, seed_simulator=case).result().get_counts()
        theirs = aer.AerSimulator(noise_model=model).run(qc, shots=40_000, seed_simulator=case).result().get_counts()
        total = sum(theirs.values())
        assert total_variation(ours, {k: v / total for k, v in theirs.items()}) < 0.025, case


def test_noisy_expectation_values_against_aer_density_matrix():
    # Pauli propagation with an Aer noise model is exact: the same values
    # as Aer's density matrix with the same model, for non-Clifford
    # circuits, through `expectation` and through the estimator.
    aer = pytest.importorskip("qiskit_aer")
    rng = np.random.default_rng(37)
    names = ["h", "s", "sx", "t", "rx", "ry", "rz", "cx", "cz", "rzz", "swap"]
    for case in range(8):
        n = 2 + case % 3
        qc = random_circuit(n, 14, rng, names)
        model = random_noise_model(n, rng, ["h", "t", "rx", "rz"], ["cx", "rzz"], symmetric_readout=True)
        labels = ["".join(rng.choice(list("IXYZ"), n)) for _ in range(3)]
        observable = SparsePauliOp(labels, rng.uniform(-1, 1, 3))
        saved = qc.copy()
        saved.save_expectation_value(observable, range(n))
        simulator = aer.AerSimulator(method="density_matrix", noise_model=model)
        want = float(np.real(simulator.run(saved).result().data()["expectation_value"]))
        got = expectation(qc, observable, min_abs_coefficient=0, noise_model=model)
        assert got.value == pytest.approx(want, abs=1e-9), case
        assert got.truncated_one_norm == 0
        result = QevedoEstimator(noise_model=model, min_abs_coefficient=0).run([(qc, observable)]).result()[0]
        assert result.metadata["method"] == "pauli_propagation"
        assert float(result.data.evs) == pytest.approx(want, abs=1e-9), case
    with pytest.raises(ValueError):
        QevedoEstimator(noise_model=model, method="statevector")


def test_noisy_expectation_on_a_large_circuit():
    # Depolarizing noise after each CX of an 80-qubit GHZ ladder. Pulled
    # back to the error after CX(q, q+1), Z0 Z79 is Z0 Z_{q+1} ... Z79,
    # which is ZZ (q = 0) or IZ on the pair. Aer's depolarizing_error(p, 2)
    # is each of the 16 two-qubit Paulis with probability p/16, 8 of which
    # anticommute with either, so each of the 79 errors scales the value
    # by 1 - 2 (8/16) p.
    noise = pytest.importorskip("qiskit_aer.noise")
    n, p = 80, 0.01
    model = noise.NoiseModel()
    model.add_all_qubit_quantum_error(noise.depolarizing_error(p, 2), "cx")
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    label = "Z" + "I" * (n - 2) + "Z"
    clean = QevedoEstimator().run([(qc, label)]).result()[0].data.evs
    noisy = QevedoEstimator(noise_model=model).run([(qc, label)]).result()[0].data.evs
    assert float(clean) == pytest.approx(1.0)
    assert float(noisy) == pytest.approx((1 - p) ** (n - 1), abs=1e-12)


def test_noise_model_instructions():
    noise = pytest.importorskip("qiskit_aer.noise")
    model = noise.NoiseModel()
    # Aer's labels put qubit 0 last: "XI" on cx(0, 1) is an X on qubit 1,
    # Stim's IX (the first of pauli_channel_2's 15).
    model.add_all_qubit_quantum_error(noise.pauli_error([("XI", 0.25), ("II", 0.75)]), "cx")
    model.add_all_qubit_quantum_error(noise.pauli_error([("Z", 0.1), ("I", 0.9)]), "measure")
    model.add_quantum_error(noise.pauli_error([("Y", 0.2), ("I", 0.8)]), "measure", [1])
    model.add_all_qubit_quantum_error(noise.pauli_error([("ZIX", 0.05), ("III", 0.95)]), "ccx")
    model.add_all_qubit_quantum_error(noise.amplitude_damping_error(0.1), "rx")  # not reached
    qc = QuantumCircuit(3, 2)
    qc.cx(0, 1)
    qc.ccx(0, 1, 2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    circuit, _ = from_qiskit(qc, model)
    assert circuit.instructions() == [
        ("cx", [0, 1], []),
        ("pauli_channel_2", [0, 1], [0.25] + [0.0] * 14),
        ("ccx", [0, 1, 2], []),
        ("correlated_error", [0, 1, 2], [0.05]),
        ("z_error", [0], [0.1]),
        ("measure", [0], [0.0]),
        ("y_error", [1], [0.2]),
        ("measure", [1], [1.0]),
    ]
    # The same Pauli mixture as Kraus operators, read through its chi
    # matrix: the same channel, letters in the same order.
    from qiskit.quantum_info import Pauli

    kraus = noise.kraus_error([math.sqrt(0.75) * np.eye(4), math.sqrt(0.25) * Pauli("XI").to_matrix()])
    as_kraus = noise.NoiseModel()
    as_kraus.add_all_qubit_quantum_error(kraus, "cx")
    instructions = from_qiskit(qc, as_kraus)[0].instructions()
    assert instructions[1][:2] == ("pauli_channel_2", [0, 1])
    assert instructions[1][2] == pytest.approx([0.25] + [0.0] * 14)
    # "ZIX" is X on qubit 0 and Z on qubit 2: on |000>, only qubit 0 flips.
    qc3 = QuantumCircuit(3)
    qc3.ccx(0, 1, 2)
    qc3.measure_all()
    only = noise.NoiseModel()
    only.add_all_qubit_quantum_error(noise.pauli_error([("ZIX", 0.05), ("III", 0.95)]), "ccx")
    counts = QevedoSimulator(noise_model=only).run(qc3, shots=20_000, seed_simulator=1).result().get_counts()
    assert set(counts) == {"000", "001"} and abs(counts["001"] / 20_000 - 0.05) < 0.008
    # A symmetric readout error: the copy onto a scratch qubit is flipped.
    model.add_readout_error(noise.ReadoutError([[0.9, 0.1], [0.1, 0.9]]), [0])
    circuit, _ = from_qiskit(qc, model)
    assert circuit.num_qubits == 4
    assert circuit.instructions()[4:9] == [
        ("z_error", [0], [0.1]),
        ("cx", [0, 3], []),
        ("x_error", [3], [0.1]),
        ("measure", [3], [0.0]),
        ("reset", [3], []),
    ]
    # Asymmetric ones are applied to the results, which a Circuit cannot hold.
    model.add_readout_error(noise.ReadoutError([[0.9, 0.1], [0.3, 0.7]]), [1])
    with pytest.raises(ValueError, match="asymmetric"):
        from_qiskit(qc, model)
    assert QevedoSimulator(noise_model=model).run(qc, shots=10).result().get_counts()


def test_noise_model_rejections():
    noise = pytest.importorskip("qiskit_aer.noise")
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    qc.measure(1, 1)
    backend = QevedoSimulator()
    for error, name in [
        (noise.amplitude_damping_error(0.1), "h"),
        (noise.thermal_relaxation_error(50, 70, 1), "h"),
        (noise.reset_error(0.1), "h"),
        (noise.coherent_unitary_error(np.diag([1, np.exp(0.1j)])), "h"),
        (noise.pauli_error([("X", 0.1), ("I", 0.9)]), "x"),  # inside the if_test body
    ]:
        model = noise.NoiseModel()
        model.add_all_qubit_quantum_error(error, name)
        with pytest.raises(ValueError, match="Pauli channel|inside `if_test`"):
            backend.run(qc, noise_model=model)
    model = noise.NoiseModel()
    model.add_all_qubit_readout_error(noise.ReadoutError([[0.9, 0.1], [0.2, 0.8]]))
    with pytest.raises(ValueError, match="asymmetric readout error"):
        backend.run(qc, noise_model=model)
    # A noiseless model changes nothing; an error on an unused gate is fine.
    model = noise.NoiseModel()
    model.add_all_qubit_quantum_error(noise.amplitude_damping_error(0.1), "rx")
    assert from_qiskit(qc, model)[0].instructions() == from_qiskit(qc)[0].instructions()


def test_noisy_repetition_code_on_many_qubits():
    noise = pytest.importorskip("qiskit_aer.noise")
    # A distance-30 repetition code, 3 rounds: 59 qubits, on the stabilizer
    # backend. Each data qubit gets an X error with probability p in each
    # round (as an error on `id`), so each syndrome bit of round 1 fires
    # with 2p(1-p) and each final data bit reads 1 with (3p + p^3 - ...)
    # = (1 - (1 - 2p)^3) / 2.
    d, rounds, p = 30, 3, 0.02
    model = noise.NoiseModel()
    model.add_all_qubit_quantum_error(noise.pauli_error([("X", p), ("I", 1 - p)]), "id")
    qc = QuantumCircuit(2 * d - 1, rounds * (d - 1) + d)
    for r in range(rounds):
        for q in range(d):
            qc.id(q)
        for a in range(d - 1):
            qc.cx(a, d + a)
            qc.cx(a + 1, d + a)
            qc.measure(d + a, r * (d - 1) + a)
            qc.reset(d + a)
    qc.measure(range(d), range(rounds * (d - 1), rounds * (d - 1) + d))
    shots = 20_000
    result = QevedoSimulator(noise_model=model).run(qc, shots=shots, seed_simulator=3).result()
    assert result.results[0].metadata["method"] == "stabilizer"
    bits = np.array([[c == "1" for c in reversed(k)] for k, v in result.get_counts().items() for _ in range(v)])
    first = bits[:, : d - 1].mean()
    data = bits[:, rounds * (d - 1) :].mean()
    assert abs(first - 2 * p * (1 - p)) < 5 * math.sqrt(2 * p / (shots * (d - 1)))
    expected = (1 - (1 - 2 * p) ** 3) / 2
    assert abs(data - expected) < 5 * math.sqrt(expected / (shots * d))
