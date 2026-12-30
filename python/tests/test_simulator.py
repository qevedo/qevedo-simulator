import cmath
import math
import random

import pytest

from qevedo.simulator import (
    Circuit,
    choose_backend,
    expectation,
    from_stim,
    gradient,
    run,
    sample,
    sample_detectors,
    statevector,
)


def probabilities(circuit):
    """Exact outcome probabilities of a circuit measured at the end."""
    unitary = Circuit(circuit.num_qubits)
    measures = []
    for name, qubits, params in circuit.instructions():
        if name == "measure":
            measures.append((qubits[0], int(params[0])))
        elif name not in ("barrier",):
            unitary.gate(name, qubits, params)
    state = statevector(unitary)
    out = {}
    width = circuit.num_clbits
    for index, amplitude in enumerate(state):
        p = abs(amplitude) ** 2
        if p < 1e-15:
            continue
        bits = ["0"] * width
        for qubit, clbit in measures:
            bits[width - 1 - clbit] = str((index >> qubit) & 1)
        key = "".join(bits)
        out[key] = out.get(key, 0.0) + p
    return out


def assert_matches(counts, exact, shots):
    for key in counts:
        assert key in exact, f"impossible outcome {key}"
    for key, p in exact.items():
        observed = counts.get(key, 0) / shots
        sigma = math.sqrt(p * (1 - p) / shots)
        assert abs(observed - p) <= 5 * sigma + 3 / shots, (key, observed, p)


def test_bell_state_on_the_stabilizer_backend():
    bell = Circuit(2).h(0).cx(0, 1).measure_all()
    result = run(bell, shots=4000, seed=1)
    assert set(result.counts) == {"00", "11"}
    assert sum(result.counts.values()) == 4000
    assert result.backend == "stabilizer"
    assert result.gates == 2


def test_qasm_text_runs_directly():
    program = """
        OPENQASM 3.0;
        include "stdgates.inc";
        qubit[3] q;
        bit[3] c;
        h q[0];
        cx q[0], q[1];
        ccx q[0], q[1], q[2];
        c = measure q;
    """
    result = run(program, shots=2000, seed=3)
    assert set(result.counts) == {"000", "111"}
    assert result.backend in ("near_clifford", "statevector")


def test_statevector_matches_known_states():
    ghz = statevector(Circuit(3).h(0).cx(0, 1).cx(1, 2))
    r = 1 / math.sqrt(2)
    assert abs(ghz[0] - r) < 1e-12 and abs(ghz[7] - r) < 1e-12
    assert sum(abs(a) ** 2 for a in ghz) == pytest.approx(1.0)
    phased = statevector(Circuit(1).h(0).t(0))
    assert abs(phased[1] - r * cmath.exp(1j * math.pi / 4)) < 1e-12


@pytest.mark.parametrize("backend", ["statevector", "mps", "near_clifford"])
def test_every_backend_samples_the_exact_distribution(backend):
    rng = random.Random(7)
    circuit = Circuit(5)
    for _ in range(40):
        a, b = rng.sample(range(5), 2)
        choice = rng.randrange(6)
        if choice == 0:
            circuit.h(a)
        elif choice == 1:
            circuit.t(a)
        elif choice == 2:
            circuit.rx(rng.uniform(0, 6.28), a)
        elif choice == 3:
            circuit.cx(a, b)
        elif choice == 4:
            circuit.cp(rng.uniform(0, 6.28), a, b)
        else:
            circuit.ccx(a, b, rng.choice([q for q in range(5) if q not in (a, b)]))
    circuit.measure_all()
    shots = 20000
    result = run(circuit, shots=shots, backend=backend, seed=5, max_bond_dimension=64)
    assert result.backend == backend
    assert_matches(result.counts, probabilities(circuit), shots)
    if backend == "mps":
        assert result.fidelity == pytest.approx(1.0)
    if backend == "near_clifford":
        assert result.peak_active_qubits is not None


def hopping(n, particles, layers, rng):
    """X on `particles` random qubits, then layers of exchange (rxx, ryy)
    and interaction (rzz) on random disjoint pairs: the number of 1s never
    changes."""
    circuit = Circuit(n)
    for q in rng.sample(range(n), particles):
        circuit.x(q)
    for _ in range(layers):
        order = rng.sample(range(n), n)
        for a, b in zip(order[0::2], order[1::2]):
            theta = rng.uniform(0.2, 1.4)
            c, i_s = math.cos(theta / 2), 1j * math.sin(theta / 2)
            ryy = [[c, 0, 0, i_s], [0, c, -i_s, 0], [0, -i_s, c, 0], [i_s, 0, 0, c]]
            circuit.gate("rxx", [a, b], [theta]).unitary(ryy, [a, b])
            circuit.gate("rzz", [a, b], [rng.uniform(-1, 1)])
    return circuit


def test_number_sector_samples_the_exact_distribution():
    circuit = hopping(9, 3, 5, random.Random(3))
    state = statevector(hopping(9, 3, 5, random.Random(3)))
    exact = {f"{i:09b}": abs(a) ** 2 for i, a in enumerate(state) if abs(a) ** 2 > 1e-15}
    circuit.measure_all()
    shots = 20000
    result = run(circuit, shots=shots, backend="number_sector", seed=2)
    assert result.backend == "number_sector"
    assert all(key.count("1") == 3 for key in result.counts)
    assert_matches(result.counts, exact, shots)
    assert run(circuit, shots=shots, backend="number_sector", seed=2).counts == result.counts


def test_number_sector_is_chosen_where_it_is_small():
    rng = random.Random(4)
    wide = hopping(36, 3, 6, rng)  # 7,140 amplitudes instead of 2^36
    wide.measure_all()
    assert choose_backend(wide) == "number_sector"
    result = run(wide, shots=500, seed=1)
    assert result.backend == "number_sector"
    assert sum(result.counts.values()) == 500
    assert all(key.count("1") == 3 for key in result.counts)
    half = hopping(12, 6, 4, rng)  # 924 of 4,096 (4.4x): the sector since 0.1.32
    half.measure_all()
    assert choose_backend(half) == "number_sector"
    small = hopping(8, 4, 4, rng)  # 70 of 256 (3.7x): below the 4x threshold
    small.measure_all()
    assert choose_backend(small) == "statevector"
    broken = hopping(36, 3, 2, rng).h(0)
    broken.measure_all()
    assert choose_backend(broken) == "mps"
    with pytest.raises(RuntimeError, match="number_sector"):
        run(broken, shots=10, backend="number_sector")


def test_sweep_samples_the_exact_distribution():
    # A brick of random two-qubit rotations on a line of 9 qubits: the
    # sweep holds a few qubits at a time.
    rng = random.Random(5)
    circuit = Circuit(9)
    for layer in range(4):
        for q in range(layer % 2, 8, 2):
            circuit.ry(rng.uniform(0, 3), q).rx(rng.uniform(0, 3), q + 1)
            circuit.cx(q, q + 1).rz(rng.uniform(0, 3), q + 1)
    state = statevector(circuit)
    exact = {f"{i:09b}": abs(a) ** 2 for i, a in enumerate(state) if abs(a) ** 2 > 1e-15}
    circuit.measure_all()
    shots = 20000
    result = run(circuit, shots=shots, backend="sweep", seed=2)
    assert result.backend == "sweep"
    assert result.peak_active_qubits < 9
    assert_matches(result.counts, exact, shots)
    assert run(circuit, shots=shots, backend="sweep", seed=2).counts == result.counts
    assert choose_backend(circuit) != "sweep"
    with pytest.raises(RuntimeError, match="sweep"):
        run(Circuit(2, 1).h(0).measure(0, 0).cx(0, 1), shots=10, backend="sweep")


def test_stabilizer_backend_rejects_non_clifford_gates():
    with pytest.raises(RuntimeError, match="not a Clifford"):
        run(Circuit(1).t(0).measure_all(), shots=10, backend="stabilizer")


def test_automatic_choice():
    big_clifford = Circuit(500).h(0)
    for q in range(1, 500):
        big_clifford.cx(q - 1, q)
    assert choose_backend(big_clifford) == "stabilizer"
    assert choose_backend(Circuit(4).h(0).t(0).cx(0, 1)) in ("statevector", "near_clifford")
    many_t = Circuit(60)
    for q in range(60):
        many_t.h(q).t(q).h(q)
    assert choose_backend(many_t) == "mps"


def test_qasm_round_trip_and_instructions():
    circuit = Circuit(3, 3)
    circuit.h(0).cx(0, 1).rz(0.25, 2).gate("cu3", [2, 0], [0.1, 0.2, 0.3]).measure(1, 2)
    with pytest.raises(ValueError, match="unitaries"):
        circuit.to_qasm()  # cu3 is not native, so it is stored as a unitary
    plain = Circuit(3, 3).h(0).cx(0, 1).rz(0.25, 2).measure(1, 2)
    again = Circuit.from_qasm(plain.to_qasm())
    assert again.instructions() == plain.instructions()
    assert plain.instructions()[2] == ("rz", [2], [0.25])
    assert plain.instructions()[3] == ("measure", [1], [2.0])


def test_unitary_from_nested_lists():
    sx = [[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]]
    a = statevector(Circuit(1).unitary(sx, [0]))
    b = statevector(Circuit(1).sx(0))
    assert all(abs(x - y) < 1e-12 for x, y in zip(a, b))
    with pytest.raises(ValueError, match="not unitary"):
        Circuit(1).unitary([[1, 1], [0, 1]], [0])


def test_errors():
    with pytest.raises(ValueError, match="out of range"):
        Circuit(2).h(2)
    with pytest.raises(ValueError, match="same qubit"):
        Circuit(2).cx(1, 1)
    with pytest.raises(ValueError, match="line 3"):
        Circuit.from_qasm('OPENQASM 2.0;\nqreg q[1];\nfoo q[0];')
    with pytest.raises(ValueError, match="unknown backend"):
        run(Circuit(1).measure_all(), backend="quantum")
    with pytest.raises(ValueError, match="unknown gate"):
        Circuit(1).gate("nope", [0])


def test_threads_and_reproducibility():
    circuit = Circuit(6)
    for q in range(6):
        circuit.h(q).t(q)
    for q in range(5):
        circuit.cx(q, q + 1)
    circuit.measure_all()
    a = run(circuit, shots=3000, seed=9, backend="statevector", threads=1)
    b = run(circuit, shots=3000, seed=9, backend="statevector", threads=4)
    assert a.counts == b.counts


def test_against_qiskit():
    qiskit = pytest.importorskip("qiskit")
    from qiskit import qasm2, qasm3
    from qiskit.circuit.random import random_circuit
    from qiskit.quantum_info import Statevector

    for seed in range(40):
        qc = random_circuit(5, 6, max_operands=3, seed=seed)
        expected = Statevector(qc).data
        for text in (qasm2.dumps(qc), qasm3.dumps(qc)):
            got = statevector(text)
            # Qiskit's exported definitions of some gates (ecr, for one) drop
            # their global phase, so compare up to a global phase.
            overlap = abs(sum(x.conjugate() * y for x, y in zip(got, expected)))
            assert overlap == pytest.approx(1.0, abs=1e-9), (seed, text[:200])


def dense_expectation(state, label):
    """<ψ|P|ψ> for a dense label (qubit 0 on the right) by direct sums."""
    n = len(label)
    total = 0.0
    for index, amplitude in enumerate(state):
        flipped, phase = index, 1.0 + 0j
        for q, p in enumerate(reversed(label)):
            bit = (index >> q) & 1
            if p in "XY":
                flipped ^= 1 << q
            if p == "Z" and bit:
                phase = -phase
            if p == "Y":
                phase *= 1j if bit == 0 else -1j
        # P|index> = phase |flipped>, so <ψ|P|ψ> sums conj(ψ[flipped]) phase ψ[index].
        total += (state[flipped].conjugate() * phase * amplitude).real
    return total


def test_expectation_matches_the_state_vector():
    rng = random.Random(7)
    gates = [("h", 1, 0), ("s", 1, 0), ("t", 1, 0), ("rx", 1, 1), ("ry", 1, 1), ("rz", 1, 1),
             ("cx", 2, 0), ("cz", 2, 0), ("cp", 2, 1), ("rzz", 2, 1), ("ccx", 3, 0)]
    for _ in range(10):
        n = rng.randint(3, 6)
        circuit = Circuit(n)
        for _ in range(25):
            name, arity, params = rng.choice(gates)
            circuit.gate(name, rng.sample(range(n), arity), [rng.uniform(-3, 3) for _ in range(params)])
        state = statevector(circuit)
        labels = ["".join(rng.choice("IXYZ") for _ in range(n)) for _ in range(3)]
        observable = {label: rng.uniform(-1, 1) for label in labels}
        result = expectation(circuit, observable, min_abs_coefficient=0)
        want = sum(c * dense_expectation(state, label) for label, c in observable.items())
        assert result.value == pytest.approx(want, abs=1e-9)
        assert result.truncated_one_norm == 0


def test_gradient_matches_finite_differences():
    # Values equal the state vector's; every derivative equals a central
    # finite difference of the state vector's expectation values.
    rng = random.Random(11)
    gates = [("h", 1, 0), ("t", 1, 0), ("rx", 1, 1), ("ry", 1, 1), ("rz", 1, 1), ("p", 1, 1), ("u", 1, 3),
             ("cx", 2, 0), ("cp", 2, 1), ("crx", 2, 1), ("cry", 2, 1), ("crz", 2, 1), ("rzz", 2, 1),
             ("rxx", 2, 1), ("ccx", 3, 0)]  # fmt: skip
    for case in range(8):
        n = rng.randint(3, 6)
        spec = []
        for _ in range(20):
            name, arity, params = rng.choice(gates)
            spec.append((name, rng.sample(range(n), arity), [rng.uniform(-3, 3) for _ in range(params)]))

        def build(spec):
            circuit = Circuit(n)
            for name, qubits, params in spec:
                circuit.gate(name, qubits, params)
            return circuit

        labels = ["".join(rng.choice("IXYZ") for _ in range(n)) for _ in range(3)]
        observables = [{label: rng.uniform(-1, 1)} for label in labels]
        observables.append([(labels[0], 0.5), ("Z0", -1.0)])
        values, jacobian = gradient(build(spec), observables)
        pairs = [(i, k) for i, (_, _, params) in enumerate(spec) for k in range(len(params))]
        assert jacobian.shape == (len(observables), len(pairs))

        def value(spec, observable):
            items = observable.items() if isinstance(observable, dict) else observable
            state = statevector(build(spec))
            total = 0.0
            for label, c in items:
                if label == "Z0":
                    label = "I" * (n - 1) + "Z"
                total += c * dense_expectation(state, label)
            return total

        h = 1e-5
        for m, observable in enumerate(observables):
            assert values[m] == pytest.approx(value(spec, observable), abs=1e-12), (case, m, observable)
            for column, (i, k) in enumerate(pairs):
                plus = [(name, qubits, list(params)) for name, qubits, params in spec]
                minus = [(name, qubits, list(params)) for name, qubits, params in spec]
                plus[i][2][k] += h
                minus[i][2][k] -= h
                fd = (value(plus, observable) - value(minus, observable)) / (2 * h)
                assert jacobian[m, column] == pytest.approx(fd, abs=1e-7), (case, m, i, k)
    # One observable, chosen parameters, and errors.
    circuit = Circuit(2).ry(0.3, 0).cx(0, 1).rz(0.5, 1)
    values, jacobian = gradient(circuit, "Z1", [(0, 0), (2, 0), (0, 0)])
    assert values == pytest.approx([math.cos(0.3)])
    assert jacobian.tolist()[0] == pytest.approx([-math.sin(0.3), 0.0, -math.sin(0.3)], abs=1e-14)
    with pytest.raises(ValueError):
        gradient(circuit, "Z0", [(1, 0)])  # cx has no parameter
    with pytest.raises(ValueError):
        gradient(circuit, "Z5")
    with pytest.raises(ValueError):
        gradient(Circuit(1).rx(0.1, 0).measure_all(), "Z0")


def test_expectation_at_utility_scale():
    # Two steps of the 127-qubit kicked Ising circuit is beyond a state
    # vector; at θ_h = 0 every <Z_q> is 1, and the sparse label form works.
    edges = [(q, q + 1) for q in range(126)]
    circuit = Circuit(127)
    for _ in range(2):
        for q in range(127):
            circuit.gate("rx", [q], [0.3])
        for a, b in edges:
            circuit.gate("rzz", [a, b], [-math.pi / 2])
    # Pauli propagation on the whole circuit (the light cone turned off).
    result = expectation(circuit, "Z62", min_abs_coefficient=1e-8, max_cone_qubits=0)
    assert -1 <= result.value <= 1 and result.peak_terms > 1 and result.cone_terms == 0
    # The same value, exactly, on the light cone: Z62's typed cone after two
    # steps of a chain is qubits 61-63.
    cone = expectation(circuit, "Z62")
    assert cone.cone_terms == 1 and cone.cone_qubits == 3 and cone.truncated_one_norm == 0
    assert cone.value == pytest.approx(result.value, abs=result.truncated_one_norm + 1e-12)
    assert expectation(circuit, [("Z62", 0.5), ("Z62", 0.5)]).value == pytest.approx(
        expectation(circuit, "Z62").value
    )
    with pytest.raises(ValueError):
        expectation(Circuit(2).h(0).measure_all(), "Z0")
    with pytest.raises(ValueError):
        expectation(Circuit(2), {"Z0": 1j})


def test_light_cone_expectation_matches_the_state_vector():
    # Sparse random circuits on up to 9 qubits with local observables, so
    # that cones are smaller than the circuit, through every route (limits
    # 0, 3 and 24 qubits); then a 200-qubit circuit whose cones are small.
    rng = random.Random(23)
    gates = [("h", 1, 0), ("s", 1, 0), ("t", 1, 0), ("sx", 1, 0), ("rx", 1, 1), ("ry", 1, 1), ("rz", 1, 1),
             ("u", 1, 3), ("cx", 2, 0), ("cz", 2, 0), ("cp", 2, 1), ("crx", 2, 1), ("rzz", 2, 1), ("rxx", 2, 1),
             ("swap", 2, 0), ("ccx", 3, 0)]  # fmt: skip
    routes = set()
    for _ in range(40):
        n = rng.randint(4, 9)
        circuit = Circuit(n)
        for _ in range(rng.randint(5, 30)):
            name, arity, params = rng.choice(gates)
            circuit.gate(name, rng.sample(range(n), arity), [rng.uniform(-3, 3) for _ in range(params)])
        state = statevector(circuit)
        observable = {}
        for _ in range(rng.randint(1, 4)):
            label = ["I"] * n
            for q in rng.sample(range(n), rng.randint(1, 2)):
                label[q] = rng.choice("XYZ")
            observable["".join(label)] = rng.uniform(-1, 1)
        want = sum(c * dense_expectation(state, label) for label, c in observable.items())
        for limit in (0, 3, 24):
            result = expectation(circuit, observable, min_abs_coefficient=0, max_cone_qubits=limit)
            assert result.value == pytest.approx(want, abs=1e-10), (limit, observable)
            assert result.cone_qubits <= limit
            routes.add(min(result.cone_terms, 1) + (result.cone_terms == len(observable)))
    assert routes == {0, 1, 2}  # none, some and all terms on cones

    circuit = Circuit(200)
    for q in range(200):
        circuit.gate("ry", [q], [0.1 * (q % 7) + 0.2])
    for q in range(0, 199, 2):
        circuit.gate("cx", [q, q + 1])
    for q in range(200):
        circuit.gate("t", [q])
        circuit.gate("rx", [q], [0.3])
    for q in range(1, 199, 2):
        circuit.gate("rzz", [q, q + 1], [0.7])
    observable = {f"Z{q} X{q + 1}": 0.01 for q in range(0, 198, 3)}
    cone = expectation(circuit, observable)
    exact = expectation(circuit, observable, min_abs_coefficient=0, max_cone_qubits=0)
    assert cone.cone_terms == len(observable) and cone.cone_qubits <= 8
    assert cone.value == pytest.approx(exact.value, abs=1e-12)


def test_expectation_against_qiskit():
    pytest.importorskip("qiskit")
    from qiskit.circuit.random import random_circuit
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qiskit import qasm2, transpile

    basis = ["h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "u", "cx", "cz", "cp", "rzz", "swap"]
    for seed in range(5):
        qc = transpile(random_circuit(5, 6, seed=seed), basis_gates=basis, optimization_level=0)
        operator = SparsePauliOp(["XXZIY", "ZZIII", "IYXZI"], [0.5, -1.0, 0.25])
        want = Statevector(qc).expectation_value(operator).real
        got = expectation(qasm2.dumps(qc), operator, min_abs_coefficient=0)
        assert got.value == pytest.approx(want, abs=1e-9)


def test_expectation_on_the_number_sector_against_qiskit():
    # Qiskit's own Heisenberg evolution (a PauliEvolutionGate of the XXZ
    # chain) from 3 ones in 14 qubits keeps the number: its energy and
    # occupations are read off the 364-amplitude sector, exactly.
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qiskit.synthesis import LieTrotter

    n = 14
    terms = [(p, [i, i + 1], 1.0 if p != "ZZ" else 0.5) for i in range(n - 1) for p in ("XX", "YY", "ZZ")]
    hamiltonian = SparsePauliOp.from_sparse_list(terms, n)
    qc = QuantumCircuit(n)
    qc.x([2, 7, 11])
    qc.append(PauliEvolutionGate(hamiltonian, time=1.5, synthesis=LieTrotter(reps=6)), range(n))
    observable = hamiltonian + SparsePauliOp.from_sparse_list([("Z", [q], 0.1 * q) for q in range(n)], n)
    observable += SparsePauliOp.from_sparse_list([("XY", [0, 5], 0.3), ("X", [3], 1.0)], n)
    # The Trotter circuit itself (Statevector would exponentiate the whole
    # Hamiltonian instead).
    want = Statevector(qc.decompose()).expectation_value(observable).real
    got = expectation(qc, observable, max_cone_qubits=12)
    assert got.sector_states == math.comb(n, 3) and got.truncated_one_norm == 0
    assert got.value == pytest.approx(want, abs=1e-10)
    # Not when the limit leaves no room for the sector (Pauli propagation,
    # here on a 2-step circuit to keep it short).
    short = QuantumCircuit(n)
    short.x([2, 7, 11])
    short.append(PauliEvolutionGate(hamiltonian, time=0.2, synthesis=LieTrotter(reps=1)), range(n))
    assert expectation(short, "Z0", max_cone_qubits=8).sector_states == 0


def test_noise_channels_flip_at_their_rates():
    pytest.importorskip("numpy")
    n, shots = 200, 20_000
    circuit = Circuit(n)
    for q in range(0, n, 2):
        circuit.x_error(q, 0.01).depolarize1(q + 1, 0.3)
    circuit.measure_all()
    assert circuit.has_noise() and choose_backend(circuit) == "stabilizer"
    bits = sample(circuit, shots, seed=3)
    assert bits.shape == (n, shots) and bits.dtype == bool
    # A bit flip shows in Z with probability p; depolarizing in 2p/3.
    for rows, p in ((bits[0::2], 0.01), (bits[1::2], 0.2)):
        sigma = math.sqrt(p * (1 - p) / rows.size)
        assert abs(rows.mean() - p) < 5 * sigma
    packed = sample(circuit, shots, seed=3, bit_packed=True)
    assert packed.shape == (n, (shots + 7) // 8)
    import numpy as np

    assert (np.unpackbits(packed, axis=1, count=shots, bitorder="little").astype(bool) == bits).all()
    # Two-qubit depolarizing: each qubit of the pair flips in 8 of 15 cases.
    pair = Circuit(2).depolarize2(0, 1, 0.75).measure_all()
    flips = sample(pair, 60_000, seed=1).mean(axis=1)
    assert abs(flips - 0.4).max() < 0.01
    counts = run(pair, 10_000, seed=1).counts
    assert set(counts) == {"00", "01", "10", "11"}


def test_noise_errors_and_stim_text():
    with pytest.raises(ValueError):
        Circuit(1).x_error(0, 1.5)
    with pytest.raises(ValueError):
        Circuit(1).pauli_channel_1(0, 0.5, 0.4, 0.3)
    with pytest.raises(ValueError):
        Circuit(2).depolarize2(0, 0, 0.1)
    noisy = Circuit(2).h(0).cx(0, 1).depolarize2(0, 1, 0.01).z_error(1, 0.02).measure_all()
    # Only the stabilizer and near-Clifford backends sample noise.
    for backend in ("statevector", "mps"):
        with pytest.raises(RuntimeError):
            run(noisy, 10, backend=backend)
    assert sum(run(noisy, 10, backend="near_clifford").counts.values()) == 10
    with pytest.raises(ValueError):
        noisy.to_qasm()
    assert noisy.instructions()[2:4] == [
        ("depolarize2", [0, 1], [0.01]),
        ("z_error", [1], [0.02]),
    ]
    assert noisy.to_stim() == "H 0\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nZ_ERROR(0.02) 1\nM 0 1\n"
    with pytest.raises(ValueError):
        sample(Circuit(1).t(0).measure_all(), 10)


def test_noise_against_stim():
    stim = pytest.importorskip("stim")
    pytest.importorskip("numpy")
    # A repetition code with noise everywhere: the same circuit in both
    # simulators must give the same rate for every measurement parity.
    circuit = Circuit(5)
    clbit = 0
    for _ in range(3):
        for a in (1, 3):
            circuit.reset(a).x_error(a, 0.02)
        for a, b in ((0, 1), (2, 1), (2, 3), (4, 3)):
            circuit.cx(a, b).depolarize2(a, b, 0.03)
        for a in (1, 3):
            circuit.x_error(a, 0.01).measure(a, clbit)
            clbit += 1
    shots = 100_000
    measured = list(range(clbit))
    ours = sample(circuit, shots, seed=2)
    theirs = stim.Circuit(circuit.to_stim()).compile_sampler(seed=2).sample(shots).T
    for i in range(2, len(measured)):
        a = (ours[i] ^ ours[i - 2]).mean()
        b = (theirs[i] ^ theirs[i - 2]).mean()
        sigma = math.sqrt(max(a * (1 - a), 1e-9) * 2 / shots)
        assert abs(a - b) < 5 * sigma, (i, a, b)


def test_pauli_channel_2_and_correlated_errors():
    with pytest.raises(ValueError):
        Circuit(2).pauli_channel_2(0, 1, [0.1] * 14)
    with pytest.raises(ValueError):
        Circuit(2).pauli_channel_2(0, 0, [0.01] * 15)
    with pytest.raises(ValueError):
        Circuit(2).pauli_channel_2(0, 1, [0.1] * 15)
    p = [0.001 * (k + 1) for k in range(15)]
    c = Circuit(2).pauli_channel_2(0, 1, p).measure_all()
    assert c.instructions()[0] == ("pauli_channel_2", [0, 1], p)
    assert c.to_stim().startswith("PAULI_CHANNEL_2(0.001, 0.002, ")
    # A chain read from Stim is one channel, written back as the chain.
    circuit, _, _ = from_stim("E(0.1) X0 Z2\nELSE_CORRELATED_ERROR(0.5) Y1\nM 0 1 2\n")
    name, qubits, probabilities = circuit.instructions()[0]
    assert (name, qubits) == ("correlated_error", [0, 2, 1])
    assert probabilities == pytest.approx([0.1, 0.45])
    assert circuit.to_stim().startswith("E(0.1) X0 Z2\nELSE_CORRELATED_ERROR(0.5) Y1\n")
    # The same channel built in Python: the first letter on the first qubit.
    built = Circuit(3).correlated_error([0, 2, 1], [(0.1, "XZI"), (0.45, "IIY")])
    assert built.instructions()[0] == ("correlated_error", [0, 2, 1], [0.1, 0.45])
    assert built.to_stim() == circuit.to_stim().split("M ")[0]
    for bad in (
        lambda: Circuit(3).correlated_error([0, 1], [(0.1, "XZI")]),  # 3 letters, 2 qubits
        lambda: Circuit(3).correlated_error([0, 1, 2], [(0.6, "XII"), (0.6, "IXI")]),  # sum > 1
        lambda: Circuit(3).correlated_error([0, 1], [(0.1, "XA")]),
        lambda: Circuit(3).correlated_error([0, 1], [(0.1, "X"), (0.1, "XX")]),
        lambda: Circuit(3).correlated_error([0, 0], [(0.1, "XX")]),
        lambda: Circuit(3).correlated_error([], [(0.1, "X")]),
    ):
        with pytest.raises(ValueError):
            bad()


def test_correlated_error_distribution():
    # Measured in Z: "XIX" flips qubits 0 and 2 together with probability
    # 0.3, "IXI" flips qubit 1 with 0.2, and nothing happens otherwise; the
    # channel acts on qubits 3, 4, 5 the same way, independently.
    shots = 200_000
    c = Circuit(6).correlated_error([0, 1, 2, 3, 4, 5], [(0.3, "XIX"), (0.2, "IXI")]).measure_all()
    exact = {}
    for a in ("000", "101", "010"):
        for b in ("000", "101", "010"):
            p = {"000": 0.5, "101": 0.3, "010": 0.2}
            # Bit 0 on the right: group one is the last three characters.
            key = b[::-1] + a[::-1]
            exact[key] = exact.get(key, 0.0) + p[a] * p[b]
    for backend in ("stabilizer", "near_clifford"):
        counts = run(c, shots, backend=backend, seed=4).counts
        assert set(counts) == set(exact), backend
        for k, p in exact.items():
            sigma = math.sqrt(p * (1 - p) / shots)
            assert abs(counts[k] / shots - p) < 5 * sigma, (backend, k)


def test_mpp_and_correlated_errors_against_stim():
    stim = pytest.importorskip("stim")
    np = pytest.importorskip("numpy")
    # A distance-3 toric code measured with MPP, with PAULI_CHANNEL_2
    # and correlated errors: every detector fires at Stim's rate, and
    # without noise none fires.
    L = 3
    h = lambda i, j: (i % L) * L + (j % L)
    v = lambda i, j: L * L + (i % L) * L + (j % L)
    stars = [[h(i, j), h(i, j - 1), v(i, j), v(i - 1, j)] for i in range(L) for j in range(L)]
    plaqs = [[h(i, j), h(i + 1, j), v(i, j), v(i, j + 1)] for i in range(L) for j in range(L)]

    def text(p):
        k = len(plaqs) + len(stars)
        lines = ["R " + " ".join(map(str, range(2 * L * L)))]
        channel = ", ".join(str(p * (j + 1) / 120) for j in range(15))
        for r in range(3):
            lines.append(f"PAULI_CHANNEL_2({channel}) " + " ".join(map(str, range(2 * L * L))))
            lines.append(f"E({p}) X0 X4\nELSE_CORRELATED_ERROR({p}) Z1 Y9")
            lines.append(f"MPP({p}) " + " ".join("*".join(f"Z{q}" for q in s) for s in plaqs))
            lines.append("MPP " + " ".join("*".join(f"X{q}" for q in s) for s in stars))
            for a in range(len(plaqs)):
                prev = f" rec[{a - 2 * k}]" if r else ""
                lines.append(f"DETECTOR rec[{a - k}]{prev}")
            if r:
                for a in range(len(plaqs), k):
                    lines.append(f"DETECTOR rec[{a - k}] rec[{a - 2 * k}]")
        return "\n".join(lines) + "\n"

    quiet, _ = sample_detectors(text(0.0), 2000, seed=1)
    assert not quiet.any()
    shots = 100_000
    ours = sample_detectors(text(0.01), shots, seed=2)[0].mean(0)
    theirs = stim.Circuit(text(0.01)).compile_detector_sampler(seed=2).sample(shots).mean(0)
    sigma = np.sqrt(np.maximum((ours + theirs) / 2 * (1 - (ours + theirs) / 2), 1e-9) * 2 / shots)
    assert (np.abs(ours - theirs) < 5 * sigma).all()


def _affine_span(rows):
    """The affine space of bit rows: (offset, pivot -> basis vector)."""
    rows = [int("".join("1" if b else "0" for b in r), 2) for r in rows]
    pivots = {}
    for r in rows:
        x = r ^ rows[0]
        while x:
            top = x.bit_length() - 1
            if top not in pivots:
                pivots[top] = x
                break
            x ^= pivots[top]
    return rows[0], pivots


def _reduce(x, pivots):
    while x:
        top = x.bit_length() - 1
        if top not in pivots:
            return x
        x ^= pivots[top]
    return 0


def test_mpp_matches_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    np = pytest.importorskip("numpy")
    # Noiseless stabilizer outcomes are uniform over an affine space of
    # bit strings: random Clifford circuits with random Pauli products
    # (inverted factors included) and Z measurements must span the same
    # space in both simulators, with the same per-bit rates.
    rng = random.Random(5)
    one = ["H", "S", "S_DAG", "SQRT_X", "SQRT_Y", "H_YZ", "C_XYZ", "X"]
    for trial in range(300):
        n = rng.randint(2, 6)
        lines = []
        for _ in range(rng.randint(1, 4)):
            for _ in range(rng.randint(1, 6)):
                if rng.random() < 0.5:
                    lines.append(f"{rng.choice(one)} {rng.randrange(n)}")
                else:
                    a, b = rng.sample(range(n), 2)
                    lines.append(f"{rng.choice(['CX', 'CZ', 'CY', 'SWAP'])} {a} {b}")
            products = []
            for _ in range(rng.randint(1, 3)):
                qubits = rng.sample(range(n), rng.randint(1, n))
                factors = [("!" if rng.random() < 0.2 else "") + rng.choice("XYZ") + str(q) for q in qubits]
                products.append("*".join(factors))
            lines.append("MPP " + " ".join(products))
            if rng.random() < 0.5:
                lines.append("M " + " ".join(map(str, range(n))))
        text = "\n".join(lines) + "\n"
        shots = 4000
        theirs = stim.Circuit(text).compile_sampler(seed=trial).sample(shots)
        ours = sample(text, shots, seed=trial).T
        offset_t, span_t = _affine_span(theirs)
        offset_o, span_o = _affine_span(ours)
        assert len(span_t) == len(span_o), text
        assert all(_reduce(v, span_t) == 0 for v in span_o.values()), text
        assert _reduce(offset_t ^ offset_o, span_t) == 0, text
        assert np.abs(theirs.mean(axis=0) - ours.mean(axis=0)).max() < 0.05, text


def test_every_stim_gate_matches_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    np = pytest.importorskip("numpy")
    # As above, with the rest of Stim's Clifford gates, two-qubit parity
    # measurements (MXX, MYY, MZZ, inverted targets included) and SPP:
    # outcomes span the same affine space as Stim's, at the same rates.
    rng = random.Random(9)
    one = ["H_NXY", "H_NXZ", "H_NYZ", "C_NXYZ", "C_NZYX", "C_XNYZ", "C_XYNZ", "C_ZNYX",
           "C_ZYNX", "H", "S", "SQRT_X"]
    two = ["CXSWAP", "SWAPCX", "CZSWAP", "SWAPCZ", "ISWAP", "ISWAP_DAG", "SQRT_XX",
           "SQRT_XX_DAG", "SQRT_YY", "SQRT_YY_DAG", "SQRT_ZZ", "SQRT_ZZ_DAG", "XCX", "XCY",
           "XCZ", "YCX", "YCY", "YCZ", "II", "CX"]
    for trial in range(300):
        n = rng.randint(2, 6)
        lines = []
        for _ in range(rng.randint(1, 4)):
            for _ in range(rng.randint(1, 6)):
                r = rng.random()
                if r < 0.3:
                    lines.append(f"{rng.choice(one)} {rng.randrange(n)}")
                elif r < 0.8:
                    a, b = rng.sample(range(n), 2)
                    lines.append(f"{rng.choice(two)} {a} {b}")
                else:
                    qubits = rng.sample(range(n), rng.randint(1, n))
                    factors = [("!" if rng.random() < 0.2 else "") + rng.choice("XYZ") + str(q) for q in qubits]
                    lines.append(f"{rng.choice(['SPP', 'SPP_DAG'])} " + "*".join(factors))
            a, b = rng.sample(range(n), 2)
            bang = "!" if rng.random() < 0.3 else ""
            lines.append(f"{rng.choice(['MXX', 'MYY', 'MZZ'])} {bang}{a} {b}")
            if rng.random() < 0.5:
                lines.append("M " + " ".join(map(str, range(n))))
        text = "\n".join(lines) + "\n"
        shots = 4000
        theirs = stim.Circuit(text).compile_sampler(seed=trial).sample(shots)
        ours = sample(text, shots, seed=trial).T
        offset_t, span_t = _affine_span(theirs)
        offset_o, span_o = _affine_span(ours)
        assert len(span_t) == len(span_o), text
        assert all(_reduce(v, span_t) == 0 for v in span_o.values()), text
        assert _reduce(offset_t ^ offset_o, span_t) == 0, text
        assert np.abs(theirs.mean(axis=0) - ours.mean(axis=0)).max() < 0.05, text


def test_heralded_errors_and_pair_measurements_against_stim():
    stim = pytest.importorskip("stim")
    np = pytest.importorskip("numpy")
    # A repetition code on erasure qubits: heralded erasures and heralded
    # Pauli channels on the data, parities measured with MZZ(p), and
    # detectors on both the heralds and the parities. Every detector
    # fires at Stim's rate.
    text = """\
R 0 1 2 3 4
REPEAT 5 {
    HERALDED_ERASE(0.02) 0 1 2 3 4
    HERALDED_PAULI_CHANNEL_1(0.01, 0.02, 0.005, 0.01) 0 2 4
    MZZ(0.01) 0 1 1 2 2 3 3 4
    DETECTOR rec[-12]
    DETECTOR rec[-9]
    DETECTOR rec[-5]
    DETECTOR rec[-4] rec[-16]
    DETECTOR rec[-3] rec[-15]
    DETECTOR rec[-2] rec[-14]
    DETECTOR rec[-1] rec[-13]
}
M 0 1 2 3 4
OBSERVABLE_INCLUDE(0) rec[-1]
"""
    # The first round's parity detectors compare with records before the
    # loop; pad with MPAD so every rec[-k] exists.
    text = "MPAD 0 0 0 0\n" + text
    shots = 200_000
    ours_d, ours_o = sample_detectors(text, shots, seed=4)
    sampler = stim.Circuit(text).compile_detector_sampler(seed=4)
    theirs_d, theirs_o = sampler.sample(shots, separate_observables=True)
    for ours, theirs in [(ours_d.mean(0), theirs_d.mean(0)), (ours_o.mean(0), theirs_o.mean(0))]:
        pooled = (ours + theirs) / 2
        sigma = np.sqrt(np.maximum(pooled * (1 - pooled), 1e-9) * 2 / shots)
        assert (np.abs(ours - theirs) < 5 * sigma).all()
        assert (ours > 0).all()


def test_feedback_matches_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    np = pytest.importorskip("numpy")
    # Classically controlled Paulis (CX/CY/CZ rec[-k] q, CZ and XCZ/YCZ
    # with the record second, sweep bits), after measurements in every
    # basis, inverted ones and MPAD: the same affine space and rates.
    rng = random.Random(17)
    controlled = {"CX": 0, "CY": 0, "ZCX": 0, "CNOT": 0, "ZCY": 0, "CZ": 2, "ZCZ": 2,
                  "XCZ": 1, "YCZ": 1}
    for trial in range(200):
        n = rng.randint(1, 5)
        lines, measured = [], 0
        for _ in range(rng.randint(4, 16)):
            r = rng.random()
            if r < 0.3:
                lines.append(f"{rng.choice(['H', 'S', 'SQRT_X', 'C_XYZ'])} {rng.randrange(n)}")
            elif r < 0.45 and n > 1:
                a, b = rng.sample(range(n), 2)
                lines.append(f"{rng.choice(['CX', 'CZ', 'ISWAP', 'XCY'])} {a} {b}")
            elif r < 0.65:
                bang = "!" if rng.random() < 0.3 else ""
                name = rng.choice(["M", "MX", "MY", "MR", "MPAD"])
                lines.append(f"MPAD {rng.randrange(2)}" if name == "MPAD"
                             else f"{name} {bang}{rng.randrange(n)}")
                measured += 1
            elif measured:
                name = rng.choice(list(controlled))
                side = controlled[name] if controlled[name] < 2 else rng.randrange(2)
                rec = f"rec[-{rng.randint(1, min(measured, 3))}]"
                if rng.random() < 0.1:
                    rec = "sweep[0]"
                q = str(rng.randrange(n))
                lines.append(f"{name} {rec} {q}" if side == 0 else f"{name} {q} {rec}")
        lines.append("M " + " ".join(map(str, range(n))))
        text = "\n".join(lines) + "\n"
        shots = 4000
        theirs = stim.Circuit(text).compile_sampler(seed=trial).sample(shots)
        ours = sample(text, shots, seed=trial).T
        offset_t, span_t = _affine_span(theirs)
        offset_o, span_o = _affine_span(ours)
        assert len(span_t) == len(span_o), text
        assert all(_reduce(v, span_t) == 0 for v in span_o.values()), text
        assert _reduce(offset_t ^ offset_o, span_t) == 0, text
        assert np.abs(theirs.mean(axis=0) - ours.mean(axis=0)).max() < 0.05, text


def test_feedback_reads_flipped_records_as_stim():
    stim = pytest.importorskip("stim")
    np = pytest.importorskip("numpy")
    # A repetition code whose ancillas are measured with M(p) and then
    # reset by feedback (CX rec[-1] a) instead of MR: a flipped record
    # leaves the ancilla wrong for the next round, as in Stim, so the
    # detectors compare each round with the one before it.
    text = """\
R 0 1 2 3 4
REPEAT 5 {
    X_ERROR(0.03) 0 2 4
    CX 0 1 2 3
    CX 2 1 4 3
    M(0.05) 1 3
    CX rec[-2] 1 rec[-1] 3
    DETECTOR rec[-2] rec[-4]
    DETECTOR rec[-1] rec[-3]
}
M 0 2 4
DETECTOR rec[-3] rec[-2] rec[-5]
DETECTOR rec[-2] rec[-1] rec[-4]
OBSERVABLE_INCLUDE(0) rec[-3]
"""
    text = "MPAD 0 0\n" + text
    shots = 200_000
    ours_d, ours_o = sample_detectors(text, shots, seed=6)
    sampler = stim.Circuit(text).compile_detector_sampler(seed=6)
    theirs_d, theirs_o = sampler.sample(shots, separate_observables=True)
    for ours, theirs in [(ours_d.mean(0), theirs_d.mean(0)), (ours_o.mean(0), theirs_o.mean(0))]:
        pooled = (ours + theirs) / 2
        sigma = np.sqrt(np.maximum(pooled * (1 - pooled), 1e-9) * 2 / shots)
        assert (np.abs(ours - theirs) < 5 * sigma).all()
        assert (ours > 0).all()
    # Pairs of detectors in the same round are correlated through the
    # shared data qubit: compare their joint rates too.
    joint_o = (ours_d[:, 0::2] & ours_d[:, 1::2]).mean(0)
    joint_t = (theirs_d[:, 0::2] & theirs_d[:, 1::2]).mean(0)
    sigma = np.sqrt(np.maximum(joint_t * (1 - joint_t), 1e-9) * 2 / shots)
    assert (np.abs(joint_o - joint_t) < 5 * sigma).all()


def test_circuit_feedback():
    # Teleport |1> from qubit 0 to qubit 2: X from the Bell measurement's
    # Z result, Z from its X result. Qubit 2 then reads 1 in every shot.
    c = Circuit(3)
    c.x(0).h(1).cx(1, 2).cx(0, 1).h(0)
    c.measure(0, 0).measure(1, 1)
    c.feedback("X", 2, 1).feedback("z", 2, 0)
    c.measure(2, 2)
    assert c.instructions()[7:9] == [("feedback_x", [2], [1.0]), ("feedback_z", [2], [0.0])]
    for backend in ("stabilizer", "statevector"):
        counts = run(c, 2000, seed=3, backend=backend).counts
        assert len(counts) == 4 and all(k[0] == "1" for k in counts), (backend, counts)
    text = c.to_stim()
    assert "CX rec[-1] 2\nCZ rec[-2] 2\n" in text
    assert from_stim(text)[0].instructions()[7:9] == c.instructions()[7:9]
    with pytest.raises(ValueError):
        c.feedback("H", 2, 0)
    with pytest.raises(Exception, match="classical feedback"):
        run(c, 10, backend="mps")


REPETITION = """\
R 0 1 2 3 4
REPEAT 4 {
    X_ERROR(0.05) 0 2 4
    CX 0 1 2 3
    CX 2 1 4 3
    MR(0.02) 1 3
    DETECTOR rec[-2] rec[-4]
    DETECTOR rec[-1] rec[-3]
}
M 0 2 4
OBSERVABLE_INCLUDE(0) rec[-3]
"""


def test_from_stim_and_detector_shapes():
    pytest.importorskip("numpy")
    # The first round's detectors refer to measurements before the first.
    with pytest.raises(ValueError, match="line 7"):
        from_stim(REPETITION)
    text = REPETITION.replace("REPEAT 4", "MR 1 3\nREPEAT 4")
    with pytest.raises(ValueError, match="M\\(p\\)"):
        from_stim(text)
    circuit, detectors, observables = from_stim(text.replace("MR(0.02)", "MR"))
    assert circuit.num_qubits == 5 and circuit.num_clbits == 2 + 8 + 3
    assert detectors[:2] == [[2, 0], [3, 1]] and len(detectors) == 8
    assert observables == [[10]]
    dets, obs = sample_detectors(text, 1000, seed=1)
    assert dets.shape == (1000, 8) and obs.shape == (1000, 1) and dets.dtype == bool
    joined = sample_detectors(text, 1000, seed=1, separate_observables=False)
    assert (joined[:, :8] == dets).all() and (joined[:, 8:] == obs).all()
    # Raw records of Stim text, one row per measurement.
    assert sample(text, 100, seed=1).shape == (13, 100)
    # Without noise nothing fires.
    quiet = text.replace("X_ERROR(0.05)", "X_ERROR(0)").replace("MR(0.02)", "MR")
    dets, obs = sample_detectors(quiet, 500, seed=2)
    assert not dets.any() and not obs.any()
    with pytest.raises(ValueError, match="not supported"):
        sample_detectors("M 0\nCX 1 rec[-1]\n", 10)


def test_bit_packed_outputs_match_the_bool_outputs():
    np = pytest.importorskip("numpy")
    # Odd shot counts and nine detectors leave partly filled bytes, whose
    # padding bits must be zero (as NumPy's packbits and Stim leave them).
    text = REPETITION.replace("REPEAT 4", "MR 1 3\nREPEAT 4") + "DETECTOR rec[-1] rec[-2]\n"
    for shots in (1, 13, 1000):
        records = sample(text, shots, seed=4)
        packed = sample(text, shots, seed=4, bit_packed=True)
        assert records.dtype == bool and packed.dtype == np.uint8
        assert (np.packbits(records, axis=1, bitorder="little") == packed).all()

        dets, obs = sample_detectors(text, shots, seed=4)
        assert dets.shape == (shots, 9)
        pd, po = sample_detectors(text, shots, seed=4, bit_packed=True)
        assert pd.shape == (shots, 2) and po.shape == (shots, 1)
        assert (np.packbits(dets, axis=1, bitorder="little") == pd).all()
        assert (np.packbits(obs, axis=1, bitorder="little") == po).all()
        joined = sample_detectors(text, shots, seed=4, separate_observables=False, bit_packed=True)
        both = np.concatenate([dets, obs], axis=1)
        assert (np.packbits(both, axis=1, bitorder="little") == joined).all()
    assert dets.any() and records.any() and not records.all()
    # The results are ordinary writable arrays, not views of shared memory.
    dets[0, 0] = not dets[0, 0]


def test_output_allocator_is_checked():
    np = pytest.importorskip("numpy")
    from qevedo.simulator import _native

    # Rust writes into the array the allocator returns, so it refuses one
    # that is the wrong size, type, layout or read-only.
    text = "R 0\nX_ERROR(0.5) 0\nM 0\n"
    readonly = np.zeros(3, dtype=np.uint8)
    readonly.flags.writeable = False
    for bad in (
        lambda n: np.empty(n + 1, dtype=np.uint8),
        lambda n: np.empty(n, dtype=np.int16),
        lambda n: np.empty(2 * n, dtype=np.uint8)[::2],
        lambda n: readonly[:n],
    ):
        with pytest.raises(RuntimeError, match="allocator"):
            _native.stim_sample_bytes(bad, text, 24)
    raw, rows = _native.stim_sample_bytes(lambda n: np.empty(n, dtype=np.uint8), text, 24)
    assert rows == 1 and raw.shape == (24,) and set(raw.tolist()) <= {0, 1}


def test_bit_packed_detectors_in_stims_layout():
    stim = pytest.importorskip("stim")
    np = pytest.importorskip("numpy")
    # Without noise, Stim's and Qevedo's packed detectors are identical (all
    # zero), and so are their shapes; with certain errors, identical too.
    circuit = stim.Circuit.generated("repetition_code:memory", distance=5, rounds=3)
    theirs = circuit.compile_detector_sampler().sample(10, bit_packed=True, append_observables=True)
    ours = sample_detectors(circuit, 10, separate_observables=False, bit_packed=True)
    assert ours.shape == theirs.shape and ours.dtype == theirs.dtype and not ours.any()
    certain = stim.Circuit(str(circuit).replace("R 0 1 2 3 4 5 6 7 8", "R 0 1 2 3 4 5 6 7 8\nX_ERROR(1) 0 4"))
    theirs = certain.compile_detector_sampler().sample(10, bit_packed=True, append_observables=True)
    ours = sample_detectors(certain, 10, separate_observables=False, bit_packed=True)
    assert theirs.any() and (ours == theirs).all()


def test_detectors_against_stim():
    stim = pytest.importorskip("stim")
    np = pytest.importorskip("numpy")
    # Stim's generated surface code with every noise parameter on: the
    # same rate for every detector and for the observable.
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
        before_round_data_depolarization=0.004,
    )
    shots = 100_000
    ours = np.concatenate(sample_detectors(circuit, shots, seed=3), axis=1).mean(axis=0)
    theirs = circuit.compile_detector_sampler(seed=3).sample(shots, append_observables=True).mean(axis=0)
    assert ours.shape == theirs.shape
    for i, (a, b) in enumerate(zip(ours, theirs)):
        sigma = math.sqrt(max(a * (1 - a) + b * (1 - b), 1e-9) / shots)
        assert abs(a - b) < 5 * sigma, (i, a, b)


def test_stim_gates_against_stim_states():
    stim = pytest.importorskip("stim")
    np = pytest.importorskip("numpy")
    # Every gate the reader knows, in random circuits from |000>: the same
    # state as Stim's, up to a global phase.
    one = "I X Y Z H H_XZ S SQRT_Z S_DAG SQRT_Z_DAG SQRT_X SQRT_X_DAG SQRT_Y SQRT_Y_DAG H_XY H_YZ C_XYZ C_ZYX".split()
    two = "CX CNOT ZCX CY ZCY CZ ZCZ SWAP".split()
    rng = random.Random(5)
    for _ in range(100):
        lines = ["I 0 1 2"]
        for _ in range(12):
            if rng.random() < 0.6:
                lines.append(f"{rng.choice(one)} {rng.randrange(3)}")
            else:
                a, b = rng.sample(range(3), 2)
                lines.append(f"{rng.choice(two)} {a} {b}")
        text = "\n".join(lines)
        circuit, _, _ = from_stim(text)
        simulator = stim.TableauSimulator()
        simulator.do(stim.Circuit(text))
        expected = simulator.state_vector(endian="little")
        assert abs(abs(np.vdot(expected, np.array(statevector(circuit)))) - 1) < 1e-5, text


def test_noisy_non_clifford_circuits_run_on_near_clifford():
    # H T X_ERROR(p) T† H on each qubit, measured before the next (so one
    # qubit is active at a time): the identity without errors. An X error
    # between T and T† leaves H S H|0> (up to the frame), which reads 1 half
    # the time; a Z error added before the measurement never shows.
    n, shots, p = 40, 20_000, 0.2
    circuit = Circuit(n, n)
    for q in range(n):
        circuit.h(q).t(q).x_error(q, p).tdg(q).h(q).z_error(q, 0.3).measure(q, q)
    assert circuit.has_noise() and choose_backend(circuit) == "near_clifford"
    result = run(circuit, shots, seed=2)
    assert result.backend == "near_clifford"
    assert sum(result.counts.values()) == shots
    ones = [0] * n
    for key, count in result.counts.items():
        for q, bit in enumerate(reversed(key)):
            ones[q] += count * (bit == "1")
    sigma = (p / 2 * (1 - p / 2) / shots) ** 0.5
    for q in range(n):
        assert abs(ones[q] / shots - p / 2) < 5 * sigma, (q, ones[q] / shots)
    with pytest.raises(RuntimeError):
        run(circuit, 10, backend="statevector")
