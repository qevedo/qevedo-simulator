"""Idea: when sampling, do not simulate the monomial ends of a circuit.

    pip install qevedo-simulator qiskit
    python benchmarks/ideas/monomial_ends.py

A monomial gate maps every basis state to one basis state, times a phase:
X, Y, Z, S, T, rz, p, CX, CY, CZ, cp, rzz, CCX, CCZ, SWAP and the like
(a permutation times a diagonal).

- At the end: measuring after a monomial gate gives the bits measured
  before it, permuted. A trailing run of monomial gates (every gate after
  it on its qubits is monomial too) is not simulated; its permutation is
  applied to each sampled bitstring instead (x: flip, cx: xor, ccx: and
  then xor, swap), and its phases vanish.
- At the start: from |0...0>, a leading run of monomial gates leaves a
  basis state. It is replaced by the X gates that prepare that state.

What is left in the middle is simulated. The script counts the gates
removed on common circuits, checks the exact distribution of the classical
bits against the whole circuit on 10 qubits, and times `run` on the whole
circuit against the middle plus the classical step. A Python prototype of
the idea, not the simulator's implementation; single runs on a shared
machine, so the times are rough.
"""

from __future__ import annotations

import csv
import time
import warnings
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CDKMRippleCarryAdder, QFTGate, quantum_volume
from qiskit.quantum_info import Statevector

import qevedo.simulator as qs

DIAGONAL = {"z", "s", "sdg", "t", "tdg", "rz", "p", "u1", "cz", "cp", "crz", "rzz", "ccz", "id"}
PERMUTING = {"x", "y", "cx", "cy", "ccx", "swap", "cswap"}
MONOMIAL = DIAGONAL | PERMUTING
BASIS = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "p", "u",
         "cx", "cz", "cp", "rzz", "rxx", "ryy", "ccx", "swap"]  # fmt: skip


def classical(name: str, bits: list[int], state: list[int]) -> None:
    """Apply a monomial gate's permutation to basis-state bits, in place."""
    if name in ("x", "y"):
        state[bits[0]] ^= 1
    elif name in ("cx", "cy"):
        state[bits[1]] ^= state[bits[0]]
    elif name == "ccx":
        state[bits[2]] ^= state[bits[0]] & state[bits[1]]
    elif name == "swap":
        state[bits[0]], state[bits[1]] = state[bits[1]], state[bits[0]]
    elif name == "cswap":
        if state[bits[0]]:
            state[bits[1]], state[bits[2]] = state[bits[2]], state[bits[1]]


def split(circuit: QuantumCircuit):
    """(head bits, middle circuit, tail gates) of a unitary circuit that is
    measured on every qubit at the end. `head bits` is the basis state the
    leading monomial gates make of |0...0>; the tail is a list of (name,
    qubits) to apply to sampled bits."""
    index = {bit: i for i, bit in enumerate(circuit.qubits)}
    gates = [(item.operation, [index[q] for q in item.qubits]) for item in circuit.data]
    n = circuit.num_qubits
    # Leading run: a gate is in it when every earlier gate on its qubits is.
    state = [0] * n
    touched = [False] * n  # a non-monomial gate has acted on the qubit
    head = [False] * len(gates)
    for i, (op, qubits) in enumerate(gates):
        if op.name in MONOMIAL and not any(touched[q] for q in qubits):
            head[i] = True
            classical(op.name, qubits, state)
        else:
            for q in qubits:
                touched[q] = True
    # Trailing run, walking back.
    blocked = [False] * n
    tail = [False] * len(gates)
    for i in range(len(gates) - 1, -1, -1):
        op, qubits = gates[i]
        if head[i]:
            continue
        if op.name in MONOMIAL and not any(blocked[q] for q in qubits):
            tail[i] = True
        else:
            for q in qubits:
                blocked[q] = True
    middle = QuantumCircuit(n)
    for q in range(n):
        if state[q]:
            middle.x(q)
    for i, (op, qubits) in enumerate(gates):
        if not head[i] and not tail[i]:
            middle.append(op, qubits)
    tail_gates = [(op.name, qubits) for i, (op, qubits) in enumerate(gates) if tail[i]]
    return state, middle, tail_gates


def post_process(bits: np.ndarray, tail) -> np.ndarray:
    """The tail's permutation on an array of sampled bits (shots x qubits)."""
    out = bits.copy()
    for name, q in tail:
        if name in ("x", "y"):
            out[:, q[0]] ^= 1
        elif name in ("cx", "cy"):
            out[:, q[1]] ^= out[:, q[0]]
        elif name == "ccx":
            out[:, q[2]] ^= out[:, q[0]] & out[:, q[1]]
        elif name == "swap":
            out[:, [q[0], q[1]]] = out[:, [q[1], q[0]]]
        elif name == "cswap":
            rows = out[:, q[0]] == 1
            out[np.ix_(rows, [q[1], q[2]])] = out[np.ix_(rows, [q[2], q[1]])]
    return out


def exact_check(circuit: QuantumCircuit) -> bool:
    """Whether the middle's distribution, pushed through the tail, is the
    whole circuit's."""
    n = circuit.num_qubits
    _, middle, tail = split(circuit)
    want = Statevector(circuit).probabilities()
    middle_p = Statevector(middle).probabilities()
    basis = (np.arange(2**n)[:, None] >> np.arange(n) & 1).astype(np.uint8)
    moved = post_process(basis, tail)
    got = np.zeros(2**n)
    np.add.at(got, (moved.astype(np.int64) << np.arange(n)).sum(axis=1), middle_p)
    return bool(np.allclose(got, want, atol=1e-9))


def lower(circuit: QuantumCircuit) -> QuantumCircuit:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return transpile(circuit, basis_gates=BASIS, optimization_level=0)


def qft(n):
    circuit = QuantumCircuit(n)
    for q in range(0, n, 3):  # an input that is not |0...0>
        circuit.x(q)
    circuit.append(QFTGate(n), range(n))
    return circuit


def adder(n):
    bits = (n - 2) // 2
    circuit = QuantumCircuit(2 * bits + 2)
    for q in range(1, 2 * bits + 1):
        circuit.h(q)  # every pair of inputs at once
    circuit.append(CDKMRippleCarryAdder(bits), range(2 * bits + 2))
    return circuit


def adder_classical(n):
    bits = (n - 2) // 2
    circuit = QuantumCircuit(2 * bits + 2)
    for q in range(1, 2 * bits + 1, 2):
        circuit.x(q)
    circuit.append(CDKMRippleCarryAdder(bits), range(2 * bits + 2))
    return circuit


def phase_estimation(n):
    circuit = QuantumCircuit(n)
    circuit.x(n - 1)
    for q in range(n - 1):
        circuit.h(q)
    for q in range(n - 1):
        circuit.cp(2 * np.pi * 0.3141 * 2**q, q, n - 1)
    circuit.append(QFTGate(n - 1).inverse(), range(n - 1))
    return circuit


def qaoa(n, layers=2):
    rng = np.random.default_rng(7)
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
    edges = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 3 / n]
    for _ in range(layers):
        for a, b in edges:
            circuit.rzz(0.4, a, b)
        circuit.rx(0.6, range(n))
    return circuit


def heisenberg(n, steps=4):
    circuit = QuantumCircuit(n)
    for q in range(0, n, 2):
        circuit.x(q)
    for _ in range(steps):
        for start in (0, 1):
            for q in range(start, n - 1, 2):
                circuit.rxx(0.2, q, q + 1)
                circuit.ryy(0.2, q, q + 1)
                circuit.rzz(0.2, q, q + 1)
    return circuit


def ghz(n):
    circuit = QuantumCircuit(n)
    circuit.h(0)
    for q in range(n - 1):
        circuit.cx(q, q + 1)
    return circuit


def volume(n):
    return quantum_volume(n, seed=3)


FAMILIES = {
    "qft": qft,
    "phase_estimation": phase_estimation,
    "adder": adder,
    "adder_classical": adder_classical,
    "ghz": ghz,
    "qaoa": qaoa,
    "heisenberg": heisenberg,
    "quantum_volume": volume,
}


def timed(circuit: QuantumCircuit, shots: int, repeats: int = 3) -> float:
    measured = circuit.copy()
    measured.measure_all()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        qs.run(measured, shots, seed=1, backend="statevector")
        best = min(best, time.perf_counter() - start)
    return best


def main() -> None:
    rows = []
    for family, make in FAMILIES.items():
        small = lower(make(10))
        assert exact_check(small), family
        big = lower(make(24))
        _, middle, tail = split(big)
        whole = timed(big, 10_000)
        start = time.perf_counter()
        pruned = timed(middle, 10_000)
        # The classical step on 10,000 shots of bits.
        bits = np.zeros((10_000, big.num_qubits), dtype=np.uint8)
        start = time.perf_counter()
        post_process(bits, tail)
        post = time.perf_counter() - start
        row = {
            "family": family,
            "qubits": big.num_qubits,
            "gates": len(big.data),
            "middle_gates": len(middle.data),
            "tail_gates": len(tail),
            "whole_seconds": f"{whole:.3f}",
            "middle_seconds": f"{pruned:.3f}",
            "classical_seconds": f"{post:.4f}",
            "ratio": f"{(pruned + post) / whole:.3f}",
        }
        rows.append(row)
        print(row, flush=True)
    path = Path(__file__).parent / "results" / "monomial_ends.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)



# --- With independent parts -------------------------------------------------
#
# Once the ends are gone, the middle often falls apart: qubits that no
# multi-qubit gate links any more are independent, and each group is
# sampled alone. A ripple-carry adder on superposed inputs keeps only its
# Hadamards, one qubit each, at any width.


def components(circuit: QuantumCircuit) -> list[list[int]]:
    parent = list(range(circuit.num_qubits))

    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    index = {bit: i for i, bit in enumerate(circuit.qubits)}
    for item in circuit.data:
        qubits = [index[q] for q in item.qubits]
        for q in qubits[1:]:
            parent[find(q)] = find(qubits[0])
    groups: dict[int, list[int]] = {}
    for q in range(circuit.num_qubits):
        groups.setdefault(find(q), []).append(q)
    return list(groups.values())


def sample(circuit: QuantumCircuit, shots: int, seed: int = 1) -> np.ndarray:
    """Sampled bits (shots x qubits) of a unitary circuit measured on every
    qubit: ends removed, independent parts sampled apart."""
    n = circuit.num_qubits
    _, middle, tail = split(circuit)
    index = {bit: i for i, bit in enumerate(middle.qubits)}
    bits = np.zeros((shots, n), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for group in components(middle):
        place = {q: i for i, q in enumerate(group)}
        part = QuantumCircuit(len(group))
        for item in middle.data:
            qubits = [index[q] for q in item.qubits]
            if qubits[0] in place:
                part.append(item.operation, [place[q] for q in qubits])
        if not part.data:
            continue
        if len(group) > 26:
            raise ValueError(f"a part of {len(group)} qubits is left")
        probabilities = np.abs(np.asarray(qs.statevector(part))) ** 2
        outcomes = rng.choice(len(probabilities), size=shots, p=probabilities / probabilities.sum())
        bits[:, group] = outcomes[:, None] >> np.arange(len(group)) & 1
    return post_process(bits, tail)


def wide() -> None:
    shots = 1000
    for bits_per_number in (11, 100, 400):
        n = 2 * bits_per_number + 2
        circuit = lower(adder(n))
        start = time.perf_counter()
        out = sample(circuit, shots)
        seconds = time.perf_counter() - start
        # CDKM: carry-in, then a (kept), b (replaced by the sum), carry-out.
        weights = [1 << i for i in range(bits_per_number)]
        a = [sum(int(x) * w for x, w in zip(row[1 : 1 + bits_per_number], weights)) for row in out]
        registers = out[:, 1 + bits_per_number : 1 + 2 * bits_per_number]
        total = [
            sum(int(x) * w for x, w in zip(row, weights)) + (int(top) << bits_per_number)
            for row, top in zip(registers, out[:, -1])
        ]
        # The sum register holds a + b for some b, uniformly: check it is
        # a valid sum (total >= a) and that sums spread over many values.
        assert all(t >= x for t, x in zip(total, a))
        distinct = len({t - x for t, x in zip(total, a)})
        line = f"adder, {n} qubits, {shots} shots: {seconds:.2f} s, {distinct} distinct b"
        try:
            measured = circuit.copy()
            measured.measure_all()
            start = time.perf_counter()
            qs.run(measured, shots, seed=1)
            line += f"; qs.run (auto) on the whole circuit: {time.perf_counter() - start:.2f} s"
            line += f" ({qs.choose_backend(measured)})"
        except Exception as error:  # noqa: BLE001 - report what the simulator says
            line += f"; qs.run on the whole circuit: {str(error)[:80]}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
    wide()
