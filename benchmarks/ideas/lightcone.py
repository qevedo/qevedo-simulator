"""Idea: exact expectation values on the observable's light cone.

    pip install qevedo-simulator qevedo-compiler qiskit
    python benchmarks/ideas/lightcone.py

<0|U† O U|0> only depends on the gates in the backward light cone of O. A
state-vector run on the cone's qubits alone is exact, with no truncation,
however many qubits the whole circuit has.

Two cones are compared:

- geometric: a gate is kept when it touches a qubit already in the cone,
  and then all its qubits join;
- commuting: each cone qubit also carries which Paulis the propagated
  observable can have there (a subset of X, Y, Z). A gate that commutes
  with every such operator is dropped and the cone does not grow: a
  diagonal gate (rz, rzz, cz, cp) where only Z can be, an X rotation where
  only X can be. A diagonal gate that is kept mixes X and Y where they
  are and can leave only a Z on its other qubits (an X rotation likewise,
  with X); any other gate makes all its qubits "anything".

The circuit is the kicked Ising model of Kim et al. (Nature 618, 500, 2023)
on IBM's 127-qubit heavy-hex layout (QCC's ibm_sherbrooke profile): each
step is rx(θ) on every qubit, then rzz(-π/2) on every coupled pair. The
cone's value is checked against Qevedo's Pauli propagation and, on small
random circuits, against the full state vector. This is a prototype of the
idea in Python, not the simulator's implementation.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import SparsePauliOp, Statevector

import qevedo.simulator as qs
from qevedo.compiler import get_device

X, Y, Z = 1, 2, 4
ANY = X | Y | Z
DIAGONAL = {"rz", "p", "z", "s", "sdg", "t", "tdg", "rzz", "cz", "cp", "crz", "ccz", "u1"}
X_LIKE = {"rx", "x", "sx", "sxdg", "rxx"}
MAX_QUBITS = 26


def cone(circuit: QuantumCircuit, observable: dict[int, str], commuting: bool):
    """The gates of `circuit` (as indices into its data) that <O> depends on,
    and the qubits they act on, walking back from the observable."""
    kinds = {q: {"X": X, "Y": Y, "Z": Z}[p] for q, p in observable.items()}
    kept = []
    index = {bit: i for i, bit in enumerate(circuit.qubits)}
    for position in range(len(circuit.data) - 1, -1, -1):
        item = circuit.data[position]
        qubits = [index[q] for q in item.qubits]
        if not any(q in kinds for q in qubits):
            continue
        name = item.operation.name
        present = [kinds.get(q, 0) for q in qubits]
        if commuting and name in DIAGONAL:
            # Diagonal gates commute with Z: where only Z can be, nothing
            # happens. Elsewhere X and Y mix, and the gate's other qubits
            # can pick up a Z, nothing else.
            if all(k | Z == Z for k in present):
                continue
            kept.append(position)
            for q, k in zip(qubits, present):
                kinds[q] = k | (X | Y if k & (X | Y) else Z)
            continue
        if commuting and name in X_LIKE:
            if all(k | X == X for k in present):
                continue
            kept.append(position)
            for q, k in zip(qubits, present):
                kinds[q] = k | (Y | Z if k & (Y | Z) else X)
            continue
        kept.append(position)
        for q in qubits:
            kinds[q] = ANY
    kept.reverse()
    return kept, sorted(kinds)


def reduced(circuit: QuantumCircuit, kept: list[int], qubits: list[int]) -> QuantumCircuit:
    place = {q: i for i, q in enumerate(qubits)}
    index = {bit: i for i, bit in enumerate(circuit.qubits)}
    out = QuantumCircuit(len(qubits))
    for position in kept:
        item = circuit.data[position]
        out.append(item.operation, [place[index[q]] for q in item.qubits])
    return out


def expectation(circuit: QuantumCircuit, observable: dict[int, str], commuting: bool = True):
    """(value, cone qubits, gates kept), exactly, on the cone's qubits."""
    kept, qubits = cone(circuit, observable, commuting)
    if len(qubits) > MAX_QUBITS:
        return None, len(qubits), len(kept)
    small = reduced(circuit, kept, qubits)
    place = {q: i for i, q in enumerate(qubits)}
    state = np.asarray(qs.statevector(small))
    label = ["I"] * len(qubits)
    for q, p in observable.items():
        label[len(qubits) - 1 - place[q]] = p
    value = Statevector(state).expectation_value(SparsePauliOp("".join(label)))
    return float(np.real(value)), len(qubits), len(kept)


def kicked_ising(edges, qubits: int, steps: int, theta: float) -> QuantumCircuit:
    circuit = QuantumCircuit(qubits)
    for _ in range(steps):
        for q in range(qubits):
            circuit.rx(theta, q)
        for a, b in edges:
            circuit.rzz(-np.pi / 2, a, b)
    return circuit


def main() -> None:
    # Exactness on small random circuits, against the whole state vector.
    worst = 0.0
    for seed in range(40):
        circuit = random_circuit(8, 5, max_operands=2, seed=seed)
        rng = np.random.default_rng(seed)
        observable = {int(q): "XYZ"[rng.integers(3)] for q in rng.choice(8, 2, replace=False)}
        label = ["I"] * 8
        for q, p in observable.items():
            label[7 - q] = p
        exact = float(np.real(Statevector(circuit).expectation_value(SparsePauliOp("".join(label)))))
        for commuting in (False, True):
            value, _, _ = expectation(circuit, observable, commuting)
            worst = max(worst, abs(value - exact))
    print(f"40 random circuits, both cones: largest error {worst:.1e}")
    assert worst < 1e-9

    device = get_device("ibm_sherbrooke")
    edges = sorted({tuple(sorted(e)) for e in device.edges})
    rows = []
    for steps in range(1, 11):
        circuit = kicked_ising(edges, device.qubits, steps, 0.7)
        row = {"steps": steps, "gates": len(circuit.data)}
        for label, commuting in (("geometric", False), ("commuting", True)):
            start = time.perf_counter()
            value, width, kept = expectation(circuit, {62: "Z"}, commuting)
            row[f"{label}_qubits"] = width
            row[f"{label}_gates"] = kept
            row[f"{label}_value"] = "" if value is None else f"{value:.12f}"
            row[f"{label}_seconds"] = "" if value is None else f"{time.perf_counter() - start:.3f}"
        start = time.perf_counter()
        result = qs.expectation(circuit, "Z62")
        row["pauliprop_seconds"] = f"{time.perf_counter() - start:.3f}"
        row["pauliprop_value"] = f"{result.value:.12f}"
        row["pauliprop_truncated"] = f"{result.truncated_one_norm:.1e}"
        row["pauliprop_peak_terms"] = result.peak_terms
        if row["commuting_value"]:
            assert abs(float(row["commuting_value"]) - result.value) < 1e-6, row
        rows.append(row)
        print(row, flush=True)
    path = Path(__file__).parent / "results" / "lightcone.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
