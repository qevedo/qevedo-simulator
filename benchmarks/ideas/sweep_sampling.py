"""Idea: exact samples of a wide, shallow circuit without its full state.

    python benchmarks/ideas/sweep_sampling.py

A qubit can be measured as soon as its last gate has run, and it need not
exist before its first. So a sample can be drawn by sweeping over the
circuit: pick a qubit, run only the gates it still depends on (and the
gates those depend on), measure it, drop it from the state, pick the
next. The state then holds the qubits that have started and not
finished, a band across the circuit, never all of them. Every bit is
drawn from its exact conditional distribution, so the samples are exact.

The price is one pass per shot, and the band's width decides everything:
it grows with depth. This script measures the width (no simulation
needed for that) for the kicked Ising circuit on IBM's 127-qubit
heavy-hex layout at 1 to 6 steps, draws shots where the band fits a small
state, checks the method on small circuits against the full state (the
product of the conditionals of each sample must be its exact
probability), and writes results/sweep_sampling.csv. A prototype in
NumPy, one shot per pass.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Operator, Statevector

import qevedo.simulator as qs
from qevedo.compiler import get_device

HERE = Path(__file__).parent
MAX_BAND = 22  # qubits simulated at once, at most


def gates_of(circuit: QuantumCircuit):
    out = []
    for item in circuit.data:
        qubits = tuple(circuit.find_bit(q).index for q in item.qubits)
        matrix = Operator(item.operation).data
        # Qiskit's matrix has its first qubit as the last tensor index.
        k = len(qubits)
        tensor = matrix.reshape((2,) * (2 * k))
        perm = list(range(k - 1, -1, -1)) + list(range(2 * k - 1, k - 1, -1))
        out.append((qubits, tensor.transpose(perm)))
    return out


def without_diagonal_tail(gates):
    """The gates without the diagonal ones that only diagonal gates follow
    on their qubits: before a measurement of every qubit they change no
    probability."""
    blocked: set[int] = set()
    keep = [True] * len(gates)
    for index in range(len(gates) - 1, -1, -1):
        wires, tensor = gates[index]
        k = len(wires)
        matrix = tensor.reshape(2**k, 2**k)
        diagonal = np.allclose(matrix, np.diag(np.diag(matrix)))
        if diagonal and not blocked & set(wires):
            keep[index] = False
        else:
            blocked.update(wires)
    return [gate for gate, kept in zip(gates, keep) if kept]


class Sweep:
    """The order of the gates for a given order of the qubits."""

    def __init__(self, gates, qubits: int):
        self.gates = gates
        self.qubits = qubits
        self.on = [[] for _ in range(qubits)]
        for index, (wires, _) in enumerate(gates):
            for q in wires:
                self.on[q].append(index)

    def schedule(self, order):
        """Yields ("gate", index) and ("measure", qubit)."""
        done = [False] * len(self.gates)
        position = [0] * self.qubits

        def run(index):
            stack = [index]
            while stack:
                top = stack[-1]
                if done[top]:
                    stack.pop()
                    continue
                waiting = False
                for q in self.gates[top][0]:
                    earlier = self.on[q][position[q]]
                    if earlier != top:
                        stack.append(earlier)
                        waiting = True
                if waiting:
                    continue
                done[top] = True
                for q in self.gates[top][0]:
                    position[q] += 1
                stack.pop()
                yield top

        for q in order:
            while position[q] < len(self.on[q]):
                for index in run(self.on[q][position[q]]):
                    yield "gate", index
            yield "measure", q

    def width(self, order) -> int:
        """The most qubits alive at once."""
        alive: set[int] = set()
        peak = 0
        for kind, what in self.schedule(order):
            if kind == "gate":
                alive.update(self.gates[what][0])
                peak = max(peak, len(alive))
            else:
                alive.discard(what)
        return peak

    def sample(self, order, rng):
        """(bits, probability of exactly these bits, peak width)."""
        state = np.ones((), dtype=np.complex128)
        axes: list[int] = []
        bits = [0] * self.qubits
        probability = 1.0
        peak = 0
        for kind, what in self.schedule(order):
            if kind == "gate":
                wires, tensor = self.gates[what]
                for q in wires:
                    if q not in axes:
                        fresh = np.zeros(state.shape + (2,), dtype=np.complex128)
                        fresh[..., 0] = state
                        state = fresh
                        axes.append(q)
                peak = max(peak, len(axes))
                where = [axes.index(q) for q in wires]
                k = len(wires)
                state = np.tensordot(tensor, state, axes=(list(range(k, 2 * k)), where))
                state = np.moveaxis(state, list(range(k)), where)
            else:
                if what not in axes:  # a qubit no gate touched
                    continue
                at = axes.index(what)
                zero = np.take(state, 0, axis=at)
                p0 = float(np.vdot(zero, zero).real)
                total = float(np.vdot(state, state).real)
                p0 /= total
                bit = int(rng.random() >= p0)
                p = p0 if bit == 0 else 1.0 - p0
                state = zero if bit == 0 else np.take(state, 1, axis=at)
                state = state / np.sqrt(p * total)
                axes.pop(at)
                bits[what] = bit
                probability *= p
        return bits, probability, peak


def breadth_first(neighbours, start):
    order, seen, queue = [], {start}, [start]
    while queue:
        q = queue.pop(0)
        order.append(q)
        for other in sorted(neighbours[q]):
            if other not in seen:
                seen.add(other)
                queue.append(other)
    return order


def greedy(sweep: Sweep, qubits: int, start: int):
    """Finish next the qubit that leaves the fewest alive."""
    position = [0] * qubits
    alive: set[int] = set()
    finished: set[int] = set()
    order = []

    def needed(q):
        """Gates still to run before q can be measured, as positions per qubit."""
        upto = {q: len(sweep.on[q])}
        stack = [q]
        while stack:
            a = stack.pop()
            for index in sweep.on[a][position[a] : upto[a]]:
                for b in sweep.gates[index][0]:
                    reach = sweep.on[b].index(index) + 1
                    if reach > upto.get(b, position[b]):
                        upto[b] = reach
                        stack.append(b)
        return upto

    while len(order) < qubits:
        if not order:
            choice, plan = start, needed(start)
        else:
            candidates = (alive - finished) or (set(range(qubits)) - finished)
            best = None
            for q in sorted(candidates):
                upto = needed(q)
                touched = {b for b, reach in upto.items() if reach > position[b]}
                size = len((alive | touched) - {q})
                if best is None or size < best[0]:
                    best = (size, q, upto)
            _, choice, plan = best
        for b, reach in plan.items():
            if reach > position[b]:
                position[b] = reach
                alive.add(b)
        alive.discard(choice)
        finished.add(choice)
        order.append(choice)
    return order


def best_order(sweep: Sweep, qubits: int):
    """The narrowest of the breadth-first orders from every qubit and of a
    few greedy ones."""
    neighbours = [set() for _ in range(qubits)]
    for wires, _ in sweep.gates:
        for a in wires:
            neighbours[a].update(set(wires) - {a})
    best = None
    for start in range(qubits):
        order = breadth_first(neighbours, start)
        order += [q for q in range(qubits) if q not in order]
        width = sweep.width(order)
        if best is None or width < best[0]:
            best = (width, order)
    for start in sorted({0, qubits // 2, qubits - 1, best[1][0]}):
        order = greedy(sweep, qubits, start)
        width = sweep.width(order)
        if width < best[0]:
            best = (width, order)
    return best


def kicked_ising(edges, qubits: int, steps: int, theta: float) -> QuantumCircuit:
    circuit = QuantumCircuit(qubits)
    for _ in range(steps):
        for q in range(qubits):
            circuit.rx(theta, q)
        for a, b in edges:
            circuit.rzz(-np.pi / 2, a, b)
    return circuit


QEVEDO_LIMIT = 120


def qevedo_run(steps: int) -> dict:
    """The simulator's own run, in a process that can be stopped."""
    code = (
        "import sys, time, json; sys.path.insert(0, sys.argv[1]);"
        "import sweep_sampling as s, qevedo.simulator as qs;"
        "d = s.get_device('ibm_sherbrooke');"
        "e = sorted({(min(a, b), max(a, b)) for a, b in d.edges});"
        "c = s.kicked_ising(e, d.qubits, int(sys.argv[2]), 0.7); c.measure_all();"
        "t = time.perf_counter(); r = qs.run(c, shots=100, seed=1, threads=4);"
        "print(json.dumps([r.backend, time.perf_counter() - t, getattr(r, 'fidelity', None)]))"
    )
    try:
        done = subprocess.run(
            [sys.executable, "-c", code, str(HERE), str(steps)],
            capture_output=True, text=True, timeout=QEVEDO_LIMIT, check=True,
        )  # fmt: skip
        backend, seconds, fidelity = json.loads(done.stdout.strip().splitlines()[-1])
        return {
            "qevedo_backend": backend,
            "qevedo_seconds_100_shots": round(seconds, 3),
            "qevedo_fidelity": fidelity,
        }
    except subprocess.TimeoutExpired:
        return {
            "qevedo_backend": f"stopped after {QEVEDO_LIMIT} s",
            "qevedo_seconds_100_shots": "",
            "qevedo_fidelity": "",
        }


def check() -> int:
    """Small circuits: each sample's probability against the full state."""
    rng = np.random.default_rng(7)
    checked = 0
    for seed in range(30):
        n = 4 + seed % 7
        circuit = random_circuit(n, 2 + seed % 5, max_operands=2, seed=seed)
        exact = Statevector(circuit).probabilities()
        for gates in (gates_of(circuit), without_diagonal_tail(gates_of(circuit))):
            sweep = Sweep(gates, n)
            orders = [list(rng.permutation(n)), best_order(sweep, n)[1]]
            for order in orders:
                for _ in range(5):
                    bits, probability, _ = sweep.sample(order, rng)
                    index = sum(bit << q for q, bit in enumerate(bits))
                    assert abs(probability - exact[index]) < 1e-10, (seed, probability)
                    checked += 1
    # And the frequencies, once: 4000 shots of one circuit.
    circuit = random_circuit(5, 4, max_operands=2, seed=99)
    sweep = Sweep(gates_of(circuit), 5)
    exact = Statevector(circuit).probabilities()
    counts = np.zeros(32)
    order = best_order(sweep, 5)[1]
    for _ in range(4000):
        bits, _, _ = sweep.sample(order, rng)
        counts[sum(bit << q for q, bit in enumerate(bits))] += 1
    assert np.abs(counts / 4000 - exact).max() < 0.03
    return checked


def main() -> None:
    print("checked", check(), "samples against the full state", flush=True)
    device = get_device("ibm_sherbrooke")
    edges = sorted({(min(a, b), max(a, b)) for a, b in device.edges})
    rng = np.random.default_rng(1)
    rows = []
    for steps in range(1, 7):
        circuit = kicked_ising(edges, device.qubits, steps, 0.7)
        whole = Sweep(gates_of(circuit), device.qubits)
        sweep = Sweep(without_diagonal_tail(whole.gates), device.qubits)
        width, order = best_order(sweep, device.qubits)
        row = {
            "qubits": device.qubits,
            "steps": steps,
            "band_qubits_every_gate": best_order(whole, device.qubits)[0],
            "band_qubits": width,
        }
        if width <= MAX_BAND:
            shots = 5
            start = time.perf_counter()
            for _ in range(shots):
                bits, probability, peak = sweep.sample(order, rng)
                assert peak == width
            row["seconds_per_shot"] = round((time.perf_counter() - start) / shots, 4)
            row["log2_probability_last_shot"] = round(float(np.log2(probability)), 2)
        else:
            row["seconds_per_shot"] = ""
            row["log2_probability_last_shot"] = ""
        # What the simulator does today with the same circuit, 100 shots,
        # on 4 threads and with two minutes at most.
        if steps <= 3:
            row.update(qevedo_run(steps))
        else:
            row.update(
                {"qevedo_backend": "not run", "qevedo_seconds_100_shots": "", "qevedo_fidelity": ""}
            )
        rows.append(row)
        print(row, flush=True)
    with (HERE / "results" / "sweep_sampling.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
