"""Idea: a conserved particle number found in the gates, and only its
sector simulated.

    python benchmarks/ideas/number_sector.py

Many circuits people bring never change the number of 1s: chemistry
ansatzes built from Givens rotations, Fermi-Hubbard and Heisenberg
evolution, quantum walks, anything made of hopping and phases. Whether a
circuit is one of them can be read off its gates: every gate (after
merging the gates on a pair into one block) must have no matrix element
between bit patterns with different numbers of 1s. If so, and the
circuit starts in a basis state with k ones, its state lives on the
C(n, k) basis states with k ones, not on 2^n.

This script detects the property, simulates in the sector with NumPy
(amplitudes indexed by the sorted list of basis states), checks the
result against the full state on small circuits, and times it beside the
Qevedo simulator's state vector and its automatic choice on circuits of
random-pair hopping (no geometry an MPS could use). It writes
results/number_sector.csv. A prototype: the sector code is NumPy, the
simulator is Rust, so the times understate what a native sector backend
would do; the amplitude counts do not.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

import qevedo.simulator as qs

HERE = Path(__file__).parent


def hopping_circuit(n: int, particles: int, layers: int, seed: int):
    """X on the first `particles` qubits, then layers of random disjoint
    pairs, each with exp(-i(a XX + a YY + b ZZ)) (hopping and interaction)."""
    rng = np.random.default_rng(seed)
    circuit = QuantumCircuit(n)
    occupied = sorted(rng.choice(n, particles, replace=False).tolist())
    circuit.x(occupied)
    blocks = []
    for _ in range(layers):
        order = rng.permutation(n)
        for a, b in zip(order[0::2], order[1::2]):
            a, b = int(a), int(b)
            hop, phase = rng.uniform(0.2, 1.4), rng.uniform(-1, 1)
            block = QuantumCircuit(2)
            block.rxx(hop, 0, 1)
            block.ryy(hop, 0, 1)
            block.rzz(phase, 0, 1)
            circuit.compose(block, [a, b], inplace=True)
            blocks.append(((a, b), Operator(block).data))
    return circuit, occupied, blocks


def conserves_number(matrix: np.ndarray) -> bool:
    size = matrix.shape[0]
    weights = np.array([i.bit_count() for i in range(size)])
    return bool(np.all(np.abs(matrix[weights[:, None] != weights[None, :]]) < 1e-12))


def sector_states(n: int, k: int) -> np.ndarray:
    """Every n-bit number with k ones, ascending."""
    out = np.fromiter(
        (sum(1 << q for q in combo) for combo in itertools.combinations(range(n), k)),
        dtype=np.int64,
        count=math.comb(n, k),
    )
    out.sort()
    return out


def simulate_sector(n: int, occupied: list[int], blocks) -> tuple[np.ndarray, np.ndarray]:
    """(basis states, amplitudes) of the circuit's state."""
    assert all(conserves_number(matrix) for _, matrix in blocks)
    states = sector_states(n, len(occupied))
    amplitudes = np.zeros(len(states), dtype=np.complex128)
    start = sum(1 << q for q in occupied)
    amplitudes[np.searchsorted(states, start)] = 1.0
    for (a, b), matrix in blocks:
        # Local pattern: bit 0 is qubit a, bit 1 is qubit b (Qiskit's order).
        bit_a = states >> a & 1
        bit_b = states >> b & 1
        new = amplitudes * np.where(
            bit_a == bit_b, np.where(bit_a == 0, matrix[0, 0], matrix[3, 3]), 0
        )
        mixed = bit_a != bit_b
        mine = np.flatnonzero(mixed)
        partner = np.searchsorted(states, states[mine] ^ (1 << a | 1 << b))
        local = (bit_a + 2 * bit_b)[mine]  # 1 or 2
        other = 3 - local
        new[mine] = matrix[local, local] * amplitudes[mine] + matrix[local, other] * amplitudes[partner]
        amplitudes = new
    return states, amplitudes


def check() -> int:
    checked = 0
    for seed in range(12):
        n = 6 + seed % 6
        k = 1 + seed % (n - 1)
        circuit, occupied, blocks = hopping_circuit(n, k, 4, seed)
        states, amplitudes = simulate_sector(n, occupied, blocks)
        full = np.zeros(2**n, dtype=np.complex128)
        full[states] = amplitudes
        exact = Statevector(circuit).data
        assert abs(np.vdot(exact, full)) > 1 - 1e-10, seed
        assert np.allclose(exact, full, atol=1e-10), seed
        checked += 1
    # A gate that does not conserve the number is seen.
    assert not conserves_number(Operator(QuantumCircuit(1).compose(_h())).data)
    return checked


def _h() -> QuantumCircuit:
    circuit = QuantumCircuit(1)
    circuit.h(0)
    return circuit


QEVEDO_LIMIT = 120


def qevedo_run(n: int, k: int, backend: str) -> dict:
    """1000 shots from the simulator, in a process that can be stopped."""
    code = (
        "import sys, time, json; sys.path.insert(0, sys.argv[1]);"
        "import number_sector as m, qevedo.simulator as qs;"
        "n, k = int(sys.argv[2]), int(sys.argv[3]);"
        "c = m.hopping_circuit(n, k, 10, 100 + n + k)[0]; c.measure_all();"
        "t = time.perf_counter();"
        "r = qs.run(c, shots=1000, seed=1, threads=4, backend=sys.argv[4]);"
        "print(json.dumps([r.backend, time.perf_counter() - t, getattr(r, 'fidelity', None)]))"
    )
    try:
        done = subprocess.run(
            [sys.executable, "-c", code, str(HERE), str(n), str(k), backend],
            capture_output=True, text=True, timeout=QEVEDO_LIMIT, check=True,
        )  # fmt: skip
        name, seconds, fidelity = json.loads(done.stdout.strip().splitlines()[-1])
        return {
            "qevedo_backend": name,
            "qevedo_seconds_1000_shots": round(seconds, 3),
            "qevedo_fidelity": fidelity,
        }
    except subprocess.TimeoutExpired:
        return {
            "qevedo_backend": f"{backend}, stopped after {QEVEDO_LIMIT} s",
            "qevedo_seconds_1000_shots": "",
            "qevedo_fidelity": "",
        }


def timed(function, repeats: int = 3):
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        best = min(best, time.perf_counter() - start)
    return best, result


def main() -> None:
    print("checked", check(), "circuits against the full state", flush=True)
    rows = []
    for n, k in [(16, 8), (20, 10), (20, 4), (24, 12), (24, 6), (24, 3), (32, 4), (40, 4), (48, 3)]:
        circuit, occupied, blocks = hopping_circuit(n, k, 10, 100 + n + k)
        seconds, (states, amplitudes) = timed(lambda: simulate_sector(n, occupied, blocks))
        row = {
            "qubits": n,
            "particles": k,
            "amplitudes_full": 2**n,
            "amplitudes_sector": len(states),
            "sector_numpy_seconds": round(seconds, 4),
        }
        assert abs(np.vdot(amplitudes, amplitudes).real - 1) < 1e-9
        if n <= 24:
            full_seconds, state = timed(lambda: np.asarray(qs.statevector(circuit)))
            overlap = abs(np.vdot(state[states], amplitudes))
            assert overlap > 1 - 1e-4, (n, k, overlap)
            row["qevedo_statevector_seconds"] = round(full_seconds, 4)
        else:
            row["qevedo_statevector_seconds"] = ""
        # The simulator's own choice up to 24 qubits; above, its MPS (the
        # state vector would need 2^n amplitudes), on 4 threads and with
        # two minutes at most.
        row.update(qevedo_run(n, k, "auto" if n <= 24 else "mps"))
        rows.append(row)
        print(row, flush=True)
    with (HERE / "results" / "number_sector.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
