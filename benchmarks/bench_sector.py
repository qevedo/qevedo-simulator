"""The number-sector backend against the simulator's other backends on
circuits that keep the number of 1s; writes results/sector.csv.

    cd python && maturin develop --release && cd ..
    python benchmarks/bench_sector.py [--rounds 5]

Qevedo against itself: no other tool is timed. Two families of circuits,
1,000 shots, every qubit measured:

- `hopping`: the circuits of `ideas/number_sector.py` (X on `k` random
  qubits, then 10 layers of random disjoint pairs, each with
  `rxx(a) ryy(a) rzz(b)`); no geometry an MPS could use.
- `heisenberg`: Qiskit's own construction, a `PauliEvolutionGate` of the
  XXZ chain `Σ X_i X_i+1 + Y_i Y_i+1 + 0.5 Z_i Z_i+1` for time 2 with
  `LieTrotter(reps=10)`, from `k` ones spread evenly. A 1D chain, which
  suits the MPS.

Backends: `number_sector`; `statevector` (single precision, the default)
where 2^n fits; `mps` (default bond dimension 256, with its estimated
fidelity) where the state vector does not, stopped after `--limit`
seconds. `auto_backend` is what `backend="auto"` chose. On 4 threads and
on 1 (the state vector on one thread only up to 24 qubits). Each
(case, backend, threads) runs in a fresh process: the circuit is converted
from Qiskit before the clock starts, one warm-up call, then the timed call;
rounds interleave the backends, and the median, minimum and maximum over
`--rounds` rounds are written. Correctness: every sector sample has `k`
ones, and up to 20 qubits `tvd` is the total variation distance between
200,000 sector shots and the exact distribution of the double-precision
state vector (sampling alone gives about 0.5 sqrt(states / shots)).
"""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

CHILD = r"""
import json, math, sys, time
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import LieTrotter
import qevedo.simulator as qs
from qevedo.simulator.qiskit import from_qiskit

def hopping(n, k, layers=10):
    rng = np.random.default_rng(100 + n + k)
    c = QuantumCircuit(n)
    c.x(sorted(rng.choice(n, k, replace=False).tolist()))
    for _ in range(layers):
        order = rng.permutation(n)
        for a, b in zip(order[0::2], order[1::2]):
            a, b = int(a), int(b)
            hop, phase = rng.uniform(0.2, 1.4), rng.uniform(-1, 1)
            c.rxx(hop, a, b)
            c.ryy(hop, a, b)
            c.rzz(phase, a, b)
    return c

def heisenberg(n, k):
    terms = [(p, [i, i + 1], 1.0 if p != "ZZ" else 0.5) for i in range(n - 1) for p in ("XX", "YY", "ZZ")]
    c = QuantumCircuit(n)
    c.x([round((j + 0.5) * n / k - 0.5) for j in range(k)])
    c.append(PauliEvolutionGate(SparsePauliOp.from_sparse_list(terms, n), time=2.0, synthesis=LieTrotter(reps=10)), range(n))
    return c

family, n, k, backend, threads, what = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
qc = (hopping if family == "hopping" else heisenberg)(n, k)
unitary = from_qiskit(qc)[0]
qc.measure_all()
circuit = from_qiskit(qc)[0]
if what == "auto":
    print(json.dumps(qs.choose_backend(circuit)))
elif what == "tvd":
    counts = qs.run(circuit, shots=200000, seed=3, threads=threads, backend="number_sector").counts
    state = np.asarray(qs.statevector(unitary))
    exact = np.abs(state) ** 2
    tvd = 0.5 * sum(abs(counts.get(format(i, f"0{n}b"), 0) / 200000 - p) for i, p in enumerate(exact) if p > 1e-15 or format(i, f"0{n}b") in counts)
    print(json.dumps(tvd))
else:
    qs.run(circuit, shots=1000, seed=1, threads=threads, backend=backend)
    start = time.perf_counter()
    result = qs.run(circuit, shots=1000, seed=2, threads=threads, backend=backend)
    seconds = time.perf_counter() - start
    ones_ok = all(key.count("1") == k for key in result.counts)
    print(json.dumps([seconds, result.backend, result.fidelity, ones_ok, result.gates]))
"""

CASES = [
    ("hopping", 10, 5),
    ("hopping", 12, 6),
    ("hopping", 14, 7),
    ("hopping", 16, 8),
    ("hopping", 18, 9),
    ("hopping", 20, 4),
    ("hopping", 20, 10),
    ("hopping", 22, 11),
    ("hopping", 24, 3),
    ("hopping", 24, 6),
    ("hopping", 24, 12),
    ("hopping", 26, 13),
    ("hopping", 32, 4),
    ("hopping", 40, 4),
    ("hopping", 48, 3),
    ("heisenberg", 10, 5),
    ("heisenberg", 12, 6),
    ("heisenberg", 14, 7),
    ("heisenberg", 16, 8),
    ("heisenberg", 18, 9),
    ("heisenberg", 20, 10),
    ("heisenberg", 22, 11),
    ("heisenberg", 24, 4),
    ("heisenberg", 24, 12),
    ("heisenberg", 40, 4),
    ("heisenberg", 48, 3),
    ("heisenberg", 48, 4),
    ("heisenberg", 40, 6),
]


def child(args, family, n, k, backend, threads, what, timeout=None):
    try:
        done = subprocess.run(
            [sys.executable, "-c", CHILD, family, str(n), str(k), backend, str(threads), what],
            capture_output=True, text=True, timeout=timeout, check=True, cwd="/",
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return None
    return json.loads(done.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--limit", type=float, default=120.0)
    parser.add_argument("--out", default=str(HERE / "results" / "sector.csv"))
    args = parser.parse_args()
    rows = []
    for family, n, k in CASES:
        auto = child(args, family, n, k, "auto", 4, "auto")
        tvd = child(args, family, n, k, "number_sector", 4, "tvd") if n <= 20 else None
        for threads in (4, 1):
            backends = ["number_sector"]
            if n <= (26 if threads == 4 else 24):
                backends.append("statevector")
            elif n > 26:
                backends.append("mps")
            times = {b: [] for b in backends}
            info = {}
            stopped = set()
            for _ in range(args.rounds):
                for backend in backends:
                    if backend in stopped:
                        continue
                    out = child(args, family, n, k, backend, threads, "run", args.limit)
                    if out is None:
                        stopped.add(backend)
                        continue
                    times[backend].append(out[0])
                    info[backend] = out
            for backend in backends:
                t = times[backend]
                row = {
                    "family": family,
                    "qubits": n,
                    "ones": k,
                    "amplitudes_full": 2**n,
                    "amplitudes_sector": math.comb(n, k),
                    "auto_backend": auto,
                    "backend": backend,
                    "threads": threads,
                    "gates": info[backend][4] if backend in info else "",
                    "median_s": f"{statistics.median(t):.4f}" if t else "",
                    "min_s": f"{min(t):.4f}" if t else "",
                    "max_s": f"{max(t):.4f}" if t else "",
                    "runs": len(t),
                    "stopped_after_s": args.limit if backend in stopped else "",
                    "mps_fidelity": info[backend][2] if backend == "mps" and backend in info else "",
                    "every_sample_has_k_ones": info[backend][3] if backend in info else "",
                    "sector_tvd_200k_shots": f"{tvd:.5f}" if tvd is not None and backend == "number_sector" else "",
                }
                rows.append(row)
                print(row, flush=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
