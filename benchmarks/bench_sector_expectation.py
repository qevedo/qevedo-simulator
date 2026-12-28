"""Expectation values on the number sector: two builds against each other;
writes results/sector_expectation.csv.

    python benchmarks/bench_sector_expectation.py --before /venv-a/bin/python --after /venv-b/bin/python

Written for 0.1.33, whose `expectation` (and so the Qiskit estimator and
the PennyLane device) reads circuits that keep the number of 1s off their
number sector (`src/lightcone.rs` `sector_value`, `SectorState::expectation`
in `src/sector.rs`). Qevedo against itself: no other tool is timed.

Cases that keep the number (the gain), as Qiskit circuits converted by
`expectation` itself, as the estimator does:

- `heisenberg`: Qiskit's `PauliEvolutionGate` of the XXZ chain
  `Σ X_i X_i+1 + Y_i Y_i+1 + 0.5 Z_i Z_i+1` for time 2 with
  `LieTrotter(reps=10)` from `k` ones spread evenly (the circuits of
  `bench_sector.py`); observable: that Hamiltonian (the energy, `3(n-1)`
  terms).
- `hopping`: `bench_sector.py`'s random-pair hopping (10 layers of
  `rxx(a) ryy(a) rzz(b)` on random disjoint pairs from `k` random ones);
  observable: the chain's `XX + YY + ZZ` on every neighbour pair plus
  `0.1 q Z_q`.

Cases that do not (the cost of asking): the 127-qubit kicked Ising circuit
of `bench_lightcone.py` (θ_h = 0.7, 3-5 steps, `Z62` and the mean
magnetisation `M`), and a 20-qubit random circuit (`h` layer, then 8
layers of `rx`, `rz`, `cx` ladders) with 20 local terms.

Every call uses the defaults (`max_cone_qubits=24`, threshold 1e-5). Each
(case, build, threads) runs in a fresh process: the circuit is built
before the clock starts, one warm-up call, then the timed call, measured
around the whole `expectation` call (conversion from Qiskit included, the
same on both sides); a process gets `--limit` seconds and 12 GB of
address space, else the row records `timeout` (or `memory`) and that
build is not run again on the case. Builds alternate within each round,
for `--rounds` rounds; median, minimum and maximum written, on 4 threads
and on 1. `exact` is the state vector's value (`qs.statevector`, double
precision, through NumPy) up to 24 qubits, else the sector's value
(checked against the dense reference in `tests/sector.rs` at up to 16
qubits); `error` is |value - exact|.
"""

import argparse
import csv
import json
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

CHILD = r"""
import json, math, random, resource, sys, time
resource.setrlimit(resource.RLIMIT_AS, (12 << 30, 12 << 30))
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import LieTrotter
import qevedo.simulator as qs

def chain(n):
    return [(p, [i, i + 1], 1.0 if p != "ZZ" else 0.5) for i in range(n - 1) for p in ("XX", "YY", "ZZ")]

def heisenberg(n, k):
    c = QuantumCircuit(n)
    c.x([round((j + 0.5) * n / k - 0.5) for j in range(k)])
    h = SparsePauliOp.from_sparse_list(chain(n), n)
    c.append(PauliEvolutionGate(h, time=2.0, synthesis=LieTrotter(reps=10)), range(n))
    return c, h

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
    terms = [(p, [i, i + 1], 1.0) for i in range(n - 1) for p in ("XX", "YY", "ZZ")]
    terms += [("Z", [q], 0.1 * q) for q in range(n)]
    return c, SparsePauliOp.from_sparse_list(terms, n)

def eagle_heavy_hex():
    rows = [(0, 14), (0, 15), (0, 15), (0, 15), (0, 15), (0, 15), (1, 14)]
    edges, starts, nxt = [], [], 0
    for r, (first, length) in enumerate(rows):
        starts.append(nxt)
        edges += [(q, q + 1) for q in range(nxt, nxt + length - 1)]
        nxt += length
        if r + 1 < len(rows):
            below_start, below_first = nxt + 4, rows[r + 1][0]
            for b in range(4):
                col = 4 * b + 2 * (r % 2)
                edges.append((starts[r] + col - first, nxt + b))
                edges.append((nxt + b, below_start + col - below_first))
            nxt += 4
    return edges

def kicked_ising(steps, name):
    c = qs.Circuit(127)
    for _ in range(steps):
        for q in range(127):
            c.gate("rx", [q], [0.7])
        for a, b in eagle_heavy_hex():
            c.gate("rzz", [a, b], [-math.pi / 2])
    return c, ("Z62" if name == "Z62" else {f"Z{q}": 1 / 127 for q in range(127)})

def random_circuit(n):
    rng = random.Random(7)
    c = qs.Circuit(n)
    for q in range(n):
        c.h(q)
    for _ in range(8):
        for q in range(n):
            c.rx(rng.uniform(0, 3), q).rz(rng.uniform(0, 3), q)
        for q in range(0, n - 1, 2):
            c.cx(q, q + 1)
    return c, SparsePauliOp.from_sparse_list([("ZZ", [q, (q + 1) % n], 0.05) for q in range(n)], n)

def build(family, n, k):
    if family == "heisenberg":
        return heisenberg(n, k)
    if family == "hopping":
        return hopping(n, k)
    if family == "kicked_ising":
        return kicked_ising(n, k)
    return random_circuit(n)

family, n, k, threads, what = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
k = int(k) if k.isdigit() else k
circuit, observable = build(family, n, k)
if what == "exact":
    qc = circuit.decompose() if isinstance(circuit, QuantumCircuit) else circuit
    from qevedo.simulator.qiskit import from_qiskit
    c = from_qiskit(qc)[0] if isinstance(qc, QuantumCircuit) else qc
    state = np.asarray(qs.statevector(c), dtype=complex)
    total = 0.0
    for label, coeff in observable.to_list():
        out = state.reshape([2] * n)
        for q, p in enumerate(reversed(label)):
            if p == "I":
                continue
            m = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}[p]
            out = np.moveaxis(np.tensordot(m, out, axes=([1], [n - 1 - q])), 0, n - 1 - q)
        total += (coeff * np.vdot(state, out.reshape(-1))).real
    print(json.dumps(total))
else:
    qs.expectation(circuit, observable, threads=threads)
    start = time.perf_counter()
    r = qs.expectation(circuit, observable, threads=threads)
    seconds = time.perf_counter() - start
    print(json.dumps([seconds, r.value, r.truncated_one_norm, getattr(r, "sector_states", 0), r.cone_terms,
                      r.cone_qubits, r.peak_terms, qs.__version__ if hasattr(qs, "__version__") else ""]))
"""

CASES = [
    ("heisenberg", 16, "8"),
    ("heisenberg", 20, "10"),
    ("heisenberg", 24, "4"),
    ("heisenberg", 24, "12"),
    ("heisenberg", 32, "4"),
    ("heisenberg", 40, "4"),
    ("heisenberg", 48, "3"),
    ("hopping", 16, "8"),
    ("hopping", 20, "10"),
    ("hopping", 24, "4"),
    ("hopping", 24, "12"),
    ("hopping", 32, "4"),
    ("hopping", 40, "4"),
    ("hopping", 48, "3"),
    ("kicked_ising", 3, "Z62"),
    ("kicked_ising", 4, "Z62"),
    ("kicked_ising", 5, "Z62"),
    ("kicked_ising", 3, "M"),
    ("kicked_ising", 4, "M"),
    ("kicked_ising", 5, "M"),
    ("random", 20, "-"),
]


def child(python, case, threads, what, limit):
    family, n, k = case
    try:
        done = subprocess.run(
            [python, "-c", CHILD, family, str(n), k, str(threads), what],
            capture_output=True, text=True, timeout=limit, cwd="/",
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return "timeout"
    if done.returncode != 0:
        return "memory" if "MemoryError" in done.stderr or "memory" in done.stderr.lower() else "error"
    return json.loads(done.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--limit", type=float, default=120.0)
    parser.add_argument("--threads", type=int, nargs="*", default=[4, 1])
    parser.add_argument("--cases", nargs="*", help="family:n:k, a subset")
    parser.add_argument("--out", default=str(HERE / "results" / "sector_expectation.csv"))
    args = parser.parse_args()
    cases = [c for c in CASES if not args.cases or f"{c[0]}:{c[1]}:{c[2]}" in args.cases]
    builds = {"before": args.before, "after": args.after}
    keys = [(case, build, t) for case in cases for t in args.threads for build in builds]
    runs = {key: [] for key in keys}
    failed = {}
    for r in range(args.rounds):
        for key in keys:
            case, build, t = key
            if key in failed:
                continue
            out = child(builds[build], case, t, "time", args.limit)
            if isinstance(out, str):
                failed[key] = out
            else:
                runs[key].append(out)
            print(r, key, out if isinstance(out, str) else out[:4], flush=True)
    exact = {}
    for case in cases:
        family, n, _ = case
        if family in ("heisenberg", "hopping", "random") and n <= 24:
            exact[case] = child(args.after, case, 4, "exact", None)
        else:
            after = runs[(case, "after", args.threads[0])]
            if after and after[0][3] > 0:
                exact[case] = after[0][1]
    rows = []
    for key in keys:
        case, build, t = key
        family, n, k = case
        got = runs[key]
        times = [g[0] for g in got]
        first = got[0] if got else None
        e = exact.get(case)
        rows.append(dict(
            simulator="qvd", build=build, version=first[7] if first else "", family=family, n=n, k=k,
            threads=t, median_s=f"{statistics.median(times):.4f}" if times else failed.get(key, ""),
            min_s=f"{min(times):.4f}" if times else "", max_s=f"{max(times):.4f}" if times else "",
            runs=len(times), value=f"{first[1]:.12f}" if first else "",
            exact="" if e is None or isinstance(e, str) else f"{e:.12f}",
            error=f"{abs(first[1] - e):.2e}" if first and isinstance(e, float) else "",
            truncated_one_norm=f"{first[2]:.2e}" if first else "", sector_states=first[3] if first else "",
            cone_terms=first[4] if first else "", cone_qubits=first[5] if first else "",
            peak_terms=first[6] if first else "",
        ))  # fmt: skip
        print(rows[-1], flush=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
