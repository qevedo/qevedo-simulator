"""Expectation values on the light cone against Pauli propagation alone;
writes results/lightcone_expectation.csv.

    cd python && maturin develop --release && cd ..
    python benchmarks/bench_lightcone.py [--rounds 5]

The circuit is IBM's 127-qubit kicked Ising circuit (Kim et al., Nature 618,
500 (2023); `library::kicked_ising` on `library::eagle_heavy_hex`, rebuilt
here in Python): each step is RX(θ_h) on every qubit, then RZZ(-π/2) on
every coupler. Two observables: Z62 (the experiment's single-qubit
magnetisation) and the mean magnetisation M = (1/127) Σ_q Z_q.

Each case runs `qevedo.simulator.expectation` two ways, Qevedo against
itself (no other tool is timed): `cone`, the default (typed light cone, a
state vector on cones of at most 24 qubits, Pauli propagation for the rest),
and `pauliprop`, `max_cone_qubits=0` (Pauli propagation on the whole
circuit, the behaviour before 0.1.30). Both use the default truncation
threshold 1e-5. `error` is |value - exact|, where `exact` is the cone's
value when every term went to a state vector (exact up to rounding), else
empty. One warm-up, then `--rounds` interleaved rounds on all threads and
on one; median, minimum and maximum time.
"""

import argparse
import csv
import math
import os
import re
import statistics
from pathlib import Path

import qevedo.simulator as qs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def eagle_heavy_hex():
    """The 144 couplers of a 127-qubit Eagle chip, as `library::eagle_heavy_hex`."""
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


def kicked_ising(steps, theta):
    edges = eagle_heavy_hex()
    circuit = qs.Circuit(127)
    for _ in range(steps):
        for q in range(127):
            circuit.gate("rx", [q], [theta])
        for a, b in edges:
            circuit.gate("rzz", [a, b], [-math.pi / 2])
    return circuit


OBSERVABLES = {"Z62": "Z62", "M": {f"Z{q}": 1 / 127 for q in range(127)}}
# Six steps only for Z62 at θ_h ≤ 0.7: M at six steps, and Z62 at θ_h = 1.2
# (185 M strings), take Pauli propagation past this VM's 15 GB.
CASES = [(steps, theta, name) for theta in (0.4, 0.7, 1.2) for steps in (3, 4, 5) for name in OBSERVABLES]
CASES += [(6, theta, "Z62") for theta in (0.4, 0.7)]
METHODS = {"cone": 24, "pauliprop": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    version = qs.__version__ if hasattr(qs, "__version__") else ""
    if not version:
        version = re.search(r'^version = "(.*)"', (ROOT / "python" / "Cargo.toml").read_text(), re.M).group(1)
    threads_all = os.cpu_count()
    circuits = {(s, t): kicked_ising(s, t) for s, t, _ in CASES}

    def run(case, method, threads):
        steps, theta, name = case
        return qs.expectation(circuits[(steps, theta)], OBSERVABLES[name], max_cone_qubits=METHODS[method],
                              threads=threads)

    keys = [(case, method, threads) for case in CASES for method in METHODS for threads in (threads_all, 1)]
    for key in keys:
        run(*key)  # warm-up
    times = {key: [] for key in keys}
    first = {}
    for _ in range(args.rounds):
        for key in keys:
            result = run(*key)
            times[key].append(result.seconds)
            first.setdefault(key, result)
        print("round done", flush=True)

    rows = []
    for (case, method, threads) in keys:
        steps, theta, name = case
        result = first[(case, method, threads)]
        cone = first[(case, "cone", threads_all)]
        exact = cone.value if cone.cone_terms == (127 if name == "M" else 1) else None
        ts = times[(case, method, threads)]
        rows.append(dict(
            simulator="qvd", version=version, qubits=127, steps=steps, theta_h=theta, observable=name,
            method=method, threads=threads, value=f"{result.value:.12f}",
            exact="" if exact is None else f"{exact:.12f}",
            error="" if exact is None else f"{abs(result.value - exact):.2e}",
            truncated_one_norm=f"{result.truncated_one_norm:.2e}", cone_terms=result.cone_terms,
            cone_qubits=result.cone_qubits, peak_terms=result.peak_terms,
            median_s=f"{statistics.median(ts):.4f}", min_s=f"{min(ts):.4f}", max_s=f"{max(ts):.4f}",
            rounds=args.rounds,
        ))
        print(rows[-1], flush=True)
    out = HERE / "results" / "lightcone_expectation.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
