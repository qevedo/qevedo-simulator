"""Sweep sampling of IBM's 127-qubit kicked Ising circuit; writes
results/sweep.csv.

    cd python && maturin develop --release && cd ..
    python benchmarks/bench_sweep.py [--rounds 5]

The circuit is `bench_lightcone.py`'s (Kim et al., Nature 618, 500 (2023)):
each step is RX(θ_h) on every qubit of a 127-qubit Eagle heavy hex, then
RZZ(-π/2) on every coupler, θ_h = 0.7, every qubit measured at the end.
Qevedo against itself, no other tool timed:

- `sweep` (`backend="sweep"`, 0.1.34): the band (most qubits alive at once)
  and the time for a shot sweep (10, 100, 1,000 shots where they finish in
  reasonable time), on all threads and on one. The one-off cost (planning:
  diagonal tail, order search, slots, fusion) is timed apart as a
  zero-shot run. One warm-up, then `--rounds` interleaved rounds; median,
  minimum and maximum of the wall time of `run` (conversion, plan,
  sampling and counts).
- `auto` (what `run` chose before: the MPS here, approximate, with its
  estimated fidelity), 100 shots on all threads, one round, in a process
  stopped after 120 s.

Correctness on the whole output: from the 1,000-shot sweep sample (or the
largest one run), the mean of Z on every qubit against its exact value
from `qevedo.simulator.expectation` (a light cone on a state vector, exact
to these depths); `worst_sigma` is the largest |mean - exact| in standard
errors over the 127 qubits, and the 127 means of Z are also summed into
the magnetisation.
"""

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import qevedo.simulator as qs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from bench_lightcone import kicked_ising  # noqa: E402

THETA = 0.7
# Shots per step count: a band of 24 takes seconds a shot.
SHOTS = {1: (10, 100, 1000), 2: (10, 100, 1000), 3: (10, 100, 1000), 4: (10, 100, 1000), 5: (4, 10)}
AUTO_STEPS = (1, 2, 3)
AUTO_LIMIT = 120


def measured(steps):
    circuit = kicked_ising(steps, THETA)
    circuit.measure_all()
    return circuit


def auto_run(steps):
    code = (
        "import sys, json, time; sys.path.insert(0, sys.argv[1]);"
        "import bench_sweep as b, qevedo.simulator as qs;"
        "c = b.measured(int(sys.argv[2]));"
        "t = time.perf_counter(); r = qs.run(c, shots=100, seed=1);"
        "print(json.dumps([r.backend, time.perf_counter() - t, r.fidelity]))"
    )
    try:
        done = subprocess.run([sys.executable, "-c", code, str(HERE), str(steps)], capture_output=True,
                              text=True, timeout=AUTO_LIMIT, check=True)
        backend, seconds, fidelity = json.loads(done.stdout.strip().splitlines()[-1])
        return backend, f"{seconds:.3f}", "" if fidelity is None else f"{fidelity:.6f}"
    except subprocess.TimeoutExpired:
        return f"auto (stopped after {AUTO_LIMIT} s)", "", ""


def z_check(steps, counts):
    """The largest deviation of the sampled <Z_q> from the exact one, in
    standard errors, and the sampled and exact magnetisation."""
    shots = sum(counts.values())
    ones = [0] * 127
    for outcome, count in counts.items():
        for q in range(127):
            if outcome[126 - q] == "1":
                ones[q] += count
    circuit = kicked_ising(steps, THETA)
    worst, sampled_m, exact_m = 0.0, 0.0, 0.0
    for q in range(127):
        exact = qs.expectation(circuit, f"Z{q}").value
        mean = 1 - 2 * ones[q] / shots
        sigma = math.sqrt(max(1 - exact**2, 1e-12) / shots)
        worst = max(worst, abs(mean - exact) / sigma)
        sampled_m += mean / 127
        exact_m += exact / 127
    return worst, sampled_m, exact_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    version = re.search(r'^version = "(.*)"', (ROOT / "python" / "Cargo.toml").read_text(), re.M).group(1)
    threads_all = os.cpu_count()
    circuits = {steps: measured(steps) for steps in SHOTS}
    keys = [(steps, shots, threads) for steps in SHOTS for shots in (0,) + SHOTS[steps]
            for threads in (threads_all, 1)]
    # Bands of 24 on one thread take minutes per round: all threads only.
    keys = [k for k in keys if not (k[0] == 5 and k[2] == 1 and k[1] > 0)]

    def run(steps, shots, threads, seed):
        return qs.run(circuits[steps], shots=shots, backend="sweep", seed=seed, threads=threads)

    for key in keys:
        run(*key, seed=0)  # warm-up
        print("warm", key, flush=True)
    times = {key: [] for key in keys}
    samples = {}
    for r in range(args.rounds):
        for key in keys:
            start = time.perf_counter()
            result = run(*key, seed=r + 1)
            times[key].append(time.perf_counter() - start)
            samples.setdefault(key, result)
        print("round", r + 1, "done", flush=True)

    rows = []
    for steps in SHOTS:
        largest = max(SHOTS[steps])
        result = samples[(steps, largest, threads_all)]
        worst, sampled_m, exact_m = z_check(steps, result.counts)
        for (s, shots, threads) in keys:
            if s != steps:
                continue
            ts = times[(s, shots, threads)]
            rows.append(dict(
                simulator="qvd", version=version, qubits=127, steps=steps, theta_h=THETA, method="sweep",
                band=samples[(s, shots, threads)].peak_active_qubits, shots=shots, threads=threads,
                median_s=f"{statistics.median(ts):.4f}", min_s=f"{min(ts):.4f}", max_s=f"{max(ts):.4f}",
                rounds=args.rounds, fidelity="1 (exact)",
                check_shots=largest if shots == largest and threads == threads_all else "",
                worst_sigma=f"{worst:.2f}" if shots == largest and threads == threads_all else "",
                magnetisation=f"{sampled_m:.4f}" if shots == largest and threads == threads_all else "",
                exact_magnetisation=f"{exact_m:.4f}" if shots == largest and threads == threads_all else "",
            ))
            print(rows[-1], flush=True)
        if steps in AUTO_STEPS:
            backend, seconds, fidelity = auto_run(steps)
            rows.append(dict(
                simulator="qvd", version=version, qubits=127, steps=steps, theta_h=THETA,
                method=f"auto ({backend})", band="", shots=100, threads=threads_all, median_s=seconds,
                min_s=seconds, max_s=seconds, rounds=1 if seconds else 0, fidelity=fidelity,
                check_shots="", worst_sigma="", magnetisation="", exact_magnetisation="",
            ))
            print(rows[-1], flush=True)
    out = HERE / "results" / "sweep.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
