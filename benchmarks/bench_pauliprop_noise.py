"""Pauli propagation with and without noise; writes results/pauliprop_noise.csv.

    cargo build --release --example pauliprop
    python benchmarks/bench_pauliprop_noise.py [--rounds 5]

Each case is IBM's 127-qubit kicked Ising circuit (library::kicked_ising on
library::eagle_heavy_hex), the observable Z62, and the example's `--noise p`:
DEPOLARIZE1(p) after every RX and DEPOLARIZE2(p) after every RZZ (p = 0 is
the noiseless circuit). This compares Qevedo with itself only: what noise
does to the strings kept, the time and the convergence at a given
threshold. No other tool is timed.

For each case: one warm-up, then `--rounds` rounds that run the cases in
turn (interleaved), on all threads and on one; the median, minimum and
maximum time are written. `converged_to` is the change in the value when
the threshold is divided by 10 (one run on all threads), a measure of the
truncation error at the case's threshold.
"""

import argparse
import csv
import os
import re
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXAMPLE = ROOT / "target" / "release" / "examples" / "pauliprop"

STEPS = 20
# (θ_h, threshold)
ANGLES = [(0.4, 1e-5), (0.6, 1e-4)]
NOISE = [0.0, 1e-3, 1e-2]


def run(theta, atol, p, threads):
    env = dict(os.environ, QVD_THREADS=str(threads))
    command = [str(EXAMPLE), str(STEPS), str(theta), "Z62", str(atol), "--noise", str(p)]
    out = subprocess.run(command, env=env, capture_output=True, text=True, check=True).stdout
    m = re.search(
        r": (-?[\d.]+) \(dropped one-norm ([\d.e+-]+|inf|NaN)\), (\d+) rotations, peak (\d+) terms, final (\d+), "
        r"([\d.]+) s",
        out,
    )
    value, norm, _, peak, final, seconds = m.groups()
    return dict(value=float(value), truncated_one_norm=float(norm), peak_terms=int(peak), final_terms=int(final),
                seconds=float(seconds))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()

    threads = os.cpu_count()
    version = re.search(r'^version = "(.*)"', (ROOT / "Cargo.toml").read_text(), re.M).group(1)
    cases = [(theta, atol, p, t) for theta, atol in ANGLES for p in NOISE for t in (threads, 1)]
    for case in cases:
        run(*case)  # warm-up
    times = {case: [] for case in cases}
    first = {}
    for _ in range(args.rounds):
        for case in cases:
            result = run(*case)
            times[case].append(result["seconds"])
            first.setdefault(case, result)
            print(case, result, flush=True)

    rows = []
    finer_runs = {}
    for theta, atol, p, t in cases:
        result = first[(theta, atol, p, t)]
        if (theta, atol, p) not in finer_runs:
            finer_runs[(theta, atol, p)] = run(theta, atol / 10, p, threads)
        finer = finer_runs[(theta, atol, p)]
        ts = times[(theta, atol, p, t)]
        rows.append(dict(
            simulator="qvd", version=version, qubits=127, steps=STEPS, theta_h=theta, observable="Z62",
            depolarizing_p=p, min_abs_coefficient=atol, threads=t, rounds=len(ts),
            median_seconds=statistics.median(ts), min_seconds=min(ts), max_seconds=max(ts),
            value=result["value"], truncated_one_norm=result["truncated_one_norm"],
            peak_terms=result["peak_terms"], final_terms=result["final_terms"],
            value_at_tenth_threshold=finer["value"], converged_to=abs(finer["value"] - result["value"]),
        ))
        print(rows[-1], flush=True)

    with open(HERE / "results" / "pauliprop_noise.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
