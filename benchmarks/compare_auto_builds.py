"""Two builds against each other on `run(..., backend="auto")`, interleaved:
what a change to the automatic choice costs circuits it does not change.

    python benchmarks/compare_auto_builds.py --before /venv-a/bin/python --after /venv-b/bin/python

Written for 0.1.31, whose `auto` first asks whether the circuit keeps the
number of 1s (`src/sector.rs`): a walk over the gates, and for most
circuits a fusion into pairs that stops at the first block that changes
the number. Cases: random circuits (`h` layers, then `rx`/`rz`/`cx`
layers) of 16, 20 and 24 qubits, the QFT of 20 qubits, Clifford+T circuits
of 60 qubits (near-Clifford), 60 qubits with many T gates (MPS), and
random-pair hopping at half filling on 18 qubits (where the sector is too
large for `auto` and the state vector runs); 1,000 shots, 4 threads, and
`choose_backend` alone on each. Each case runs in a fresh process per build
and round (best of `--repeats` calls), builds alternating, for `--rounds`
rounds. Writes results/auto_before_after.csv: per case the median, minimum
and maximum of after / before over the rounds, and both builds' choices.
"""

import argparse
import csv
import json
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

CHILD = r"""
import json, math, random, sys, time
import qevedo.simulator as qs

def random_circuit(n, layers, seed):
    rng = random.Random(seed)
    c = qs.Circuit(n)
    for q in range(n):
        c.h(q)
    for _ in range(layers):
        for q in range(n):
            c.rx(rng.uniform(0, 3), q).rz(rng.uniform(0, 3), q)
        for q in range(rng.randrange(2), n - 1, 2):
            c.cx(q, q + 1)
    return c

def qft(n):
    c = qs.Circuit(n)
    for q in range(n):
        c.x(q) if q % 3 == 0 else None
    for j in range(n):
        c.h(j)
        for k in range(j + 1, n):
            c.cp(math.pi / 2 ** (k - j), k, j)
    return c

def clifford_t(n, gates, ts, seed):
    rng = random.Random(seed)
    c = qs.Circuit(n)
    t_at = set(rng.sample(range(gates), ts))
    for g in range(gates):
        a, b = rng.sample(range(n), 2)
        if g in t_at:
            c.t(a)
        else:
            [lambda: c.h(a), lambda: c.s(a), lambda: c.cx(a, b)][rng.randrange(3)]()
    return c

def many_t(n):
    c = qs.Circuit(n)
    for q in range(n):
        c.h(q).t(q).h(q)
    for q in range(n - 1):
        c.cx(q, q + 1)
    return c

def hopping(n, k, layers, seed):
    rng = random.Random(seed)
    c = qs.Circuit(n)
    for q in rng.sample(range(n), k):
        c.x(q)
    for _ in range(layers):
        order = rng.sample(range(n), n)
        for a, b in zip(order[0::2], order[1::2]):
            t = rng.uniform(0.2, 1.4)
            co, si = math.cos(t / 2), 1j * math.sin(t / 2)
            c.gate("rxx", [a, b], [t]).unitary([[co, 0, 0, si], [0, co, -si, 0], [0, -si, co, 0], [si, 0, 0, co]], [a, b])
            c.gate("rzz", [a, b], [rng.uniform(-1, 1)])
    return c

CASES = {
    "random 16q": lambda: random_circuit(16, 20, 1),
    "random 20q": lambda: random_circuit(20, 20, 2),
    "random 24q": lambda: random_circuit(24, 20, 3),
    "qft 20q": lambda: qft(20),
    "clifford+t 60q 12 T": lambda: clifford_t(60, 600, 12, 4),
    "many T 60q (mps)": lambda: many_t(60),
    "hopping 18q 9 ones": lambda: hopping(18, 9, 10, 5),
}

case, what, repeats = sys.argv[1], sys.argv[2], int(sys.argv[3])
circuit = CASES[case]()
circuit.measure_all()
best = math.inf
for _ in range(repeats):
    start = time.perf_counter()
    if what == "choose":
        chosen = qs.choose_backend(circuit)
    else:
        chosen = qs.run(circuit, shots=1000, seed=1, threads=4).backend
    best = min(best, time.perf_counter() - start)
print(json.dumps([best, chosen]))
"""

CASE_NAMES = [
    "random 16q",
    "random 20q",
    "random 24q",
    "qft 20q",
    "clifford+t 60q 12 T",
    "many T 60q (mps)",
    "hopping 18q 9 ones",
]


def one(python, case, what, repeats):
    done = subprocess.run(
        [python, "-c", CHILD, case, what, str(repeats)],
        capture_output=True, text=True, check=True, cwd="/",
    )  # fmt: skip
    return json.loads(done.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default=str(HERE / "results" / "auto_before_after.csv"))
    parser.add_argument("--cases", nargs="*", default=CASE_NAMES, help="a subset of the cases, by name")
    args = parser.parse_args()
    rows = []
    for case in args.cases:
        for what in ("run", "choose"):
            # One warm-up per build (page cache, CPU frequency).
            one(args.before, case, what, 1)
            one(args.after, case, what, 1)
            ratios, before_times, after_times = [], [], []
            for r in range(args.rounds):
                pair = [("before", args.before), ("after", args.after)]
                if r % 2:
                    pair.reverse()
                times = {}
                for name, python in pair:
                    times[name], chosen = one(python, case, what, args.repeats)
                    times[name + "_backend"] = chosen
                before_times.append(times["before"])
                after_times.append(times["after"])
                ratios.append(times["after"] / times["before"])
            row = {
                "case": case,
                "call": "run 1000 shots" if what == "run" else "choose_backend",
                "before_backend": times["before_backend"],
                "after_backend": times["after_backend"],
                "before_median_s": f"{statistics.median(before_times):.6f}",
                "after_median_s": f"{statistics.median(after_times):.6f}",
                "ratio_median": f"{statistics.median(ratios):.3f}",
                "ratio_min": f"{min(ratios):.3f}",
                "ratio_max": f"{max(ratios):.3f}",
                "rounds": args.rounds,
            }
            rows.append(row)
            print(row, flush=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
