"""Two builds of the Qevedo simulator on `bench_pennylane.py`'s cases, interleaved.

Each case runs Qevedo's device only, in a fresh process per build and
round (best of `--repeats` calls after one warm-up call), the two builds in
random order each round. Prints, per case, the best time of each build and
the median over rounds of new / old.

    python benchmarks/compare_pennylane_builds.py OLD_PYTHON NEW_PYTHON \\
        --cases "vqe energy 20 qubits, 4 layers|ghz 100 qubits" --rounds 20
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def one(name, repeats, threads):
    sys.path.insert(0, HERE)
    import bench_pennylane as b

    qubits, _, call, _, _ = b.CASES[name]()
    dev = b.make_device("qvd", qubits, threads)
    call(dev, "qvd")
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        call(dev, "qvd")
        best = min(best, time.perf_counter() - start)
    print(json.dumps(best))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("old", nargs="?")
    parser.add_argument("new", nargs="?")
    parser.add_argument("--cases", required=True, help="case names separated by |")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        one(args.cases, args.repeats, args.threads)
        return
    pythons = {"old": args.old, "new": args.new}
    for case in args.cases.split("|"):
        times, ratios = {"old": [], "new": []}, []
        for _ in range(args.rounds):
            order = ["old", "new"]
            random.shuffle(order)
            for build in order:
                out = subprocess.run(
                    [pythons[build], __file__, "--one", "--cases", case,
                     "--repeats", str(args.repeats), "--threads", str(args.threads)],
                    capture_output=True, text=True, check=True,
                )
                times[build].append(json.loads(out.stdout.strip().splitlines()[-1]))
            ratios.append(times["new"][-1] / times["old"][-1])
        print(f"{case:<40} old {min(times['old']):.4f} s  new {min(times['new']):.4f} s  "
              f"median new/old {statistics.median(ratios):.3f}  best-of {min(times['new']) / min(times['old']):.3f}",
              flush=True)


if __name__ == "__main__":
    main()
