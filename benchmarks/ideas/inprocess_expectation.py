"""In-process timing of one expectation call, for paired build comparisons.

    for build in before after; do /venv-$build/bin/python benchmarks/ideas/inprocess_expectation.py ki5 4; done

Case `ki5`: `expectation(kicked_ising(5, 0.7), "Z62")` (the 19-qubit typed
cone of `bench_lightcone.py`); `random20`: `bench_sector_expectation.py`'s
20-qubit random circuit and its 20 `ZZ` terms. One warm-up, then 60
calls; prints the median. Written in the 2026-12-28 run: one fresh-process call per round
(`bench_sector_expectation.py`) read 1.12 after/before on this 12 ms case,
where the added number-sector check costs 3.4 µs; alternated in-process
runs (6 per build, case and thread count; medians of the medians) read
0.994 (4 threads) and 1.001 (1) on `ki5`, 1.017 and 1.007 on `random20`
(check 0.11 ms of 11 ms).
"""

import statistics
import sys
import time
from pathlib import Path

import qevedo.simulator as qs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench_lightcone import kicked_ising  # noqa: E402


def random_circuit(n):
    import random

    rng = random.Random(7)
    c = qs.Circuit(n)
    for q in range(n):
        c.h(q)
    for _ in range(8):
        for q in range(n):
            c.rx(rng.uniform(0, 3), q).rz(rng.uniform(0, 3), q)
        for q in range(0, n - 1, 2):
            c.cx(q, q + 1)
    return c, {f"Z{q} Z{(q + 1) % n}": 0.05 for q in range(n)}


case = sys.argv[1]
threads = int(sys.argv[2]) if len(sys.argv) > 2 else None
circuit, observable = (kicked_ising(5, 0.7), "Z62") if case == "ki5" else random_circuit(20)
qs.expectation(circuit, observable, threads=threads)
times = []
for _ in range(60):
    start = time.perf_counter()
    qs.expectation(circuit, observable, threads=threads)
    times.append(time.perf_counter() - start)
print(statistics.median(times))
