"""Spot check: Qevedo near-Clifford vs clifft 0.14 on the benchmark's circuits, compile and sample timed separately."""
import sys, time, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clifft
from bench_noisy_nearclifford import noisy_clifford_t
from qevedo.simulator import run

def best(f, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts)

shots = 10_000
for n, depth, t, p in [(24, 20, 10, 1e-3), (100, 30, 14, 1e-3), (200, 40, 12, 1e-3), (24, 20, 24, 1e-3), (24, 20, 24, 0.0)]:
    circ, text = noisy_clifford_t(n, depth, t, p)
    prog = clifft.compile(text)
    for th in (1, 4):
        q = best(lambda: run(circ, shots, backend="near_clifford", seed=1, threads=th))
        cc = best(lambda: clifft.compile(text))
        cs = best(lambda: clifft.sample(prog, shots, seed=1, threads=th))
        print(f"n={n} T={t} p={p} th={th}: qevedo {q:.4f} s | clifft compile {cc:.4f} + sample {cs:.4f} = {cc+cs:.4f} s | ratio clifft/qevedo {(cc+cs)/q:.2f}", flush=True)
print("clifft", clifft.__version__ if hasattr(clifft, "__version__") else "?", "load", os.getloadavg())
