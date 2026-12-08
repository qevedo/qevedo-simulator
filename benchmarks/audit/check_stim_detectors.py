"""Spot check: detection events at d=51, 10,000 shots, one thread: Qevedo vs Stim's fastest paths."""
import time, os, tempfile
import numpy as np, stim
import qevedo.simulator as q

d, shots, p = 51, 10_000, 0.001
c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
    after_clifford_depolarization=p, after_reset_flip_probability=p,
    before_measure_flip_probability=p, before_round_data_depolarization=p)

def best(f, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts)

samp = c.compile_detector_sampler(seed=1)
samp.sample(10)
out = {}
out["stim sample() bool"] = best(lambda: samp.sample(shots))
out["stim sample(bit_packed)"] = best(lambda: samp.sample(shots, bit_packed=True))
tmp = os.path.join(tempfile.mkdtemp(), "x.b8")
out["stim sample_write b8 (to file)"] = best(lambda: samp.sample_write(shots, filepath=tmp, format="b8"))
def flip():
    sim = stim.FlipSimulator(batch_size=shots, disable_stabilizer_randomization=True)
    sim.do(c)
    return sim.get_detector_flips(bit_packed=True)
out["stim FlipSimulator detector flips (packed)"] = best(flip)
txt = str(c)
out["qevedo 1 thread bool"] = best(lambda: q.sample_detectors(c, shots, seed=1, threads=1))
out["qevedo 1 thread packed"] = best(lambda: q.sample_detectors(c, shots, seed=1, threads=1, bit_packed=True))
out["qevedo 8 threads packed"] = best(lambda: q.sample_detectors(c, shots, seed=1, threads=8, bit_packed=True))
for k, v in out.items():
    print(f"{v:8.3f} s  {k}")
print("load avg", os.getloadavg())
