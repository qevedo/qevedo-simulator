# Spot checks from the December 2026 benchmark audit

An audit of the simulator's comparisons found several unfair to the other
tools (see the notes in the main README). These scripts produced the spot
checks quoted there, on a shared i9-14900K (a virtual machine was running,
load average about 14), with qevedo-simulator 0.1.23, stim 1.16.0 and
clifft 0.14.0. They show direction and rough size; the full re-measurement
will replace them.

- `check_stim_detectors.py`: detection events of Stim's generated
  distance-51 surface code, 10,000 shots, against Stim's `sample()`,
  `sample(bit_packed=True)`, `sample_write(format="b8")` and
  `FlipSimulator.get_detector_flips`.
- `check_clifft.py`: the noisy near-Clifford benchmark's circuits and two
  with 24 T gates, with Clifft's compile and sample timed separately.

Run each with `python -I <script>` outside this folder, in an environment
with `qevedo-simulator`, `stim` and `clifft` installed.
