# Benchmarks

Recorded results, the scripts that produced them, and the charts drawn from
them. Every comparison runs the same OpenQASM file, written by Qevedo, through
each simulator.

```
benchmarks/
├── results/
│   ├── machine.json            hardware, versions, measurement notes
│   ├── statevector.csv         dense simulation: Qevedo vs qsim vs Qiskit Aer
│   ├── stabilizer.csv          Clifford circuits: Qevedo vs Stim vs Qiskit Aer
│   ├── noise.csv               noisy (and noiseless) surface codes: Qevedo vs Stim
│   ├── noise_agreement.csv     detection rates of noisy codes: Qevedo vs Stim
│   ├── detectors*.csv          detection events of Stim's circuits: Qevedo vs Stim
│   ├── output.csv              records and detection events into NumPy: Qevedo vs Stim
│   ├── output_before_after.csv the same, two Qevedo builds interleaved (0.1.3 vs 0.1.4)
│   ├── mpp*.csv                MPP toric-code memory with correlated errors: Qevedo vs Stim
│   ├── dynamic.csv             Qiskit dynamic circuits (`if_test` feed-forward): Qevedo vs Qiskit Aer
│   ├── examples_before_after*.csv the Rust examples, two builds interleaved (0.1.33 vs 0.1.34: `_sweep` and its 30-round `_sweep_recheck` of the sector cases; 0.1.31 vs 0.1.32: `_sector_kernel`, the sector's passes; 0.1.30 vs 0.1.31: `_sector`, `_sector_recheck`, `_sector_swapped`, `_sector_aa`; 0.1.28 vs 0.1.29: the file itself, `_recheck`, `_pauliprop` and `_pauliprop_swapped`, with `examples_mps_aa`, `examples_mps_swapped` and `examples_pauliprop_aa`; earlier 0.1.26 vs 0.1.27; earlier 0.1.25 vs 0.1.26, 0.1.24 vs 0.1.25, 0.1.23 vs 0.1.24, 0.1.10 vs 0.1.11, 0.1.13 vs 0.1.14, `_shots_recheck` its 40-round rerun; `_feedback` 0.1.16 vs 0.1.17 and its recheck)
│   ├── aer_noise.csv           Aer noise models through Qiskit: Qevedo vs Qiskit Aer
│   ├── cirq.csv                Cirq circuits through cirq.Sampler: Qevedo vs Cirq, qsim, Stim
│   ├── pennylane.csv           PennyLane QNodes: Qevedo vs default.qubit, Lightning, default.clifford, default.mixed
│   ├── pennylane_before_after.csv the same cases on Qevedo only, two builds interleaved (0.1.22 vs 0.1.23)
│   ├── mps.csv                 matrix product states: Qevedo vs Qiskit Aer vs quimb
│   ├── nearclifford.csv        Clifford+T circuits: Qevedo vs Qiskit Aer
│   ├── noisy_nearclifford*.csv noisy Clifford+T circuits: Qevedo vs Clifft, and two Qevedo builds
│   ├── pauliprop.csv           expectation values: Qevedo vs IBM's pauli-prop
│   ├── pauliprop_noise.csv     expectation values with depolarizing noise: Qevedo only, p = 0, 1e-3, 1e-2
│   ├── lightcone_expectation.csv expectation values on light cones against Pauli propagation alone: Qevedo only
│   ├── sector_expectation.csv  expectation values on the number sector: 0.1.32 against 0.1.33, conserving and other circuits (`_recheck`: 15 rounds of the others)
│   ├── sector.csv              circuits that keep the number of 1s: the number sector against the state vector and the MPS, Qevedo only
│   ├── sweep.csv               sweep sampling of the 127-qubit kicked Ising circuit (bands, shot sweep, 4 and 1 threads, a check of every qubit's mean Z), against `auto` (MPS), Qevedo only
│   ├── auto_before_after.csv   `backend="auto"` on circuits the sector does not take, two builds interleaved (0.1.30 vs 0.1.31; `_sector_kernel` and its 21-round `_recheck`: 0.1.31 vs 0.1.32)
│   └── stabilizer_steps.csv    how each optimisation changed the d=101 time
├── charts/                     SVGs drawn from results/ by plot.py
├── compare.py                  times Qiskit Aer and qsim on a QASM file
├── compare_stim.py             times Stim and Qiskit Aer's stabilizer method
├── bench_noise.py              noisy surface codes against Stim -> noise*.csv
├── bench_detectors.py          Stim's circuits, detection events -> detectors*.csv
├── bench_output.py             sample / sample_detectors, bool and bit-packed -> output.csv
├── compare_builds.py           two builds interleaved -> output_before_after.csv
├── bench_mpp.py                MPP, PAULI_CHANNEL_2 and correlated errors -> mpp*.csv
├── compare_feedback_stim.py    random circuits with classical feedback against Stim (pass/fail)
├── bench_dynamic.py            Qiskit dynamic circuits through backend.run against Aer -> dynamic.csv
├── bench_aer_noise.py          Aer noise models through backend.run against Aer -> aer_noise.csv
├── bench_cirq.py               Cirq circuits through cirq.Sampler against Cirq, qsim, Stim -> cirq.csv
├── bench_pennylane.py          PennyLane QNodes against default.qubit, Lightning, default.clifford, default.mixed -> pennylane.csv
├── compare_pennylane_builds.py the same cases, two Qevedo builds interleaved (median of new/old)
├── compare_examples.py         the Rust examples of two builds interleaved -> examples_before_after.csv
├── compare_mps.py              times Qiskit Aer's and quimb's MPS simulators
├── compare_nearclifford.py     times Qiskit Aer's methods on Clifford+T circuits
├── bench_noisy_nearclifford.py noisy Clifford+T circuits against Clifft -> noisy_nearclifford*.csv
├── compare_noisy_builds.py     the same circuits, two builds interleaved -> noisy_nearclifford_before_after.csv
├── compare_pauliprop.py        times IBM's pauli-prop on an expectation value
├── bench_pauliprop.py          runs Qevedo and pauli-prop on every case -> pauliprop.csv
├── bench_pauliprop_noise.py    the kicked Ising circuit with and without depolarizing noise -> pauliprop_noise.csv
├── bench_lightcone.py          the kicked Ising circuit on light cones and by Pauli propagation alone -> lightcone_expectation.csv
├── bench_sector_expectation.py two builds' `expectation` on circuits that keep the number of 1s and on others -> sector_expectation.csv
├── bench_sector.py             hopping and Heisenberg circuits on the number sector, the state vector and the MPS -> sector.csv
├── bench_sweep.py              the 127-qubit kicked Ising circuit sampled by the sweep, checked against the light cone's exact <Z_q> -> sweep.csv
├── compare_auto_builds.py      `auto` on other circuits, two builds interleaved -> auto_before_after.csv
└── plot.py                     results/*.csv -> charts/*.svg
```

The CSV files are in long format (one row per simulator and case), with
times in seconds, so they can be loaded directly by other tools or pages.

## Machine

Intel Core i9-14900K (8 P-cores with hyper-threading + 16 E-cores, 32
threads, AVX2 + FMA, no AVX-512), 62 GB DDR5, Linux 7.0, Rust 1.96. Python
packages: qiskit 2.5.2, qiskit-aer 0.17.2, qsimcirq 0.22.1, cirq-core 1.7.0,
stim 1.16.0, quimb 1.15.0. Measured on 2026-10-09.

## State-vector simulation

![State-vector benchmark](charts/statevector.svg)

Random circuits are depth-20 Google-style circuits (√X, √Y, √W on every
qubit and CZ on a brick pattern); QFT is the quantum Fourier transform.
Each simulator gets its best of 16 or 32 threads. Qevedo's times include
allocating the state; the others include sampling one shot, and qsim's
include converting the circuit in Python. qsim's CPU backend is single
precision only. Amplitudes agree with Qiskit Aer to 7×10⁻¹³ in double
precision.

## Clifford circuits

![Stabilizer benchmark](charts/stabilizer.svg)

Rotated surface-code memory experiments, d rounds, 10,000 shots. Qevedo ran
on a pool of 8 P-cores and on one thread; Stim is single-threaded. Stim is
timed two ways:
- `reference_sample()` plus a `FlipSimulator`, whose results are
  measurement-major like Qevedo's (the fair comparison);
- `compile_sampler().sample(bit_packed=True)`, which returns shot-major
  arrays and is much slower at these sizes.

Qiskit Aer's stabilizer method was not run past d = 21 (it took 636 s
there). A virtual machine shared the machine: Stim, Aer and Qevedo on one
thread ran while it used about six cores, and Qevedo on 8 P-cores was
re-measured after the parallel reference shot while it used about 14. So
absolute times are a little high, and pessimistic for Qevedo's 8-core column.

![Stabilizer optimisation steps](charts/stabilizer_steps.svg)

The steps that took the distance-101 code (20,401 qubits, 101 rounds) from
37 s to 1.5 s. Steps 1–7 were measured on a quiet machine. Step 8 was
measured under the heavier load; under that same load the build before it
took 2.57 s. [docs/DESIGN.md](../docs/DESIGN.md)
explains each one.

Stim's times here come from circuits with one instruction per line, as
`compare_stim.py` wrote them then; that slows Stim by 1.7× at d = 21 and
1.07× at d = 51 (measured on the 4-vCPU VM below). The script now groups
consecutive instructions, and the next section has the fair comparison.

## Noisy Clifford circuits

![Noisy stabilizer benchmark](charts/noise.svg)

The surface codes above with uniform circuit-level depolarizing noise,
p = 0.001 (`library::with_depolarizing_noise`), and without it (p = 0 rows
in `noise.csv`), 10,000 shots. Measured on the 4-vCPU Xeon virtual machine
(`pauliprop_machine` in `machine.json`), not the i9. Both simulators read
the same Stim file written by the `stabilizer` example (`--stim`), with one
instruction per layer and channel as in Stim's generated circuits. Qevedo ran
on 4 threads and on 1 (best of 3); Stim on one thread, best of 3 (one run
at d = 101). `noise_agreement.csv` compares the fraction of shots in which
each detector fires (XOR of consecutive measurements of one ancilla),
Qevedo through the Python package against Stim's sampler, 200,000 shots each,
with a two-sample z-score per detector.

## Stim circuits and detection events

Stim's own generated circuits (`surface_code:rotated_memory_z`, d rounds,
all four noise parameters at p = 0.001), read by Qevedo's Stim reader, against
Stim's detector sampler, 10,000 shots (`detectors.csv`). Measured on a
4-vCPU Xeon virtual machine (`detectors_machine` in `machine.json`). Both
run in one Python process and return shot-major NumPy bool arrays; Qevedo on
4 threads and on 1, its time including reading the text; Stim on one
thread, with and without `bit_packed=True`; best of 3. Distance 101 is
left out: a shot-major result of a million detectors × 10,000 shots is
10 GB in either simulator. `detectors_agreement.csv` compares detection
rates (200,000 shots, a two-sample z-score per detector) and the logical
error rates after the same PyMatching decoder; `detectors_long.csv` repeats
the smallest code with 24 million shots per simulator, per detector.

## Output into NumPy

`bench_output.py` (`output.csv`) times what a Python user gets back from
the same generated codes (p = 0.001, 10,000 shots, best of 3; once at
d = 101): raw measurement records from Qevedo's `sample` (measurement-major,
bool or eight shots per byte) against Stim's `compile_sampler().sample`
(shot-major, bool or bit-packed; Stim has no measurement-major output
from its sampler), and detection events from both simulators, shot-major,
bool and bit-packed. At d = 101 only the bit-packed outputs run, since a
bool array would be 10 GB. Same 4-vCPU machine type as `detectors.csv`,
measured on 2026-11-02 with numpy 2.5.4 and stim 1.16.0.

`compare_builds.py` (`output_before_after.csv`) runs two builds of the
package (0.1.3 from before this output work, and 0.1.4) in turn, each case
in a fresh process, best of 3 calls over 3 rounds, to show what the change
did on the same machine at the same time.

## Pauli product measurements and correlated errors

`bench_mpp.py` writes a toric-code memory in Stim's format (`toric_mpp`
in the script): L×L toric code, 2L² data qubits and no ancillas, every
stabilizer measured directly with `MPP(p)` for L rounds. Before each
round: `DEPOLARIZE1(p)` on every qubit, a biased `PAULI_CHANNEL_2` (ZZ at
p/3, XX at p/6, the others at p/30) on the horizontal and vertical edge
of every vertex, and L correlated chains `E(p) X X;
ELSE_CORRELATED_ERROR(p) Z Z` on random pairs. `mpp.csv`: 10,000 shots of
detection events, shot-major bool, best of 3; Qevedo on 4 threads and 1,
Stim's detector sampler on one. `mpp_agreement.csv`: detection rates and
logical error rates after PyMatching (from Stim's detector error model,
`approximate_disjoint_errors=True` for the chains), 200,000 shots, plus
the number of detection events in 10,000 noiseless shots.
`mpp_long.csv` (`--long`): 4–12 million shots per simulator and case.
Same 4-vCPU machine type as `detectors.csv`, measured on 2026-11-04 with
stim 1.16.0 and pymatching 2.4.0.

## Dynamic circuits (Qiskit `if_test`)

`bench_dynamic.py` runs Clifford circuits with mid-circuit measurements and
feed-forward through Qiskit's `backend.run` on `QevedoSimulator` and on
`AerSimulator`, with each one's defaults: Qevedo turns the `if_test` blocks
(Pauli corrections) into classical feedback and samples them on its
stabilizer backend from one reference shot; Aer's automatic method picks
its stabilizer method and simulates every shot again. Both get the same
`QuantumCircuit` (no transpiling), all 4 vCPUs of the VM
(`dynamic_machine` in `machine.json`, 2026-11-28), best of 3, with the
conversion included. Every result is checked against what the circuit must
give (the `check` column): the teleported state undone reads 0, the GHZ
data qubits agree, every repetition-code round repeats the first one's
syndrome.

| Circuit | Qubits | `if_test`s | Shots | Qevedo | Qiskit Aer 0.18.4 | Aer / Qevedo |
|---|---|---|---|---|---|---|
| teleport 50 | 50 | 49 | 1,000 | 0.0029 s | 0.082 s | 28× |
| teleport 50 | 50 | 49 | 10,000 | 0.0124 s | 0.523 s | 42× |
| teleport 200 | 200 | 199 | 1,000 | 0.0103 s | 0.556 s | 54× |
| teleport 200 | 200 | 199 | 10,000 | 0.0277 s | 4.032 s | 146× |
| ghz 25 (49 qubits) | 49 | 300 | 1,000 | 0.0077 s | 0.185 s | 24× |
| ghz 25 (49 qubits) | 49 | 300 | 10,000 | 0.0166 s | 1.194 s | 72× |
| ghz 100 (199 qubits) | 199 | 4950 | 1,000 | 0.1011 s | 4.632 s | 46× |
| ghz 100 (199 qubits) | 199 | 4950 | 10,000 | 0.1185 s | 28.148 s | 238× |
| repetition d=25, 10 rounds | 49 | 240 | 1,000 | 0.0093 s | 0.380 s | 41× |
| repetition d=25, 10 rounds | 49 | 240 | 10,000 | 0.0256 s | 2.446 s | 96× |
| repetition d=50, 20 rounds | 99 | 980 | 1,000 | 0.0393 s | 2.293 s | 58× |
| repetition d=50, 20 rounds | 99 | 980 | 10,000 | 0.1194 s | 19.613 s | 164× |

The cases: *teleport n*, a state passed down a line of n qubits by one-bit
teleportation (CZ, a measurement in X, an X correction per hop); *ghz k*,
the constant-depth GHZ preparation of IBM's dynamic-circuit tutorials (k
data qubits, k - 1 ancillas measuring neighbouring parities, then an X on
each data qubit for every odd parity before it, one `if_test` per bit, so
k(k - 1)/2 of them); *repetition d, r rounds*, ZZ checks on data qubits in
|+>, the ancillas reset by measurement and an `if_test` X. Aer's time grows
with the shots (about 2.8 ms a shot at 199 qubits); Qevedo's grows far
less (1.2-4.3× for ten times the shots), so the gap is larger at 10,000
shots. Conditions on several bits
(`expr.bit_xor`, register values) and bodies with non-Pauli gates are not
covered: Qevedo rejects them, while Aer runs them.

## Noisy circuits with an Aer noise model (Qiskit)

`bench_aer_noise.py` gives `QevedoSimulator` and `AerSimulator` the same
`QuantumCircuit` and the same Qiskit Aer `NoiseModel` through
`backend.run(..., noise_model=...)`: depolarizing errors after every CX
(p = 0.001) and after H and T (p / 10), an X error after every reset (p),
and readout errors of p (asymmetric, 0.01 and 0.03, in one case). Each
simulator uses its defaults on all 4 vCPUs (`aer_noise_machine` in
`machine.json`, 2026-11-30), best of 3, with the conversion of the circuit
and the noise model included. Qevedo turns the errors into Pauli channels
and samples Pauli frames off one reference shot (stabilizer backend), or
runs its near-Clifford backend; Aer's automatic method picks its
stabilizer method and simulates every shot again, or the state vector for
the Clifford+T circuit. Every result is checked against Aer's: each
classical bit's rate of 1s agrees within 5 standard errors (largest
deviation in `max_z`, 1.15-3.45 here).

| Circuit | Qubits | Shots | Qevedo | Qiskit Aer 0.18.4 | Aer / Qevedo |
|---|---|---|---|---|---|
| repetition d=25, 10 rounds | 49 | 1,000 | 0.0065 s | 0.557 s | 86× |
| repetition d=25, 10 rounds | 49 | 10,000 | 0.0150 s | 5.095 s | 339× |
| repetition d=50, 20 rounds | 99 | 1,000 | 0.0227 s | 2.748 s | 121× |
| repetition d=50, 20 rounds | 99 | 10,000 | 0.0818 s | 27.822 s | 340× |
| repetition d=25, 10 rounds, feedback resets | 49 | 1,000 | 0.0114 s | 0.862 s | 76× |
| repetition d=25, 10 rounds, feedback resets | 49 | 10,000 | 0.0217 s | 8.261 s | 381× |
| ghz 100 | 100 | 1,000 | 0.0032 s | 0.205 s | 63× |
| ghz 100 | 100 | 10,000 | 0.0058 s | 1.782 s | 305× |
| ghz 100, asymmetric readout | 100 | 1,000 | 0.0059 s | 0.179 s | 30× |
| ghz 100, asymmetric readout | 100 | 10,000 | 0.0355 s | 1.770 s | 50× |
| clifford+T 16 qubits, 8 T | 16 | 1,000 | 0.0028 s | 11.378 s | 4,031× |
| clifford+T 16 qubits, 8 T | 16 | 10,000 | 0.0049 s | 113.051 s | 23,303× |

The repetition codes measure each ancilla and reset it (by `reset`, or in
the feedback case by an `if_test` X on the result, where Qevedo measures
through a scratch qubit so that the `if_test` reads the flipped bit).
Asymmetric readout errors cost Qevedo the most: they are applied in Python
to every shot's bits after the run (0.0355 s at 10,000 shots against
0.0058 s symmetric). The Clifford+T ratio compares unlike methods: Aer
runs a 16-qubit state vector once per shot when there is noise, Qevedo's
near-Clifford backend keeps a small dense part and shares it between
shots. Errors that are not Pauli channels (amplitude damping, thermal
relaxation, so the models of `NoiseModel.from_backend`) are rejected by
Qevedo and run by Aer.

## Cirq circuits (`cirq.Sampler`)

`bench_cirq.py` samples the same `cirq.Circuit` through the `cirq.Sampler`
interface of each simulator, so every time includes converting the
circuit: Qevedo's `QevedoSampler` (method "auto"), Cirq's `cirq.Simulator`
(or `cirq.CliffordSimulator` for GHZ), `qsimcirq.QSimSimulator` and Stim's
`stimcirq.StimSampler`, each where it can run the case, all 4 vCPUs of the
VM for Qevedo and qsim (`cirq_machine` in `machine.json`, 2026-12-02), best
of 3; a run over 120 s is recorded once (`runs` = 1). Every result is
checked (the `check` column): the random and Clifford+T samples' linear
cross-entropy against the exact probabilities is within 5σ of its exact
expectation (the reference state is Qevedo's, checked against qsim's), GHZ
qubits agree, the teleported state undone reads 0, and every check of the
noisy repetition codes fires at Stim's rate in every round within 5σ.

| Circuit | Qubits | Shots | Qevedo (method) | qsim 0.22.1 | Stim 1.16 (stimcirq) | Cirq 1.7 | Best other / Qevedo |
|---|---|---|---|---|---|---|---|
| random, 14 cycles | 20 | 1,000 | 0.0386 s (state vector) | 0.0460 s | — | 1.448 s | 1.2× |
| random, 14 cycles | 26 | 1,000 | 2.057 s (state vector) | 4.138 s | — | — | 2.0× |
| Clifford+T, 33 T | 24 | 1,000 | 0.1275 s (near-Clifford) | 0.538 s | — | 10.06 s | 4.2× |
| Clifford+T, 33 T | 40 | 1,000 | 0.1640 s (near-Clifford) | — | — | — | — |
| GHZ | 100 | 10,000 | 0.0063 s (stabilizer) | — | 0.0102 s | 123.6 s (Clifford, 1 run) | 1.6× |
| GHZ | 1000 | 10,000 | 0.0340 s (stabilizer) | — | 0.0801 s | — | 2.4× |
| teleportation, classical control | 50 | 10,000 | 0.0092 s (stabilizer) | — | 0.0098 s | 178.8 s (1 run) | 1.1× |
| teleportation, classical control | 200 | 10,000 | 0.0213 s (stabilizer) | — | 0.0498 s | — | 2.3× |
| repetition d = 15, 15 rounds, p = 0.001 | 29 | 10,000 | 0.0235 s (stabilizer) | — | 0.0548 s | — | 2.3× |
| repetition d = 31, 31 rounds, p = 0.001 | 61 | 10,000 | 0.0844 s (stabilizer) | — | 0.250 s | — | 3.0× |

The cases: *random*, Google-style random circuits on a line (each cycle
`X**0.5`, `Y**0.5` or `PhasedXPowGate(0.25, 0.5)` on every qubit, then
`FSimGate(π/2, π/6)` on alternating pairs, which Qevedo runs as exact
two-qubit matrices); *Clifford+T*, 400 random H, S, CX and T gates after an
H layer; *teleportation*, a state passed down a line by one-bit
teleportation with a classically controlled X per hop
(`with_classical_controls`); *repetition*, d rounds of ZZ checks with
`cirq.depolarize(p, 2)` after every CX, `cirq.bit_flip(p)` before every
measurement, and ancillas reset. Qevedo's time includes reading the Cirq
circuit in Python (for the repetition code at d = 31, 0.026 s of the
0.084 s), as stimcirq's includes its own conversion to Stim. At 40 qubits
no state vector fits, so only Qevedo's near-Clifford backend runs the
Clifford+T case. Not covered: noise channels that are not Pauli channels
(amplitude damping), readout confusion matrices, and classical control on
several bits or with non-Pauli bodies; Qevedo rejects them, Cirq's
simulators run them.

## PennyLane QNodes (`qml.device("qevedo.simulator")`)

`bench_pennylane.py` runs the same QNode on each device through
`qml.QNode`, so every time includes PennyLane building and preprocessing
the tape: Qevedo's device (`threads` = 4), `default.qubit`,
`lightning.qubit` (OpenMP on all 4 vCPUs), `default.clifford` (Stim) and
`default.mixed`, each where it can run the case (`pennylane_machine` in
`machine.json`, 2026-12-08), best of 3. Every result is checked (the `check`
column): exact energies equal Lightning's to 1e-8 and gradients to 1e-7,
GHZ counts hold only the two GHZ outcomes with 5σ of half the shots each,
Clifford energies equal `default.clifford`'s to 1e-9, and sampled `<Z>`
values are within 5σ of the exact ones (Lightning's, or `default.mixed`'s
for the noisy case).

| Case | Qubits | Shots | Qevedo (method) | default.qubit | lightning.qubit 0.45 | default.clifford | default.mixed | Best other / Qevedo |
|---|---|---|---|---|---|---|---|---|
| VQE energy, 4 layers, Ising H (39 terms) | 20 | exact | 0.0527 s (state vector) | 1.600 s | 1.322 s | — | — | 25.1× |
| VQE energy, 4 layers, Ising H (47 terms) | 24 | exact | 0.943 s (state vector) | 66.2 s | 38.6 s | — | — | 40.9× |
| VQE gradient, 3 layers (72 parameters) | 12 | exact | 0.0120 s (adjoint) | 0.0643 s (backprop) | 0.0084 s (adjoint) | — | — | **0.70×** |
| VQE gradient, 4 layers (160 parameters) | 20 | exact | 0.432 s (adjoint) | 9.15 s (backprop) | 1.279 s (adjoint) | — | — | 3.0× |
| VJP, 16 `<Z>` outputs, 3 layers (96 parameters), `device_vjp=True` | 16 | exact | 0.0611 s (adjoint) | 0.4545 s (backprop) | 0.0511 s (adjoint) | — | — | **0.84×** |
| GHZ, `qml.counts()` | 100 | 10,000 | 0.0104 s (stabilizer) | — | — | 0.1061 s | — | 10.2× |
| GHZ, `qml.counts()` | 1000 | 10,000 | 0.142 s (stabilizer) | — | — | 1.555 s | — | 11.0× |
| Clifford energy, depth 10, Ising H | 100 | exact | 0.0384 s (Pauli propagation) | — | — | 0.0348 s | — | **0.91×** |
| Clifford energy, depth 10, Ising H | 1000 | exact | 0.397 s (Pauli propagation) | — | — | 0.432 s | — | 1.09× |
| Clifford+T, 400 gates, 16 T, `<Z>` per wire | 24 | 10,000 | 0.0381 s (near-Clifford) | 91.1 s | 8.65 s (exact) | — | — | 227× |
| noisy Clifford+T, 4 T, p = 0.001, `<Z>` per wire | 10 | 10,000 | 0.0213 s (near-Clifford) | — | — | — | 28.8 s (exact) | 1352× |

Exact energies and gradients come from Rust (`qvd::adjoint`): the energy
from one forward run and one gather per Pauli string, the gradient by
adjoint differentiation (one forward and one backward pass over the state,
every derivative), where 0.1.21 returned the state to NumPy (0.321 s at 20
qubits on 2026-12-04's machine) and differentiated by parameter shift
(0.549 s for the 12-qubit gradient). 0.1.23 made the Rust passes cheaper
(a values-only pass that never builds `O psi`, Pauli strings grouped so
their lane shuffles vectorise, one-qubit derivative dots on fixed-size
blocks, a thread pool kept across calls) and added the device VJP; paired
against 0.1.22 on this machine (`compare_pennylane_builds.py`,
`pennylane_before_after.csv`) see the improvement log of 2026-12-08.
Weaknesses, plainly: the **12-qubit gradient** is slower than Lightning's
adjoint (0.70× in this best-of-3 run; such millisecond rows moved by tens
of percent between runs on this VM): PennyLane's tape handling dominates
both, and the device computes the derivatives in a second call after the
forward run (`grad_on_execution=True` on the QNode does both in one call,
at the cost of a full adjoint pass on every plain evaluation with
trainable parameters). The **16-qubit VJP** is 0.84× Lightning's; 0.1.22
refused `device_vjp=True`. `qml.var`, `qml.probs` and
`qml.state` are differentiated by parameter shift. **Exact Clifford
energies** are level with `default.clifford` (0.91× at 100 qubits, 1.09× at
1000): PennyLane's construction of the tape (20,000 operations at 1000
qubits) takes most of either device's time (0.86 of 1.39 s under cProfile). In the Clifford+T and noisy rows, Lightning
and `default.mixed` compute the exact values (the reference, no sampling)
and `default.qubit` samples; Qevedo samples. The cases: *VQE*, RY and RZ on
every wire then a CNOT ladder, per layer, and the transverse-field Ising
Hamiltonian `Σ Z_i Z_(i+1) + 0.7 Σ X_i`; *Clifford energy*, layers of
random H, S, X or Y on every wire and CNOT or CZ on random pairs;
*Clifford+T*, an H layer then 400 random H, S, CNOT and T gates (16 T);
*noisy*, 100 such gates (4 T) with `qml.DepolarizingChannel(0.001)` on every
qubit each gate touches.

## Before and after a change (Rust examples)

`compare_examples.py` runs the benchmark examples (`bench`, `shots`,
`mps`, `nearclifford`, `pauliprop`, `stabilizer`, including its Stim
`detectors` mode) from two directories of binaries in alternation, 9
rounds, and records each build's best time and the median of the
per-round ratios. Since 0.1.28, `examples_before_after.csv` compares
0.1.27 (HEAD before the change, built from `git archive`) with 0.1.28's
reused split buffers, both with the repository's native flags, on the
binaries whose `.text` changed (`shots`, `mps`, `nearclifford`,
`stabilizer`; `bench`, `pauliprop`, `bandwidth`, `kernels`, `l2` are
byte-identical), 9 rounds: medians 0.972-1.061;
`examples_before_after_recheck.csv` reruns the three at 1.03 or above
(`mps qft 100`, noiseless `nearclifford` at 10,000 shots, stabilizer
d = 21, with d = 21 noisy matched too) for 30 rounds: 0.979-1.000. None of
them runs the changed code. Before that (0.1.27), it compared
0.1.26 (HEAD before the change, built from `git archive`) with 0.1.27's
counts maps filled largest first, both with the repository's native
flags, on every example, 9 rounds: `shots` (24 qubits, 1M shots, the
state vector's counts) 0.790 median paired (0.862 → 0.686 s), the others
0.937-1.034; `examples_before_after_recheck.csv` reruns the three at 1.03
or above (`mps` random, stabilizer d = 21 with noise, `pauliprop` 5
steps) for 25 rounds: 0.994-1.026. Before that (0.1.26), it compared
0.1.25 (HEAD before the change, built from `git archive`) with 0.1.26's
packed counts, both for x86-64-v3, on the binaries whose `.text` changed
(`shots`, `mps`, `nearclifford`, `stabilizer`; `bench`, `pauliprop`,
`bandwidth`, `kernels`, `l2` are byte-identical), 9 rounds: medians
0.955-1.146; `examples_before_after_recheck.csv` reruns the four above
1.03 (noiseless `nearclifford` at 10,000 shots, stabilizer d = 51 with
and without noise, Stim detectors d = 21) for 30 rounds: 0.961-1.026.
Only `nearclifford` runs the changed code. Before that (0.1.25), `examples_before_after.csv` compared
0.1.24 (HEAD before the change, built from `git archive`) with 0.1.25's
cheaper noisy groups, both for x86-64-v3, 7 rounds: nine of ten binaries'
`.text` changed (the noisy code is linked into each; only `bandwidth` is
byte-identical), medians 0.982-1.058; `examples_before_after_recheck.csv`
reruns the four above 1.03 (state vector random 26 f32, Pauli propagation
20 steps, noisy stabilizer d = 21, Stim detectors d = 21) for 30 rounds:
0.979-1.008. None of them runs the changed code. Before that (0.1.24),
`examples_before_after.csv` compared
0.1.23 (HEAD before the change, built from `git archive`) with 0.1.24's
early measurements, both for x86-64-v3, on the binaries whose `.text`
changed (`shots`, `mps`, `nearclifford`; `bench`, `pauliprop`,
`stabilizer`, `bandwidth`, `kernels`, `l2` are byte-identical), 9 rounds:
medians 0.950-1.040; `examples_before_after_recheck.csv` reruns the two
above 1.03 (noiseless `nearclifford` at 10,000 and 100,000 shots) for 30
rounds: 0.993 and 1.001. The noiseless path's logic did not change. Before
that, `examples_before_after.csv` compared 0.1.10 with the
build released as 0.1.11 on the 4-vCPU VM, which changed only the noisy
near-Clifford path (sign registers) and added one tableau function: best-of
ratios 0.903-1.152, medians 0.920-1.054. The `bench`, `stabilizer` and
`pauliprop` binaries have byte-identical machine code (`.text`) to 0.1.10's
sources built with the version number bumped (the bump alone changes
symbol hashes and so the layout), so their cases, including readings up to
1.069 best-of, are the VM's noise. `examples_before_after_mps_recheck.csv`
reran the two `mps` cases of that comparison for 60 rounds: 0.987 and
1.000 best-of, 1.001 and 1.000 median. `examples_before_after_recheck.csv`
then compared 0.1.13 with the build released as 0.1.14 (fixed costs of the
noiseless near-Clifford frames: `nearclifford/mod.rs`, a two-outcome
retirement in `nearclifford/dense.rs` and `dense/avx2.rs`, one tableau
function), both with the version 0.1.14 and built for x86-64-v3: `bench`,
`stabilizer`, `pauliprop`, `kernels`, `l2` and `bandwidth` have
byte-identical `.text`; of the binaries that differ, 15 rounds gave
`shots` 0.964 best-of (0.989 median), `mps` 0.985 and 1.018 (1.004,
1.000), and the noiseless 100-qubit 24-T `nearclifford` case 0.835 at
1000 shots, 0.622 at 10,000 and 0.511 at 100,000 (medians 0.843, 0.630,
0.526; the times include the 0.1 s of gates, on 4 threads). An earlier
15-round run of the same comparison read `shots` 1.109 best-of (0.993
median); `examples_before_after_shots_recheck.csv` reruns it for 40
rounds: 1.007 best-of, 0.996 median. (0.1.13 against 0.1.12: best-of
0.938-1.062, medians 0.964-1.000; `examples_before_after_mps_recheck.csv`
reran its 1.062 for 40 rounds: 1.012 best-of, 0.989 median.)

`examples_before_after_feedback.csv` compares 0.1.16 with the classical
feedback change (released as 0.1.17; a new `Instruction` variant, so every
binary's `.text` differs), both with the version 0.1.16 and built for
x86-64-v3, 9 rounds: best-of 0.895-1.169, medians 0.938-1.083. That run
had the feedback step inlined into the stabilizer frame loop; the shipped
build keeps it out of line (`#[cold]`), and
`examples_before_after_feedback_recheck.csv` times that build on every
case whose median read above 1.03 (30 rounds: `mps` random 0.993, `mps`
QFT 1.043, then 0.973 over 120 rounds, against an A/A run of the old build
at 0.994-0.995; 10,000-shot `nearclifford` 0.984, stabilizer d = 21 1.000
with and without noise) and on the other stabilizer and Stim cases (15
rounds: medians 0.986-1.015). The 63 ms QFT case is printed to the
millisecond, so one tick is 1.6%.

## Noisy near-Clifford, before and after

`compare_noisy_builds.py` times the circuits of `bench_noisy_nearclifford.py`
(and three noise rates of its sweep, and since 0.1.24 four T-heavy
circuits) from two Python environments with the two builds installed, in
alternation, 5 rounds, best of 3 per process.
`noisy_nearclifford_before_after.csv` and `..._1shot.csv` now compare
0.1.27 with 0.1.28 (splits into finished groups' buffers, errors without
a vector; same counts for a seed), 7 rounds: at 10,000 shots medians
0.888-1.076, the rows above 1.03 at 0.962-1.017 over 30-60 rounds (the
60-round 24 q 24 T one in `..._recheck.csv`, against an A/A of the old
build on that row of 1.036 over 30, `noisy_nearclifford_aa.csv`); one
shot 0.939-1.178, the rows above 1.03 at 0.963-1.027 over 40 rounds (24 q
24 T in `..._1shot_recheck.csv`). Before that they compared
0.1.26 with 0.1.27 (counts maps filled largest first; same counts for a
seed), 7 rounds: at 10,000 shots medians 0.832-1.070, the rows above
1.03 (60 qubits) at 0.920-1.020 over 40 rounds
(`..._recheck.csv`); one shot 0.837-1.170, the 24-qubit 10-T row at 0.973
and 1.035 over 60 rounds (`..._1shot_recheck.csv`), against an A/A of the
old build on that row of 0.945 and 1.033 over 30
(`noisy_nearclifford_aa_1shot.csv`). Before that they compared
0.1.25 with 0.1.26 (packed counts; same counts for a seed), 7 and 10
rounds: at 10,000 shots one thread 0.796-0.977 and four threads
0.791-0.987, except 24 qubits 10 T on four threads (1.535), 24 qubits
20 T on four (1.093) and 24 qubits 24 T on one (1.048), which read 0.960,
1.016 and 1.026 in 40-60-round rechecks (`..._recheck.csv`, which also
holds the other 24-qubit rows of those runs: 24 qubits 10 T on one
thread read 1.073 over 40 rounds and 0.999 over 60). One shot:
0.956-1.028 but for 24 qubits 16 T on one thread (1.074) and 40 qubits
24 T (1.108 four threads, 1.033 one), 0.994-1.013 over 30-60 rounds
(`..._1shot_recheck.csv`); an A/A run of the 16-T case (the old build in
two environments, 60 rounds) read 1.089 and 1.022, so differences of
this size at one shot are noise on this VM. Before that they compared
0.1.24 with 0.1.25 (no allocation per step for small groups; same counts
for a seed): at 10,000 shots, medians of paired ratios over 7 rounds, one
thread 0.549-0.924 on every circuit, four threads 0.566-0.973 but for two
60-qubit cases (1.057, 1.046) that read 0.862 and 0.945 in a 40-round
recheck; the 200-qubit circuit 0.922 / 0.963 (one / four threads) over 30
rounds (`..._recheck.csv`). One shot, 10 rounds: 0.906-1.024 but for three
sub-millisecond four-thread cases (1.031-1.046), 0.981-1.009 in 30-round
rechecks (`..._1shot_recheck.csv`). The sentences below describe the files
as they were before.
Before that they compared 0.1.23 with 0.1.24 (early measurements): the five benchmark circuits and the sweep's three rates, which get no copies, read 0.769-1.086 (medians of paired ratios, 5 rounds) and 0.983-1.025 in 40-round rechecks of the 24-qubit (10 T), 60- and 100-qubit cases (`noisy_nearclifford_before_after_recheck.csv`); the T-heavy circuits 0.032-0.837 on one thread and 0.041-0.953 on four. One shot (10 rounds, after `MIN_WORK` was added): 0.958-1.023 on the circuits without copies, 0.041-0.388 from 20 T up. The 10,000-shot file was measured before `MIN_WORK`, which changes nothing at that many shots. The paragraph
below describes the files as they were before.
Then `noisy_nearclifford_before_after.csv` compared 0.1.13 with the build
released as 0.1.14, whose changes are on the noiseless path (the noisy
path's kernels have the same source and its compile step the same logic), 20 rounds, both
built for x86-64-v3 on the 4-vCPU VM: best-of 0.934-1.188, medians
0.928-1.128, with no direction. The VM was noisy during this run: the
same build against itself (5 rounds) read 0.770-1.434 best-of.
`noisy_nearclifford_before_after_recheck.csv` then reran the 60-qubit cases,
which read highest, for 40 rounds: best-of 0.971-1.017, medians
0.995-1.018. Earlier comparisons, from the improvement log: 0.1.13
against 0.1.12, 0.222-0.596 best-of (shot-major rows; same counts for a
seed on 19 cases); `noisy_nearclifford_before_after_1shot.csv`
(`--shots 1`, best of 15 per process, 0.1.12 against 0.1.13) 0.786-1.208,
and `noisy_nearclifford_before_after_1shot_recheck.csv` its 24- and
100-qubit cases for 20 rounds, 0.934-1.134 (medians 0.952-1.023). (0.1.12
against 0.1.11 was 0.285-0.704; 0.1.11 against 0.1.10 0.24-0.77; 0.1.10
against 0.1.9 0.60-0.91; 0.1.9 against 0.1.8 0.25-0.59.) `--qubits N` keeps only the
cases of N qubits.

## Matrix product states

![MPS benchmark](charts/mps.svg)

1000 shots, χ capped as labelled and the smallest singular values dropped
while their squares sum below 10⁻¹⁶, in all three simulators. Qevedo ran on 8
P-cores (best of three), Qiskit Aer with 8 threads, quimb's
`CircuitPermMPS` with 8 BLAS threads after a warm-up. Aer reports only a
total; `mps.csv` has gate and sampling times for the other two, and the
fidelity estimates. A busy virtual machine shared the machine during these
runs, for all three alike.

## Clifford+T circuits

![Clifford+T benchmark](charts/nearclifford.svg)

Random Clifford+T circuits from `library::random_clifford_t` (layers of
random one-qubit Cliffords and CX on random pairs, T gates on random
qubits), 1000 shots, 8 threads. Qevedo's near-Clifford time is the best of
three; every Aer method ran in its own process, stopped at 600 s. Aer's
`extended_stabilizer` is approximate and rejects circuits over 63 qubits;
there is no state vector past 30 qubits. A virtual machine shared the
machine during these runs.

## Noisy Clifford+T circuits

`bench_noisy_nearclifford.py` builds random Clifford+T circuits with
uniform depolarizing noise (`DEPOLARIZE1(p)` after each one-qubit gate,
`DEPOLARIZE2(p)` after each CX, `X_ERROR(p)` before each measurement) and
runs the same circuit on Qevedo's near-Clifford backend (Python `Circuit`) and
on Clifft (Stim-format text with `T` and `T_DAG`). `noisy_nearclifford.csv`
(0.1.24, Clifft 0.14.0, following the rules in CLAUDE.md): 1,000, 10,000
and 100,000 shots on 1 and 4 threads, one warm-up then 5 interleaved
rounds, median, minimum and maximum. Qevedo's `total` is a whole `run`,
counts included; Clifft's `compile` is timed on its own (5 rounds), its
`sample` is the call on the compiled program with `bit_packed=True`, its
records neither converted nor counted, and its `total` is compile plus
sample per round. `peak_active_qubits` is Qevedo's peak, or the widest
dense state in Clifft's plan (`inspect()`). `noisy_nearclifford_clifft_knobs.csv`
(`--clifft-knobs`): Clifft's sampler options at 10,000 shots on three
circuits (defaults, `bit_packed`, `batch_size="tune"`, `sharing=False`,
`group_by_noise=False`); `bit_packed` was fastest or level everywhere,
and `"tune"` costs 0.25-0.5 s per call. `noisy_nearclifford_sweep.csv`
(`--sweep`, not rerun since the audit: Clifft 0.13 with its compile on
every repeat): the 100-qubit circuit at p = 0 to 10⁻³ on one thread.
`noisy_nearclifford_agreement.csv`: 200,000 shots each; per-qubit rates
with two-sample z-scores, and on up to 8 qubits a chi-square test of
homogeneity of the whole distribution; the last two circuits are T-heavy
ones on which Qevedo measures early.

## Expectation values (Pauli propagation)

![Pauli propagation benchmark](charts/pauliprop.svg)

`<Z62>` of IBM's 127-qubit kicked Ising circuit (`library::kicked_ising`
on `library::eagle_heavy_hex`), the same coefficient threshold in both.
Measured on a different machine from the rest of this page: a cloud
virtual machine with 4 vCPUs of an Intel Xeon at 2.80 GHz and 15 GB
(`pauliprop_machine` in `machine.json`). Qevedo ran on 4 threads and on 1
(best of 3); pauli-prop 0.2.1 ran once per case in its own process, on
one thread (its CPU time matched its wall time), with `max_terms` well
above what each case needs so that only the threshold truncates. Its
"propagation only" time is its Rust propagation through the rotations;
its total adds moving the Cliffords out in Python and evolving the final
strings through them in Qiskit. Both return the same value, the same
number of strings and the same dropped one-norm in every case.

## Sweep sampling

`bench_sweep.py` (0.1.35, `results/sweep.csv`) samples the 127-qubit
kicked Ising circuit (θ_h = 0.7, 1-5 steps, all qubits measured) with
`backend="sweep"`: bands 1, 7, 12, 17, 24; planning (a 0-shot run)
0.006-0.046 s; 1,000 shots in 0.009, 0.019, 0.31 and 11.7 s at 1-4 steps on
4 threads (0.014, 0.041, 1.16, 45.9 s on one); 10 shots at 5 steps 27.2 s.
`auto` (the MPS) took 0.066 s for 100 shots at 1 step and was stopped after
120 s at 2 and 3. One warm-up, 5 interleaved rounds, median wall time of
`run`; the MPS one round in a separate process. Every qubit's sampled mean
Z is checked against the exact light-cone value (worst 2.4-3.1 standard
errors of 127 at 1-4 steps). Qevedo against itself; no other simulator
timed. The full table is in the main README. Against 0.1.34 the sweep is
compared with the Rust example (`compare_examples.py`, four sweep cases;
`results/examples_before_after_fold_sweep.csv`: 0.63-0.86 of 0.1.34's
time at 3-5 steps).

## Expectation values on the number sector

`bench_sector_expectation.py` (0.1.33, `results/sector_expectation.csv`)
times `qevedo.simulator.expectation` at its defaults in two builds, 0.1.32
and 0.1.33 built from source, on Qiskit circuits that keep the number of
1s (`bench_sector.py`'s Heisenberg chains and random-pair hopping, with
the chain's energy as the observable) and on circuits that do not (the
127-qubit kicked Ising circuit at 3-5 steps, `Z62` and `M`; a 20-qubit
random circuit), each call in a fresh process with one warm-up, builds
alternating, 5 rounds on 4 threads and on 1, a process stopped at 120 s
or 12 GB. The table and its weak spots are in the main README (number
sector section). In short: 0.1.33 reads every conserving case off the
sector, exactly (within 2e-12 of the state vector up to 24 qubits),
1.4-2.5× faster at half filling, 56-304× faster at 24 qubits with 4
ones, and in 0.03-0.09 s at 32-48 qubits where 0.1.32's Pauli
propagation ran past 120 s or 12 GB. On the other circuits the added
check costs 3.4 µs to 0.11 ms; the 5-round medians there (0.75-1.29) are
fresh-process noise on 1-30 ms calls, see `_recheck` and
`ideas/inprocess_expectation.py`.

## Expectation values on light cones

`bench_lightcone.py` (0.1.30, `results/lightcone_expectation.csv`) runs
`qevedo.simulator.expectation` on the same 127-qubit kicked Ising circuit
two ways: by default (typed light cones, a state vector on cones of at
most 24 qubits, Pauli propagation for the rest) and with
`max_cone_qubits=0` (Pauli propagation on the whole circuit, as before
0.1.30), both at the default threshold 10⁻⁵. Observables: `Z62` and the
mean magnetisation `M = Σ Z_q / 127`; θ_h = 0.4, 0.7, 1.2; 3-5 steps (and
6 for `Z62` at θ_h ≤ 0.7). Qevedo against itself only, on the 4-vCPU VM:
one warm-up, then 5 interleaved rounds on 4 threads and on 1, medians.
"error" is the distance from the cone's value, which is exact when every
term took a state vector (all cases up to 5 steps).

| Steps | θ_h | Observable | Cone qubits | Pauli propagation's error | Cone, 4 threads | Pauli prop., 4 threads | Cone, 1 thread | Pauli prop., 1 thread |
|---|---|---|---|---|---|---|---|---|
| 5 | 0.4 | Z62 | 19 | 1.8e-4 | 0.013 s | 0.022 s | 0.037 s | 0.018 s |
| 5 | 0.7 | Z62 | 19 | 3e-15 | 0.013 s | 0.228 s | 0.033 s | 0.919 s |
| 5 | 1.2 | Z62 | 19 | 1.9e-4 | 0.014 s | 0.260 s | 0.036 s | 1.021 s |
| 4 | 0.4 | M | 13 (each) | 2.4e-4 | 0.048 s | 0.038 s | 0.049 s | 0.031 s |
| 5 | 0.4 | M | 19 (each) | 2.0e-3 | 0.779 s | 0.073 s | 1.532 s | 0.071 s |
| 5 | 0.7 | M | 19 (each) | 3.3e-3 | 0.744 s | 0.376 s | 1.564 s | 1.052 s |
| 5 | 1.2 | M | 19 (each) | 1.2e-3 | 0.784 s | 1.179 s | 1.486 s | 4.004 s |
| 6 | 0.7 | Z62 | 31 (too wide) | – | 1.43 s | 3.85 s | 5.03 s | 14.34 s |

At 3 and 4 steps `Z62` is exact either way and takes 0.1-1.1 ms on its
cone against 3.6-8.0 ms; `M` at 3 steps is exact either way, 8 ms against
9-12 ms. A sum of many local terms runs one state vector
per term: `M` at 5 steps and θ_h = 0.4 is 10.7× slower than Pauli
propagation on 4 threads (21× on one), for an exact value where Pauli
propagation is off by 2.0e-3; pass `max_cone_qubits=0` to keep the old
behaviour. Above 24 qubits the cone still pays: Pauli propagation on the
reduced circuit skips the passes over its strings for every dropped
rotation (6 steps, θ_h = 0.7: same 11.5 M strings, 2.7× faster on 4
threads, 2.9× on one; the value moves 4.8e-5, both truncated).

## Circuits that keep the number of 1s

`bench_sector.py` (`sector.csv`, 0.1.32) runs circuits that never change
the number of 1s on the number sector (`backend="number_sector"`), on the
state vector (single precision) where it fits and on the MPS (bond
dimension 256) where it does not, 1,000 shots, on 4 threads and on 1:
random-pair hopping (`rxx·ryy·rzz`, 10 layers, our generator; MPS-hostile
by design) and Qiskit's `PauliEvolutionGate` of the XXZ chain with
`LieTrotter(reps=10)` (a chain, which suits the MPS). Qevedo only. Each
call runs in a fresh process after one warm-up call, 5 rounds with the
backends interleaved, median, minimum and maximum; runs over 120 s are
stopped and say so. Every sector sample had exactly `k` ones; up to 20
qubits, 200,000 sector shots against the exact distribution gave total
variation distances of 0.01-0.33, at the level of sampling noise for 252
to 184,756 states (the Rust tests check the distribution at 5σ on smaller
sectors, and the amplitudes against the reference simulator).

With 0.1.32's kernel the sector won every half-filled case, 10 to 26
qubits (4.1-6.5× fewer amplitudes than the state vector): 1.25-10× on 1
and 4 threads, the least at 10-14 qubits (1.25-1.6× for hopping, runs of
1-4 ms), and 15-670× at low filling (20-24 qubits). Against the MPS on
random pairs it took 0.01-0.04 s where the MPS took 2.9-55 s or did not
finish in 120 s. On the Heisenberg chains the sector was 1.3-1.9× faster
at 40 qubits with 4 ones and 48 with 3 (17,296 and 91,390 amplitudes),
but the MPS was 2.0-2.4× faster at 48 qubits with 4 ones (194,580) and
2.4× (4 threads) to 8.7× (1 thread) at 40 qubits with 6 (3.8 million),
exact there too; `auto` keeps chains on the MPS. `auto_backend` in the CSV
is the choice of `choose_backend`: the threshold is now 4× fewer
amplitudes, so every half-filled row runs on the sector.

How much faster the kernel is (`compare_examples.py --only sector`,
`examples_before_after_sector_kernel.csv`, `examples/sector.rs`: the
sector's passes alone, 0.1.31 against 0.1.32 built from source on the same
machine, 9 interleaved rounds, 4 threads): the median per-round ratio
new / old was 0.21 at 48 qubits with 3 ones (random pairs and chain),
0.35 at 32 with 4, 0.54 at 40 with 4, 0.64-0.70 at half filling (20 and
24 qubits, random pairs and chain).

`compare_auto_builds.py` (`auto_before_after.csv`) runs `backend="auto"`
on random, QFT, Clifford+T and many-T circuits, and half-filled hopping,
with 0.1.30 and 0.1.31 interleaved in fresh processes, 7 rounds: the cost
of asking every circuit whether it keeps the number.
0.1.31 against 0.1.32 (`auto_before_after_sector_kernel.csv`, both built
from source): `run` medians 0.91-1.02 on the circuits the sector does not
take, and `choose_backend` 0.89-1.22 over 7 rounds, the 1.22 (random, 24
qubits; spread 0.64-1.37) at 0.99 over 21 rounds (`_recheck`). Half-filled
hopping on 18 qubits now runs on the sector, 0.49× the time; its
`choose_backend` takes 0.49 ms instead of 0.10 ms, since the plan is now
built in full instead of stopping at the sector's size.

## Reproducing

```sh
python3 -m venv .bench-venv
.bench-venv/bin/pip install qiskit qiskit-aer qsimcirq cirq-core ply stim matplotlib quimb

# State vector: Qevedo's time is printed; the QASM file feeds the others.
cargo run --release --example bench -- random 28 20 f32 4 14 --qasm /tmp/c.qasm
.bench-venv/bin/python benchmarks/compare.py /tmp/c.qasm --precision single --threads 32

# Clifford: surface code of distance 51, 51 rounds, 10,000 shots.
cargo run --release --example stabilizer -- surface 51 51 10000 --qasm /tmp/s.qasm
.bench-venv/bin/python benchmarks/compare_stim.py /tmp/s.qasm --shots 10000

# Noisy surface codes against Stim (and the Python package, for agreement).
cargo build --release --example stabilizer
(cd python && maturin develop --release)
.bench-venv/bin/python benchmarks/bench_noise.py

# Detection events of Stim's generated circuits against Stim
# (pip install pymatching; the Python package built as above).
.bench-venv/bin/python benchmarks/bench_detectors.py --distances 11,21,51
.bench-venv/bin/python benchmarks/bench_detectors.py --long

# MPP, PAULI_CHANNEL_2 and correlated errors: a toric-code memory against Stim.
.bench-venv/bin/python benchmarks/bench_mpp.py
.bench-venv/bin/python benchmarks/bench_mpp.py --long

# Records and detection events into NumPy, bool and bit-packed, against Stim.
.bench-venv/bin/python benchmarks/bench_output.py
# Aer noise models through Qiskit, against Aer (pip install qiskit-aer).
python benchmarks/bench_aer_noise.py
# Cirq circuits through cirq.Sampler, against Cirq, qsim and Stim
# (pip install cirq-core qsimcirq stimcirq).
python benchmarks/bench_cirq.py
# PennyLane QNodes against PennyLane's devices
# (pip install pennylane pennylane-lightning stim).
python benchmarks/bench_pennylane.py

# Two builds of the package, interleaved (each venv has one build installed).
.bench-venv/bin/python benchmarks/compare_builds.py --before /venv-old/bin/python --after /venv-new/bin/python

# MPS: 64 qubits, depth 20, χ ≤ 256, 1000 shots.
cargo run --release --example mps -- random 64 20 256 1000 --qasm /tmp/m.qasm
.bench-venv/bin/python benchmarks/compare_mps.py /tmp/m.qasm --max-bond 256 --shots 1000

# Clifford+T: 100 qubits, depth 30, 24 T gates, 1000 shots.
cargo run --release --example nearclifford -- 100 30 24 1000 --qasm /tmp/n.qasm
.bench-venv/bin/python benchmarks/compare_nearclifford.py /tmp/n.qasm --shots 1000 \
    --methods matrix_product_state,extended_stabilizer

# Pauli propagation: every case, Qevedo and pauli-prop (pip install pauli-prop).
cargo build --release --example pauliprop
.bench-venv/bin/python benchmarks/bench_pauliprop.py

# Light cones against Pauli propagation alone (the Python package built as above).
.bench-venv/bin/python benchmarks/bench_lightcone.py

# After editing results/*.csv:
.bench-venv/bin/python benchmarks/plot.py
```

`bench` takes the circuit (`random`, `qft`, `ghz`), qubits, depth, precision
(`f32`, `f64`), maximum fused qubits and region bits (0 turns cache blocking
off); `QVD_PLACEMENT=pcores|pthreads|allcores|all` selects the threads. The
`stabilizer` example takes `surface <distance> <rounds> <shots>` or
`random <qubits> <depth> <shots>`, with `--noise P` for depolarizing noise
and `--stim FILE` to write the circuit in Stim's format, or
`detectors <Stim file> <shots>` to time reading a Stim file, sampling its
detectors and making them shot-major;
`QVD_THREADS=pcores|all|<n>` selects the threads (P-cores by default). The `mps` example takes
`<random|grid|qft|ghz> <qubits | ROWSxCOLS> <depth> <max bond> [shots]`, and
the `nearclifford` example `<qubits> <depth> <T count> [shots] [--backend nc|sv|mps]`,
and the `pauliprop` example `<steps> <θ_h> <observable> [threshold] [max terms]`
(`QVD_THREADS=<n>` sets its threads).
