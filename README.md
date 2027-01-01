# qevedo-simulator

[![CI](https://github.com/qevedo/qevedo-simulator/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/qevedo/qevedo-simulator/actions/workflows/ci.yml)

The Qevedo simulator is a Rust crate (`qvd`) and the Python package
`qevedo-simulator` (imported as `qevedo.simulator`).

A quantum circuit simulator in Rust, built around one fact: on a modern CPU,
simulating a large circuit is limited by **memory bandwidth**, not by
arithmetic. Every gate on a 30-qubit state reads and writes 8–16 GiB, so the
fastest simulator is the one that makes the fewest passes over memory.

It has seven backends behind one interface: an AVX2 state vector; a
stabilizer backend for Clifford circuits, with Pauli noise and classical
feedback, that reads Stim's circuit files and returns detection events; a
near-Clifford backend (a Clifford frame around a small dense state, after
Clifft) for circuits with few non-Clifford gates, noise included; a matrix
product state backend for low-entanglement circuits; a number-sector
backend for circuits that never change the number of 1s (hopping,
exchange, Heisenberg and fermionic evolution), on the `C(n, k)` basis states
with `k` ones instead of all `2^n`; a sweep sampler for wide, shallow
circuits measured at the end, which measures each qubit as soon as its last
gate has run and reuses its place, so a shot holds only the qubits alive at
once; and Pauli propagation
for expectation values of circuits far beyond any state vector, such as
`<Z62>` of IBM's 127-qubit kicked Ising "utility" circuit, with the same
result as IBM's pauli-prop. Qiskit (backend, primitives, dynamic circuits
and Aer noise models), Cirq (`cirq.Sampler`) and PennyLane
(`qml.device("qevedo.simulator")`, adjoint gradients) circuits run on all of
them.

> **Benchmarks are being re-measured.** An audit in December 2026 found that
> several earlier comparisons were not fair to the other simulators: some
> were timed through a slower interface than their fastest one, left at
> default settings, given single-threaded numbers against our multi-threaded
> ones, or measured on different machines and versions. The headline
> speed-ups that used to be here have been removed. The sections below keep
> the old tables for reference, with notes where they are known to be
> wrong; new numbers will replace them, measured on one machine with each
> tool at its best settings. What is known so far, from spot checks on a
> shared i9-14900K ([`benchmarks/audit/`](benchmarks/audit/)):
>
> - **Stim:** on one thread, detection events of Stim's generated
>   distance-51 surface code (10,000 shots) take Qevedo 0.74–0.81 s and
>   Stim's fastest outputs 0.72–0.76 s: level. Qevedo on 8 threads in one
>   process takes 0.28 s; Stim runs one thread per process.
> - **Clifft 0.14:** faster than Qevedo's near-Clifford backend on circuits
>   with more T gates (8–12× at 24 T gates on 24 qubits). Qevedo is faster
>   on the benchmark's large circuits with few T gates, mostly because
>   Clifft's compile step costs more there.
> - Earlier comparisons with PennyLane Lightning timed its energies
>   together with a gradient; qsim ran at its default gate fusion; Aer's MPS
>   ran without LAPACK and on one thread; the Pauli propagation end-to-end
>   figure included a Qiskit Python step outside pauli-prop.

## How it works

| Technique | What it does | Effect measured here |
|---|---|---|
| Blocked state layout | 8 real + 8 imaginary floats per 64-byte cache line (qsim's layout); the 3 lowest qubits live inside one AVX2 register | Complex multiply-add is 4 FMAs, no shuffles |
| AVX2 + FMA kernels | Dense kernels for 1–6-qubit gates, a diagonal kernel, and controls that skip the uncontrolled half of the state | 1–4-qubit gates run at **97% of DRAM bandwidth** |
| Gate fusion | Merges dependent gates into up to 4-qubit matrices, respecting only true dependencies | 830 gates → 69 kernels; 9.3× faster |
| Cache-blocked stages | Applies every gate of a stage to 1 MiB regions that stay in L2; relabels qubits instead of moving them back; diagonal gates and controls never break a stage | 69 memory passes → 9; 2.2× faster |
| Huge pages, parallel first touch, P/E-core-aware thread pools | `mmap` + `MADV_HUGEPAGE`, pinned rayon pools | Bandwidth saturated with 8 P-cores; all 32 threads for compute-bound stages |
| Two-pass sampling | Any number of shots costs two passes over the state | 1M shots of 28 qubits: 0.6 s |

The design follows a deep-research survey of the fastest simulators and the
literature, in [`reports/`](reports/) (with the underlying notes in
[`research_notes/`](research_notes/)). [docs/DESIGN.md](docs/DESIGN.md)
explains how each finding maps to the code and what was measured.

## Results

The recorded data (CSV), the scripts that produced it and the charts are in
[`benchmarks/`](benchmarks/), with the full method in
[benchmarks/README.md](benchmarks/README.md).

> **Provisional.** These comparisons predate the December 2026 audit and
> are being re-measured (see the note at the top). Known problems include
> competitors timed through slower interfaces or at default settings,
> single-threaded tools compared with multi-threaded runs, mixed machines
> and versions, and some tables assembled by hand from printed output.

### State-vector simulation

> **Known problem (December 2026 audit):** The random circuits here are on a 1D line, which suits cache blocking; qsim's and Google's are 2D. Each competitor ran once at default fusion, through Python with one shot sampled, while Qevedo was timed in a Rust binary. qsim's QFT times did not reproduce in a recheck.

![State-vector benchmark: Qevedo vs qsim vs Qiskit Aer](benchmarks/charts/statevector.svg)

Same OpenQASM circuits, same machine, best of 16 or 32 threads for each
simulator. Random circuits are depth-20 Google-style circuits (√X, √Y, √W
on every qubit and CZ on a brick pattern); QFT is the quantum Fourier
transform.

| Circuit | Qubits | Precision | Qevedo | qsim 0.22 | Qiskit Aer 0.17 | Speed-up vs. best |
|---|---|---|---|---|---|---|
| Random | 26 | single | **0.43 s** | 1.84 s | 5.51 s | 4.3× |
| Random | 28 | single | **2.09 s** | 7.63 s | 23.0 s | 3.7× |
| Random | 30 | single | **9.75 s** | 30.4 s | 89.8 s | 3.1× |
| Random | 26 | double | **0.91 s** | — | 8.52 s | 9.4× |
| Random | 28 | double | **4.26 s** | — | 34.5 s | 8.1× |
| Random | 29 | double | **9.60 s** | — | 68.7 s | 7.2× |
| QFT | 26 | single | **0.18 s** | 9.75 s | 3.18 s | 17.5× |
| QFT | 28 | single | **0.98 s** | 43.2 s | 12.1 s | 12.3× |
| QFT | 30 | single | **4.44 s** | 192 s | 45.7 s | 10.3× |

Qevedo's times include allocating the state; the others include sampling one
shot, and qsim's include converting the circuit in Python. qsim's CPU
backend is single precision only. Amplitudes were checked against Qiskit Aer
(maximum difference 7×10⁻¹³ in double precision).

### Clifford circuits

> **Known problem (December 2026 audit):** Stim was given one instruction per line, which slows it down, and the columns were measured under different loads with version 0.1.0. Not a fair comparison.

![Stabilizer benchmark: Qevedo vs Stim vs Qiskit Aer](benchmarks/charts/stabilizer.svg)

Rotated surface code memory experiments (d rounds), 10,000 shots, from the
same OpenQASM file. Qevedo on 8 P-cores (single-threaded in brackets); Stim is
single-threaded. Details are in
[docs/DESIGN.md](docs/DESIGN.md#7-stabilizer-backend-stabilizer).

| Distance | Qubits | Gates | Measurements | Qevedo, 8 P-cores (1 thread) | Stim 1.16, reference + `FlipSimulator` | Stim `sample()` | Qiskit Aer 0.17 stabilizer |
|---|---|---|---|---|---|---|---|
| 11 | 241 | 6,160 | 1,441 | **0.001 s** (0.003 s) | 0.004 s | 0.11 s | 10.8 s |
| 21 | 881 | 44,520 | 9,681 | **0.010 s** (0.018 s) | 0.036 s | 0.32 s | 636 s |
| 51 | 5,201 | 652,800 | 135,201 | **0.14 s** (0.29 s) | 0.45 s | 6.9 s | — |
| 101 | 20,401 | 5,110,600 | 1,040,401 | **1.5 s** (4.4 s) | 12.4 s | 131 s | — |

These runs shared the machine with a virtual machine using 6–14 cores, so
absolute times are a little high; the Qevedo 8-core column was measured under
the heavier load ([details](benchmarks/README.md#clifford-circuits)). Stim's `sample()` returns shot-major arrays and is much slower
here; its flip simulator returns measurement-major results, as Qevedo does,
and is the fairer comparison.

The stabilizer backend runs a Stim-style reference shot on an inverse
tableau and propagates bit-packed Pauli frames for all other shots. Four
additions matter at this scale:
- the tableau switches between row and column layouts depending on whether
  gates or random measurements dominate;
- rows keep a bitmap of their nonzero words, so products of the sparse rows
  of a local code touch a few words instead of 319;
- gates on disjoint qubits run in parallel in the reference shot;
- frames run in parallel, cache-sized blocks.

Stim's times in this table were measured with one instruction per line
(`compare_stim.py` wrote its circuits that way), which slows Stim down:
by 1.7× at d = 21 and 1.07× at d = 51, measured on the 4-vCPU VM. The
script now groups consecutive instructions as Stim's own circuits do. The
fair comparison, re-run on that VM, is in the next section; there Stim and
Qevedo are within 1.3× of each other at d = 11 and 21, and Qevedo's lead starts
at d = 51.

### Noisy Clifford circuits (error correction)

> **Known problem (December 2026 audit):** Measured on a 4-vCPU VM; Stim ran once at d = 101, and half of its time there is a one-off reference sample that error-correction runs spread over millions of shots.

![Noisy stabilizer benchmark: Qevedo vs Stim](benchmarks/charts/noise.svg)

The same surface codes with uniform circuit-level depolarizing noise of
strength p = 0.001 (`library::with_depolarizing_noise`):
- `DEPOLARIZE1` after every one-qubit gate and `DEPOLARIZE2` after every
  two-qubit gate;
- a bit flip before every measurement and after every reset.

These match Stim's generated circuits with all their noise parameters set
to p. Both simulators run the same Stim file, written by Qevedo, with one
instruction per layer and channel. 10,000 shots, measured on a 4-vCPU Xeon
virtual machine (not the i9 above); Stim is single-threaded.

| Distance | Qubits | Qevedo, 4 vCPUs (1 thread) | Stim 1.16, reference + `FlipSimulator` | Stim `sample()` | Without noise: Qevedo, 4 vCPUs (1 thread) | Stim, reference + `FlipSimulator` |
|---|---|---|---|---|---|---|
| 11 | 241 | 0.009 s (**0.007 s**) | 0.008 s | 0.046 s | **0.005 s** (0.005 s) | 0.006 s |
| 21 | 881 | **0.040 s** (0.050 s) | 0.060 s | 0.51 s | 0.037 s (**0.030 s**) | 0.039 s |
| 51 | 5,201 | **0.54 s** (0.90 s) | 1.54 s | 13.3 s | **0.40 s** (0.57 s) | 0.83 s |
| 101 | 20,401 | **6.0 s** (14.9 s) | 37.5 s | 375 s | **4.1 s** (8.9 s) | 26.7 s |

With noise, Qevedo is 1.1–2.5× faster than Stim on one thread and 1.5–6.3×
faster on 4 vCPUs from d = 21 up. At d = 11 the run takes a few milliseconds
and the two are level. Errors cost little: Qevedo draws the gap to the next
error (geometrically distributed) instead of a random number per qubit and
shot, as Stim does. Its reference shot, the largest part at d = 101, does
not see the noise.

The two agree statistically. A detector (a stabilizer compared with its
value in the round before) fires at the same rate in both, within
sampling error. 200,000 shots, `benchmarks/bench_noise.py`:

| Code | p | Detectors | Qevedo detection rate | Stim detection rate | Largest \|z\| over detectors |
|---|---|---|---|---|---|
| d = 3, 3 rounds | 0.001 | 16 | 0.011983 | 0.011900 | 1.57 |
| d = 5, 5 rounds | 0.001 | 96 | 0.013543 | 0.013561 | 2.42 |
| d = 5, 5 rounds | 0.005 | 96 | 0.064268 | 0.064356 | 2.41 |
| d = 7, 7 rounds | 0.003 | 288 | 0.041984 | 0.041948 | 4.19 |

The d = 7 row's 4.19 is a single detector. Repeated with four other seeds,
the largest |z| was 2.4–3.3 and fell on a different detector each time,
which is what chance gives over 288 detectors. The tests also check
sampled distributions against exact ones summed over every combination of
errors.

### Stim's circuits and detection events

> **Known problem (December 2026 audit):** Stim was timed through `compile_detector_sampler().sample()`, its slowest output path. Its `sample_write` and `FlipSimulator` outputs are 4–11× faster, and level with Qevedo on one thread at d = 51. Stim does have measurement-major output (`FlipSimulator.get_measurement_flips`). The speed-ups below overstate Qevedo.

Decoders do not take measurement records but detection events: which
detectors (parities of measurements that are fixed without noise) fired,
and whether the logical observable flipped. Qevedo reads Stim's circuit
format with its `DETECTOR` and `OBSERVABLE_INCLUDE` annotations, `REPEAT`
blocks and measurement-flip probabilities (`M(p)`), and samples detection
events as Stim's detector sampler does, so Stim's own generated circuits
and the tools around them run unchanged.

Stim's `surface_code:rotated_memory_z`, d rounds, with all four of its
noise parameters at p = 0.001, 10,000 shots, the same text in both. Both
return shot-major NumPy arrays (detectors, observables), in one Python
process: bool, or bit-packed with eight detectors per byte. Qevedo's time
includes reading the text, and Stim's compiling its sampler. Measured on a
4-vCPU Xeon virtual machine (2.1 GHz, not the one of the table above);
Stim is single-threaded (`benchmarks/bench_output.py`,
`results/output.csv`).

| Distance | Detectors | Qevedo, 4 vCPUs | Qevedo, 1 thread | Stim 1.16 `compile_detector_sampler().sample` | Qevedo bit-packed, 4 vCPUs (1 thread) | Stim, `bit_packed=True` |
|---|---|---|---|---|---|---|
| 11 | 1,320 | 0.009 s | 0.012 s | 0.055 s | **0.009 s** (0.010 s) | 0.045 s |
| 21 | 9,240 | 0.080 s | 0.179 s | 0.593 s | **0.052 s** (0.090 s) | 0.423 s |
| 51 | 132,600 | 1.13 s | 1.97 s | 10.1 s | **0.99 s** (1.78 s) | 12.5 s |
| 101 | 1,030,200 | — | — | — | **13.6 s** (34.0 s) | 303 s |

With bool arrays, Qevedo is 2.4–5.1× faster than the faster of Stim's two
outputs on one thread, and 5.0–9.0× on 4 vCPUs. Bit-packed against
bit-packed, it is 4.5–8.9× faster on one thread and 5.0–22.3× on 4 vCPUs.
Stim's bit-packed output is slower than its bool output at d = 51 (as in
every run here), which widens the gap there. At d = 101 only the
bit-packed outputs fit: the result is 1.3 GB, where a bool array would be
10 GB on a 15 GB machine. The raw measurement records of `sample`
(measurement-major in Qevedo, shot-major in Stim's `compile_sampler`) show
the same: 0.72 s against Stim's 11.8 s at d = 51, and bit-packed at
d = 101 7.9 s against 312 s (20.9 s on one thread).

The statistics agree. 200,000 shots of each code, decoded by the same
PyMatching decoder (built from Stim's detector error model),
`benchmarks/bench_detectors.py`:

| Code | p | Detectors | Detection rate, Qevedo / Stim | Largest \|z\| over detectors | Logical error rate, Qevedo / Stim | \|z\| |
|---|---|---|---|---|---|---|
| d = 3, 3 rounds | 0.001 | 24 | 0.012322 / 0.012200 | 2.29 | 0.000825 / 0.000635 | 2.22 |
| d = 5, 5 rounds | 0.001 | 120 | 0.014646 / 0.014570 | 2.95 | 0.000145 / 0.000075 | 2.11 |
| d = 5, 5 rounds | 0.005 | 120 | 0.069166 / 0.069051 | 2.69 | 0.014225 / 0.014435 | 0.56 |
| d = 7, 7 rounds | 0.003 | 336 | 0.046054 / 0.046134 | 3.02 | 0.001200 / 0.001465 | 2.30 |
| d = 9, 9 rounds | 0.005 | 720 | 0.077522 / 0.077548 | 3.90 | 0.007065 / 0.006460 | 2.33 |

Four of the five logical error rates differ by more than two standard
errors, in both directions, which is more than chance usually gives. So
the smallest code was run again with 24 million shots in each simulator
(six seeds, `--long`): every detector and the observable agree, the
largest |z| is 1.64 (`results/detectors_long.csv`). The tests also check
every gate against Stim's states, each measurement basis and `M(p)`
against rates computed by hand, and detection events against the raw
measurement records shot by shot.

**Pauli product measurements and correlated errors.** Some codes measure
their stabilizers directly: Floquet codes such as the honeycomb code,
lattice surgery, and measurement-only versions of the surface and toric
codes are written with `MPP` (`MPP X0*X1 Z2*Z3*Z4*Z5`). Hardware noise
models add two-qubit Pauli channels with uneven probabilities
(`PAULI_CHANNEL_2`) and correlated errors (`E(p) X0 X1`, with
`ELSE_CORRELATED_ERROR` for mutually exclusive alternatives). Qevedo reads
all three. Each `MPP` product becomes rotations to Z, a CX ladder onto
one of its qubits, a Z measurement and the same gates undone, so the
reference shot and the frames need no new code. A chain of correlated
errors becomes one channel with the unconditional probability of each
product.

`benchmarks/bench_mpp.py` builds a toric-code memory of this kind: L×L
toric code, every stabilizer measured with `MPP(p)` for L rounds, with
`DEPOLARIZE1`, a biased `PAULI_CHANNEL_2` on edge pairs and correlated
`E`/`ELSE_CORRELATED_ERROR` chains on random pairs, p = 0.001, 10,000
shots of detection events (shot-major bool), on the same 4-vCPU machine
type as the table above:

| L | Qubits | Detectors | Qevedo, 4 vCPUs | Qevedo, 1 thread | Stim 1.16 `compile_detector_sampler().sample` |
|---|---|---|---|---|---|
| 10 | 200 | 2,000 | 0.021 s | **0.019 s** | 0.083 s |
| 20 | 800 | 16,000 | **0.162 s** | 0.173 s | 1.116 s |
| 30 | 1,800 | 54,000 | **0.787 s** | 0.898 s | 4.310 s |

Qevedo is 4.0–6.9× faster than Stim here (4.4–6.5× on one thread). Four
threads gain at most 1.14× at these sizes (and lose 10% at L = 10).

The statistics agree (`results/mpp_agreement.csv`, 200,000 shots each;
every noiseless run gave no detection events at all):

| Code | p | Detectors | Detection rate, Qevedo / Stim | Largest \|z\| over detectors | Logical error rate, Qevedo / Stim | \|z\| |
|---|---|---|---|---|---|---|
| L = 3, 3 rounds | 0.003 | 54 | 0.019126 / 0.018965 | 2.62 | 0.001095 / 0.001005 | 0.88 |
| L = 5, 5 rounds | 0.002 | 250 | 0.012692 / 0.012665 | 2.61 | 0.000075 / 0.000010 | 3.15 |
| L = 5, 5 rounds | 0.005 | 250 | 0.031039 / 0.031083 | 4.18 | 0.000380 / 0.000355 | 0.41 |
| L = 7, 7 rounds | 0.003 | 686 | 0.018442 / 0.018460 | 3.17 | 0.000020 / 0.000010 | 0.82 |

Two values in that table are large for chance: 15 logical failures
against 2 at L = 5, p = 0.002, and one detector at |z| = 4.18. So the
script's `--long` mode repeats the cases with millions of shots
(`results/mpp_long.csv`). With 12 million shots per simulator at L = 5,
the logical error rates are 0.0000314 / 0.0000359 (z = −1.90) at
p = 0.002 and 0.0004027 / 0.0003862 (z = 2.03) at p = 0.005; with 4
million at p = 0.01, 0.0122548 / 0.0121862 (z = 0.88) at L = 3 and
0.0031688 / 0.0031325 (z = 0.91) at L = 5. The largest detector |z| is
2.81–3.39, and the mean z² over detectors 0.99–1.05, except 1.44 over
the 54 detectors at L = 3. No difference keeps its sign from one run to
the next.
The parts are checked exactly as well: in the Python tests, on 300
random Clifford circuits with random `MPP` products, Qevedo's outcomes span
the same affine space as Stim's with the same per-bit rates, and the Rust
tests compare `MPP` against
the reference state vector, `PAULI_CHANNEL_2`'s order against Stim's,
and correlated chains and both channels against distributions summed
exactly over every error.

The reader takes every instruction of Stim 1.16: all of Stim's Clifford
gates (`ISWAP`, `SQRT_XX`, `XCY`, `CXSWAP`, `C_NXYZ`, ...), two-qubit
parity measurements (`MXX`, `MYY`, `MZZ`), `SPP`/`SPP_DAG`, heralded
errors (`HERALDED_ERASE`, `HERALDED_PAULI_CHANNEL_1`, run on one extra
qubit that records the herald), tags (`X_ERROR[leak](0.1) 0`) and
classical feedback (`CX rec[-1] 5`, `CY`, `CZ`, `XCZ`, `YCZ`; sweep bits
read 0, as in Stim's samplers given no sweep data). Feedback reads the
record as Stim does, flips and inversions included. In the
Python tests, 300 random circuits of all of these give the same outcome
spaces and rates as Stim, and a repetition code on erasure qubits with
heralds and `MZZ(p)` fires every detector at Stim's rate; the Rust tests
pin each gate's Pauli table to Stim's and `SPP` to its matrix.

Feedback is an instruction of its own (`Circuit.feedback("X", qubit,
clbit)` in Python): the stabilizer backend runs it in the reference shot
on that shot's result and in each shot's Pauli frame on the shots whose
result differs; the state vector runs it shot by shot. The Rust tests
check both against distributions summed exactly over every outcome and
error; 600 random circuits with feedback, flipped and inverted records,
`MPAD`, `MPP` and noise give the same outcome spaces, rates, pair
correlations and detector rates as Stim
(`benchmarks/compare_feedback_stim.py 600 2026`).

What is not there yet: sweep data (sweep bits always read 0), feedback on
the MPS and near-Clifford backends, writing detectors in `to_stim`, and
noise on the state-vector and MPS backends.

### Dynamic circuits (Qiskit `if_test`, OpenQASM `if`)

Qiskit's `if_test` on one classical bit (or one-bit register), with or
without `else`, whose bodies apply only Pauli gates, and OpenQASM's
`if (c[k]) x q;`, become the same feedback, so Clifford dynamic circuits
(teleportation, resets by measurement, the constant-depth GHZ preparation
of IBM's tutorials, repetition-code rounds) run on the stabilizer backend.
Through Qiskit's `backend.run` on a 4-vCPU VM, against Qiskit Aer 0.18.4
on the same circuit (`benchmarks/bench_dynamic.py`, every result checked
against the circuit's invariant):

| Circuit | Qubits | `if_test`s | Qevedo, 10,000 shots | Qiskit Aer | Aer / Qevedo (1,000 shots) |
|---|---|---|---|---|---|
| teleportation along 200 qubits | 200 | 199 | **0.028 s** | 4.03 s | 146× (54×) |
| constant-depth GHZ, 100 data qubits | 199 | 4,950 | **0.12 s** | 28.1 s | 238× (46×) |
| repetition code d = 50, 20 rounds, feedback resets | 99 | 980 | **0.12 s** | 19.6 s | 164× (58×) |

All 12 cases are in the [benchmarks README](benchmarks/README.md#dynamic-circuits-qiskit-if_test)
(24-238× in all). Aer simulates every shot again; Qevedo samples Pauli
frames off one reference shot. Not covered: conditions on several bits
(`expr.bit_xor`, register values), bodies with other gates, loops and
`switch`; Qevedo rejects them with a clear error, Aer runs them. In the
tests, 30 random Qiskit dynamic circuits (and 60 random OpenQASM 3
programs) match the `if`s applied literally, branch by branch.

### Noisy circuits from Qiskit (Aer noise models)

> **Known problem (December 2026 audit):** Aer ran without shot branching (`shot_branching_enable`), which can make its state-vector case much faster. These are comparisons of interfaces, not of methods.

`QevedoSimulator(noise_model=noise)` reads a Qiskit Aer `NoiseModel`:
`pauli_error`, `depolarizing_error`, `phase_damping_error` and other errors
that are Pauli channels become the simulator's Pauli channels, placed where
Aer applies them, and readout errors flip the recorded bits (symmetric
ones inside the shot, so `if_test` reads them as in Aer). Noisy Clifford
circuits then run on the stabilizer backend and noisy Clifford+T ones on
the near-Clifford backend. Through `backend.run` on a 4-vCPU VM, against
Qiskit Aer 0.18.4 with the same circuit and model (`benchmarks/bench_aer_noise.py`;
depolarizing p = 0.001 after CX, readout errors 0.001; every bit's rate
agrees with Aer's within 5 standard errors):

| Circuit | Qubits | Qevedo, 10,000 shots | Qiskit Aer | Aer / Qevedo (1,000 shots) |
|---|---|---|---|---|
| repetition code d = 50, 20 rounds | 99 | **0.082 s** | 27.8 s | 340× (121×) |
| repetition code d = 25, 10 rounds, feedback resets | 49 | **0.022 s** | 8.26 s | 381× (76×) |
| GHZ, 100 qubits | 100 | **0.0058 s** | 1.78 s | 305× (63×) |
| GHZ, 100 qubits, asymmetric readout | 100 | **0.036 s** | 1.77 s | 50× (30×) |

All 12 cases are in the [benchmarks README](benchmarks/README.md#noisy-circuits-with-an-aer-noise-model-qiskit),
including a noisy 16-qubit Clifford+T circuit, where Aer runs a state
vector per shot (113 s against 0.0049 s). Asymmetric readout errors are
applied in Python after the run, the slowest part here, and are not
allowed in circuits with `if_test`. Not covered: errors that are not
Pauli channels (amplitude damping, thermal relaxation, so the models of
`NoiseModel.from_backend`; reset errors, coherent rotations), errors
inside `if_test` bodies, and correlated readout errors; Qevedo rejects
them, naming the gate, and Aer runs them. In the tests, random dynamic
circuits under random noise models match a density-matrix evaluation of
Aer's documented behaviour, and agree with Aer itself.

### Circuits from Cirq

> **Known problem (December 2026 audit):** qsim ran at its default gate fusion (`f = 2`); larger fusion is faster on these circuits, so the qsim margins below may be gone. The stimcirq rows measure Python conversion, not Stim.

`qevedo.simulator.cirq.QevedoSampler` is a `cirq.Sampler`: Cirq's gates are
matched to the simulator's own by their matrices (global phase kept aside),
so a Clifford circuit is recognised as one whatever gate family it is
written in, and Clifford+T circuits reach the near-Clifford backend;
measurements anywhere (with `invert_mask` and repeated keys), resets,
`with_classical_controls` on one measured qubit with a Pauli body (as
feedback), and Pauli noise channels (`depolarize`, `bit_flip`,
`asymmetric_depolarize`, `phase_damp`, Kraus channels that are Pauli
channels, or a `noise=` model) all run. Through `cirq.Sampler.run` on a
4-vCPU VM, conversion included, against each simulator that can run the
case (`benchmarks/bench_cirq.py`, every result checked: cross-entropy
against the exact distribution, GHZ and teleportation invariants, the
repetition code's detector rates against Stim's):

| Circuit | Qubits | Shots | Qevedo | qsim 0.22.1 | Stim 1.16 (stimcirq) | Cirq 1.7 |
|---|---|---|---|---|---|---|
| random (FSim), 14 cycles | 26 | 1,000 | **2.06 s** | 4.14 s | — | — |
| Clifford+T, 33 T | 24 | 1,000 | **0.128 s** | 0.538 s | — | 10.1 s |
| GHZ | 1000 | 10,000 | **0.034 s** | — | 0.080 s | — |
| teleportation, classical control | 200 | 10,000 | **0.021 s** | — | 0.050 s | — |
| repetition d = 31, 31 rounds, p = 0.001 | 61 | 10,000 | **0.084 s** | — | 0.250 s | — |

All 10 cases are in the [benchmarks README](benchmarks/README.md#cirq-circuits-cirqsampler)
(1.2–4.2× against qsim, 1.1–3.0× against Stim, 38–19,600× against Cirq's
own simulators). The smallest margins are at the small end (random circuits
of 20 qubits, 1.2× qsim; teleportation along 50 qubits, 1.1× Stim), where
reading the circuit in Python is a large part of Qevedo's time. Not
covered: channels that are not Pauli channels (amplitude damping), readout
confusion matrices, and classical control on several bits or with
non-Pauli bodies; Qevedo rejects them, naming the operation, and Cirq's
simulators run them. In the tests, every gate family (and 60 random
circuits) gives Cirq's final state exactly, global phase included, and 24
random noisy dynamic circuits match an exact density-matrix evaluation.

### Circuits from PennyLane

> **Known problem (December 2026 audit):** With trainable parameters, `lightning.qubit` computes a full adjoint gradient on every energy call by default, so the energy speed-ups below compare an energy with an energy plus a gradient.

`qml.device("qevedo.simulator")` is a PennyLane device: with shots, each
tape runs on the method `run` picks (stabilizer, near-Clifford, state
vector, MPS), Pauli noise channels included; without shots, Pauli-sum
expectation values of large Clifford circuits come from exact Pauli
propagation, expectation values of smaller circuits from a Rust pass over
a double-precision state vector, and everything else from that state
vector in NumPy. Gradients of exact expectation values come from adjoint
differentiation (Jones & Gacon, arXiv:2009.02823) in Rust: one forward and
one backward pass give every derivative (`qevedo.simulator.gradient` from
Python). Through `qml.QNode` on a 4-vCPU VM, PennyLane's tape handling included,
against PennyLane's devices (`benchmarks/bench_pennylane.py`, every result
checked against an exact reference):

| Case | Qubits | Shots | Qevedo | lightning.qubit 0.45 | default.clifford | default.qubit / default.mixed |
|---|---|---|---|---|---|---|
| VQE energy, Ising H | 24 | exact | **0.943 s** | 38.6 s | — | 66.2 s |
| VQE gradient, 72 parameters | 12 | exact | 0.0120 s (adjoint) | **0.0084 s** (adjoint) | — | 0.0643 s (backprop) |
| VQE gradient, 160 parameters | 20 | exact | **0.432 s** (adjoint) | 1.279 s (adjoint) | — | 9.15 s (backprop) |
| VJP of 16 outputs, `device_vjp=True` | 16 | exact | 0.0611 s (adjoint) | **0.0511 s** (adjoint) | — | 0.4545 s (backprop) |
| GHZ, `qml.counts()` | 1000 | 10,000 | **0.142 s** | — | 1.555 s | — |
| Clifford energy, depth 10 | 1000 | exact | **0.397 s** | — | 0.432 s | — |
| Clifford+T, 16 T, `<Z>` per wire | 24 | 10,000 | **0.0381 s** | 8.65 s (exact) | — | 91.1 s |
| noisy Clifford+T, 4 T | 10 | 10,000 | **0.0213 s** | — | — | 28.8 s (exact, default.mixed) |

All 11 cases are in the [benchmarks README](benchmarks/README.md#pennylane-qnodes-qmldeviceqevedosimulator).
Weaknesses: at 12 qubits gradients are slower than Lightning's adjoint
(0.70× in the recorded best-of-3 run; millisecond rows move by tens of
percent between runs on the VM), and so is the 16-qubit device VJP
(0.84×), since PennyLane's tape handling dominates both and the
device computes derivatives in a second call after the forward run (a QNode
with `grad_on_execution=True` gets both from one call, which makes plain
evaluations with trainable parameters slower); `qml.var`, `qml.probs` and
`qml.state` are differentiated by parameter shift. Exact Clifford energies
are level with `default.clifford` (0.91× at 100 qubits, 1.09× at 1000),
since building the tape in PennyLane takes most of either device's time.
Mid-circuit measurements are deferred by PennyLane (extra qubits) rather
than run as feedback; noise needs shots. In the tests, every gate family
and 40 random circuits give `default.qubit`'s state exactly, global phase
included; exact measurements, Pauli propagation, gradients (every
parameterized gate family, against backprop) and mid-circuit measurements
agree with `default.qubit`, and sampled noise with `default.mixed`.

### Low-entanglement circuits (MPS)

> **Known problem (December 2026 audit):** Aer ran with `mps_lapack=False` and one OpenMP thread for its MPS, and quimb's time is mostly per-shot Python sampling; competitors ran once, Qevedo best of 3, under heavy load.

![MPS benchmark: Qevedo vs Qiskit Aer vs quimb](benchmarks/charts/mps.svg)

1000 shots each, the same truncation in all three (at most χ singular
values per bond, discarded weight below 10⁻¹⁶), 8 threads. Random 1D
circuits are brick-pattern versions of the random circuits above; the grid
circuit applies CZ on all four coupler orientations of an 8×8 grid in turn.

| Circuit | χ cap | Qevedo | Qiskit Aer 0.17 MPS | quimb 1.15 `CircuitPermMPS` | Fidelity estimate |
|---|---|---|---|---|---|
| Random 1D, 64 qubits, depth 10 | 256 | **0.018 s** | 0.25 s | 10.3 s | 1 (exact, χ = 32) |
| Random 1D, 64 qubits, depth 20 | 256 | **8.5 s** | 114 s | 31.9 s | 1.8×10⁻⁵ |
| Random 1D, 100 qubits, depth 16 | 128 | **1.9 s** | 18.0 s | 25.5 s | 7.6×10⁻⁷ |
| Random 8×8 grid, depth 10 | 64 | **6.3 s** | 10.2 s | 18.4 s | 10⁻¹⁶ |
| QFT, 100 qubits | 256 | **0.040 s** | 0.11 s | 21.7 s | 1 (χ = 1) |
| Random 1D, 64 qubits, depth 12, labels scrambled | 64 | **0.049 s** | 21.3 s | 26.6 s | 1 (Qevedo), 2×10⁻¹³ (quimb) |

Qevedo's fidelity estimates agree with quimb's to four digits on the 1D
circuits. Low numbers are the circuits' entanglement exceeding χ, not
numerical trouble: on a 4×5 grid small enough to check against the exact
state, the estimate tracks the true overlap within a factor of two.
quimb's time is mostly sampling, which it does shot by shot in Python.
On the last row the circuit's qubit labels are permuted at random, as for a
circuit written for other hardware. Qevedo places the qubits on the chain by
their interactions first, so the circuit stays exact at χ = 64; the others
route every gate as long-range. The runs shared the machine with a busy
virtual machine (Qevedo's column was measured last, under the heavier load).

The MPS is SVD-bound. Gates that cannot truncate run in parallel layers.
Gates that may truncate run one at a time, so that every truncation sees
the exact state; truncating a whole layer at once lost up to 3000× in
fidelity. Capped bonds use a Gram-matrix eigendecomposition, about twice as
fast as an SVD. Details are in
[docs/DESIGN.md](docs/DESIGN.md#8-matrix-product-state-backend-mps).

### Clifford+T circuits (near-Clifford)

> **Known problem (December 2026 audit):** The noiseless table against Aer below predates the audit (one run per tool, 8 threads only, version 0.1.0). The noisy comparison with Clifft further down was re-measured in 0.1.24 following the rules in CLAUDE.md.

Random Clifford+T circuits (`library::random_clifford_t`: layers of random
one-qubit Cliffords and CX on random pairs, with T gates on random qubits),
1000 shots, 8 threads.

![Clifford+T benchmark: Qevedo vs Qiskit Aer](benchmarks/charts/nearclifford.svg)

| Circuit | Peak active qubits | Qevedo near-Clifford | Qevedo state vector | Qiskit Aer state vector | Aer extended stabilizer (approximate) | Aer MPS |
|---|---|---|---|---|---|---|
| 24 qubits, depth 20, 10 T | 10 | **0.003 s** | 0.55 s | 2.9 s | 508 s | > 600 s |
| 30 qubits, depth 20, 12 T | 12 | **0.003 s** | 51 s | 210 s | > 600 s | > 600 s |
| 60 qubits, depth 20, 16 T | 16 | **0.013 s** | — | — | > 600 s | > 600 s |
| 100 qubits, depth 30, 24 T | 23 | **0.85 s** | — | — | over its 63-qubit limit | > 600 s |
| 200 qubits, depth 40, 20 T | 20 | **0.11 s** | — | — | over its 63-qubit limit | > 600 s |

Runs were stopped at 600 s. The state vector is double precision (Qevedo's
30-qubit run spends most of its time on the CX gates between random qubit
pairs, which fuse poorly). The CX layers make these circuits highly
entangled, which is why the MPS methods cannot follow.

The backend keeps `|ψ> = C (|φ> ⊗ |0...0>)`. `C` is a Clifford frame (an
inverse stabilizer tableau), and `φ` is a dense state of the few *active*
qubits:
- Clifford gates only update `C`.
- A non-Clifford rotation activates at most one qubit.
- Measurements retire active qubits again.

The cost is exponential only in the peak number of active qubits. A dry run
of the frame computes that peak exactly before simulating, and `Backend::Auto`
uses it to choose this backend when it beats the state vector by a wide
margin. Final measurements are sampled with per-shot Pauli frames, so 1000
shots cost little more than one.

**Noise on Clifford+T circuits.** The near-Clifford backend samples Pauli
noise too (all of Stim's channels that Qevedo takes), as Clifft does: each
shot carries a Pauli frame, errors multiply into it, and shots share a
dense state until an error makes a rotation act differently on them and no
Pauli in the frame can make up the difference
(details in [docs/DESIGN.md](docs/DESIGN.md#9-near-clifford-backend-nearclifford)).
Noisy circuits that are not Clifford used to be refused by every backend;
`Backend::Auto` now sends them here.

Against Clifft 0.14.0 (the latest release) on random Clifford+T circuits
(depth layers of random one-qubit Cliffords and CX on a random matching, T
or T† on random qubits) with uniform depolarizing noise of strength p, the
same circuit in both (`benchmarks/bench_noisy_nearclifford.py`, 4-vCPU
Xeon VM, qevedo-simulator 0.1.25). Each cell is the median of 5
interleaved rounds after a warm-up; the CSV has the minimum and maximum,
and 1,000 and 100,000 shots too. Qevedo's time is a whole `run`
(compile, sample, counts). Clifft's compile is a one-off cost and is shown
on its own; its sample time is `clifft.sample` on the compiled program
with `bit_packed=True` (its fastest option here:
`results/noisy_nearclifford_clifft_knobs.csv`), without converting or
counting its records. These are the script's own circuits, not a standard
suite: the standard Clifford+T sampling circuits (magic-state
cultivation) are Stim files with `T` gates, which Qevedo's reader does
not take yet. 10,000 shots (`results/noisy_nearclifford.csv`):

| Circuit | p | Peak active qubits (Qevedo / Clifft) | Clifft compile | Qevedo, 1 thread | Clifft sample, 1 thread | Qevedo, 4 threads | Clifft sample, 4 threads |
|---|---|---|---|---|---|---|---|
| 24 qubits, depth 20, 10 T | 0.001 | 10 / 5 | 0.0126 s | 0.0071 s | **0.0020 s** | 0.0048 s | **0.0009 s** |
| 60 qubits, depth 20, 12 T | 0.001 | 12 / 5 | 0.0571 s | 0.0142 s | **0.0028 s** | 0.0076 s | **0.0012 s** |
| 60 qubits, depth 20, 12 T | 0.01 | 12 / 5 | 0.0516 s | 0.0209 s | **0.0092 s** | 0.0086 s | **0.0031 s** |
| 100 qubits, depth 30, 14 T | 0.001 | 14 / 5 | 0.2935 s | 0.0263 s | **0.0082 s** | 0.0147 s | **0.0025 s** |
| 200 qubits, depth 40, 12 T | 0.001 | 12 / 11 | 1.0932 s | **0.0445 s** | 0.1350 s | **0.0287 s** | 0.0351 s |
| 24 qubits, depth 20, 16 T | 0.001 | 16 / 8 | 0.0128 s | 0.0161 s | **0.0088 s** | 0.0084 s | **0.0027 s** |
| 24 qubits, depth 20, 20 T | 0.001 | 15 / 13 | 0.0145 s | **0.0483 s** | 0.2000 s | **0.0205 s** | 0.0524 s |
| 24 qubits, depth 20, 24 T | 0.001 | 15 / 13 | 0.0150 s | **0.0527 s** | 0.2135 s | **0.0175 s** | 0.0559 s |
| 40 qubits, depth 20, 24 T | 0.001 | 14 / 11 | 0.0325 s | **0.0347 s** | 0.0631 s | **0.0132 s** | 0.0162 s |

Plainly: once a circuit is compiled, Clifft samples faster than Qevedo on
the circuits with few T gates, 1.5–9.3× on the 24-, 60- and 100-qubit
rows with 10–16 T (at every shot count and thread count measured).
Clifft keeps fewer qubits active (5 where Qevedo keeps 10–14) and runs
each shot through a compact plan. Qevedo samples faster on the T-heavy
24-qubit circuits (1.3–9.1×; 5.0–9.1× at 100,000 shots), at 200 qubits
from 10,000 shots up (up to 4.8× on one thread; Clifft is faster there at
1,000 shots) and on the 40-qubit, 24-T circuit from 10,000 shots up. It
needs no separate compile: counting Clifft's compile, Qevedo's whole run
is faster at 1,000 and 10,000 shots on every circuit, while at 100,000
shots Clifft's compile plus sample is faster on four of the nine on one
thread (24 qubits 10 T and 16 T, both 60-qubit rows; 1.15–2.23×). The
peak column is that of a one-shot run, which makes no early copies
(`MIN_WORK`). Clifft's kernels use AVX-512; Qevedo's x86-64 wheels use AVX2.

**Early measurements** (0.1.24, `nearclifford/hoist.rs`). Until 0.1.23
the T-heavy rows were where Qevedo lost badly: the dense part only
shrinks at measurements, and with every qubit measured at the end the
24-qubit, 24-T circuit kept up to 21 qubits active, so every group of
shots that errors had split off worked on 2^21 amplitudes (3.0 s on one
thread at 10,000 shots, against Clifft's 0.31 s). Measuring `Z_q` at the
end is the same as measuring earlier the Pauli `Q` that `Z_q` is when
carried back through the Cliffords in between, as long as `Q` commutes
with every rotation, measurement and reset on the way (Clifft's compiler
also measures early). Qevedo adds such an early copy of each measurement,
just before the earliest rotation it can pass, and keeps the original,
which then reads a fixed outcome off the shots' frames, errors after the
copy included. Dropping the copy's result is the channel
`ρ → (ρ + QρQ)/2`, which passes everything the walk passed and arrives at
the original as a Z dephasing that a Z measurement cannot see, so the
counts keep their distribution exactly. The peak falls to 15. Copies are
not free: shots then split by the copies' outcomes mid-circuit, and every
group runs the rest of the program alone. On the circuits that peak at
10–14 qubits, copies everywhere made runs 1.9–3.6× slower, so they are
made only where the dense part would otherwise reach 16 qubits (1 MiB of
amplitudes), and those circuits run as before. Paired against 0.1.23 on
the same machine (`compare_noisy_builds.py`,
`results/noisy_nearclifford_before_after*.csv`): at 10,000 shots the T-heavy circuits take 0.837 (24 qubits, 16 T), 0.157 (20 T), 0.032 (24 T: 2.86 → 0.087 s) and 0.050 (40 qubits, 24 T) of 0.1.23's time on one thread (medians of paired ratios over 5 rounds; 0.041-0.953 on 4 threads), and 0.04-0.21 at one shot from 20 T up; the circuits without copies time as before (40-round rechecks 0.983-1.025, one shot 0.958-1.023) and keep 0.1.23's counts for a seed.

**Cheaper small groups** (0.1.25, `nearclifford/noisy.rs`). Once errors
and the final measurements have split the shots, most groups hold one
shot or a few, and each step of such a group used to gather a column of
bits into a fresh vector: on the 24-qubit, 10-T circuit at 10,000 shots
that was 180,000 allocations, about a quarter of the run's instructions,
against a tenth in the dense kernels. Steps now read and write each live
shot's row in place, reuse two buffers per batch, keep a group's own
dense state in its `Arc`, and flip the rows of a 50/50 measurement's
outcomes with a mask instead of a branch on each shot's coin (that
branch alone mispredicted 941,000 times on the 200-qubit circuit). The
random draws are the same, so the counts for a seed are 0.1.24's (78
seeded runs). Paired against 0.1.24 (`compare_noisy_builds.py`,
`results/noisy_nearclifford_before_after*.csv`), 10,000 shots, medians of
paired ratios over 7 rounds: 0.549–0.924 on one thread (24 qubits 16 T
0.549, 40 qubits 24 T 0.553, 24 qubits 10 T 0.793, 200 qubits 0.924) and
0.566–0.973 on four, with two 60-qubit four-thread cases at 1.057 and
1.046 that read 0.862 and 0.945 over 40 rounds; one shot 0.906–1.024
(rechecks of the three cases above 1.03: 0.981–1.009 over 30 rounds).

**Counts without a string per shot** (0.1.26, `nearclifford/mod.rs`). With
noise, nearly every shot ends in a group of its own, and each one's
classical bits became a `Vec<bool>`, then a `String`, then an entry in the
counts map: two allocations per shot and about a fifth of the
instructions of a 10,000-shot run of the 24-qubit, 10-T circuit. The
records now go into one buffer of words, are sorted as integers, and get a
string only once per distinct outcome. The random draws are the same, so
the counts for a seed are 0.1.25's (276 seeded runs). Paired against
0.1.25 (`compare_noisy_builds.py`, `results/noisy_nearclifford_before_after*.csv`),
10,000 shots, medians of paired ratios over 7 rounds: 0.796–0.977 on one
thread and 0.791–0.987 on four, except three cases that read 0.960–1.026
in 40-60-round rechecks (24 qubits 24 T on one thread is the slowest at
1.026); one shot 0.956–1.028, its three cases above 1.03 at 0.994–1.013
over 30-60 rounds. In Rust on one thread (16 alternated pairs) the
24-qubit 10-T circuit takes 0.785 of 0.1.25's time at 10,000 shots and
0.649 at 100,000. The gain is mostly fewer allocations: this version runs
slightly more instructions than 0.1.25 on that circuit (77.7M against
75.2M), because each distinct outcome is still inserted into the map.

**Counts maps filled from the largest outcome down** (0.1.27,
`simulator.rs`, every backend). The standard library's B-tree compares a
new key with each node's keys from the left, so the in-order inserts above
compared every outcome with every key on its path. The distinct outcomes
now go in from the largest down, one comparison per level, with no
temporary buffers; the state-vector, stabilizer and MPS backends share the
same code, which also writes each string as bytes instead of a `Vec<bool>`
and `char`s. The map is the same (counts identical to 0.1.26 on 36 seeded
runs). On one thread the 24-qubit, 10-T circuit at 10,000 shots runs
67.1M instructions instead of 77.4M. Paired against 0.1.26
(`compare_examples.py`, `results/examples_before_after.csv`, 9 rounds),
the state vector's `shots` example (24 qubits, 1M shots, mostly distinct
outcomes) takes 0.790 of the time (0.862 → 0.686 s); the noisy
near-Clifford circuits at 10,000 shots read 0.83–1.02 in paired medians
after 20-40-round rechecks, and one-shot runs are unchanged within the
VM's noise.

Earlier changes, in short: since 0.1.9 the shared frame's work is
compiled once into a program that one group of shots at a time runs
through; 0.1.10 added AVX2 dense kernels; since 0.1.11 a shot keeps one
sign bit per rotation and measurement instead of a Pauli frame (which bits
an error flips is worked out once per run); since 0.1.12 errors no longer
split shots off at a rotation that brings a new qubit into the dense part
(that qubit is in `|0>` and a Z on it turns the rotation's angle around);
since 0.1.13 a split copies a few words per shot. The noise-rate sweep
(`results/noisy_nearclifford_sweep.csv`) predates the audit and was not
rerun: it times Clifft 0.13 with its compile on every repeat.

The results agree. 200,000 shots each with Clifft 0.14
(`results/noisy_nearclifford_agreement.csv`, measured with 0.1.24): the
whole distributions of three 6- and 8-qubit circuits pass a chi-square
test of homogeneity (p-values 0.522, 0.111, 0.649), and every qubit's rate
of reading 1 agrees on 24 and 60 qubits (largest |z| 2.09 and 3.44, mean
z² 1.05 and 1.42) and on the two T-heavy 24-qubit circuits where Qevedo
measures early (largest |z| 1.88 and 3.34, mean z² 1.11 and 1.29). The tests
check sampled distributions against exact ones summed over every
combination of errors, including a circuit whose errors strike just
before each qubit joins the dense part, and the same with early copies of
every measurement forced on (`run_with_early_measurements` with
`min_peak` 0), with mid-circuit measurements, resets and errors between a
copy and its original. Circuits that get no copies keep 0.1.23's counts
for a seed (76 seeded runs over 7 circuits, 1 to 10,000 shots, 1 and 4 threads); those that do draw differently. Noiseless
circuits never get copies.

### Expectation values (Pauli propagation)

> **Known problem (December 2026 audit):** The end-to-end figures include a Qiskit Python step outside pauli-prop's algorithm, and the 4-thread figures compare with a single-threaded tool. On one thread against pauli-prop's propagation alone, Qevedo is 2.4–5.5× faster in this data.

![Pauli propagation benchmark: Qevedo vs IBM pauli-prop](benchmarks/charts/pauliprop.svg)

`<Z62>` of the kicked Ising circuit of IBM's utility experiment (Kim et
al., Nature 618, 500 (2023)): 127 qubits on the Eagle heavy-hex lattice,
each step `RX(θ_h)` on every qubit and `RZZ(-π/2)` on all 144 couplers.
Strings with coefficients below the threshold are dropped, the same in
both. Measured on a 4-vCPU Xeon virtual machine, not the i9 above.

| Steps | θ_h | Threshold | Value | Strings | Qevedo, 4 threads | Qevedo, 1 thread | IBM pauli-prop 0.2.1, total | pauli-prop, propagation only |
|---|---|---|---|---|---|---|---|---|
| 20 | 0.2 | 10⁻⁵ | 0.978495 | 25,041 | **0.25 s** | 0.25 s | 5.7 s | 1.2 s |
| 20 | 0.4 | 10⁻⁵ | 0.834608 | 1,162,230 | **9.6 s** | 27.4 s | 191 s | 152 s |
| 20 | 0.6 | 10⁻⁴ | 0.463959 | 587,226 | **6.1 s** | 18.0 s | 89 s | 73 s |
| 5 | 1.2 | 10⁻⁶ | 0.048770 | 2,047,259 | **0.74 s** | 2.3 s | 87 s | 7.6 s |
| 5 | 1.4 | 10⁻⁶ | 0.004617 | 469,018 | **0.23 s** | 0.65 s | 13.3 s | 1.6 s |

Both return the same value, keep the same strings and drop the same
total coefficient in every case. pauli-prop runs on one thread; its total
includes moving the Clifford gates out in Python and evolving the final
strings through them in Qiskit, which dominates when millions of strings
remain.

The observable, a sum of Pauli strings, is propagated backwards through
the circuit; each non-Clifford rotation can split a string in two, and
strings with small coefficients are dropped (the sparse Pauli dynamics of
Begušić, Gray and Chan, arXiv:2308.05077). Cliffords collect in a frame
and cost nothing, and the strings live in 64 hash maps that a rotation
updates in two parallel passes. The sum of the dropped coefficients
bounds the error and is reported, but it is loose: at 20 steps it is
above 1 in the table, and the practical check is convergence as the
threshold falls (10⁻⁵, 10⁻⁶ and 10⁻⁷ give 0.048586, 0.048771 and 0.048772
at 5 steps, θ_h = 1.2). At 20 steps and θ_h = 0.6 the value is not
converged (0.464 at 10⁻⁴, 0.570 at 10⁻⁵ with 42 million strings), and
finer thresholds or larger θ_h run out of this machine's 15 GB. Details
are in [docs/DESIGN.md](docs/DESIGN.md#10-pauli-propagation-pauliprop).

**With noise** (0.1.29). Pauli noise channels in the circuit, or an Aer
noise model of Pauli errors for a Qiskit circuit, are exact in the
propagation: each channel scales every string by `1 - 2 Σ p_E` over the
errors it anticommutes with and adds none, so strings of high weight
fade (Angrisani et al., arXiv:2501.13101). The same circuit with
`DEPOLARIZE1(p)` after every RX and `DEPOLARIZE2(p)` after every RZZ
(`benchmarks/bench_pauliprop_noise.py`, Qevedo only, same VM, median of
5 interleaved rounds; "change" is how far the value moves when the
threshold is divided by 10):

| θ_h | Threshold | p | Value | Strings | 4 threads | 1 thread | Change at threshold/10 |
|---|---|---|---|---|---|---|---|
| 0.4 | 10⁻⁵ | 0 | 0.834608 | 1,162,230 | 4.64 s | 20.4 s | 0.0069 |
| 0.4 | 10⁻⁵ | 10⁻³ | 0.766460 | 673,106 | 4.50 s | 17.5 s | 0.0025 |
| 0.4 | 10⁻⁵ | 10⁻² | 0.332538 | 20,248 | 0.77 s | 1.03 s | 0.0003 |
| 0.6 | 10⁻⁴ | 0 | 0.463959 | 587,226 | 2.63 s | 9.30 s | 0.106 |
| 0.6 | 10⁻⁴ | 10⁻³ | 0.449590 | 327,280 | 2.89 s | 7.18 s | 0.053 |
| 0.6 | 10⁻⁴ | 10⁻² | 0.218194 | 7,576 | 0.57 s | 0.63 s | 0.0052 |

At p = 10⁻³ the run keeps 42-44% fewer strings but takes about as long:
applying the channels (one per gate) costs as much as the strings saved.
At p = 10⁻² it is 6× faster on four threads and 15-20× on one, and the
value is closer to converged at the same threshold. No other tool was
timed with noise. Values are checked against Aer's density matrix with
the same noise model on small circuits.

**On the light cone** (0.1.30). `expectation` first cuts the circuit
down to the observable's light cone: walking back from the observable,
each qubit carries the Paulis the observable can have there, and a gate
that commutes with all of them is dropped (a diagonal gate where only Z
can be, an X rotation where only X can be, any gate outside its reach),
as are controlled gates on qubits still in `|0>`. When the rest acts on
at most `max_cone_qubits` qubits (24 by default) and holds a non-Clifford
rotation, a state vector on those qubits gives the value exactly; the
whole observable is tried first, then each term. On the kicked Ising
circuit `<Z62>` after 5 steps has a 19-qubit typed cone (the plain light
cone has 81 qubits) and comes out exact in 0.013-0.014 s on 4 threads,
where Pauli propagation at 10⁻⁵ took 0.022-0.26 s and was off by up to
1.9e-4 (`benchmarks/bench_lightcone.py`, Qevedo only). Weak spot: a sum of
many local terms runs one state vector per term, so the mean
magnetisation at 5 steps, θ_h = 0.4, took 0.78 s instead of 0.073 s (for
an exact value where Pauli propagation was 2.0e-3 off);
`max_cone_qubits=0` restores Pauli propagation alone. Wider cones go to
Pauli propagation on the reduced circuit, which skips the dropped
rotations (6 steps, θ_h = 0.7: 2.7× faster, same strings). Noisy circuits
and Clifford circuits are not cut. Details in
[benchmarks/README.md](benchmarks/README.md#expectation-values-on-light-cones).

### Circuits that keep the number of 1s (number sector)

Exchange (`XX + YY`), Givens rotations, phases and `SWAP` never move
amplitude between basis states with different numbers of 1s. Started from
a basis state with `k` ones, such a circuit's state has `C(n, k)`
amplitudes: 35,960 for 4 ones in 32 qubits instead of 4.3 billion. The
`number_sector` backend (0.1.31) reads the property off the gates (the
gates that prepare the start state, then blocks of at most two qubits,
since `RXX` and `RYY` each change the number and only their product
keeps it), and simulates exactly in the sector. Since 0.1.32 a pass visits
only the groups of states a block mixes, and skips the states it only
multiplies by a global phase. `auto` uses it when the sector is at least
4 times smaller than the state vector, and instead of the MPS unless the
circuit is a chain of neighbouring pairs, where the MPS was faster once
the sector passed about 100,000 amplitudes.

Qevedo against itself, 1,000 shots, median of 5 interleaved runs on a
4-vCPU VM, conversion from Qiskit not timed
([`benchmarks/bench_sector.py`](benchmarks/bench_sector.py),
`results/sector.csv`). `hopping` is 10 layers of `rxx·ryy·rzz` on random
pairs (our generator); `heisenberg` is Qiskit's own
`PauliEvolutionGate` of the XXZ chain with `LieTrotter(reps=10)`.

| Circuit | Qubits | Ones | Amplitudes | Number sector, 4 threads (1) | Other backend, 4 threads (1) |
|---|---|---|---|---|---|
| hopping | 12 | 6 | 924 | **0.0018 s** (0.0013) | state vector 0.0023 s (0.0021) |
| hopping | 20 | 4 | 4,845 | **0.0035 s** (0.0032) | state vector 0.054 s (0.138) |
| hopping | 24 | 3 | 2,024 | **0.0027 s** (0.0025) | state vector 0.50 s (1.68) |
| hopping | 24 | 12 | 2,704,156 | **0.46 s** (1.49) | state vector 1.43 s (5.42) |
| hopping | 26 | 13 | 10,400,600 | **1.62 s** (5.46) | state vector 9.66 s (—) |
| hopping | 32 | 4 | 35,960 | **0.014 s** (0.015) | MPS 46.6 s (55.0) |
| hopping | 40 | 4 | 91,390 | **0.039 s** (0.037) | MPS stopped at 120 s |
| hopping | 48 | 3 | 17,296 | **0.016 s** (0.011) | MPS 7.02 s (2.94) |
| heisenberg | 24 | 4 | 10,626 | **0.0084 s** (0.0080) | state vector 1.32 s (3.77) |
| heisenberg | 24 | 12 | 2,704,156 | **1.04 s** (2.59) | state vector 5.22 s (18.5) |
| heisenberg | 48 | 3 | 17,296 | **0.022 s** (0.016) | MPS 0.042 s (0.028) |
| heisenberg | 48 | 4 | 194,580 | 0.17 s (0.14) | **MPS 0.082 s** (0.070) |
| heisenberg | 40 | 6 | 3,838,380 | 1.58 s (3.90) | **MPS 0.65 s** (0.45) |

The sector's results are exact; the MPS's estimated fidelity was
0.999999994 or better where it finished. Weak spots, plainly: a pass over the
sector still costs several times more per amplitude than the state
vector's, so at half filling (4.1-6.5× fewer amplitudes, 10-26 qubits)
the gain is 1.25-10×, and 1.25-3.3× below 16 qubits, where both take
a few milliseconds; on 1D chains the MPS is faster once the sector is
large (2.0-8.7× on the 48-qubit chain with 4 ones and the 40-qubit chain
with 6), which is why `auto` keeps chains there, though on the smallest
chains (40 qubits with 4 ones, 48 with 3) the sector was 1.3-1.9× faster;
circuits whose exchange is written with one-qubit basis
changes (`H`, `CX`, `RZ`, `CX`, `H`, as `qc.decompose()` or the transpiler
write it) are not recognised by `auto`, and once the transpiler merges the
one-qubit gates not at all. The state vector's times here are this VM's
(26 qubits: 9.66 s for 403 gates).

**Expectation values on the sector** (0.1.33). `expectation`, and so the
Qiskit estimator and the PennyLane device, reads a circuit that keeps the
number off its sector: one state, every term exact, a Pauli string's
value a single walk over the sector (strings that flip the same qubits,
such as a hopping term's `XX + YY`, share it). It is used when the sector
fits within a state vector of `max_cone_qubits` qubits (24 by default)
and the light cone does not, or when it is at least 4 times smaller than
the cone's state vector. Unlike `auto`, it checks the circuit in full, so
it also takes the `SX`, `CX`, `RZ` ladders Qiskit's conversion for Pauli
propagation writes for `RYY`. 0.1.32 against 0.1.33, both built from
source on the same 4-vCPU VM, each call in a fresh process including the
conversion from Qiskit, median of 5 interleaved runs
([`benchmarks/bench_sector_expectation.py`](benchmarks/bench_sector_expectation.py),
`results/sector_expectation.csv`). The observable is the chain's energy
(`heisenberg`: the XXZ Hamiltonian the circuit evolves, 3(n-1) terms;
`hopping`: `XX + YY + ZZ` on every neighbour pair and `0.1 q Z_q`):

| Circuit | Qubits | Ones | 0.1.32, 4 threads (1) | 0.1.33, 4 threads (1) |
|---|---|---|---|---|
| heisenberg | 16 | 8 | 0.030 s (0.027), cone | **0.017 s** (0.018) |
| heisenberg | 20 | 10 | 0.103 s (0.321), cone | **0.063 s** (0.151) |
| heisenberg | 24 | 4 | 1.62 s (6.55), cone | **0.022 s** (0.022) |
| heisenberg | 24 | 12 | 1.79 s (6.52), cone | **0.73 s** (2.62) |
| heisenberg | 32 / 40 / 48 | 4 / 4 / 3 | Pauli propagation, stopped at 120 s | **0.043 / 0.083 / 0.042 s** (0.043 / 0.090 / 0.042) |
| hopping | 16 | 8 | 0.019 s (0.020), cone | **0.014 s** (0.014) |
| hopping | 20 | 10 | 0.067 s (0.192), cone | **0.047 s** (0.111) |
| hopping | 24 | 4 | 0.96 s (3.45), cone | **0.017 s** (0.018) |
| hopping | 24 | 12 | 0.94 s (3.52), cone | **0.54 s** (1.93) |
| hopping | 32 / 40 / 48 | 4 / 4 / 3 | Pauli propagation, over 12 GB | **0.035 / 0.064 / 0.034 s** (0.035 / 0.076 / 0.035) |

Both builds agree with the state vector to 2e-12 or better up to 24
qubits; above, 0.1.32 gave no value within 120 s or 12 GB. Weak spots: at
half filling the gain is 1.4-2.5×, the sector's per-amplitude cost
again; circuits that do not keep the number pay for the check (3.4 µs on
the 19-qubit cone of the kicked Ising circuit, 0.11 ms on a 20-qubit
random circuit whose pairs never meet a third qubit, against calls of
12-33 ms). One fresh-process call per round is noisy at these sizes: on
the kicked Ising and random cases the medians read 0.75-1.29 after/before
over 5 rounds and 0.92-1.12 over 15 (`sector_expectation_recheck.csv`),
and medians of 60 calls in one process, builds alternated, read
0.994-1.001 on the kicked Ising cone and 1.007-1.017 on the random
circuit (`benchmarks/ideas/inprocess_expectation.py`, 6 alternations). This is Qevedo against itself;
fermionic simulators such as ffsim (arXiv:2605.03123) also keep a fixed
particle number and were not timed.

### Wide, shallow circuits: samples from a sweep

A qubit can be measured as soon as its last gate has run, and need not
exist before its first. `backend="sweep"` (0.1.34, `qvd::sweep`) draws each
shot by sweeping over the circuit: it finishes one qubit (runs the gates
it still depends on), measures it, reuses its place for a qubit not yet
started, and goes on, so the state holds only the qubits alive at once, the
*band*, and every bit comes from its exact conditional distribution. It is
the qubit-reuse compilation of DeCross et al. (arXiv:2210.08039, PRX 13,
041057 (2023)) used to simulate: the circuit on `n` qubits runs as a
circuit on `band` slots with mid-circuit measurements and resets. Diagonal
gates at the very end (they change no probability) are dropped first, and
the order of the qubits is the narrowest of breadth-first orders from up
to 128 starts and of four greedy ones. The band is reported as
`peak_active_qubits`. `auto` never picks it.

IBM's 127-qubit kicked Ising circuit (θ_h = 0.7, every qubit measured;
[`benchmarks/bench_sweep.py`](benchmarks/bench_sweep.py),
`results/sweep.csv`, 5 interleaved rounds, median wall time of `run`,
4 threads (1 thread)). Planning is the 0-shot time. Qevedo against itself:
`auto` runs these on the MPS, which is approximate.

| Steps | Band | Plan | 10 shots | 100 shots | 1,000 shots | `auto` (MPS), 100 shots |
|---|---|---|---|---|---|---|
| 1 | 1 | 0.006 s | 0.006 s (0.006) | 0.007 s (0.007) | 0.009 s (0.014) | 0.066 s, fidelity 1.0 |
| 2 | 7 | 0.006 s | 0.008 s (0.010) | 0.009 s (0.011) | 0.019 s (0.041) | stopped after 120 s |
| 3 | 12 | 0.012 s | 0.020 s (0.026) | 0.045 s (0.134) | 0.31 s (1.16) | stopped after 120 s |
| 4 | 17 | 0.021 s | 0.18 s (0.49) | 1.20 s (4.62) | 11.7 s (45.9) | not run |
| 5 | 24 | 0.046 s | 27.2 s (not run) | not run | not run | not run |

The samples are checked on the whole output: the mean of Z on each of the
127 qubits from 1,000 shots (10 at 5 steps) against its exact value from
the light cone (`expectation`), worst deviation 2.4-3.1 standard errors
over the 127 qubits at 1-4 steps (3.5 at 5 steps from 10 shots); the
Rust tests check every outcome's probability against the full state to
1e-12. Since 0.1.35 a measurement is one read of at most half the state
and no write: its collapse and reset go into the next gate on its slot,
and later probabilities are read only where the pending slots hold their
outcomes. Against 0.1.34 on the same machine (Rust examples, 9 paired
rounds, `results/examples_before_after_fold_sweep.csv`), 0.63× the time
at 3 steps (f32; 0.78× in f64), 0.71× at 4 and 0.86× at 5; at bands 1
and 7, 1,000 shots take 0.11× and 0.28× (parallel shots in larger jobs).
The samples for a seed are the same. The weaknesses: one pass over
`2^band` amplitudes per fused gate and one read per measurement, per
shot, with nothing shared between shots, so the cost grows as `2^band`
times the shots: 2.7 s a shot at a band of 24 (4 threads), and a band of
29 (6 steps) was not run. A circuit whose band is near its width is
cheaper on the state vector, which samples all shots from one state.

## How many qubits?

A full state of *n* qubits holds 2ⁿ amplitudes: 8 bytes each in single
precision, 16 in double.

| Qubits | Single | Double |
|---|---|---|
| 30 | 8 GiB | 16 GiB |
| 32 | 32 GiB | 64 GiB |
| 40 | 8 TiB | 16 TiB |

With 62 GB, a general circuit tops out at **32 qubits in single precision
or 31 in double**, and that ceiling holds for every simulator. No credible
source shows a general 40-qubit simulation on one workstation: the records
(45 qubits in 2017, 50 in 2025) used supercomputers. Larger qubit counts on
one machine are possible only for circuits with structure: Clifford
circuits (Qevedo's stabilizer backend handles 20,000 qubits in seconds),
Clifford circuits with a few non-Clifford gates (Qevedo's near-Clifford
backend: 200 qubits with 20 T gates in a tenth of a second),
low-entanglement circuits (Qevedo's MPS backend: 100 qubits and more),
circuits that keep the number of 1s (Qevedo's number sector: 48 qubits
with 3 ones in 0.016 s), samples of wide, shallow circuits (Qevedo's sweep:
1,000 exact shots of the 127-qubit kicked Ising circuit at 3 steps in
0.31 s), expectation values of observables that stay
sparse in the Pauli basis
(Qevedo's Pauli propagation: 127 qubits and up to 1024), or a few amplitudes
rather than the whole state.

## Usage

### From Python

```bash
pip install qevedo-simulator        # imports as qevedo.simulator
```

```python
from qevedo.simulator import Circuit, expectation, run, statevector

result = run(Circuit(2).h(0).cx(0, 1).measure_all(), shots=1000)
print(result.counts, result.backend)   # backend chosen automatically

run(open("circuit.qasm").read(), shots=1000)   # OpenQASM 2 or 3 text
state = statevector(Circuit(3).h(0).cx(0, 1))  # NumPy array if installed

# <0|U† O U|0>, any size up to 1024 qubits: exactly on a state vector of
# the observable's light cone when it has at most max_cone_qubits=24
# qubits, else by Pauli propagation.
ghz = Circuit(100).h(0)
for q in range(99):
    ghz.cx(q, q + 1)
e = expectation(ghz, {"Z0 Z99": 1.0, "X0": 0.5}, min_abs_coefficient=1e-5)
print(e.value, e.truncated_one_norm)   # value and a bound on its error

# Pauli noise channels are exact there: each damps the strings it
# anticommutes with. For a Qiskit circuit, noise_model= takes an Aer model
# of Pauli errors (also QevedoEstimator(noise_model=...)).
noisy = Circuit(100).h(0)
for q in range(99):
    noisy.cx(q, q + 1).depolarize2(q, q + 1, 0.01)
print(expectation(noisy, "Z0 Z99").value)
```

Clifford circuits take Pauli noise channels (`x_error`, `y_error`,
`z_error`, `pauli_channel_1`, `depolarize1`, `depolarize2`,
`pauli_channel_2`). `sample`
returns the raw measurement records of every shot, and `to_stim` writes
the same circuit for Stim:

```python
from qevedo.simulator import Circuit, sample

c = Circuit(3)
for _ in range(10):                      # a small repetition code
    c.reset(1).x_error(1, 0.001)
    c.cx(0, 1).depolarize2(0, 1, 0.001).cx(2, 1).depolarize2(2, 1, 0.001)
    c.x_error(1, 0.001).measure(1, c.num_clbits)
bits = sample(c, 100_000, seed=1)        # NumPy bool array, (10, 100000)
```

Circuits in Stim's format, with their `DETECTOR` and
`OBSERVABLE_INCLUDE` annotations, run directly: `sample_detectors` returns
detection events and observable flips, shot-major as Stim's detector
sampler and decoders such as PyMatching use them:

```python
import stim
from qevedo.simulator import sample_detectors

circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5,
                                 after_clifford_depolarization=0.003)
detectors, observables = sample_detectors(circuit, 100_000, seed=1)  # (100000, 120), (100000, 1)
packed, _ = sample_detectors(circuit, 100_000, seed=1, bit_packed=True)  # (100000, 15) uint8
```

See [python/README.md](python/README.md). The bindings are a PyO3 module
built with maturin; simulations release the GIL.

### From Qiskit

```bash
pip install "qevedo-simulator[qiskit]"   # Qiskit 2.x
```

```python
from qiskit import transpile
from qevedo.simulator.qiskit import QevedoEstimator, QevedoSampler, QevedoSimulator

backend = QevedoSimulator()                              # BackendV2, no coupling map
counts = backend.run(transpile(qc, backend), shots=1000).result().get_counts()
bits = QevedoSampler().run([qc], shots=1000).result()[0].data.meas         # SamplerV2
evs = QevedoEstimator().run([(qc_unmeasured, ["ZZ", "XX"])]).result()[0].data.evs  # EstimatorV2
```

The backend and sampler choose the method as `run` does, and they keep
mid-circuit measurements, resets and `if_test` blocks of Pauli
corrections (as feedback; see [dynamic circuits](#dynamic-circuits-qiskit-if_test-openqasm-if)). The estimator is exact on the state
vector up to 24 qubits and uses Pauli propagation beyond that. Every
standard Qiskit gate runs, and `run`, `statevector` and `expectation` also
accept a `QuantumCircuit`. Qiskit Aer noise models of Pauli and readout
errors run too (`QevedoSimulator(noise_model=...)`, see
[noisy circuits from Qiskit](#noisy-circuits-from-qiskit-aer-noise-models)).
See [python/README.md](python/README.md#from-qiskit).

### From Cirq

```bash
pip install "qevedo-simulator[cirq]"   # cirq-core 1.4 or later
```

```python
import cirq
from qevedo.simulator.cirq import QevedoSampler, final_state_vector

result = QevedoSampler(seed=1).run(circuit, repetitions=1000)          # cirq.Result
noisy = QevedoSampler(noise=cirq.depolarize(0.001)).run(circuit, repetitions=1000)
state = final_state_vector(unmeasured)        # as cirq.final_state_vector, with its global phase
```

`run_sweep`, `sample`, `run_batch` and `sample_expectation_values` come
with `cirq.Sampler`. See [circuits from Cirq](#circuits-from-cirq) and
[python/README.md](python/README.md#from-cirq).

### From PennyLane

```bash
pip install "qevedo-simulator[pennylane]"   # PennyLane 0.42 or later
```

```python
import pennylane as qml

dev = qml.device("qevedo.simulator", wires=20)    # registered by the package
energy = qml.QNode(circuit, dev)                    # exact; qml.set_shots(energy, 1000) to sample
```

See [circuits from PennyLane](#circuits-from-pennylane) and
[python/README.md](python/README.md#from-pennylane).

### From Rust

```rust
use qvd::{run, statevector, Circuit, Options};

fn main() -> std::io::Result<()> {
    let mut circuit = Circuit::new(3);
    circuit.h(0).cx(0, 1).cx(1, 2).measure_all();

    // Sample shots (single precision).
    let result = run::<f32>(&circuit, 1000, &Options::default())?;
    println!("{:?}", result.counts); // e.g. {"000": 480, "111": 520}

    // Or get the final state (double precision) of a unitary circuit.
    let mut ghz = Circuit::new(3);
    ghz.h(0).cx(0, 1).cx(1, 2);
    let (state, _stats) = statevector::<f64>(&ghz, &Options::default())?;
    println!("{:.4} {:.4}", state.get(0), state.get(7)); // 0.7071+0.0000i 0.7071+0.0000i
    Ok(())
}
```

This is `examples/quickstart.rs`. Gates follow Qiskit's definitions and qubit order (qubit 0 is the least
significant bit). `Circuit::to_qasm` exports OpenQASM 2, and `qvd::qasm::parse`
reads OpenQASM 2 and 3:
- **Gates:** the gates of `qelib1.inc` and `stdgates.inc`, gate definitions
  and parameter expressions.
- **Operations:** register broadcasting and ranges, measure, reset and
  barrier.
- **Modifiers:** OpenQASM 3's `inv @`, `ctrl @`, `negctrl @` and integer
  `pow @`.

- **Feed-forward:** `if` on one classical bit whose body (and `else` body)
  applies only Pauli gates, as classical feedback: OpenQASM 3's
  `if (c[0]) x q[1];`, `if (!c[1]) { z q[0]; y q[2]; } else x q[2];`,
  `== 0`, `!= true`, and OpenQASM 2's `if (c == 1) x q[0];` on a one-bit
  register, as Qiskit's exporters write them.

Other programs that need classical state (`if` on several bits or with
other gates, loops, variables) are rejected with the line and column of the
statement. The Python tests check the reader against Qiskit on 40 random
circuits exported both ways; the Rust tests check 60 random programs with
`if`s against the same `if`s applied literally, branch by branch.

`run` picks the backend: with the default `Backend::Auto`, circuits made only
of Clifford gates (including rotations by multiples of π/2), measurements and
resets run on the stabilizer backend. Circuits with few non-Clifford gates
run on the near-Clifford backend when at most 28 qubits are ever active in
it and it is much cheaper than the state vector (or the state vector does
not fit). Everything else runs on the state vector if it fits in 80% of
memory, and on a matrix product state if not, except circuits that keep
the number of 1s, which run on the number sector (`Backend::NumberSector`,
`qvd::sector`) when it is at least 4 times smaller than the state vector,
or in place of the MPS unless every two-qubit gate is on neighbours.
`Backend::Sweep` (`qvd::sweep`; `sweep::Plan::for_circuit(&circuit, 4)` gives
the band before running) samples circuits measured at the end on a state
of only the qubits alive at once; it is never chosen automatically.
`Backend::Mps` forces the MPS; `Options::max_bond_dimension` (default 256)
and `Options::truncation_threshold` (default 10⁻¹⁶) set its truncation, and
`result.stats.fidelity` reports the estimated fidelity. For many shots or
many classical bits, `stabilizer::sample` returns bit-packed results without
building strings:

```rust
let circuit = qvd::library::surface_code(25, 25);
let samples = qvd::stabilizer::sample(&circuit, 100_000, Some(1)).unwrap();
let first_shot_bit_0 = samples.get(0, 0);
```

Noise channels (`Circuit::noise` with a `qvd::Noise`, or `x_error`,
`depolarize1`, `depolarize2`, ...) run on the stabilizer backend;
`library::with_depolarizing_noise` adds the standard circuit-level model to
any Clifford circuit, and `stabilizer::to_stim` writes Stim's format:

```rust
let circuit = qvd::library::with_depolarizing_noise(&qvd::library::surface_code(25, 25), 0.001);
let samples = qvd::stabilizer::sample(&circuit, 100_000, Some(1)).unwrap();
std::fs::write("d25.stim", qvd::stabilizer::to_stim(&circuit).unwrap()).unwrap();
```

`qvd::stim::parse` reads Stim's format (Clifford gates, `M`/`MX`/`MY`/`MR`
with measurement-flip probabilities, Pauli product measurements `MPP`,
resets, Pauli channels including `PAULI_CHANNEL_2`, correlated errors `E`
and `ELSE_CORRELATED_ERROR`, `DETECTOR`, `OBSERVABLE_INCLUDE`, `REPEAT`),
and `stabilizer::sample_detectors` samples its detection events:

```rust
let text = std::fs::read_to_string("surface_code.stim").unwrap();
let circuit = qvd::stim::parse(&text).unwrap();
let samples = qvd::stabilizer::sample_detectors(&circuit, 100_000, Some(1)).unwrap();
let fired = samples.detector(0, 3);            // shot 0, detector 3
let shot_major = samples.detectors_shot_major(); // one byte per detector and shot
```

Expectation values come from `qvd::pauliprop::expectation`, for circuits
of any gates except two- and more-qubit `Unitary` matrices, with Pauli
noise channels anywhere (`c.depolarize1(q, p)`, `c.depolarize2(a, b, p)`,
`c.noise(...)`). `qvd::lightcone::expectation(&circuit, &observable,
&options, 24)` runs light cones of up to 24 qubits on a state vector
first (any gates there, `Unitary` matrices included) and circuits that
keep the number of 1s on their number sector
(`qvd::sector::Plan::simulate`, then `SectorState::expectation`), and
`qvd::lightcone::cone` returns the reduced circuit itself:

```rust
use qvd::library::{eagle_heavy_hex, kicked_ising};
use qvd::pauliprop::{PropagationOptions, expectation, parse_pauli};

let circuit = kicked_ising(127, &eagle_heavy_hex(), 20, 0.4);
let observable = vec![(1.0, parse_pauli("Z62").unwrap())];
let options = PropagationOptions { min_abs_coefficient: 1e-5, max_terms: None };
let result = expectation(&circuit, &observable, &options).unwrap();
println!("{} ± {}", result.value, result.truncated_one_norm);
```

Threads run on rayon's global pool by default. To choose cores explicitly
(the stabilizer backend is fastest on P-cores only):

```rust
use qvd::threads::{pool, Placement};
pool(&Placement::AllThreads).install(|| { /* simulate */ });
```

## Building and benchmarking

The Python package lives in `python/`:

```sh
cd python
pip install "maturin==1.15.0"
maturin develop --release          # into the active virtualenv
pip install pytest numpy && pytest
```

A push to master that changes the version in `python/Cargo.toml` (or a
tag `vX.Y.Z` matching it) builds wheels for Linux, macOS and Windows,
publishes them to PyPI and creates the tag and GitHub release
(`.github/workflows/release.yml`). x86-64 wheels target `x86-64-v3` (AVX2 +
FMA) for the AVX2 kernels.

Requires Rust 1.87 or newer. `.cargo/config.toml` builds with
`-C target-cpu=native` so the AVX2 kernels are used; without AVX2 + FMA a
portable fallback with the same layout is compiled.

```sh
cargo test --release
cargo run --release --example bandwidth            # memory bandwidth per thread placement
cargo run --release --example kernels -- 30 f32    # gate cost vs. one memory sweep
cargo run --release --example bench -- random 28 20 f32 4 14 --qasm /tmp/c.qasm
cargo run --release --example shots -- 28 1000000
cargo run --release --example stabilizer -- surface 101 101 10000 --qasm /tmp/s.qasm
cargo run --release --example stabilizer -- surface 51 51 10000 --noise 0.001 --stim /tmp/s.stim
cargo run --release --example stabilizer -- detectors /tmp/d.stim 10000   # a Stim file's detectors
cargo run --release --example mps -- random 64 20 256 1000 --qasm /tmp/m.qasm
cargo run --release --example nearclifford -- 100 30 24 1000 --qasm /tmp/n.qasm
cargo run --release --example pauliprop -- 20 0.4 Z62 1e-5 --qasm /tmp/k.qasm

# Compare with Qiskit Aer and qsim on the same circuit:
python3 -m venv .bench-venv
.bench-venv/bin/pip install qiskit qiskit-aer qsimcirq cirq-core ply stim matplotlib quimb
.bench-venv/bin/python benchmarks/compare.py /tmp/c.qasm --precision single --threads 32

# Clifford circuits against Stim and Aer's stabilizer method:
.bench-venv/bin/python benchmarks/compare_stim.py /tmp/s.qasm --shots 10000

# Noisy surface codes against Stim, timing and detection statistics
# (needs the Python package built with maturin, see below):
.bench-venv/bin/python benchmarks/bench_noise.py     # -> results/noise*.csv

# Detection events of Stim's generated circuits against Stim's detector
# sampler, with decoded logical error rates (pip install pymatching):
.bench-venv/bin/python benchmarks/bench_detectors.py  # -> results/detectors*.csv

# MPS circuits against Qiskit Aer and quimb (pip install quimb):
.bench-venv/bin/python benchmarks/compare_mps.py /tmp/m.qasm --max-bond 256 --shots 1000

# Clifford+T circuits against Qiskit Aer (extended stabilizer, MPS, state vector):
.bench-venv/bin/python benchmarks/compare_nearclifford.py /tmp/n.qasm --shots 1000

# Aer noise models through Qiskit's backend.run, against Aer:
.bench-venv/bin/python benchmarks/bench_aer_noise.py     # -> results/aer_noise.csv

# Cirq circuits through cirq.Sampler, against Cirq, qsim and Stim:
.bench-venv/bin/python benchmarks/bench_cirq.py          # -> results/cirq.csv

# PennyLane QNodes against PennyLane's devices (pip install pennylane pennylane-lightning stim):
.bench-venv/bin/python benchmarks/bench_pennylane.py     # -> results/pennylane.csv

# Expectation values against IBM's pauli-prop (pip install pauli-prop):
.bench-venv/bin/python benchmarks/compare_pauliprop.py /tmp/k.qasm Z62 --atol 1e-5
.bench-venv/bin/python benchmarks/bench_pauliprop.py     # every case -> results/pauliprop.csv

# Redraw benchmarks/charts/ from benchmarks/results/*.csv:
.bench-venv/bin/python benchmarks/plot.py
```

`bench` arguments: circuit (`random`, `qft`, `ghz`), qubits, depth,
precision, maximum fused qubits, region bits for cache blocking (0 turns it
off). `QVD_PLACEMENT=pcores|pthreads|allcores|all` selects the threads.

## Roadmap

1. ~~Stabilizer (Clifford) backend~~ (done, with automatic selection of
   Clifford circuits).
2. ~~Matrix product state backend~~ (done; chosen automatically when the
   state vector does not fit).
3. ~~Near-Clifford backend~~ (done; chosen automatically when it is much
   cheaper than the state vector).
4. ~~Pauli propagation for expectation values~~ (done: `qvd::pauliprop`,
   and `expectation` in Python); a backend selector calibrated by
   benchmarks on this machine is still to do.
5. ~~OpenQASM input and Python bindings~~ (done: `qvd::qasm`, and the
   `qevedo-simulator` package in `python/`, imported as `qevedo.simulator`).
6. ~~Noise~~ (done: Stim's Pauli channels on the stabilizer backend,
   sampled with geometric gaps between errors, and Stim's format with its
   detector annotations; and on the near-Clifford backend's per-shot
   frames).
7. ~~Qiskit integration~~ (done: `qevedo.simulator.qiskit` with a
   `BackendV2`, `SamplerV2` and `EstimatorV2`, dynamic circuits with Pauli
   feed-forward, and Aer noise models of Pauli and readout errors).
8. ~~Cirq integration~~ (done: `qevedo.simulator.cirq`, a `cirq.Sampler`
   with noise and classical control) and PennyLane integration (done:
   `qevedo.simulator.pennylane`, a device with adjoint differentiation).

## License

MIT
