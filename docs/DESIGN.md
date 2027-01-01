# Design and measurements

This document records how the research in
[`reports/Fastest quantum circuit simulator design.md`](../reports/Fastest%20quantum%20circuit%20simulator%20design.md)
turned into code, and what each decision measured on the development
machine: Intel i9-14900K (8 P-cores with hyper-threading + 16 E-cores, 32
threads, AVX2 + FMA, no AVX-512), 62 GB DDR5, Linux.

## 1. The budget is memory bandwidth

`examples/bandwidth.rs` measures sustained bandwidth for an in-place
read-modify-write sweep (the access pattern of a gate) and a STREAM triad:

| Threads | Read-modify-write | Triad |
|---|---|---|
| 8 P-cores | 78.9 GB/s | 76.2 GB/s |
| 16 P-core threads | 78.3 GB/s | 79.1 GB/s |
| 24 cores (P + E) | 77.2 GB/s | 67.2 GB/s |
| 32 threads | 76.6 GB/s | 65.0 GB/s |

Eight P-cores saturate memory; E-cores add nothing to streaming and cost
10–15% on the triad. One pass over a 30-qubit single-precision state (8 GiB
read + 8 GiB written) therefore costs at least **0.218 s**, and every
optimisation below is about doing fewer such passes, or doing more work
per pass for free.

## 2. Layout and kernels (`simd.rs`, `kernels.rs`, `state.rs`)

**Layout.** Amplitudes are stored in 64-byte blocks: 8 real parts then 8
imaginary parts in single precision (4 + 4 in double), as in qsim. A
complex multiply-accumulate on split registers is exactly four FMAs. Bit
`q` of an amplitude index is qubit `q`; the lowest 3 qubits (2 in double)
select a lane inside a register, the rest select blocks.

**Kernel.** For a gate on `k` qubits, targets above the lane bits select
`NH = 2^high` blocks per iteration; targets inside the register are handled
by `NT = 2^low` lane-permuted copies of each input register
(`vpermps`), with per-lane coefficient vectors precomputed per gate. The
loop index is spread over the remaining bits with BMI2 `pdep`; controls on
block bits are fixed bits of the loop index, so each control halves the
memory touched. Every `(NH, NT)` shape is a separate monomorphised kernel.
Diagonal gates get a kernel with one complex multiply per amplitude.

**Measured** (`examples/kernels.rs`, 30 qubits, single precision; time
relative to one 0.218 s memory sweep):

| Gate | Cost (sweeps) |
|---|---|
| dense, 1–4 qubits, any positions | 1.02–1.08 |
| dense, 5 qubits | 2.09 (8 P-cores), 1.60 (32 threads) |
| dense, 6 qubits | 5.17 (8 P-cores), 3.23 (32 threads) |
| diagonal, 4 qubits | 1.02 |
| CX | 0.51 |

Kernels up to four qubits run at 97% of memory bandwidth. Double precision
costs the same per byte (a 29-qubit double state behaves like a 30-qubit
single state).

**Two kernel fixes found by measurement.**

- *FMA latency.* The first kernel summed every term of an output into one
  accumulator: a chain of dependent FMAs at ~4 cycles each. Splitting each
  sum into four accumulators and computing two output rows per pass over the
  inputs (`dense_row_pair`) raised in-cache throughput 1.4–2×.
- *Which in-cache number matters.* A 4-qubit gate on high qubits looked 3×
  slower than on low qubits when the state lived in the shared L3 (8 MiB):
  16 concurrent streams per thread defeat the prefetchers. Target spacing
  made no difference (tested from adjacent qubits to qubits 3, 8, 13, 19).
  On an L2-resident region, the regime cache blocking runs in, every shape
  reaches 8–10 G FMA/s per P-core, about 2 FMAs per cycle, the core's peak
  (`examples/l2.rs`).

## 3. Gate fusion (`fusion.rs`)

Because a 4-qubit gate costs the same memory pass as a 1-qubit gate,
merging gates into 4-qubit unitaries cuts passes directly. The fuser
follows only true dependencies: a gate joins a group if no earlier,
not-yet-fused gate shares one of its qubits, so gates on unrelated qubits in
between do not stop it. Groups first grow along gates connected to them,
then fill spare room with unrelated gates (filling first wasted room on
qubits the chain never needed).

Measured on a 28-qubit, depth-20 random circuit (830 gates), without cache
blocking:

| Max fused qubits | Fused gates | Time |
|---|---|---|
| 1 | 812 | 39.1 s |
| 2 | 270 | 15.3 s |
| 3 | 137 | 8.1 s |
| 4 | 69 | 4.2 s |
| 5 | 50 | 5.0 s |

Four is the optimum: five-qubit kernels are compute-bound. This matches
qsim's documented advice (f = 4 for large circuits) and the research's
roofline argument.

## 4. Cache-blocked stages (`blocking.rs`)

The state is divided into regions of 2^14 blocks (1 MiB). Physical qubits
inside a region are *local*. A *stage* is a set of gates that can run with
the current local qubits: non-diagonal targets must be local, while
diagonal gates and controls may use any qubit, since within a region the
other qubits are fixed. Each thread applies all of a stage's gates to one
region while it stays in L2, so a stage costs one memory pass.

Stages are extracted from the *unfused* gate list by dependency: every gate
whose predecessors are done and whose qubits fit is taken, wherever it sits
in the program. When nothing more fits, a lookahead simulates the next
stage with a growing set of wanted qubits, and one pass swaps the wanted
global qubits with unneeded local ones. The state records the new
logical-to-physical layout instead of moving data back, so every public
method still speaks logical qubits. Only then is each stage fused, never
merging a global control or diagonal qubit into a dense matrix.

Measured on the same 28-qubit circuit with fusion up to 4 qubits:

| Scheduling | Memory passes | Time (32 threads) |
|---|---|---|
| No blocking | 69 | 4.28 s |
| Stages cut from the fused list in program order | 39 | 3.22 s |
| Dependency-aware stages with lookahead | 9 | 1.96 s |

The first, program-order version stopped a stage at the first fused gate
that needed a global qubit. Taking gates by dependency instead brought
passes from 39 to 9. With memory no longer the limit, the work becomes
compute-bound, which is where the E-cores finally help: 32 threads beat
16 P-core threads (1.96 s vs 2.61 s). With blocking, fusion widths 2–4
perform alike (1.70–1.74 s), since fusion now saves compute rather than
memory.

## 5. Measurement (`measure.rs`, `simulator.rs`)

Sampling makes two passes over the state for any number of shots: parallel
per-chunk probability sums, then sorted uniforms walked through the chunks
in parallel. Counts are formed from integer keys sorted in parallel, and
only distinct outcomes are formatted as strings, inserted into the result
map from the largest down so that the B-tree finds each one's place with
one comparison per level (`counts_from_sorted`). All sums accumulate in
double precision. Circuits whose measurements all come at the end are
simulated once; mid-circuit measurements and resets collapse the state and
run shot by shot.

| Case | Time |
|---|---|
| 28 qubits, 1M shots | 0.60 s sampling (1.7 s gates) |
| 30 qubits, 100k shots | 0.25 s sampling |
| 24 qubits, 10M shots, 6.25M distinct outcomes | 3.4 s (mostly building the result map) |

## 6. Correctness

- 800 random gates per precision on random qubit sets, controls and
  diagonals, against a plain reference simulator (`tests/kernels.rs`).
- Random circuits over the whole gate set at every fusion width, and with
  tiny regions that force many stages, global controls, global diagonals and
  relabeling passes (`tests/simulator.rs`).
- Sampling statistics, mid-circuit measurement, reset and layout-permuted
  sampling.
- Against Qiskit Aer through OpenQASM: random circuit and QFT amplitudes
  agree to 7×10⁻¹³ and 8×10⁻¹⁴ in double precision, including the global
  phase, so gate conventions match Qiskit's exactly.

## 7. Stabilizer backend (`stabilizer/`)

Circuits of Clifford gates (H, S, CX, CZ, Paulis, SWAP, √X, and rotations
by multiples of π/2), measurements and resets keep the state a stabilizer
state, which `O(n²)` bits describe exactly. `Backend::Auto` sends such
circuits here (`stabilizer::lower` decides, gate by gate); `stabilizer::sample`
returns bit-packed shots, 64 per word.

**Two passes, as in Stim.** One *reference* shot runs on a stabilizer
tableau and records an outcome for every measurement. All other shots are
Pauli *frames* relative to it: `x`/`z` bits per qubit, 64 shots per word,
pushed through the gates with a few XORs. A frame's X component flips a
measurement; its Z component is randomised at the start and after each
measurement and reset, which makes exactly the random measurements come out
random (Gidney, *Quantum* 5, 497, 2021).

**Inverse tableau (`tableau.rs`).** For each generator `g` among
`X_0…X_{n-1}, Z_0…Z_{n-1}` the tableau stores `C† g C` as `x`/`z` bit rows
plus a sign. A gate is a product of two rows, with the phase accumulated
bit-sliced over 64 qubits at a time. A Z measurement is deterministic when
row `Z_q` has no X bits, and its sign is then the outcome. Otherwise one of
two collapse methods runs. In the row layout, every row is conjugated by a
closed-form layer of CX/CZ gates. In the column layout, Stim's method
prepends CX gates, then H, then X: each is a column operation.

**What made the d = 101 surface code fast.** The benchmark is a
rotated surface code of distance 101 (20,401 qubits, 101 rounds:
5,110,600 gates and 1,040,401 measurements), sampled 10,000 times. The
first version of the generator measured each ancilla straight after its
closing H (`h a; measure a; h b; measure b; …`), which is the hard case
for every layout policy:

| Step | Time |
|---|---|
| Row-major tableau, collapse = a pass over all 40,802 rows | 37.3 s (with 64 shots) |
| Transpose to columns for runs of random measurements | 19.0 s |
| Cache the x bits of 64 rows while in columns | 16.6 s |
| Gates in the column layout as sparse row updates; adaptive layout switching | 11.2 s |
| Per-row bitmap of nonzero words: row products touch only those | 4.3 s |
| Frames in parallel blocks on the P-cores | 3.5 s |
| Generator emits the H layer, then the measurement layer | 2.4 s |
| Reference shot: gates on disjoint qubits in parallel | **1.5 s** (under load, see below) |

The steps, in order:

- **Columns for collapses.** Each random measurement in the row layout
  touches a few words of every one of the `2n` rows, which is a strided
  pass over 208 MB. Transposing once (64×64 bit-block transposes, in
  parallel) turns the collapses into column operations of `O(n/64)` words
  each.
- **Row cache.** Locating a row's X bits in the column layout reads one
  word per column. A transposed copy of the x bits of the current 64-row
  group, patched after each column operation, serves a run of consecutive
  measurements instead.
- **Adaptive layout.** Interleaved H gates forced a transposition back to
  rows before every gate. Now a gate in the column layout gathers its two
  rows and flips only the bits that change. A running balance of what the
  other layout would have saved triggers a transposition once it exceeds
  the transposition's cost. Measurement-heavy stretches stay in columns and
  gate-heavy ones go back to rows. `Layout::Rows` and `Layout::Columns`
  force one layout (the tests run all three).
- **Sparse rows.** In a code with local checks, inverse-tableau rows have
  weight `O(d)`: about 2 nonzero words out of 319. Each row keeps a bitmap
  of its nonzero words, so a row product reads and writes only the source
  row's nonzero words, and a row-layout collapse skips rows that are zero
  on the words it changes. Dense rows fall back to the vectorised loop.
- **Parallel frames.** The reference pass records the circuit as steps.
  Frame blocks of up to 2,048 shots then walk the steps in parallel, in
  32k-step segments so that the step list stays in cache. Each block's
  frames fit in L2. The blocks synchronise after each segment, so a pool
  of P-cores is faster than all 32 threads (frames 1.0 s vs 3.8 s at
  d = 101). Each 64-shot word has its own random stream, which makes
  results depend only on the seed and not on the thread count.
- **Parallel reference shot.** The reference pass was then most of the
  time: about 2.2 s, all cache misses in the 208 MB tableau, on one core.
  Consecutive gates on pairwise disjoint qubits commute and touch disjoint
  rows, so the reference pass collects them into layers (a layer ends at a
  gate that reuses a qubit, or at a measurement or reset) and applies each
  layer in parallel. Each row's words and occupancy bits belong to one gate
  of the layer; sign bits, 64 rows to a word, are flipped with atomic XORs.
  The sequential and parallel paths share the same row code, and the
  result is identical to applying the gates in order. The reference shot
  at d = 101 drops to 0.75 s. This step was measured while a virtual
  machine kept about 14 cores busy; under that same load, the previous
  build took 2.57 s and this one 1.52 s (best of five, interleaved).
  Checking runs of determined measurements in parallel as well made no
  measurable difference, so the measurements stay sequential.

**Against Stim and Qiskit Aer.** Same OpenQASM circuits (layered
generator), 10,000 shots, timed by `benchmarks/compare_stim.py`. Stim 1.16
is single-threaded; Qevedo is shown on 8 P-cores and on one thread. Stim is
timed two ways: `reference_sample()` plus a `FlipSimulator` with
measurement-major output (the fair comparison), and
`compile_sampler().sample(bit_packed=True)`.

| Distance | Qubits | Gates | Measurements | Qevedo, 8 P-cores (1 thread) | Stim 1.16, reference + `FlipSimulator` | Stim `sample()` | Qiskit Aer 0.17 stabilizer |
|---|---|---|---|---|---|---|---|
| 11 | 241 | 6,160 | 1,441 | **0.001 s** (0.003 s) | 0.004 s | 0.11 s | 10.8 s |
| 21 | 881 | 44,520 | 9,681 | **0.010 s** (0.018 s) | 0.036 s | 0.32 s | 636 s |
| 51 | 5,201 | 652,800 | 135,201 | **0.14 s** (0.29 s) | 0.45 s | 6.9 s | — |
| 101 | 20,401 | 5,110,600 | 1,040,401 | **1.5 s** (4.4 s) | 12.4 s | 131 s | — |

These runs shared the machine with a virtual machine. Stim, Aer and Qevedo on
one thread ran while it used about six cores; Qevedo on 8 P-cores was
re-measured after the parallel reference shot while it used about 14, which
can only have slowed Qevedo down. (One thread takes the same sequential path as
before.) At d = 51 Stim spends 0.17 s on its reference shot and the rest in
frames; at d = 101 its reference shot alone takes 8.0 s, against 0.75 s
for Qevedo's. `sample()`, which returns shot-major bits, is 9–27× slower than
Stim's flip simulator here. Single-threaded, Qevedo is 1.3–2.8× faster than
Stim; with 8 P-cores it is 3–8× faster.

**Noise.** A Pauli noise channel (`Noise::Pauli1 { px, py, pz }` per
qubit, which covers Stim's `X_ERROR`, `Y_ERROR`, `Z_ERROR`, `DEPOLARIZE1`
and `PAULI_CHANNEL_1`, `Noise::Depolarize2(p)` and `Noise::Pauli2` per
pair for `DEPOLARIZE2` and `PAULI_CHANNEL_2`, and `Noise::Correlated` for
Stim's correlated errors) puts a random Pauli error on a shot. A Pauli error only multiplies the shot's frame, so
the reference shot ignores noise altogether and each frame XORs in its own
errors, exactly as in Stim. Three details make it cheap:
- *Gaps, not coin flips.* Within a 64-shot word, the shots × targets of a
  channel are one run of Bernoulli trials. The sampler draws the
  geometrically distributed gap to the next error,
  `⌊ln u / ln(1 − p)⌋`. A second draw picks the Pauli. At p = 10⁻³
  one qubit in 16 gets an error in a given word, so a layer costs one draw
  per word plus two per error, instead of a random bit per qubit and shot. Every word keeps its own random stream, so results still depend
  only on the seed (a test compares 1 and 3 threads bit for bit).
- *Layers of noise.* Channels are held back until a gate, measurement or
  reset touches one of their qubits: a Pauli channel commutes with gates on
  other qubits and with other Pauli channels. So
  `CX a b; DEPOLARIZE2 a b; CX c d; DEPOLARIZE2 c d; …` becomes one noise
  step per layer, and the gaps span the whole layer.
  `library::with_depolarizing_noise` builds its circuits the same way, and
  `stabilizer::to_stim` puts consecutive instructions of the same name on
  one line. That matters to Stim: one instruction per line cost it 1.7× at
  d = 21 without noise, and 14 GB at d = 51 with noise (it was killed).
- *Small steps.* A noise step stores only an index into a side table. With
  the channel inline, every step doubled in size and noiseless circuits
  ran 5–8% slower, since the steps are walked in cache-sized segments.
  `Frames::noise` is also kept out of line for the same reason. After both
  changes, noiseless runs time the same as before (best of 5–9,
  interleaved, ratios 0.998–1.008).

Noisy circuits run on the stabilizer backend and, since 0.1.8, on the
near-Clifford backend (section 9); the others return an error rather than
ignore the channels. Against Stim (same file,
4-vCPU VM, p = 0.001, 10,000 shots): 0.54 s against 1.54 s at d = 51 and
6.0 s against 37.5 s at d = 101 (0.90 s and 14.9 s on one thread). The
detection rates agree within sampling error (`benchmarks/bench_noise.py`;
README, "Noisy Clifford circuits").

**Stim circuits and detectors** (`stim.rs`, `stabilizer::sample_detectors`).
Error-correction circuits are written in Stim's format, with `DETECTOR`
and `OBSERVABLE_INCLUDE` lines naming the measurements a decoder compares.
`stim::parse` reads them into a `Circuit` with one classical bit per
measurement, in Stim's `rec` order, unrolling `REPEAT` blocks, and keeps
the detectors and observables as lists of measurements. Measurement and
reset bases other than Z become basis changes around `M` and `R`
(`MX` = H M H, `MY` = S† H M H S), so the sampler itself did not change.
Stim's other Clifford gates become short sequences of the simulator's
own (checked against `stim.Tableau.from_named_gate`); `MXX`/`MYY`/`MZZ`
are two-factor `MPP`s; `SPP P` is an S on the last qubit between the
same basis changes and CX ladder that `MPP` uses. A heralded error on
`q` is a correlated error `X_h ⊗ {I, X, Y, Z}_q` (at most one product)
on an extra qubit `h` in `|0>`, which is then measured into the herald's
record and reset: herald and Pauli are exactly as correlated as in Stim.
Anything it cannot run exactly is an error naming the line, never
skipped. Six details:
- *Feedback in the frames.* `CX rec[-k] q` is `Instruction::Feedback`:
  X on `q` when the record reads 1. The reference shot applies it on
  its own result `r`. A shot's result is `r` XOR its frame's flip `f`,
  so it needs `X^(r ⊕ f)`, which is the reference's `X^r` times `X^f`:
  the frame XORs the shot's flip bits, already in the record, into its
  X component (Z for `CZ`, both for `CY`). No new random draws, so the
  noiseless and noisy paths are unchanged. Stim's feedback reads the
  record after its flip (`M(p)`); the reader's flips are applied after
  the run, so in a circuit with feedback a flipped measurement instead
  copies Z of `q` onto a scratch qubit in `|0>` (CX q→s), puts the
  flip on the copy as an X error, measures and resets it. Measuring the
  copy collapses `q` as measuring `q` would. An inverted record (`M !q`,
  `MPAD 1`) is the Pauli unconditionally, then the feedback.
  OpenQASM's `if (c[k]) x q;` and Qiskit's `if_test` with Pauli bodies
  arrive the same way: the body taken when the bit reads 0 is applied
  unconditionally, then, when it reads 1, the product of both bodies on
  each qubit (`qasm.rs` `Parser::conditional`, `qiskit.py`
  `_append_if`). Paulis multiply up to a phase, and a phase conditioned
  on a measured (or never written) bit is unobservable.
- *Qiskit Aer noise models become the same channels* (`qiskit.py`
  `_Noise`). Each error goes where Aer puts it (after its gate or reset,
  before its measurement; a qubit's local error replaces the all-qubit
  one), as a mixture of Pauli products: `pauli_error` and
  `depolarizing_error` are already Pauli circuits; other errors are read
  through their chi matrix, `chi[P, Q] = Σ_j tr(P K_j) conj(tr(Q K_j)) / d²`
  over the Kraus operators, which is diagonal exactly when the channel is
  a Pauli mixture (phase damping is; amplitude damping, resets and
  rotations are not, and are rejected). One- and two-qubit mixtures use
  the inlined `Pauli1`/`Pauli2` channels, larger ones `Correlated`.
  A readout error flips the record but not the qubit. A symmetric one is a
  Pauli channel on a copy, measured through the scratch qubit as Stim's
  `M(p)` is in feedback circuits, so `if_test` reads the flipped bit. An
  asymmetric one is not: Pauli channels are unital, so a flip that depends
  on the bit's value needs an AND of two random bits, which Clifford gates,
  Pauli channels and XOR feedback cannot make. It is applied to the
  results after the run, which is exact when nothing reads the bit during
  the run, so it is rejected in circuits with `if_test`.
- *Detection events are relative to the reference shot.* A detector fires
  when its measurements' parity differs from the noiseless circuit's, as in
  Stim. The sampler's reference shot is that noiseless run, so
  `sample_detectors` XORs each detector's rows of the measurement record
  and inverts the row when the reference parity is odd. Inverted results
  (`M !q`) change a measurement and its reference alike and cancel.
- *`MPP` as gates.* A Pauli product measurement `P1 ⊗ … ⊗ Pk` becomes
  the rotations that take each `Pi` to Z (those of `MX` and `MY`), CX
  gates from the first k − 1 qubits onto the last, a Z measurement of the
  last, and the same gates undone. The CX ladder maps `Z_last` to `Z_1 …
  Z_k`, so the reference shot measures the product on the tableau, and in
  the frames the random Z put on the measured qubit afterwards becomes the
  random product that Stim applies after an `MPP`. Neither the tableau nor
  the frame loop changed. Checked against Stim on 300 random circuits in
  the Python tests (same affine space of outcomes, same per-bit rates)
  and in the Rust tests against the reference state vector (±1 eigenstates always give their
  sign, other states a fair coin).
- *Correlated errors as one channel.* `E(p1) P1` followed by
  `ELSE_CORRELATED_ERROR(p2) P2`, … applies at most one product per shot,
  `Pi` with probability `pi ∏_{j<i}(1 − pj)`. The reader merges a chain
  into one `Noise::Correlated` over the union of its qubits, products
  padded with `I`, holding those unconditional probabilities. It is then a
  channel like any other: one geometric gap draw finds the next shot with
  an error, a second draw picks the product. Annotations may come between
  the lines of a chain; anything else ends it, and an
  `ELSE_CORRELATED_ERROR` with no chain to extend is an error.
  `PAULI_CHANNEL_2` is sampled the same way over its 15 Paulis. Both are
  picked in a function kept out of line, so the loop of the common
  channels is unchanged.
- *Measurement flips after the run.* `M(p)` flips the recorded result,
  not the state. Each Stim measurement has its own classical bit and
  nothing reads the record during the run, so the flips are drawn after
  it, over all measurements with the same p as one run of Bernoulli
  trials with geometric gaps (as the noise channels are). The frame loop
  is untouched: noiseless and noisy benchmark circuits time the same as
  before (interleaved best of 5–11, ratios 0.96–1.03).
- *Shot-major output without a second copy.* Decoders take one row per
  shot, so the detector rows are transposed into bytes. Detection events
  are rare, so each 64-shot word is walked by its set bits
  (`trailing_zeros`) into a zeroed block of `64 × detectors` bytes that
  stays in cache, one rayon task per block. The Python binding writes
  straight into the array it returns: at d = 51 the result is 1.3 GB, and
  the NumPy unpack and transpose it replaced, or even one more copy, cost
  as much as the sampling.
- *Every output layout written once, by Rust.* The same transpose writes
  bit-packed shot-major rows (Stim's `bit_packed=True`: detector `d` in bit
  `d % 8` of byte `d / 8`), and detectors and observables into one row per
  shot when the observables are appended, instead of NumPy joining two
  arrays afterwards. The packing is a const generic, and rows are found by
  arithmetic: a table of row slices, read again by every 64-shot block, was
  measurably slower at d = 51. Measurement records (`sample`) are dense
  rather than rare, so they are not walked by set bits: each byte of a row
  expands to eight bytes of 0 or 1 through a 256-entry table, one rayon
  task per run of rows.
- *Where the output memory comes from matters as much as the writing.* The
  binding first wrote into a Python `bytearray`, which one thread zeroes
  in 4 KB pages before Rust sees it; that made a distance-21 record slower
  to return on one thread than the NumPy unpack it replaced. Rust now
  calls `numpy.empty` and writes into that array (address and layout
  checked from its `__array_interface__`): NumPy asks for huge pages above
  4 MB and does not zero, so the pages are first touched by the parallel
  writers. The arrays are made before sampling, since their sizes follow
  from the circuit, so that one visit to the thread pool samples and
  writes; a second visit waits for a sleeping worker, which showed in the
  8 ms calls at d = 11. (PyO3's buffer protocol would be the tidier route,
  but it needs the limited API of Python 3.11 and the wheel supports
  3.10.) The effect against 0.1.3, interleaved on one machine
  (`benchmarks/compare_builds.py`, `results/output_before_after*.csv`):
  at d = 51, returning records takes 0.41× the time on 4 threads and
  0.55× on one, bool detection events 0.67× and 0.87×, detection events
  with the observables appended 0.35× and 0.37×; at d = 21 the same are
  0.48/0.75×, 0.57/0.70× and 0.49/0.65×. Bit-packed records, already cheap,
  took 0.75–0.97× at d = 21 and 51. At d = 11 a call takes a few
  milliseconds, so those cases were also timed with 15 repeats
  (`output_before_after_small.csv`): 0.93× and 1.03× for bit-packed
  records, where the 3-repeat pass had given 1.70× on 4 threads, a spike
  the 15-repeat run did not reproduce.

Against Stim's detector sampler, on Stim's generated surface codes with
p = 0.001 (10,000 shots, shot-major bool arrays from both, 4-vCPU VM):
0.080 s against 0.423 s at d = 21 and 1.13 s against 10.1 s at d = 51
(0.179 s and 1.97 s on one thread; Stim's better of plain and bit-packed
output; `results/output.csv`, version 0.1.4). Bit-packed on both sides,
13.6 s against 303 s at d = 101. In 0.1.3, at d = 51 on 4 threads, the
Rust side split into reading 0.09–0.10 s,
sampling 0.71–0.77 s and the shot-major transpose 0.33–0.36 s (three runs
of the `stabilizer` example's `detectors` mode on a file written by
`stim.Circuit.generated`). Detection rates
and decoded logical error rates agree with Stim's
(`benchmarks/bench_detectors.py`; README, "Stim's circuits and detection
events").

**Correctness** (`tests/stabilizer.rs`): expectation values of random Pauli
strings and deterministic measurement outcomes against the dense simulator
on random Clifford circuits. Forced collapse outcomes are checked against
dense projection under every layout policy, including frequent switching.
Sampled distributions are checked against exact branching distributions
(5σ). Further tests cover 1,000-qubit GHZ sampling, the surface code's
stabilizers repeating from round to round (d = 3, 5, 7), reproducibility
across thread counts, parallel gate layers against the same gates in order
(from both layouts), and 64×64 transposes. With noise: sampled
distributions of 40 random noisy circuits (every channel, probabilities
including 0 and 1, mid-circuit measurements and resets) against the exact
distribution summed over every combination of errors (5σ); flip rates of
each channel on 300 qubits × 20,000 shots, so that gaps cross word and
target boundaries; reproducibility across thread counts; surface-code
detection rates growing linearly in p; and the Stim export. The Python
tests compare a noisy repetition code with Stim directly. The Stim reader
(`tests/stim.rs`): blocks, records and annotations; errors naming the
line; every gate against Stim's table of where it sends X and Z; each
measurement and reset basis; detectors that never fire without noise,
fire exactly where certain errors put them, fire at the rates measurement
flips give by hand (5σ), and equal the parities of the raw records shot
by shot; reproducibility across thread counts; and a round trip through
`to_stim`. In Python, Stim's generated surface code (every detector and
the observable, 5σ) and 100 random circuits of every gate (the same
state as Stim's, up to a global phase).

## 8. Matrix product state backend (`mps/`)

Past the state vector's memory, circuits with limited entanglement still
fit as a matrix product state: one tensor `A[l, p, r]` per qubit, joined by
bonds of dimension χ, `O(n χ²)` memory. `Backend::Auto` uses it for
non-Clifford circuits whose state vector would not fit in 80% of memory;
`Backend::Mps` forces it.

**Gates.** A one-qubit gate updates one site and keeps its canonical form.
A gate on `k` qubits moves them next to each other with adjacent SWAPs,
around the qubit at the median site, and leaves them there (lazy
permutation, as quimb's `CircuitPermMPS`; swapping them back after each
gate made the fidelity neither better nor worse on grid circuits and costs
twice the SWAPs). Their sites are then contracted into one tensor, the
gate's matrix is applied to its physical index, and the block is split back
by `k - 1` SVDs. The state is kept in mixed canonical form around an
orthogonality center (moved with QR), so each SVD sees the exact Schmidt
coefficients of its bond: keeping the largest χ, and dropping the smallest
while their squares sum to at most the threshold, is the optimal cut. The
product of the kept weights is the fidelity estimate. On a 4×5 grid it
tracks the true overlap with the exact state within a factor of two down to
10⁻⁹, and on 1D circuits it matches quimb's estimate to four digits.

**Parallel layers, only where exact.** Gates on disjoint sites can run in
parallel in a different form: every site right-canonical and every bond's
Schmidt coefficients stored. A step then needs only its own sites and the
coefficients `Λ` of the bond to its left. The block is split by SVDs of
`diag(Λ) θ` from the right, and its first site becomes `θ` times the adjoint
of the new rest, so no coefficient is ever inverted (Hastings, PRB 79,
165102). The planner routes every gate first, as bookkeeping that emits SWAP
steps. Each step is then classified with an upper bound on its new bonds:
neighbouring bonds times `2^j`, and the old bond times the gate's operator
Schmidt rank (2 for CZ and CX, 4 for SWAP). Runs of steps that cannot reach
χ_max are scheduled as early as their sites allow and run in parallel
layers. Steps that may truncate run one at a time, in circuit order, with
the moving center.

Running truncating steps in parallel was tried and rejected. It truncates
all bonds of a layer at once, each from the state before the others, and it
needs a full SVD sweep after every truncating layer to restore the form.
Even then, on the 64-qubit depth-20 circuit at χ = 256 the fidelity fell
from 1.8×10⁻⁵ to 5.7×10⁻⁹, and on small circuits the true overlap fell by
2–5×. As built, results under truncation equal the sequential ones (the same
fidelity estimates as quimb's), apart from the choice among exactly equal
singular values at a cut, which these √X/CZ circuits often have.

**Small products.** faer dispatches every matrix product to the thread pool.
For the χ = 1 or 2 tensors that dominate early layers and QFT-like circuits,
that overhead was most of the time: a 100-qubit QFT took 0.92 s on the
default 32-thread pool, 0.10 s once small products (under 2¹⁸
multiply-adds) ran sequentially. The operator Schmidt rank of each gate,
needed for the bounds above, is a 4×4 Gaussian elimination rather than an
SVD call for the same reason.

Against the previous version, same machine and load, best of three:

| Circuit | Before | After |
|---|---|---|
| Random 1D, 64 qubits, depth 10 (exact) | 0.070 s | **0.018 s** |
| Random 1D, 40 qubits, depth 16 (exact) | 2.31 s | **0.54 s** |
| Random 1D, 64 qubits, depth 20, χ = 256 | 15.2 s | **8.5 s** (same fidelity) |
| Random 1D, 100 qubits, depth 16, χ = 128 | 4.08 s | **1.90 s** (same fidelity) |
| Random 8×8 grid, depth 10, χ = 64 | 6.28 s | 6.28 s |
| QFT, 100 qubits | 0.084 s | **0.040 s** |

**Qubit order.** The bond between two sites is at most `2^(gates crossing
it)`, so the qubits are placed on sites to keep interacting qubits close.
Three orders compete: the circuit's own, reverse Cuthill–McKee, and the
spectral order (the Laplacian's Fiedler vector). The winner is the one with
the fewest gates across the worst cut, then across all cuts. Circuits whose
labels follow their geometry keep their order. Circuits whose labels do not
gain hugely:

| Circuit | Circuit's order | Chosen order |
|---|---|---|
| 1D, 64 qubits, depth 12, labels scrambled, χ = 64 | 5.2 s, fidelity 4×10⁻¹² | **0.028 s, exact** |
| 1D, 40 qubits, depth 16, labels scrambled, χ = 256 | 19.4 s, fidelity 1.2×10⁻⁴ | **0.42 s, exact** |
| 6×10 grid, depth 12, χ = 64 (columns first) | 6.4 s, fidelity 5×10⁻¹⁹ | 5.1 s, fidelity 7×10⁻¹⁷ |
| 8×8 grid, depth 10, labels scrambled, χ = 64 | fidelity 1.5×10⁻¹⁷ | fidelity 1.5×10⁻¹⁶ |

**SVD.** faer 0.24's thin SVD, which runs on the rayon pool (12.6 s vs 22 s
single-threaded for the 64-qubit depth-20 case). On one 128×128 matrix, finite
and well scaled but with nearly degenerate leading singular values, it
returned NaN factors. Every SVD is therefore checked; the SVD of the
adjoint, then a Hermitian eigendecomposition of the Gram matrix, are the
fallbacks, and the unit tests run all three methods.

When χ_max binds on a large bond (at least 256 rows and columns), the
eigendecomposition of the smaller Gram matrix is used instead: 46 ms
against 106 ms for a 512×512 SVD, with singular values within 10⁻¹⁴. The
other factor, `a` times the eigenvectors divided by the singular values, is
accurate to about `10⁻¹⁶ (s_max/s)²`. It is therefore accepted only if every
kept singular value is at least 10⁻³ of the largest. Otherwise the SVD runs,
and that bond skips the Gram attempt for its next 32 splits. On the capped
benchmarks this saves 30–35% (64 qubits, depth 20: 7.1 s → 5.0 s;
100 qubits: 1.47 s → 1.0 s) with identical fidelity.

**Sampling.** With every site but the first right-canonical, a shot is drawn
site by site from the left, keeping only a running left vector. The vectors
of a batch of 256 shots form a matrix, so each site costs two matrix
products: 1000 shots of the 64-qubit χ = 256 state take 0.7 s instead of
2.8 s shot by shot. Each batch has its own random stream, so results depend
only on the seed. Circuits with mid-circuit measurements or resets run the
gates before the first one once, then each shot continues from a copy.

**Against Qiskit Aer and quimb** (same QASM, same truncation, 1000 shots, 8
threads; `benchmarks/compare_mps.py`):

| Circuit | χ cap | Qevedo | Qiskit Aer 0.17 MPS | quimb 1.15 `CircuitPermMPS` |
|---|---|---|---|---|
| Random 1D, 64 qubits, depth 10 | 256 | **0.018 s** | 0.25 s | 10.3 s (0.23 s gates) |
| Random 1D, 64 qubits, depth 20 | 256 | **8.5 s** | 114 s | 31.9 s (14.4 s gates) |
| Random 1D, 100 qubits, depth 16 | 128 | **1.9 s** | 18.0 s | 25.5 s (4.1 s gates) |
| Random 8×8 grid, depth 10 | 64 | **6.3 s** | 10.2 s | 18.4 s (5.8 s gates) |
| QFT, 100 qubits | 256 | **0.040 s** | 0.11 s | 21.7 s (3.1 s gates) |
| Random 1D, 64 qubits, depth 12, labels scrambled | 64 | **0.049 s** | 21.3 s | 26.6 s (10.5 s gates) |

Qevedo's gates are 2–2.6× faster than quimb's on the 1D circuits and about
equal on the grid. Aer is 1.6–14× slower in total, and quimb's total is
dominated by sampling shot by shot in Python. On scrambled labels the
qubit order makes the difference: exact at χ = 64 for Qevedo, 2×10⁻¹³ fidelity
for quimb. Qevedo's column was measured last, under heavier load than the
others. The research target, a 64-qubit depth-10 random circuit within
quimb's ~10 s, is met by a wide margin for the 1D circuit. The 2D grid is
the harder case, where the SWAP routing multiplies the SVDs.

**Correctness** (`tests/mps.rs`): exact states against the dense reference
for random circuits over the full gate set (non-adjacent and three-qubit
gates), measurement against dense projection, sampled distributions with
mid-circuit measurement and reset against exact branching, truncation
bounds and fidelity tracking, a 300-qubit GHZ state chosen automatically,
long-range routing, and reproducibility across thread counts.

## 9. Near-Clifford backend (`nearclifford/`)

Circuits that are mostly Clifford, with a few non-Clifford gates (T gates,
small rotations, Toffolis), are what error-correction and magic-state
experiments look like. Following Clifft (Chase & Labib, arXiv:2604.27058),
the state is kept as `|ψ> = C (|φ>_A ⊗ |0...0>_D)`: a Clifford frame `C`
(an inverse stabilizer tableau, reusing `stabilizer/`) around a dense
vector `φ` of the few *active* virtual qubits, with the other virtual
qubits *dormant* in `|0>`.

**Gates.** Clifford gates update only the frame. Every other gate is
lowered, exactly up to global phase, to Cliffords and Pauli rotations
`exp(-iθ/2 P)`:
- T, RZ, RX, RY and U become one to three rotations;
- CP, CRZ, CRX, CRY, RZZ and RXX become one to three rotations, some on two
  qubits;
- CH, CCX and CSWAP use their standard Clifford+T circuits;
- one-qubit unitaries use ZYZ Euler angles.

A rotation's Pauli, pulled back through the frame (`C† P C`), acts on
dormant qubits only through its X parts, since Z on `|0>` is `+1`. If it has
none, the rotation is applied to `φ` alone. Otherwise CX gates between the
dormant qubits gather those X parts onto one of them. The CX gates are
prepended to the frame (`C -> C W`), and `W` fixes `|0...0>`, so `φ` does
not change. That qubit then becomes active, doubling `φ`. So each
non-Clifford rotation activates at most one qubit.

**Measurements.** A Z measurement pulls `Z_q` back the same way:
- **X on a dormant qubit `d`:** the outcome is exactly 50/50. The collapsed
  state, `φ⊗|0> ± (P_A φ)⊗|1>`, equals `CP_A · H_d · X_d^b (φ⊗|0>)`, so the
  collapse is three Cliffords prepended to the frame, with no dense work.
- **Active qubits only:** it is measured on `φ`. A Clifford on the active
  qubits (applied to `φ` and prepended to the frame) then turns the measured
  Pauli into Z on one qubit, which is retired to dormant, halving `φ`.
  On `φ`, the projection, that Clifford and the removal of the qubit are one
  gather into the half-size state (`Dense::retired`): every gate of the
  plan but its last H fixes the indices with the retired bit clear, so the
  new amplitude at `a` is `(φ(a0) ± c φ(a0 ^ x)) / √(2 prob)` (or one
  amplitude of `φ` for a Z-type Pauli). Before 0.1.9 these were separate
  passes, up to two per gate.

The cost is exponential only in the number of active qubits. A dry run of
the frame alone finds the exact peak, because which qubits are active never
depends on measurement outcomes: `nearclifford::peak_active_qubits`.

**Sampling.** Shots are not simulated one by one:
- **Before the final measurements,** each measurement or reset is done once
  per branch of a measurement tree. Its probability splits the branch's
  shots binomially. Branches share `φ` copy-on-write.
- **The final measurements** use per-shot Pauli frames, as in Clifft. Each
  shot's state is `C P_s (φ⊗0)` for a Pauli `P_s`, kept 64 shots per word,
  conjugated by every Clifford prepended to the frame. A fixed outcome flips
  where `P_s` anticommutes with the measured Pauli. A 50/50 one collapses
  the shared state once and puts each shot's random outcome into its frame
  as `X_d`.
- **Only measurements on `φ` branch,** and only on their outcome in the
  shared state. The measurements that act on `φ` go first, each halving it,
  so the dense work is about `k·2^k` for any number of shots.

On 100 qubits with 23 active, 1000 shots took 214 s shot by shot, 38 s with
the tree alone and 1.3 s with the frames.

**Fixed costs of the noiseless frames** (0.1.14). Past a few hundred shots
the groups split by outcome down to single shots, so a 10,000-shot run of
that circuit does about 98,000 dense measurements, nearly all in groups of
one, and their fixed costs outweighed the kernels:
- the next measurement is the first pending one that acts on `φ` (then the
  first fixed one): `next_measurement` stops scanning at it, where every
  pending measurement was classified before each one (about three
  classifications per measurement instead of up to a hundred), and a
  `Classifier` reads the pulled-back bits against a mask of the active
  qubits without allocating;
- a dense measurement pulls its Pauli back once (`dense_probability_one`,
  `collapse_dense`), where the probability and each collapse pulled it back
  again (a row gathered bit by bit from the column-major frame);
- a split writes both outcomes' states in one pass over the parent
  (`Dense::retired_both`, `split_dense`), where each collapse read the
  parent, which near the root of the tree is the full state;
- a group's classical bits are one allocation, and columns that are zero
  over the group are not gathered at a split.
The arithmetic is unchanged, so the counts for a seed are those of 0.1.13.

**Gathers and allocations of the noiseless frames** (0.1.15). With the
fixed costs above gone, the profile (callgrind, 20,000 shots, one thread)
was bookkeeping again: allocation, `Group::extract` and gathering rows of
the column-major frame. `Tableau::row_into` collects a row's bits 64 columns
at a time in registers, from a slice cut to the words it reads, and
`pull_back` writes its first row in place; one `Classifier` and two word
buffers serve a whole branch of `sample_frames`; `extract` plans each word
of the chosen-shots mask once and reuses the plan over all columns, copying
full words, moving sparse ones bit by bit and compressing dense ones with
Hacker's Delight's `compress` (not BMI2 `pext`, which is microcoded on
AMD Zen 1 and 2). 7.69e9 instructions became 6.03e9; the 100-qubit example
takes 0.80× 0.1.14's time at 100,000 shots, with the same counts.

**Noise** (`nearclifford/noisy.rs`). Pauli channels (all of `Noise`) use
per-shot Pauli frames from the first channel on, as Clifft's virtual Pauli
frame does. Each shot is in the state `C P_s (φ_g ⊗ |0...0>)`: the frame `C`
and the active qubits are shared by all shots, the dense part `φ_g` by the
shots of a group `g`, and `P_s` is the shot's own.
- An error `E` on physical qubits is the virtual Pauli `C† E C`; the shots
  it hits multiply it into their frames. The gaps between errors are drawn
  geometrically, as in the stabilizer sampler, over a whole run of
  channels of the same probability (all the sites between two rotations
  or measurements, typically), so a shot draws one gap per error rather
  than one per channel.
- Clifford gates leave the frames alone (`G C P_s = (G C) P_s`); Cliffords
  prepended to `C` (gathering, collapses, retiring) conjugate them.
- A rotation `exp(-iθ/2 P')` passes through `P_s` as `exp(+iθ/2 P')` where
  the two anticommute, so a group with shots of both kinds splits there,
  with one exception (0.1.12). When the rotation brings a dormant qubit
  `d` into the dense part, `d` is in `|0>` and `P'` has X or Y on it, so
  `Z_d` anticommutes with `P'` and fixes `φ|0>`: `exp(+iθ/2 P') φ|0> =
  Z_d exp(-iθ/2 P') φ|0>`. The whole group takes the majority's sign and
  the minority puts `Z_d` into its frames (a row of sign bits, `C Z_d C†`
  physically, from `Tableau::push_forward_z`). Nearly every rotation of a
  Clifford+T circuit is of this kind until the dense part stops growing, so
  groups then split only at dense measurements, by outcome.
- A measurement draws each shot's outcome from its group's `φ_g` (flipped
  where `P_s` anticommutes with the measured Pauli) or, for a 50/50
  outcome that only changes the frame, puts it into `P_s` as `X_d`. A group
  with both outcomes of a dense measurement splits. Retiring the measured
  qubit would prepend an X to `C` for outcome 1 only; that X goes into the
  shots' frames instead, so `C` stays shared. A reset measures into a
  scratch column, then multiplies the frames of the shots that read 1 by
  `C† X_q C`.

Nothing that happens to `C` depends on a shot, so `compile` walks the
circuit once with a symbolic state and writes a program of steps on `P_s`
and `φ_g` alone: the Cliffords that conjugate the frames, rotations with
the Pauli (on positions) and the virtual Pauli whose anticommutation flips
the angle, the three kinds of measurement with their collapse or retire
Cliffords, and noise runs with the images of `X_q` and `Z_q` at each site.
`run` then takes one group at a time through the whole program, depth
first: at a split one part goes on and the other waits on a stack (sharing
`φ` copy-on-write). One group's `φ` (256 KB at 14 active qubits) stays in
the cache from step to step, as in Clifft's per-shot execution; dense
measurements write into one reused buffer. Batches of at least 256 shots
and at most a sixteenth of them run in parallel with their own random
streams, so the counts depend on the seed and not on the thread count.
Noise does not change which qubits are active, so `peak_active_qubits`
stays exact. Noiseless circuits do not take this path.

**Sign registers** (since 0.1.11, `link` in `noisy.rs`). A shot's frame
matters only through whether it anticommutes with each *check*: the
virtual Pauli of a rotation (the sign of its angle) or of a measurement
(a flip of its outcome). And `P_s` is a product of Paulis put in at known
steps (errors at noise sites, `X_d` for a 50/50 outcome of 1, the X on a
retired qubit reading 1, a reset's fix); only whether each one goes in
depends on the shot. The conjugations that follow are the same in every
shot and linear over GF(2), and so is the symplectic product with a
check, so each insertion flips a fixed set of checks, its *row*. The
program therefore keeps, per shot, one bit per check (its sign register,
as Clifft keeps sign bits of its expressions) instead of frame words: an
error XORs its row (a few words), a check reads one bit per shot, and the
Clifford conjugations disappear from the run.

The rows are found in the physical picture: conjugating by `C` turns frame
Paulis into physical ones, and there a Pauli in the frame changes only
with the physical Clifford gates (`G C P = (G C) P`), never with the
Cliffords prepended to `C`. An error is then a one-qubit Pauli and a
measurement's check is `Z_q`, where their virtual images span most
virtual qubits. `rows` walks the program from the end with one slot per
check (a `Group` of them): slot `k` takes the check's physical Pauli where
the check is and is conjugated back through each earlier physical gate
(on the symplectic part each gate is its own inverse); at an `X_q` error
the slots with Z on `q` are its row, one column read. The X of a 50/50 or
retired measurement is the one insertion that needs `C X_v C†`, read off
the tableau's rows (`Tableau::push_forward_x`). Checks are few (212 on the
200-qubit benchmark circuit, against 29,000 insertions), so this costs
little, and `compile` no longer pulls back the image of every error: one
shot takes 0.64-0.78 of 0.1.10's time on the noisy benchmark circuits
(0.66 at 200 qubits). A first version
carried the virtual images forwards, one slot per insertion: the same
rows, 18-30 ms at 200 qubits, and one-shot runs 1.04-1.56× slower than
0.1.10. A row is stored as (word, bits) pairs. The random draws are the
same as before, so the counts for a seed did not change.

Two earlier versions (timed with the same script on the same machine) are
gone. The first gave every group its own copy of `C` and ran each group as
its own task, repeating the Clifford work per shot. The second (0.1.8)
shared `C` and moved all groups through each operation in lockstep:
2.8× faster at 200 qubits, but once errors had split most shots off, each
operation streamed every group's `φ` through memory (112 MB per batch of
640 shots at 14 active qubits), at 4-10 ns per amplitude, and the dense
measurements, done as a projection, up to two passes per Clifford of the
retire plan and a shrink, took 80% of the time.

**Early measurements** (since 0.1.24, `nearclifford/hoist.rs`, noisy path
only). The dense part shrinks only at measurements, so a circuit that
measures every qubit at the end keeps every active qubit to the end (the
24-qubit, 24-T benchmark circuit peaks at 21). A measurement of `Z_q` can
be copied earlier: carried back through the Clifford steps (`Q -> G† Q G`,
signs ignored), `Z_q` is some Pauli `Q` at each earlier point, and while
`Q` commutes with every rotation and measurement it passes (and has no X
or Y on a reset qubit), measuring `Q` there and dropping the result is
the channel `ρ -> (ρ + QρQ)/2`, which moves forward through all of them
(Pauli noise commutes with it) and reaches the original as a Z dephasing,
invisible to a Z measurement. The copy goes just before the earliest
rotation the walk passed. The noisy compile measures it directly as a
pulled-back physical Pauli (`kind_of`, `collapse_symbolic`, the same
`measure` as for `Z_q`), into a scratch record column the caller drops;
the original then pulls back to a Pauli with no dense part and becomes a
fixed measurement, flipped by the copy's outcome X and by any error after
the copy through the shots' sign registers. Peak 21 → 15 on that circuit,
3.0 s → 0.09 s at 10,000 shots on one thread. Two variants lost: copies
built from gates (basis changes and a CX ladder, as Stim's `MPP`) added
about 5,000 Cliffords per run on 100 qubits and tripled one-shot runs;
keeping only the copies that measured the dense part raised the peak to
18 (dropping the frame-only copies changed which later ones were dense).
Copies also cost: shots split by the copies' outcomes mid-circuit, and
each group runs the rest of the program (mostly noise sites) alone; on
circuits peaking at 10-14 qubits the program steps run by groups rose
17-fold while dense work fell 15-fold, and runs were 1.9-3.6× slower. So
they are made only when the program without them would reach 16 active
qubits (`hoist::MIN_PEAK`; `run_with_early_measurements` takes another
threshold). The noiseless path never makes them: there one group of all
shots runs each rotation once, and early splits multiply the branches of
the measurement tree.

**Dense kernels** (`nearclifford/dense.rs`, `nearclifford/dense/avx2.rs`).
With one group per shot, most of the time went to three loops over `φ`:
the expectation of a measured Pauli, the rotation, and the one-pass
retirement. On a state in the cache (2^14 amplitudes) the scalar loops ran
at 0.9-1.4 ns per amplitude: one complex number at a time, a population
count per sign, and the expectation's sum waiting on one floating-point
accumulator (a sum of 2^14 terms with one accumulator took 2.1 ns per term
against 0.3 with eight). In builds with AVX2 and FMA (the x86-64 wheels
target x86-64-v3) states of 32 or more amplitudes go through
`dense/avx2.rs`: a register holds the two amplitudes at `i, i + 1` as they
lie in memory, and with `x = x0 + xh` (bit 0 and the rest) the partners of
that register are the register at `i ^ xh`, swapped when `x0 = 1`, so every
Pauli, including those whose X part starts at position 0 (common, since
positions follow activation order), reads whole registers. Signs
`(-1)^{|z & i|}` are XOR-linear in `i`: a per-call table for the low bits
and one population count per block of 16, applied as sign-bit XORs. The
expectation keeps only the product its phase needs (`Re(conj(b) a)` when
`sign(x) = 1`, else `Im`) and visits each pair once. Measured in a
microbenchmark on 2^14 amplitudes: expectation 0.88 → 0.22-0.43 ns per
amplitude, rotation 1.3 → 0.38-0.47, retirement 1.3 → 0.32-0.43 (per input
amplitude). Other builds (ARM wheels among them), and smaller states, use
the scalar loops, whose serial sums now keep four accumulators. The
Z-type retirement is a copy and stays scalar.

**Against Clifft** (`benchmarks/bench_noisy_nearclifford.py`, 4-vCPU VM,
10,000 shots; random Clifford+T circuits with uniform depolarizing noise,
the same circuit in both). Since 0.1.13 Qevedo is faster on all 10 cases,
by 1.17-16.1× (1.17× on the 24-qubit circuit on 4 threads; Clifft was
faster there until 0.1.12); 0.1.13 took 0.222-0.596 of 0.1.12's time on
the noisy cases, and 0.1.12 0.285-0.704 of 0.1.11's (paired runs). Against 0.1.8, in paired runs on the same machine
(`benchmarks/compare_noisy_builds.py`), 0.1.9 was 1.7-4.1× faster on every
case; the AVX2 kernels of 0.1.10 took 0.60-0.91 of 0.1.9's time on the
noisy cases, and the sign registers of 0.1.11 0.24-0.77 of 0.1.10's (0.24
at 200 qubits on one thread, where the frames were widest). On the
100-qubit circuit on one thread (`--sweep`,
`results/noisy_nearclifford_sweep.csv`), 0.1.13: 0.044 s against Clifft's
0.197 s without errors, 0.044 s against 0.314 s at p = 10⁻⁵, 0.038 s
against 0.302 s at 10⁻⁴, 0.036 s against 0.253 s at 10⁻³ (0.1.12 took
0.176 s at 10⁻³, 0.1.11 0.56 s). A shot still splits off at a rotation on
qubits already in the dense part and at a dense measurement; what it then
costs: its own dense state through every later step, AVX2 rather than
Clifft's AVX-512 kernels, and a second expectation pass when a group
splits at a dense measurement.

**Shot rows** (0.1.13). Once the final measurements start, a group splits
at nearly every dense measurement, by outcome, down to single shots:
57,580 splits and single-shot measurements in a 10,000-shot run of the
100-qubit circuit. Timers in `run` found 95 of its 145 ms in the
bookkeeping of those splits, against 5 ms of expectations and 15 ms of
retirements: the classical bits were columns over the shots, one `Vec`
per bit, so a split allocated two vectors per classical bit (100 here),
the leaving shots and the compacted staying ones, and gathered every
column bit by bit. `Shots` now keeps one row per shot, its sign register
then its classical bits then scratch bits for resets in progress; a split
copies the leaving shots' rows (a few words each) and compacts the others
in place. Writing an outcome costs a bit per shot instead of a word per 64
shots, which the splits saved many times over. The draws are unchanged,
so the counts for a seed are 0.1.12's; the noisy cases take 0.22-0.60 of
its time.

**Counts from packed records** (0.1.26, `Leaves` in `nearclifford/mod.rs`).
Both paths end with a leaf per group of shots that share a record, and
with noise that is about one leaf per shot (errors split most shots off
on their own). Each leaf was a `Vec<bool>`, turned into a `String` one
`char` at a time and inserted into a `BTreeMap`: two allocations per
shot, and about a fifth of the instructions of a 10,000-shot run of the
24-qubit 10-T circuit (callgrind: 15.8M of 75M outside the sampler).
Leaves now write their records into one buffer of words (classical bit
`c` at bit `c % 64` of word `c / 64`; the noisy path copies them out of
each shot's row a word at a time, leaving out the scratch bits of early
copies). The counts sort them as `u64` keys (up to 64 classical bits),
`u128` keys (up to 128) or indices, sum equal runs, and write one string
per distinct record, as ASCII bytes set at the ones' positions, inserted
in order into the map. Building the map with `BTreeMap::from_iter` instead
ran fewer instructions (63M against 78M at 10,000 shots, since each
insert compares strings down the tree) but made the 24-qubit 20-T circuit
4% slower on one thread in paired runs: its few hundred KB of temporary
buffers raise glibc's dynamic mmap threshold, which changes where the
128 KB dense states of that circuit are allocated (with the threshold
pinned by `MALLOC_MMAP_THRESHOLD_`, the same build was 0.91 of 0.1.25's
time). Allocations per shot matter more here than instructions: the
inserting version is 0.79 of 0.1.25's time on that 10-T circuit at
10,000 shots and 0.65 at 100,000 (Rust, one thread) with more
instructions. The draws are unchanged, so the counts for a seed are
0.1.25's.

**Correctness** (`tests/nearclifford.rs`, plus unit tests of the dense
kernels):
- expectation values of random Pauli strings after random circuits over the
  full gate set, against the dense reference;
- measurement collapse against dense projection;
- sampled distributions with mid-circuit measurement and reset against exact
  branching (checked again with 2 million shots: worst deviation 2.1σ over
  48 outcomes);
- a 200-qubit GHZ state with a T gate, checked against its analytic
  expectation values;
- the dry-run peak against real runs, automatic selection, and
  reproducibility across thread counts;
- noisy circuits (every channel of `Noise`, between non-Clifford gates,
  with mid-circuit measurement and reset; and a channel of one probability
  after every gate, which makes runs of sites) against the exact
  distribution summed over every error, the one-pass retirement against
  the projection, gates and shrink it replaces, and 300 small circuits with mid-circuit
  measurements and resets on the noisy path against exact branching;
- a 150-qubit circuit whose errors split groups at known rates, and
  agreement with Clifft (`results/noisy_nearclifford_agreement.csv`:
  chi-square tests of the whole distribution of 6- and 8-qubit circuits,
  per-qubit rates on 24 and 60 qubits, 200,000 shots each).

**Against Qiskit Aer** (random Clifford+T circuits from
`library::random_clifford_t`, 1000 shots, 8 threads;
`benchmarks/compare_nearclifford.py`):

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
entangled, which is why the MPS methods cannot follow. The dense work is exponential in the peak
number of active qubits (at most one per T gate), not in the qubit count,
so 200 qubits with 20 T gates (peak 20) cost less than 100 qubits with 24
(peak 23).

## 10. Pauli propagation (`pauliprop/`)

Many questions about a circuit are expectation values, `<0|U† O U|0>` for
an observable `O`, and need no state at all. Propagating `O` backwards
through the circuit (the Heisenberg picture) keeps it a sum of Pauli
strings with real coefficients. A Clifford gate maps each string to one
string. A Pauli rotation `exp(-iφ/2 Q)` leaves strings that commute with
`Q` alone and splits each one that anticommutes:
`P -> cos φ P + sin φ (iQP)`. Dropping strings with small coefficients
keeps the sum sparse: the "sparse Pauli dynamics" with which Begušić,
Gray and Chan reproduced IBM's 127-qubit kicked Ising experiment
(arXiv:2308.05077, Science Advances 2024). Rudolph et al. review the
method (arXiv:2505.21606), and Angrisani et al. prove its mean squared
error small for random circuits (arXiv:2409.01706).

**Strings.** A string is two bit words per 64 qubits, `P(x, z) = i^{x·z}
X^x Z^z`, so `Y = iXZ` and every string is Hermitian. A product's phase
comes from four popcounts. The word count is a const generic, compiled for
1, 2, 4, 8 and 16 words (up to 1024 qubits).

**Clifford frame.** Walking the circuit from its end, Cliffords never
touch the observable. They are collected in a frame `K`, stored as the
`2n` images `K X_q K†` and `K Z_q K†`. A rotation met behind them moves
past them, `K R_Q(θ) = R_{KQK†}(θ) K`, so only the rotation, with its
Pauli rewritten, is applied to the sum. At the end each surviving string
contributes `c_P <0|K† P K|0>`: zero if `P` anticommutes with a stabilizer
`K Z_q K†`, otherwise ±1, the sign of the product of the stabilizers that
make up `P`. In the kicked Ising circuits the `RZZ(-π/2)` gates (144 of
every 271) are Clifford and cost nothing. IBM's pauli-prop moves its
Cliffords the same way, in Python, before propagating.

**Quarter turns.** Rotations by multiples of π/2 that appear only after
lowering (the halves of `CP(π)`, say) go to the frame too. Splitting other
angles into `θ - π/2` and a Clifford `π/2`, as Clifford perturbation
theory does (arXiv:2306.04797), was tried and removed: for a coefficient
threshold it changes nothing, since it yields the same strings with
cosine and sine swapped. pauli-prop, which does not split, kept exactly
the same strings on every benchmark below.

**Sharded sum.** The strings live in 64 hash maps, chosen by an
independent hash of the string. A rotation runs in two parallel passes:
every shard scales its anticommuting strings by `cos φ` in place and
emits each partner `iQP` with `sin φ c` to the partner's shard, then every
shard adds what it received. `P -> QP` is a bijection, so each string
receives at most one contribution per rotation: no locks, and a
cancellation is final. Strings below the threshold are dropped one
rotation late, on their next visit, so a string scaled by `cos φ` can
still receive its partner's contribution first. Below 16,384 strings the
shards run on one thread. An optional cap keeps only the largest strings
after every rotation.

**Noise.** Pauli noise channels (every channel the circuit type has:
`Pauli1`, `Depolarize2`, `Pauli2` and correlated products) are exact and
add no strings. A channel `N(ρ) = Σ_E p_E E ρ E` is its own adjoint and
`E P E = ±P`, so in the Heisenberg picture it scales each string by
`1 - 2 Σ_{E anticommutes with P} p_E`: strings of high weight anticommute
with more errors and fade fastest (the reason noisy circuits are easier to
propagate; Angrisani, Mele, Rudolph, Cerezo and Holmes, arXiv:2501.13101;
Schuster, Yin, Gao and Yao, arXiv:2407.12768). IBM's pauli-prop damps
strings the same way for Pauli-Lindblad noise. A channel met behind the
frame `K` acts on the sum with errors `K E K†`, so each target's
generators `K X_i K†`, `K Z_i K†` are computed once (`Damping`), and a
string's factor is read from a table indexed by which generators it
anticommutes with (`4^k` entries for `k` ≤ 4 qubits; a list of error
masks above). The channels met between two rotations are applied in the
first pass of the next rotation, so they cost no pass of their own; a
string that touches none of a channel's qubits skips it after `2W` word
tests, and a batch of more than 8 channels (one per gate after a layer of
two-qubit gates) is indexed by qubit so each string visits only the
channels on its own qubits. The noiseless pass is a separate instance of
the same inlined function: a shared closure stopped being inlined into
the map's iteration and cost noiseless runs 26-29% more instructions.

**Error.** The dropped part of the observable keeps its operator norm
through the rest of the circuit (the adjoint of a Pauli channel never
increases it either), so the error is at most the sum of the
dropped magnitudes, reported as `truncated_one_norm`. The bound is
rigorous but loose: at the thresholds below it is far above 1 for 20
steps. On 12-qubit chains, where the exact value is known, the error is
far below the bound and a fine threshold converges to it (tested). Convergence is the practical check: at
5 steps and θ_h = 1.2, thresholds 10⁻⁵, 10⁻⁶ and 10⁻⁷ give 0.048586,
0.048771 and 0.048772. At 20 steps and θ_h = 0.6, 10⁻⁴ gives 0.464 and
10⁻⁵ gives 0.570 with 42 million strings at the peak, so neither is
converged. At θ_h = 1.0, 20 steps at 10⁻⁵ ran out of this machine's
15 GB (at 1.2 and 1.4 it had not finished after 120 s, and 10⁻⁶ ran out
of memory at all three).

**Correctness** (`tests/pauliprop.rs`, plus unit tests of the algebra):
- exact propagation (threshold 0) against the dense reference over every
  supported gate, with angles at and near multiples of π/2, and sums of up
  to three strings;
- Clifford circuits, which must need no rotations at all;
- qubits spread over 70 to 1024 positions, for the multi-word strings;
- error within the reported bound for coefficient and term-count
  truncation, and convergence at a fine threshold, on 12-qubit kicked
  Ising chains;
- the 127-qubit circuit at its Clifford points (θ_h = 0, π/2, π) against
  the near-Clifford backend's exact expectation values, and the Eagle
  lattice's shape;
- noisy circuits (every gate, every channel kind with probabilities 0 and
  1 included, correlated products on up to six qubits) against an exact
  density matrix, batches of 36 channels between two rotations (the
  index by qubit), channels moved past Cliffords in closed form, and the
  error bound and string count under noise on a 7-qubit kicked Ising
  chain;
- in Python, against Qiskit's `Statevector.expectation_value`, and noisy
  values (`expectation(..., noise_model=)`, `QevedoEstimator(noise_model=)`)
  against Aer's density matrix with the same noise model.

**Against IBM's pauli-prop 0.2.1** (Rust-accelerated, single-threaded;
`benchmarks/bench_pauliprop.py`). `<Z62>` of the 127-qubit kicked Ising
circuit, with the same threshold in both, on a 4-vCPU Xeon virtual
machine (not the i9). Both return the same value, the same number of
strings and the same dropped one-norm in every case.

| Steps | θ_h | Threshold | Strings | Qevedo, 4 threads | Qevedo, 1 thread | pauli-prop, total | pauli-prop, propagation only |
|---|---|---|---|---|---|---|---|
| 20 | 0.2 | 10⁻⁵ | 25,041 | **0.25 s** | 0.25 s | 5.7 s | 1.2 s |
| 20 | 0.4 | 10⁻⁵ | 1,162,230 | **9.6 s** | 27.4 s | 191 s | 152 s |
| 20 | 0.6 | 10⁻⁴ | 587,226 | **6.1 s** | 18.0 s | 89 s | 73 s |
| 5 | 1.2 | 10⁻⁶ | 2,047,259 | **0.74 s** | 2.3 s | 87 s | 7.6 s |
| 5 | 1.4 | 10⁻⁶ | 469,018 | **0.23 s** | 0.65 s | 13.3 s | 1.6 s |

On one thread Qevedo's whole run is 2.4–5.5× faster than pauli-prop's Rust
propagation alone; with four threads and end to end, 14.6–117×. pauli-prop's
total adds its Clifford preprocessing and evolving the final strings
through that Clifford in Qiskit, which dominates when millions of strings
remain (79 of its 87 s at 5 steps, θ_h = 1.2).

## 11. Adjoint differentiation (`adjoint.rs`)

`qvd::adjoint::gradient` returns the exact expectation values
`<0| U† O_m U |0>` of a unitary circuit for Pauli-sum observables `O_m`,
and their derivatives by any chosen gate parameters, by the adjoint method
of Jones & Gacon ("Efficient calculation of gradients in classical
simulations of variational quantum algorithms", arXiv:2009.02823), on a
double-precision state vector. PennyLane's device uses it for
`diff_method="adjoint"` and `"best"`; Python reaches it as
`qevedo.simulator.gradient`.

With `psi_i = U_i ... U_1 |0>` and `lambda_i = U_(i+1)† ... U_N† O psi_N`, a
parameter `t` of gate `i` has `df/dt = 2 Re <lambda_i| dU_i/dt |psi_(i-1)>`.
One forward pass gives `psi_N`, one block-wise pass gives
`lambda_N = O psi_N` and another the value `<psi_N| O |psi_N>`, and a
backward walk applies `U_i†` to `psi` and to each `lambda`, taking each
requested derivative on the way and stopping at the first requested gate.
The cost is about three circuit passes for every derivative, against two
circuit runs per parameter by parameter shift; memory is two states plus one
per observable.

- **Derivative matrices.** Every parameter of the native gates enters its
  matrix at a single frequency `w` (rotation angles and `U`'s θ as
  half-angles, `w = 1/2`; the phases of `P`, `CP` and `U`'s φ, λ as `e^{it}`,
  `w = 1`), so `dM/dt = w (M(t + s) - M(t - s)) / 2` with `s = π/(2w)`,
  exact entry by entry. A controlled gate's identity block cancels to zero,
  as it must; no gate needs its own derivative code.
- **One pass per derivative.** Copying `psi`, applying the derivative and
  taking the inner product moves six state-sized buffers; the derivative is
  instead taken as `2 Re <lambda| D |psi>` in one read of both states, over
  `D`'s non-zero entries only (a controlled gate's derivative is half zero,
  a Z rotation's diagonal). When every gate qubit is a block bit (qubit ≥ 2
  in double precision) the four lanes of a block are the inner,
  vectorisable loop; gates on qubits 0 and 1 use a scalar loop. One-qubit
  gates (most parameters of a variational circuit) have their own loops on
  fixed-size blocks with the four entries as constants: on a block qubit
  the pair is lane `j` of blocks `b` and `b + 2^(q-2)`, on a lane qubit
  lanes `j` and `j ^ 2^q` of one block, with each lane's diagonal and
  off-diagonal entry chosen once (RY at 16 qubits: 243 → 133 µs on a block
  qubit, 773 → 208 µs on a lane qubit).
- **Observable.** `O psi` is built block by block: for a string
  `i^(#Y) X^x Z^z`, output lane `j` of block `b` reads lane `j ^ (x & 3)` of
  block `b ^ (x >> 2)`, with the sign split into a block part and a lane
  part folded into the string's coefficients. Strings are grouped by
  `x & 3`, so each group's lane permutation is a compile-time shuffle, and
  the all-Z strings (`x = 0`) are first summed into one real diagonal per
  block. Without parameters (an energy) no `O psi` is built at all: each
  block of it is formed in registers and dotted with `psi` at once. The
  first version gathered every lane through a per-string table and cost as
  much as the forward pass (20 qubits, 39 strings: 31 ms against 30; now
  8 ms). Small passes (up to 1024 blocks, 12 qubits) run on the calling
  thread.
- **Layout.** The forward pass is fused but not cache-blocked, so every
  state keeps the identity layout and the inner products are plain dot
  products of the raw buffers (`Re(conj(a) b) = a.re b.re + a.im b.im`).

Through PennyLane on a 4-vCPU Xeon VM (`benchmarks/bench_pennylane.py`, the
energy and its gradient for RY/RZ layers and a CNOT ladder under a
transverse-field Ising Hamiltonian, PennyLane's tape handling included,
2026-12-08): a 12-qubit, 72-parameter gradient takes 0.0120 s against
Lightning's adjoint 0.0084 s (0.549 s by parameter shift in 0.1.21); 20
qubits and 160 parameters 0.432 s against 1.279 s; the energy alone (the
values-only pass) 0.0527 s at 20 qubits and 0.943 s at 24, against
Lightning's 1.32 s and 38.6 s.

**Vector-Jacobian products.** The derivative is linear in the observable,
so `sum_m dy_m d<O_m>/dt` is the derivative of `<sum_m dy_m O_m>`: the
PennyLane device's `compute_vjp` runs one pass on that single Pauli sum,
one backward state whatever the number of expectation values (16 `<Z>`
outputs at 16 qubits: 0.0611 s against Lightning's 0.0511 s).

**Threads.** The Python bindings of `expectation` and `adjoint_gradient`
run on a rayon pool kept per placement (`threads::shared_pool`): building
one per call cost 0.10-0.15 ms, a quarter of a 12-qubit energy. The
samplers keep a fresh pool per call, since a kept pool made near-Clifford
sampling 10-15% slower for reasons not yet understood.

**Correctness** (`tests/adjoint.rs`): every derivative matrix against
finite differences of the gate's matrix; 40 random circuits of 3-7 qubits
with every parameterized gate, fixed controlled gates, dense unitaries and
barriers, and up to three random Pauli sums, against central finite
differences of the reference simulator (values to 1e-12, derivatives to
1e-7); a 15-qubit circuit (many blocks and parallel chunks); one and two
qubits (fewer amplitudes than a block); repeated, reordered and missing
parameters; errors. In Python, PennyLane's device against `default.qubit`'s
backprop for every parameterized gate family (native and decomposed) and
random circuits, and `qevedo.simulator.gradient` against finite differences.
Six mutations of the Rust module and nine of the device each fail a test.

## 12. Light cones (`lightcone.rs`)

`qvd::lightcone::expectation` computes `<0|U† O U|0>` on the part of the
circuit the observable depends on, and `qvd::lightcone::cone` returns that
part as a circuit on its own qubits. Python's `expectation` uses it by
default (`max_cone_qubits=24`).

**Typed backward cone.** Each qubit carries a set of Pauli letters; the
propagated observable always lies in the span of the products of the
sets (with I). Walking from the last gate, a gate whose qubits all have
empty sets is dropped. For any other gate `G` on up to three qubits,
every product `P` of its qubits' sets is conjugated, `G† P G`, from the
gate's matrix and expanded in the `4^k` Paulis (`Tr(T G† P G) / 2^k`). If
every product comes back as itself, `G` commutes with everything the
observable can be there and is dropped; otherwise the new sets are the
letters that appear (with a coefficient above 1e-12). One rule covers
every gate: diagonal gates where only Z can be are dropped, X rotations
where only X can be, a Clifford maps the sets exactly, a kept `RZZ`
between `{X}` and nothing leaves `{X, Y}` and `{Z}`. Gates on four or more
qubits make their qubits "anything". The transfer of each named gate is
memoised per pattern of sets (the kicked Ising circuit has two gates).

**Forward from `|0...0>`.** A qubit touched only by diagonal gates is still
`|0>` (a diagonal gate keeps `|0> ⊗ ψ` a product), so a controlled gate
with such a control is the identity and a diagonal gate on such qubits
only adds a global phase; both are dropped before the backward walk.

**Routing.** No cut for noisy circuits or Clifford circuits (Pauli
propagation keeps one string per term there). Otherwise the whole
observable's cone runs on a state vector when it has at most
`max_cone_qubits` qubits and a non-Clifford rotation; failing that, each
term's cone, cheapest first, while their work (gates × amplitudes) stays
within one state vector of the limit over the whole circuit, so a
Hamiltonian of thousands of terms cannot turn into thousands of wide state
vectors. The rest goes to Pauli propagation on its own cone. Cones of at
most 10 qubits run gate by gate on a plain dense vector (the fused state
vector's fixed costs were 0.2 ms against 0.02 ms for a 7-qubit, 21-gate
cone), larger ones on the fused double-precision state vector of
`adjoint`'s values-only pass.

**Measured** (`benchmarks/bench_lightcone.py`, 127-qubit kicked Ising,
see benchmarks/README.md): `<Z62>` cones of 1, 4, 7, 13, 19, 31 qubits for
1 to 6 steps (the plain light cone: 25, 43, 62, 73, 81, 91), exact values
up to 5 steps in 0.1-14 ms; the mean magnetisation is slower than Pauli
propagation where that was already nearly exact (one state vector per
term). Above the limit, Pauli propagation on the reduced circuit was
2.4-2.9× faster than on the whole circuit at 6 steps.

**Correctness** (`tests/lightcone.rs`): 300 random circuits of every gate,
random one- to four-qubit unitaries and diagonal unitaries, barriers and
angles at multiples of π/2, the reduced circuit against the whole circuit
on the reference simulator; every route (limits 0, 2, 4, 6, 30 on 200 more)
against the reference; wider cones on the fused state vector; the budget;
the kicked Ising cones' widths and values against exact Pauli propagation
at 127 qubits. Six mutations (diagonal gates always dropped at the front,
controls read from the target, letters overwritten instead of joined,
letters shifted, the Y phase in the dense value, the budget ignored) each
fail 1-5 tests; another (checking only
`P`'s own coefficient for commutation) survives and is equivalent:
conjugation keeps the Hilbert-Schmidt norm, so a coefficient of 1 on `P`
leaves 0 for every other Pauli.

## 13. Number sectors (`sector.rs`)

`Backend::NumberSector` runs circuits that never change the number of 1s
(exchange `XX + YY`, Givens rotations, phases, `SWAP`, `CSWAP`: hopping,
Heisenberg and XXZ evolution, Jordan-Wigner fermions at fixed particle
number) on the `C(n, k)` basis states with `k` ones. Fermionic simulators
restrict to a number sector for the same reason (the Fermionic Quantum
Emulator, Rubin et al., arXiv:2104.13944, Quantum 5, 568 (2021)); here the
property is read off the gates of any circuit.

**Detection** (`Plan`). Gates on qubits no later gate has touched, that map
the current basis state to one basis state (a single nonzero entry in that
column), prepare the start state classically, phase included; they commute
with everything before them in the second part, which shares no qubit. The
rest is grouped as it arrives into blocks of at most two qubits (`Pairs`):
a pair's block takes later gates on the same pair and one-qubit gates on
either qubit until a gate couples one of them to a third qubit, and is then
checked: no entry between local patterns of different weight (above
1e-12). Pairs matter because `RXX` and `RYY` each change the number and only
their product keeps it; wider blocks could swallow half of the next pair's
ladder. The checked blocks are then fused to `max_fused_qubits` (4), which
keeps the property. `Backend::Auto` also refuses at once any one-qubit gate
that mixes 0 and 1 after the preparations, so a typical circuit that is not
for this backend is refused at its first such gate, before any product
(`benchmarks/compare_auto_builds.py` times `auto` before and after); circuits
that keep the number only through basis changes inside a pair (`H`, `CX`,
`RZ`, `CX`, `H`) run here only when asked for by name.

**Indexing** (`Sector`). Colexicographic ranks, `rank = Σ_j C(p_j, j+1)`
over the positions of the ones; a pass walks states in rank order with
Gosper's step (next integer with the same number of ones), and the rank of
any other state is one table lookup per byte (`(k+1) × 256` entries per
byte, indexed by the ones below it). States are `u64`: at most 63 qubits.

**Kernel** (`SectorState::apply`). For a block on `m` qubits, the states that
agree outside the block and have `w` ones inside form a group the block maps
to itself, through its `w`-th diagonal sub-block. Since 0.1.32 a pass visits
the groups directly: for each weight whose sub-block is not the identity it
walks the settings of the other `n - m` qubits with `k - w` ones (Gosper's
step on `n - m` bits; `Block::expand` inserts a zero at each of the block's
qubits), ranks the first member in full and the others from it (members
differ only in the bytes the block's qubits span, so their ranks are the
first one's plus the difference over those bytes alone), gathers, multiplies
and scatters. Classes of 1, 2, 3, 4 and 6 states (blocks of up to four
qubits) have a fixed-size product the compiler unrolls (`Walk::run::<S>`).
The patterns with no 1 and with every 1 are one-state classes, multiplied by
a phase; `Block::new` divides the phase of the larger one (`C(n-m, k)`
against `C(n-m, k-m)` states) out of the block and puts it on the starting
amplitude (an exact global phase), so those states are not visited. 0.1.31
walked all `C(n, k)` states each pass and computed every state's local
pattern: at 20 qubits with 10 ones that was 260 instructions per state and
pass (callgrind), and `Block::local` with the walk about a third of it; the
direct walk is about 180, and 1.8-4.8× faster at 3-4 ones in 32-48 qubits,
1.4-1.6× at half filling. Groups are disjoint, so tasks of about 2^14
states run on separate threads without locks (passes over fewer than 2^16
states stay on one thread). A pass still costs more per amplitude than the
state vector's (no SIMD, gathers by rank, one pass per block, no cache
blocking): the sector wins by having fewer amplitudes, at half filling
(4.1-6.5× fewer) by 1.25-10×. Sampling draws sorted targets and walks the
cumulative probabilities once.

**Choice.** `auto` takes the sector when it has at least 4× fewer amplitudes
than the state vector or the near-Clifford dense state it replaces (8× until
0.1.32; every half-filled case of 10-26 qubits won at 1 and 4 threads), and,
instead of a matrix product state, up to 2^30 amplitudes while 16 bytes each
fit in 80% of memory (exact where the MPS truncates), unless every
two-qubit block acts on neighbours `q`, `q + 1`: on such chains the MPS was
faster once the sector passed about 100,000 amplitudes (2.0-8.7× at 48
qubits with 4 ones and 40 with 6; the sector won 1.3-1.9× at 40 with 4 and
48 with 3), on random pairs it was 270-3,800× slower or did not finish in
120 s. Measured in `benchmarks/bench_sector.py` (see benchmarks/README.md).

**Correctness** (`tests/sector.rs`): 120 random conserving circuits (random
conserving unitaries on 2 and 3 qubits, `RXX`·`RYY`, `RZZ`, `SWAP`, `CZ`,
`CSWAP`, `CP`, `RZ`, `T`, preparations before and after other gates) at
fusion widths 1, 2, 4 and 6 against the reference state amplitude by amplitude
(1e-10, phase included); sampled distributions of random measured subsets
within 5σ over 200,000 shots, and repeatable by seed; refusal of `H`, `RX`, a
lone `RXX`, `CX` and an `X` on a qubit already mixed; ranks against the
enumerated states and at 63 qubits. Two mutations (preparations accepted on
touched qubits; groups of weight 1 skipped) each fail 3-4 of the 6 tests.

**Expectation values** (0.1.33, `SectorState::expectation`, called from
`lightcone::expectation`). A Pauli string with X-part mask `x`, Z-part mask
`z` and `y` Ys maps `|b>` to `i^y (-1)^|b & z| |b ^ x>`; the partner
`b ^ x` stays in the sector only when `b` holds half of `x`'s qubits, so a
string with an odd number of X and Y factors reads 0 and the others are
one walk over the sector (Gosper's step, the partner ranked by table).
Strings with the same `x` share the walk, so a hopping term's `XX + YY`
and all diagonal terms cost one walk each; chunks run on threads and their
sums are added in order, so the value does not depend on the thread count.
`lightcone::expectation` offers the sector the cone's circuit, then the
whole circuit (a cone can drop an `RXX` and keep its `RYY`, which alone
changes the number), when the cone has more than 10 qubits and a
non-Clifford rotation, and takes it when the sector fits within a state
vector of `max_cone_qubits` qubits and the cone does not, or is 4× smaller
than the cone's. The conservation check is the full one (not `auto`'s
quick refusal), because Qiskit's conversion for Pauli propagation writes
`RYY` as `SXdg`, `CX`, `RZ`, `CX`, `SX`; it cost 3.4 µs on the kicked Ising
circuit's 19-qubit cone and 0.11 ms on a 20-qubit random circuit whose
pairs never meet a third qubit (the worst case: every pair fused before the
check), next to a cone of more than 10 qubits. Tests: 60 random conserving
circuits against the reference state with random strings (odd ones,
shared flip masks, qubits outside the circuit), the three routes into the
sector, and the fallback to the whole circuit; three mutations (no `i^y`,
no half-filling test, no Z sign) each fail 2-3 tests.

## 14. Sweep sampling (`sweep.rs`)

`Backend::Sweep` (0.1.34; Python `backend="sweep"`) samples circuits
measured at the end without ever holding their full state. A qubit can be
measured as soon as its last gate has run, and need not exist before its
first gate, so a shot sweeps over the circuit: finish one qubit (run the
gates it still depends on, and those they depend on), measure it, reuse
its place, finish the next. The state holds only the qubits that have
started and not finished, the *band*. Each bit is drawn from its exact
conditional distribution given the bits before it, so the samples are
exact. This is qubit-reuse compilation (DeCross et al., arXiv:2210.08039,
PRX 13, 041057 (2023), where a finished qubit is measured and reset on
hardware) used for simulation; the owner's NumPy prototype is
`benchmarks/ideas/sweep_sampling.py`.

**Plan** (`Plan::for_circuit`). Diagonal gates that only diagonal gates
follow on their qubits are dropped first (they change no probability of a
final computational-basis measurement): the kicked Ising circuit's last
`RZZ` layer, which takes its band at 3 steps from 17 to 12. The order of
the qubits decides the band, a path-width problem; the plan takes the
narrowest of the breadth-first orders of the interaction graph from up to
128 starting qubits and, when `qubits^2 * gates <= 4e7`, of four greedy
orders (finish next the alive qubit whose remaining gates leave the fewest
alive). `Sweep::schedule` turns an order into gates and measurements: a
depth-first walk back from each of the qubit's remaining gates through the
gates before them on their other qubits. Slots go to qubits as they start,
the lowest free one first; a measurement frees its slot. The gates, on
slots, are fused to `max_fused_qubits` with each measurement as an
unfusable marker op (`fusion::fuse_indexed` returns each fused op with the
index of the op its group started from, which identifies the markers), so
nothing on a slot's next qubit moves above the measurement of the
previous one.

**Pass** (`Plan::pass`). A state vector of `2^band` amplitudes in the usual
blocked layout, with the plan's kernels built once per run for its size;
a measurement is one read of part of the state (`weight_where`) and no
write (0.1.35). Its collapse stays pending: the slot's outcome is kept in
a mask, later probabilities are read only on the subspace where every
pending slot holds its outcome (each pending slot above the lanes halves
the blocks read), and the next gate on the slot runs as a variant that
maps the outcome read to `|0>` and drops the other half
(`with_folded_collapses`: the gate's columns for the outcome, zero for
the rest), which is the reset the slot's next qubit needs. One variant
per combination of the outcomes a gate takes in, built on first use.
Nothing is renormalised: the subspace's squared norm is the product of
the probabilities drawn, and each probability is read relative to it;
below 2^-40 one diagonal pass zeroes everything outside the subspace and
rescales the rest (at a probability near 2^-300 single-precision
amplitudes would otherwise underflow; `long_runs_of_outcomes_are_renormalised`).
An unmeasured qubit is swept too, its bit drawn and discarded,
which traces it out. Each shot has its own random stream, so samples do
not depend on the thread count. While a state is at most 8 MB (band 20 in
single precision) shots run in parallel, one state per thread, on serial
kernels; larger ones one at a time on threaded kernels. On the 127-qubit
kicked Ising circuit (4 threads) parallel shots took 16 ms a shot at band
17 against 78 ms, and 3.5-5.6 s against 3.3-3.5 s at band 24.

**Cost and limits.** One pass over `2^band` amplitudes per fused gate and
a read of at most half of them per measurement, per shot; nothing is
shared between shots. At band 24 (5 steps) a shot is 221 fused gates and
127 measurements over 128 MB; before 0.1.35 it was 475 passes, the
measurements more than half of them. Parallel shots go to rayon in jobs
that cover at least `2^16` amplitudes of states (at most a thread's share
of the shots; one shot a job from band 16 up): each job makes its own
state, which at small bands cost more than the shots (band 1, 1,000
shots, 4 threads: 0.026 s in jobs of one shot, 0.0027 s in jobs of 250). Not chosen by
`auto`: a circuit whose band is close to its width is cheaper on the state
vector, which samples every shot from one state, and a low-entanglement
circuit with a wide band can be cheaper on the MPS.

**Correctness** (`tests/sweep.rs`): 60 random circuits of 2-10 qubits
(dense 1-3-qubit unitaries, diagonal ones, `CX`, `CCX`, `RZ`, `H`, a
diagonal `RZZ` layer at the end, sometimes an untouched qubit) at fusion
widths 1, 2 and 4: every outcome's probability from a forced pass
(`Plan::probability`, the product of the conditionals) against the
reference state, to 1e-12 (over 10,000 outcomes), and in single precision
to 1e-5; sampled distributions of random measured subsets into shuffled
classical bits within 5σ over 100,000 shots in both precisions; the same
counts on 1 and 4 threads on both sides of the parallel-shots limit; the
band of a 10 × 10 grid's two-step kicked Ising circuit; refusal of
mid-circuit measurements, resets and noise. Three mutations (the slot not
reset after a 1; every diagonal gate dropped; markers fusable) each fail
3-4 of the 6 tests.

## 15. Not done yet

- **Calibration.** Fusion width (4) and region size (2^14 blocks) are fixed
  defaults chosen from the measurements above. A per-machine calibration
  step and a cost-based fuser (Aer-style dynamic programming) would adapt
  them.
- **Smarter stage planning.** The lookahead is greedy; Atlas finds a
  minimal number of stages with an ILP.
- **Other backends.** A cost-based selector calibrated on this machine
  (the current one compares rough work estimates) is on the roadmap in the
  README.
- **Light cones.** Cones wider than a state vector could run on the MPS
  backend (31-81 qubits on the kicked Ising circuit at 6-10 steps); terms
  sharing most of a cone could share one state vector; noisy cones could
  run on Pauli propagation's damping or a density matrix.
- **Pauli propagation.** Truncation by Pauli weight is not implemented. Two-
  and more-qubit `Unitary` gates are rejected; a KAK decomposition would
  lower two-qubit ones to rotations (inside a light cone that fits a state
  vector they run as they are). Memory, not time, limits the 20-step
  utility circuits at fine thresholds; a more compact store than hash maps
  of full strings would reach further.
- **Near-Clifford.** Gates after mid-circuit measurements multiply with the
  branches of the measurement tree. Pauli frames could carry them too (as
  in Clifft) when the gates are Clifford. Rotations whose angle is a
  multiple of π/2 inside decompositions could be frame updates rather
  than dense passes.
- **Faster capped MPS.** Gates that truncate still run one at a time
  (simultaneous truncation costs too much fidelity, see section 8). Each one
  is a Gram eigendecomposition or SVD; a randomized range finder would cut
  that further when χ_max is far below the bond's rank. For 2D circuits,
  routing that also moves qubits apart again (or a 2D tensor network) would
  reduce the SWAPs.
- **Noise on more backends, and more of Stim's format.** The state
  vector and MPS backends do not take noise (trajectories would). The
  near-Clifford backend does not read Stim's format or return detection
  events. The Stim reader has no sweep data (sweep bits read 0), and
  `to_stim` does not write detectors. `sample_detectors` keeps
  every measurement record in memory (one bit per measurement and shot)
  before reducing them to detectors. Sampling detectors directly, with a cost that
  does not grow with the measurements (the Stim paper notes such a method
  and that Stim does not implement it), is not done either.
- **Fewer cache misses in the stabilizer reference shot.** Its gates are
  cache misses in a 208 MB tableau at d = 101. Storing each row's x and z
  words side by side would halve them. Random measurements (the first and
  last rounds of a surface code) still collapse one at a time.
- **Encoded or out-of-core states.** A 2-byte encoding would reach 34
  qubits here at some precision cost; SSD-backed states need a dedicated
  multi-terabyte NVMe array to be practical.
