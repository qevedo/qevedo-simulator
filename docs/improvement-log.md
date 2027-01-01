# Improvement log

One entry per improvement run: what changed, why, what it measured, and
what to try next. Newest first.

See [experiments.md](experiments.md) for the short index: what worked, what
didn't (and why), what was considered, and the current next steps. Read it
before choosing a change, and update it in the same commit.

## 2027-01-01 — One read per measurement in the sweep (0.1.35)

**What.** In the sweep sampler (`src/sweep.rs`) a measurement no longer
collapses and resets the state. Its outcome is kept in a pending mask;
later probabilities are read only on the subspace where every pending
slot holds its outcome (`StateVector::weight_where`, new in
`src/measure.rs`: the squared norm of the amplitudes whose index matches
a mask, reading only the blocks of the subspace, in runs of consecutive
blocks, with lane bits selected once at the end); and the next gate on
the slot (the first gate of the slot's next qubit) runs as a variant
that maps the outcome read to |0> and drops the other half
(`with_folded_collapses`: the gate's columns for the outcome, zero
elsewhere), which is the collapse and the reset. A gate gets one variant
per combination of the outcomes it takes in, built on first use
(`Kernels`, `OnceLock`). Nothing is renormalised until the product of
the probabilities drawn falls below 2^-40; then one diagonal pass zeroes
everything outside the subspace and rescales. Parallel shots are handed
to rayon in jobs covering at least 2^16 amplitudes of states
(`min_shots_per_job`), since each job makes a state. `probability_one`
now uses `weight_where`, so the state vector's measurements read half
the state instead of all of it.

**Why.** Next item 3(a). Timers in `Plan::pass` (0.1.34, kicked Ising)
put the measurement passes at 29% of a shot at band 17 (probability 22%,
collapse 7%) and 35% at band 24 (21%, 14%): the probability pass read
the whole state with a test per lane, and the collapse was a full 2×2
pass. Other candidates: cache blocking between measurements (the gates'
share, a bigger rewrite of the kernel loop), cheaper sector ranks (Next
2a, a third of a kernel that already wins), light cones for overlapping
terms (Next 1a, our own benchmark). This one speeds up the backend added
last run on its own benchmark, verifiable end to end today. Searched:
Bravyi, Gosset & Liu's gate-by-gate sampling (arXiv:2112.08499) needs
amplitudes, not marginals, but on a state vector a bit's probability is
one read either way (Considered).

**Measured.** Rust examples, 0.1.34 against this build, x86-64-v3, 9
paired interleaved rounds (`benchmarks/compare_examples.py`, which now
has four sweep cases; `results/examples_before_after_fold_sweep.csv`):
kicked Ising 3 steps (band 12, 100 shots) 0.633 f32 and 0.784 f64, 4
steps (band 17, 30 shots) 0.707, 5 steps (band 24, 1 shot) 0.864. A
paired loop over `examples/sweep` (random order, 20 rounds): bands 1 and
7 at 1,000 shots 0.105 and 0.276, band 12 at 100 shots 0.853 (job size
alone); 2 steps at 10 shots 0.565. Every other example (the full list,
`examples_before_after_fold.csv`): 0.984-1.018, pauliprop 5 steps 1.035
then 1.007 over 30 rounds (`_recheck`). `bench_sweep.py` in full
(`results/sweep.csv`, 5 rounds, 4 threads (1)): 1,000 shots 0.009 s
(0.014), 0.019 s (0.041), 0.31 s (1.16), 11.7 s (45.9) at 1-4 steps; 10
shots at 5 steps 27.2 s. Same samples as 0.1.34 for the benchmark seeds
(worst σ 2.69, 2.35, 3.06, 2.42, 3.45 and the magnetisations unchanged).
Tests: `long_runs_of_outcomes_are_renormalised` (300 qubits, every
outcome near 2^-300 against a closed form, f64 to 1e-10 and f32 to 1e-3
relative) and `subspace_weights_double`/`_single` (`tests/kernels.rs`,
random masks against a brute-force sum, threaded and not bit-identical);
the existing sweep tests (every outcome to 1e-12 at fusion 1/2/4)
unchanged. Mutations: reading without the pending mask fails 4 sweep
tests, a fold that ignores the outcome 4, no renormalisation 1. Full
`cargo test --release`, the scalar build (`target-cpu=x86-64`) of the
sweep, kernel and simulator tests, and 336 Python tests pass.

**Learned.** Building every variant up front cost more than it saved at
small shot counts (2 steps, 1 shot 2.33×). The parallel-shot loop made a
state per rayon job, so at band 1, 4 threads were 4× slower than one;
jobs of a fixed fraction of the shots hurt band 17 (1.03) and band 12
(2.09 with a minimum of 64). Full benchmark runs drift by up to 1.6× on
single rows within a session; only paired runs decided.

**Next.** The probability read folded into the last kernel on the slot
(the reads are now the main measurement cost); cache blocking between
measurements at bands ≥ 20; shots sharing passes; the dual circuit as a
second order; `auto` after a benchmark against the MPS.

**Release.** `Release 0.1.35` (707c09e): Release run 53127252957 passed
on its first attempt; 0.1.35 is on PyPI (6 files) with tag v0.1.35 and
its GitHub release. The feature commit's CI (952744d) was green on all
four jobs. qevedo.com (4d475e0): the sweep's benchmarks entry and home
page sentence at 0.1.35's numbers, a methods entry for the folded
collapses (tagged ours); live within 3 minutes (last-modified 10:59:25
UTC).

## 2026-12-30 — Samples from a sweep over the circuit (0.1.34)

**What.** A new backend, `Backend::Sweep` (`src/sweep.rs`, Python
`backend="sweep"`). A qubit is measured as soon as its last gate has run
and gets a slot only at its first gate, so a shot runs the circuit on a
state of `2^band` amplitudes, the band being the most qubits alive at
once. `Plan::for_circuit` drops the diagonal tail (diagonal gates followed
only by diagonal gates), picks the narrowest of breadth-first orders from
up to 128 starts and four greedy orders, schedules each qubit's remaining
gates (a depth-first walk back through their dependencies), assigns the
lowest free slot to each starting qubit, and fuses the slotted gates with
each measurement as an unfusable marker (`fusion::fuse_indexed`, new: it
returns each fused op with the index of its group's first op). A pass
applies kernels built once per run; a measurement is `probability_one`
then one 2×2 pass that keeps the half read and moves it to `|0>`. One
random stream per shot (results do not depend on threads); shots in
parallel while a state is at most 8 MB, otherwise one at a time on
threaded kernels. `Plan::probability` forces every bit and returns the
product of the conditionals (tests). Not chosen by `auto`.

**Why.** Next item 3, from the owner's prototype
(`benchmarks/ideas/sweep_sampling.py`): the 127-qubit kicked Ising
circuit at 2-3 steps had no exact sampler here (the MPS took 33 s with
fidelity 0.9996 at 2 steps in the prototype's run and passed 120 s at 3).
This is qubit-reuse compilation (DeCross et al., arXiv:2210.08039, PRX 13,
041057 (2023)) used for simulation. Other candidates: cheaper sector ranks
(Next 2a, about a third of a kernel that already wins), light cones on one
state vector for overlapping terms (Next 1a, a benchmark of our own); the
sweep turns circuits that did not finish into ones that take milliseconds.
0.1.33 never reached PyPI (macOS runners lost), so this release also
ships its sector expectation values.

**Measured.** `benchmarks/bench_sweep.py` (`results/sweep.csv`, 5
interleaved rounds after a warm-up, median wall time of `run`, 4 threads
(1)): bands 1, 7, 12, 17, 24 at 1-5 steps, as the prototype found; 1,000
shots in 0.031, 0.042, 0.49, 16.7 s at 1-4 steps (0.030, 0.071, 1.52,
61.9 s); 10 shots at 5 steps 36.2 s; planning 0.005-0.051 s. `auto` (MPS),
100 shots: 0.072 s at 1 step, stopped after 120 s at 2 and 3. Checked on
the whole output: each qubit's sampled mean Z against the light cone's
exact value, worst of 127 qubits 2.35-3.06 standard errors at 1-4 steps
(1,000 shots), magnetisation 0.6370 against 0.6372 at 4 steps. Rust
examples, 0.1.33 against this build (`.text` changed in bench, shots, mps,
nearclifford, sector through the dispatch and fusion;
`examples_before_after_sweep.csv`, 9 rounds): median paired ratios
0.957-1.036, the sector's ms-scale cases rechecked over 30 rounds
0.983-1.008 (`_recheck`). Tests: `tests/sweep.rs` (every outcome of 60
random circuits at fusion 1/2/4 to 1e-12, f32 to 1e-5, 5σ distributions
of measured subsets in both precisions, thread independence, a 100-qubit
grid's band, refusals) and two unit tests; one Python test. Three
mutations (slot not reset after a 1; every diagonal gate dropped; markers
fusable) fail 3-4 tests each.

**Learned.** Parallel shots win while states fit in cache (band 17: 16 ms
against 78 ms a shot) and lose at band 24 (3.5-5.6 s against 3.3-3.5 s).
At band 24 more than half the passes are measurements (254 of 475). The
prototype's 33 s MPS time at 2 steps did not reproduce (stopped at 120 s).

**Next.** Fewer measurement passes (fold the probability and collapse
into neighbouring kernels); cache blocking between measurements; shots
sharing passes while their bits agree; the dual (reversed) circuit as a
second order; `auto` after a benchmark against the MPS.

**Release.** `Release 0.1.34` (0fe7012): Release run 52722044870
passed on its first attempt; 0.1.34 is on PyPI (6 files) with tag v0.1.34
and its GitHub release. 0.1.33 stays without a PyPI release or tag; its
changes ship in 0.1.34. qevedo.com (c9f6293): seven backends on the home
page, benchmarks entries for sweep sampling and sector expectation
values, two methods entries (tagged extended); live within 2 minutes
(last-modified 09:55:25 UTC).

## 2026-12-28 — Expectation values on the number sector (0.1.33)

**What.** `SectorState::expectation` (`src/sector.rs`): `<ψ|O|ψ>` for a
sum of Pauli strings on a sector state. A string with X-part mask `x`
maps `|b>` to `i^y (-1)^|b & z| |b ^ x>`, so it reads 0 when it has an
odd number of X and Y factors, and otherwise is one walk over the sector
that ranks the partner `b ^ x` of each state holding half of `x`'s
qubits. Strings with the same `x` share the walk (a hopping term's
`XX + YY`; every diagonal term together); chunk sums are added in order.
`lightcone::expectation` (`sector_value` in `src/lightcone.rs`) offers the
sector the cone's circuit, then the whole circuit, when the cone has more
than 10 qubits and a non-Clifford rotation, and takes it when the sector
fits in a state vector of `max_cone_qubits` qubits and the cone does not,
or is at least 4× smaller than the cone's state vector (`auto`'s rule).
The conservation check is the full one. New result field
`sector_states` (Rust `Expectation`, Python `ExpectationResult`). So the
Python `expectation`, the Qiskit estimator and the PennyLane device all
get it.

**Why.** Next item 2 (c). Circuits that keep the number (Heisenberg and
Fermi-Hubbard evolution, hopping, Givens-rotation ansatzes: the VQE and
dynamics circuits an estimator is asked about) have light cones that span
the chain after a few Trotter steps, so 0.1.32 ran them on a full state
vector up to 24 qubits and by truncated Pauli propagation above, which
on Qiskit's 14-qubit Heisenberg circuit took 2.8 s and was off in the
4th digit (bound 2.0e2); the sector answers exactly in 15 ms. Sampling
already used the sector (0.1.31-0.1.32); expectation values did not.
Other candidates: cheaper ranks (Next 2a) speed up what already runs;
sweep sampling (Next 3) is larger and not verifiable in one run; light
cones on one state vector for overlapping terms (Next 1a) helps a
benchmark of our own. ffsim ("ffsim: faster
simulation of fermionic quantum circuits", arXiv:2605.03123, Quantum
2026) computes energies in a fixed-number (and Sz) sector the same way,
as `vdot(vec, H @ vec)`.

**Measured** (4-vCPU VM, 0.1.32 and 0.1.33 built from source,
`bench_sector_expectation.py`, `results/sector_expectation.csv`; fresh
process per call, conversion from Qiskit included, 5 interleaved rounds,
4 threads (1)). Heisenberg XXZ chain (Qiskit `PauliEvolutionGate`,
`LieTrotter(reps=10)`), energy: 16 q 8 ones 0.030 → 0.017 s; 20 q 10
ones 0.103 → 0.063 (0.321 → 0.151); 24 q 4 ones 1.62 → 0.022 s (6.55 →
0.022); 24 q 12 ones 1.79 → 0.73 (6.52 → 2.62); 32 q 4 ones, 40 q 4, 48 q
3: 0.1.32 stopped at 120 s, 0.1.33 0.043, 0.083, 0.042 s. Random-pair
hopping: 16/8 0.019 → 0.014; 20/10 0.067 → 0.047 (0.192 → 0.111); 24/4
0.96 → 0.017 (3.45 → 0.018); 24/12 0.94 → 0.54 (3.52 → 1.93); 32/4,
40/4, 48/3: 0.1.32 over 12 GB (Pauli propagation), 0.1.33 0.035, 0.064,
0.034 s. Values within 2e-12 of the state vector up to 24 qubits.
Circuits that do not keep the number (kicked Ising 3-5 steps `Z62` and
`M`, 20-qubit random circuit): the check costs 3.4 µs (19-qubit cone)
to 0.11 ms (random circuit, all pairs fused before the check; scratch
Rust loop of 1,000 checks); fresh-process medians 0.75-1.29 over 5
rounds, 0.92-1.12 over 15 (`sector_expectation_recheck.csv`), and
in-process medians of 60 calls, 6 alternations
(`ideas/inprocess_expectation.py`): 0.994 / 1.001 (kicked Ising cone, 4
/ 1 threads), 1.017 / 1.007 (random 20 q). Rust examples
(`examples_before_after_sector_expectation*.csv`, 5 rounds): 0.980-1.080,
the five above 1.03 rechecked over 30 rounds at 0.995-1.048; the 1.048
(Stim detectors d21, 53 ms, untouched code) read 0.992 with the builds
swapped and 1.024 old against old.

**Tests.** `tests/sector.rs`: 60 random conserving circuits (3-10 qubits,
fusion 1-4) against the dense reference with random strings, shared flip
masks and factors on qubits outside the circuit; the three routes into the
sector (cone too wide, cone fits and sector 4.8× smaller, 12 qubits with
a limit of 11) and a non-conserving circuit refused; the fallback to the
whole circuit when the cone keeps an `RYY` without its `RXX`. Python:
Qiskit's 14-qubit Heisenberg circuit against `Statevector`, and a limit
too small for the sector. Mutations (no `i^y`; no half-filling test; no Z
sign) fail 2, 3 and 2 tests.

**Learned.** The quick check `auto` uses refused the Qiskit estimator's
circuits: conversion for Pauli propagation writes `RYY` through its
definition (`SXdg`, `CX`, `RZ`, `CX`, `SX`), and the `SXdg` on a fresh
qubit is a mixing one-qubit gate. The full check accepts it, because the
pair's `RXX` (native) closes the block before. Qiskit's
`Statevector(qc)` on a 14-qubit `PauliEvolutionGate` exponentiates the
whole Hamiltonian (minutes): decompose first in tests. Single fresh-process
calls of 1-30 ms are too noisy to judge a 1% cost: time in process.

**Release.** `Release 0.1.33` (ea8e5b7) pushed; its Release run
52275375436 failed four times (the first attempt and three reruns by
`retry-release.yml`, 10:24-12:11 UTC), each time on a macOS job "not
acquired by Runner of type hosted" (attempt 1 the macOS test job,
attempts 2-4 the macOS arm64 wheel); every other job passed, so nothing
was published and 0.1.33 is not on PyPI. The feature commit's CI passed
on its second attempt. Not retried by other means; left to the owner
(rerun the failed jobs). qevedo.com not updated: its rule is to wait for
PyPI. Prepared for the next run, once 0.1.33 is on PyPI: a benchmarks
entry "Expectation values on the number sector" (the table above, with
links to `bench_sector_expectation.py` and `sector_expectation.csv` at
a346cd2), a methods entry (tag extended; ffsim arXiv:2605.03123 and FQE
arXiv:2104.13944 as sources), and the home page's simulator highlight.

**Next.** Cheaper ranks (DanceQ halves) now also speed up the expectation
walk; an Sz (two-species) sector for Fermi-Hubbard circuits; gradients
(`gradient`) on the sector; a comparison with ffsim on its own circuits
under the CLAUDE.md rules.

## 2026-12-26 — The number sector visits only the groups a block mixes (0.1.32)

**What.** `SectorState::apply` (`src/sector.rs`) no longer walks all
`C(n, k)` states of the sector each pass. For each weight `w` whose
sub-block is not the identity it walks the settings of the other `n - m`
qubits with `k - w` ones (Gosper's step on `n - m` bits; `Block::expand`
inserts a zero at each of the block's qubits), ranks the group's members
and applies the sub-block (`Walk::run::<S>`, a fixed-size product for
classes of 1, 2, 3, 4 and 6 states; `run_any` for wider blocks).
`Block::new` divides the phase of the larger one-state class (no 1s, or
all 1s) out of the block and puts it on the starting amplitude, so those
states, most of the sector at low filling, are never visited. `auto` now
takes the sector at 4× fewer amplitudes than the state vector instead of
8×. Clippy 1.101's new `manual_range_patterns` lint is fixed in
`src/adjoint.rs` and `src/stim.rs` (same meaning).

**Why.** Next item 2 (a) and (b). callgrind on 20 qubits with 10 ones
showed 260 instructions per state and pass, about a third of them the
walk and `Block::local` on states the block does not change; at 3 ones in
48 qubits 77% of the states have no 1 on a 4-qubit block and only got a
phase. The research this run (DanceQ, arXiv:2407.14591; ffsim) points at
cheaper ranks and spin sectors, which are next; the walk was the largest
measured cost and could be fixed and checked end to end today.

**Measured.** Rust, the sector's passes alone (`examples/sector.rs`,
`compare_examples.py --only sector`, 0.1.31 against 0.1.32 built from
source, 9 interleaved rounds, 4 threads,
`examples_before_after_sector_kernel.csv`): median per-round ratio 0.21 at
48 qubits with 3 ones (random pairs and chain), 0.35 at 32 with 4, 0.54
at 40 with 4, 0.64-0.70 at half filling (20 and 24 qubits). One thread,
scratch runs: 24 q 12 ones 2.23 → 1.45 s, 48 q 3 ones 0.028 → 0.0053 s.
`bench_sector.py` (`results/sector.csv`, 1,000 shots, 5 rounds, fresh
processes; new half-filling rows 10-22 qubits and chains 48 q 4 ones, 40
q 6 ones): every half-filled case of 10-26 qubits beats the state vector
on 1 and 4 threads, 1.25-10× (1.25-1.6× for 10-14-qubit hopping, runs of
1-4 ms), hence the 4× threshold; 24 q 12 ones 0.46 s against 1.43 s (one
thread 1.49 against 5.42); 26 q 13 ones 1.62 against 9.66 s; 48 q 3 ones
0.016 s against the MPS's 7.0 s. On chains the sector won at 40 q 4 ones
and 48 q 3 (1.3-1.9×) but lost at 48 q 4 (MPS 2.0-2.1×) and 40 q 6 (2.4×
on 4 threads, 8.7× on one), so `auto` still leaves chains on the MPS.
`auto` on circuits the sector does not take
(`auto_before_after_sector_kernel*.csv`): `run` 0.91-1.02, `choose_backend`
0.89-1.22 over 7 rounds, the 1.22 rechecked at 0.99 over 21. Half-filled
hopping on 18 qubits now runs on the sector in 0.49× the time; its
`choose_backend` costs 0.49 ms instead of 0.10 (the plan is built in
full). No other Rust example's code path changed (the lint fixes are
identical patterns).

**Tests.** The amplitude test now also runs at fusion width 6 (classes of
5, 10 and 20 states: the general kernel). `auto_takes_small_sectors_only` asserted the old 8× rule (16 q half filling on the state vector); it now asserts the sector there and the state vector at 8 q with 4 ones (3.7×), as strict as before; the Python test `test_number_sector_is_chosen_where_it_is_small` likewise (12 q 6 ones now on the sector, 8 q 4 ones on the state vector). Mutations: dropping the
factored phase fails 1 test; inserting the zero bits highest first fails
3. All Rust tests and the Python suite (326 passed, 8 skipped) pass.

**Learned.** Profile before tuning arithmetic: the walk, not the
products, was the cost at low filling. A global phase per block costs
nothing to keep and saves most of a low-filling pass. The kernel is now
about one third ranks and one third arithmetic.

**Shipped.** 0.1.32 reached PyPI from the Release run's first attempt,
with its tag and GitHub release; qevedo.com (benchmarks, methods) showed
the change within 3 minutes of the push.

**Next.** Cheaper ranks (half tables or updates along Gosper's step),
SIMD products, a cost model against the MPS on chains, sector expectation
values, spin and parity sectors.

## 2026-12-24 — The number-sector backend (0.1.31)

**What.** A sixth backend, `src/sector.rs` (`Backend::NumberSector`,
Python `backend="number_sector"`), for circuits that never change the
number of 1s: hopping, exchange (`XX + YY`), Givens rotations, Heisenberg
and XXZ evolution, fermions at fixed particle number. Their state from a
basis state with `k` ones lives on the `C(n, k)` basis states with `k`
ones, and is simulated there exactly. `auto` takes it when the sector is
at least 8× smaller than the state vector (or the near-Clifford dense
state), and in place of the MPS unless the circuit is a chain of
neighbouring pairs.

**Why.** Next item 27, the owner's prototype of 2026-12-23: 32 qubits
with 4 ones in 0.05 s in NumPy where the simulator needed 13.3 s (MPS) or
67.8 s (state vector). It could be built and verified end to end in one
run; sweep sampling (item 26) promises more on the kicked Ising circuit
but needs a new schedule and band order. Fermionic simulators restrict to
a number sector for the same reason (the Fermionic Quantum Emulator,
Rubin et al., arXiv:2104.13944); here the symmetry is read off any
circuit's gates.

**How.** Detection: a gate on qubits no later gate has touched that maps
the current basis state to one basis state runs classically on the start
state (with its phase); the rest is grouped as it arrives into blocks of
at most two qubits, each checked once complete for entries between local
patterns of different weight, then fused to 4 qubits. `auto` refuses at
the first non-diagonal one-qubit gate after the preparations. Indexing:
colexicographic ranks (combinatorial number system), one table lookup per
byte, Gosper's step for the walk. Kernel: per block, groups of states
equal outside the block with `w` ones inside, each handled by its
smallest member (gather by rank, the block's `w`-th sub-block, scatter),
chunks on threads without locks. Sampling: sorted targets, one walk.

**Measured** (`benchmarks/bench_sector.py`, `results/sector.csv`; Qevedo
only, 1,000 shots, 5 interleaved rounds, 4 threads with one thread in
brackets). Random-pair hopping: 24 qubits 3 ones 0.0048 s (0.0050)
against the state vector's 0.63 s (1.67); 12 ones 0.99 s (2.28) against
1.68 s (5.26); 26 qubits 13 ones 3.04 s against 11.6 s; 32 qubits 4 ones
0.040 s against the MPS's 56.8 s; 40 qubits 4 ones 0.089 s, the MPS
stopped at 120 s; 48 qubits 3 ones 0.041 s against 7.47 s. Qiskit's
`PauliEvolutionGate` XXZ chain: 24 qubits 4 ones 0.017 s against 1.28 s,
12 ones 1.38 s against 4.81 s; on the 40- and 48-qubit chains the MPS was
1.4-2.3× faster (and exact), so `auto` leaves chains there. Every sector
sample had `k` ones. `auto` on circuits the sector does not take
(`compare_auto_builds.py`, 0.1.30 against 0.1.31 in fresh processes): run
medians 0.91-1.06 over 7 rounds, the two highest rechecked over 20 at 0.96
and 1.004. Rust examples whose code changed: within 3% on rechecks over
30-40 rounds in both orders (shots 1.033 one way, 1.002 the other; A/A
1.015).

**Tests.** `tests/sector.rs`: 120 random conserving circuits (random
conserving 2- and 3-qubit unitaries, `RXX`·`RYY`, `RZZ`, `SWAP`, `CZ`,
`CSWAP`, `CP`, `RZ`, `T`, preparations before and after other gates) at
fusion widths 1, 2, 4 against the reference simulator amplitude by
amplitude; sampled distributions within 5σ and repeatable by seed;
refusals; `auto`'s choices (including chains and decomposed exchange);
48-qubit norms and fusion-width agreement. Unit tests: binomials, ranks
against enumeration and at 63 qubits. Python: distribution and `auto`.
Two mutations (preparations on touched qubits; weight-1 groups skipped)
fail 3-4 of the 6 tests.

**Learned.** A check every circuit pays for must stop early: fusing the
whole circuit first cost `auto` up to 6 ms. The sector's kernel costs
several times the state vector's per amplitude, so at half filling the
gain is 1.1-4.1×, not the amplitude ratio. Exchange decomposed into
one-qubit basis changes and CX ladders is not recognised.

**Shipped.** 0.1.31 reached PyPI from the Release run's first attempt,
with its tag and GitHub release; qevedo.com (home, benchmarks, methods)
showed the change within 5 minutes of the push.

**Next.** Lower the 8× threshold to about 5 after a sweep; profile and
speed up the kernel (an exchange-only kernel, SIMD); expectation values
in the sector; parity and spin sectors; decomposed exchange.

## 2026-12-23 — Two ideas measured: sweep sampling and number sectors (no release)

An interactive session of the owner's. No code of the simulator changed.

**Why.** The owner asked for ideas far from the log's usual ones and for
prototypes of three; two are the simulator's (the third is the
compiler's, in qevedo/qcc).

**Samples from a sweep** (`benchmarks/ideas/sweep_sampling.py`). Sampling
needs no state of every qubit: finish one qubit (its remaining gates and
whatever they depend on), measure it, drop it, go on. The state is the
band of qubits in progress. On the 127-qubit kicked Ising circuit the
band is 1, 7, 12, 17, 24 and 29 qubits at 1 to 6 steps. The NumPy
prototype draws an exact shot in 0.003 s at 2 steps, 0.011 s at 3 and
0.82 s at 4; the simulator today picks the MPS, which took 33.4 s for
100 shots at 2 steps (fidelity 0.99964, 4 threads) and did not finish
3 steps in 120 s. Checked: 600 samples on small random circuits, each
with exactly the full state's probability, and the frequencies of 4000
shots of one circuit. Steps 5 and 6 were not run (shared machine).

**A particle number read off the gates** (`benchmarks/ideas/number_sector.py`).
Hopping circuits keep the number of 1s; the state then has C(n, k)
amplitudes. At 4 particles in 32 qubits that is 35,960, simulated
exactly in 0.05 s by NumPy where the MPS needs 13.3 s and the state
vector 67.8 s; at 40 qubits 0.15 s against 23.5 s (and the MPS's
fidelity is 0.99978, the sector's result exact). At half filling the
gain is the amplitude count alone, 6.2x at 24 qubits, and the NumPy
prototype is slower than the Rust state vector there (10 s against
0.40 s). Checked: 12 circuits against Qiskit's full state, and the
state against the simulator's own up to 24 qubits.

**Limits.** Prototypes in NumPy against the simulator in Rust; one
circuit family each, of our own; the simulator's runs were held to 4
threads and 120 s because the machine was shared. Nothing here is a
publishable comparison. Both are in **Next** (26, 27) of `experiments.md`.

## 2026-12-22 — Exact expectation values on typed light cones (0.1.30)

**What.** A new module, `src/lightcone.rs`, takes the owner's prototype
of the same day (`benchmarks/ideas/lightcone.py`) into the simulator.
`qvd::lightcone::cone` cuts a unitary circuit down to the gates an
observable depends on: walking back from the observable, each qubit
carries the Paulis the observable can have there, and every gate on up
to three qubits is tested exactly from its matrix (`G† P G` expanded in
Paulis for every product `P` of its qubits' sets): if every product comes
back unchanged the gate is dropped, otherwise the sets become the letters
that appear. A forward pass first drops controlled gates whose control is
still `|0>` and diagonal gates on qubits all still `|0>`.
`qvd::lightcone::expectation` runs the cone on a double-precision state
vector when it has at most `max_cone_qubits` qubits and a non-Clifford
rotation (the whole observable first, then each term, within a work
budget of one state vector of the limit over the whole circuit), and the
rest by Pauli propagation on its own cone. Python's `expectation` uses it
by default (`max_cone_qubits=24`; 0 is the old behaviour), and with it
the Qiskit estimator and the PennyLane device's propagation path; the
result gains `cone_terms` and `cone_qubits`.

**Why.** The prototype's numbers (19 qubits for `<Z62>` at 5 steps where
the plain cone has 81) and the owner's note to take it early; it was Next
item 25. It turns Pauli propagation's truncated values into exact ones
wherever the typed cone fits, can be checked exactly end to end today,
and was chosen over Next item 1 (cheaper noise in Pauli propagation, a
speed-up of an approximate method) because it fixes accuracy. Research:
light-cone reduction is standard in classical checks of hardware
experiments (e.g. arXiv:2612.10163 removes "provably irrelevant" gates;
light-cone cancellation for VQE on noisy Max-Cut, arXiv:2404.19497; and
arXiv:2606.20441 notes that a plain light-cone cut made before Pauli noise
amplification gives an invalid observable, one reason noisy circuits are
not cut here; all three read from search abstracts only). The typed rule
from the gate matrices, rather than per-gate tables, is ours.

**Measured** (`benchmarks/bench_lightcone.py`, `results/lightcone_expectation.csv`;
4-vCPU VM, Qevedo against itself, 5 interleaved rounds, medians).
127-qubit kicked Ising at threshold 10⁻⁵: `<Z62>` exact up to 5 steps
(19-qubit cones) in 0.1-14 ms; at 5 steps 0.013-0.014 s against Pauli
propagation's 0.022-0.26 s on 4 threads and 0.033-0.037 s against
0.018-1.02 s on one (θ_h = 0.4 one thread is the one row where it is
slower, 2×), where Pauli propagation was off by 1.8e-4 (θ_h = 0.4) and
1.9e-4 (1.2). Mean magnetisation (127 terms, one cone each): exact, but
0.78 s against 0.073 s at 5 steps θ_h = 0.4 (Pauli propagation 2.0e-3
off), 0.74 against 0.38 s at 0.7 (3.3e-3 off), 0.78 against 1.18 s at 1.2
(1.2e-3 off). Six steps (31-qubit cone, too wide): Pauli propagation on
the reduced circuit 1.43 s against 3.85 s (4 threads) and 5.03 against
14.34 s (one), the same 11.5 M strings, the value moving 4.8e-5 (both
truncated). The cones' widths for 1-4 steps (1, 4, 7, 13) match the
prototype's. Rust examples: nine of ten `.text` byte-identical with the
old tree at the same version; `pauliprop` (its result struct grew two
fields) runs 2,899,903,072 instructions against 2,899,903,025 (callgrind,
8 steps, one thread). Python, Clifford circuit (1000 qubits, 2,000-term
Hamiltonian, the PennyLane benchmark's shape), random-order pairs against
`max_cone_qubits=0`: median 1.002 over 600.

**Variants dropped.** The fused state vector for every cone (0.2 ms of
fixed cost on a 7-qubit cone: `M` at 3 steps 40 ms against Pauli
propagation's 10 ms; with cones of ≤ 10 qubits on a plain dense vector,
12 ms, and 8 ms in the benchmark); the plain vector up to 14 qubits
(13-qubit cones 91 ms against 62 ms); a cone walk without the named-Clifford
shortcut (14% slower on the Clifford case, paired; then 5% in a fixed
order whose A/A read 3.7%, then 1.002 in random order).

**Learned.** Run a probe that builds dense states only on cones known to
be small: a test loop calling the reference simulator on a 6-step cone
(31 qubits, 32 GB) was what the kernel killed, not the code under test.
Fixed-order paired timings of millisecond calls carried a 4% order bias
here; randomise the order.

**Release.** 0.1.30 is on PyPI (Release run 51025457732, second attempt,
started by `retry-release.yml` after the first lost its macOS runner). Its
`github-release` job failed with HTTP 403 ("Resource not accessible by
integration"), so the `v0.1.30` tag and GitHub release are missing; left
to the owner. qevedo.com (ce7eba7: home highlight, benchmarks entry,
methods entry) was live within minutes of the push.

**Next.** Cones for sums of terms that share most of their qubits (one
state vector for several terms); MPS for 25-81-qubit cones; cutting noisy
circuits for Pauli propagation (channels map each string to a multiple of
itself, so the same typed sets hold; the 6-step speed-up would carry
over); the cone's exact values as the reference for Pauli propagation's
real truncation error.

## 2026-12-22 — An idea measured: exact expectation values on a typed light cone (no release)

An interactive session of the owner's. No code of the simulator changed.

**What.** `benchmarks/ideas/lightcone.py`, a Python prototype: walk the
circuit backwards from the observable, keep the gates it depends on, and
run only those, on their qubits, with `statevector`. Two cones: the plain
one (a gate touching the cone is kept and all its qubits join), and a
typed one, where each cone qubit carries which of X, Y, Z the propagated
observable can have there. A diagonal gate where only Z can be is dropped;
one that is kept mixes X and Y where they are and can leave only a Z on
its other qubits; X rotations likewise with X; any other gate makes its
qubits "anything".

**Why.** The owner asked for new ideas. `expectation` is Pauli propagation
only: approximate once it truncates, with a bound that says little.
Nothing in `experiments.md` uses the light cone.

**Measured** (`results/lightcone.csv`; i9-14900K shared with a VM, single
runs through Python, so times are rough). Kicked Ising on 127 qubits
(Kim et al.; QCC's `ibm_sherbrooke` couplings, θ = 0.7), `<Z62>`:

| Steps | Plain cone | Typed cone | Typed, exact | Pauli propagation |
|---|---|---|---|---|
| 1 | 25 q | 1 q | 0.001 s | 0.004 s |
| 2 | 43 | 4 | 0.001 s | 0.004 s |
| 3 | 62 | 7 | 0.001 s | 0.004 s |
| 4 | 73 | 13 | 0.002 s | 0.006 s, 2,774 strings |
| 5 | 81 | 19 | 0.019 s | 0.100 s, 1.3 M strings, bound 4.7 |
| 6 | 91 | 31 | not run | 1.35 s, 11 M strings, bound 280 |
| 10 | 118 | 81 | too wide | 43.7 s, 63 M strings, bound 11,000 |

The two values agree to 12 digits at every step both ran (1 to 5). On 40
random 8-qubit circuits with random two-qubit observables both cones match
the full state vector to 6e-16.

**Learned.** The plain cone fails on this circuit only because the rzz
gates of one layer are written one after another: types see that they
commute. At 5 steps Pauli propagation's value was exact to 12 digits
while its `truncated_one_norm` said 4.7: the cone is the reference that
shows how loose that bound is.

**Next.** The typed light cone item in `experiments.md`'s Next list.

## 2026-12-20 — Pauli noise in Pauli propagation (0.1.29)

**What.** `src/pauliprop/mod.rs`: `expectation` takes circuits with Pauli
noise channels (`Pauli1`, `Depolarize2`, `Pauli2`, correlated products).
A channel `Σ_E p_E E ρ E` is its own adjoint and `E P E = ±P`, so in the
Heisenberg picture it scales each string by `1 - 2 Σ p_E` over the errors
it anticommutes with and adds no strings. A channel met behind the
Clifford frame `K` acts with errors `K E K†`: `Damping` stores each
target's generators `K X_i K†`, `K Z_i K†` and a table of factors indexed
by which of them a string anticommutes with (`4^k` entries up to four
qubits, a list of error masks above; correlated products up to 32
qubits), plus their joint support for a quick exit. `Channels` collects
the channels met between two rotations; they are applied in the next
rotation's first pass (`split_pass`, `#[inline(always)]`, generic over a
first step, a no-op for noiseless runs) or in a pass of their own at the
end, and a batch of more than 8 (one per gate after a layer of two-qubit
gates) is indexed by qubit. Python: `expectation(..., noise_model=)` for
Qiskit circuits and `QevedoEstimator(noise_model=)` (Aer models of Pauli
errors, placed as `QevedoSimulator` places them; the estimator then
always uses Pauli propagation). `examples/pauliprop.rs --noise p`,
`benchmarks/bench_pauliprop_noise.py`.

**Why.** Next item 16's second half ("weight truncation and noise",
arXiv:2501.13101), chosen over item 1 (Clifft's few-T lead: seven runs
in a row on the noisy near-Clifford path, the last gains 2-17% in
instructions). Expectation values of noisy 127-qubit circuits were a
missing capability: the state vector cannot hold them, the samplers give
them only with shot noise, and IBM's pauli-prop already propagates
noise. Noise also makes propagation easier, which is the point of
Angrisani et al.: high-weight strings fade. It is exact, so it can be
checked against a density matrix today.

**Measured** (4-vCPU Xeon VM). `results/pauliprop_noise.csv` (127-qubit
kicked Ising, 20 steps, `<Z62>`, `DEPOLARIZE1(p)` after every RX and
`DEPOLARIZE2(p)` after every RZZ, median of 5 interleaved rounds after a
warm-up): θ_h = 0.4 at 10⁻⁵: p = 0 1,162,230 strings, 4.64 s on four
threads, 20.4 s on one; p = 10⁻³ 673,106, 4.50 s / 17.5 s; p = 10⁻²
20,248, 0.77 s / 1.03 s. θ_h = 0.6 at 10⁻⁴: 587,226 / 327,280 / 7,576
strings, 2.63 / 2.89 / 0.57 s on four threads, 9.30 / 7.18 / 0.63 s on
one. The value's change when the threshold is divided by 10: 0.0069 /
0.0025 / 0.0003 (θ_h = 0.4) and 0.106 / 0.053 / 0.0052 (θ_h = 0.6). No
other tool timed. Noiseless runs: callgrind instructions (x86-64-v3, one
thread) 1.450G → 1.444G (20 steps θ_h = 0.2) and 7.81G → 7.71G (5 steps
θ_h = 1.2); `compare_examples.py` 15 rounds 0.954 / 0.998, swapped 1.000
/ 0.978 (`results/examples_before_after_pauliprop*.csv`). Other examples
(9 rounds, `results/examples_before_after.csv`; `bench`, `bandwidth`,
`kernels`, `l2` byte-identical `.text`): 0.944-1.051; the four at 1.03 or
above over 30 rounds (`..._recheck.csv`): `nearclifford` 10k shots 1.000,
stabilizer d = 51 noisy 1.015, `mps` random 1.046, which read 1.019 with
the builds swapped and 0.973 in an A/A over 20 rounds, and whose
functions have the same instructions in both builds (only rodata offsets
differ). Tests: 6 new Rust tests (density matrix over every gate and
channel kind, closed forms through the frame, six-qubit correlated
products, batches of 36 channels between rotations, the error bound
under noise), 2 new Python tests (Aer's density
matrix with random Pauli noise models, an 80-qubit closed form); Rust
suite, clippy (Rust 1.100.1) and the 331 Python tests (2 new) pass. Mutations caught:
no frame conjugation (4 tests fail), X and Z swapped in `Pauli1` (2),
`Pauli2`'s letter order swapped (1), pending channels never cleared (3),
a channel counted once per qubit in the indexed batch (1, by the test
added for it).

**Learned.** A first version applied the channels in a pass of their own
before each rotation: 5.30 s against 3.75 s noiseless at p = 10⁻³. Fusing
them into the rotation's pass barely helped (5.22 s); the factors are the
cost (46% of a noisy run's instructions on 8 steps), so at p = 10⁻³ fewer
strings only pay for the noise. Two attempts to share the pass-1 loop
between noisy and noiseless runs (an emptiness test per string, then a
shared closure) made noiseless runs 26-29% more instructions because the
closure fell out of hashbrown's inlined iteration; `#[inline(always)]`
on a generic function fixed it. `compare_examples.py` reads up to 1.08 in
an A/A on the 0.12 s case, so suspicious rows need both orders.

**Release.** 0.1.29 (Release run 50613323684) is on PyPI. The feature
commit's CI failed on macOS and Windows only because pip installed
PyPI's 0.1.28 wheel over the local build of the same version; the
release commit's CI passed everywhere. qevedo.com commit 44c63f4 (0.1.28
and 0.1.29 entries) is on master but the live site still served
2026-12-17's pages 35 minutes later, as with 2026-12-19's commit.

**Next.** Cheaper channel factors (defer channels past commuting
rotations; compose one-qubit channels); a noisy comparison with IBM's
pauli-prop under the rules; exact noisy expectation values on the
PennyLane device without shots.

## 2026-12-18 — Splits into finished groups' buffers, errors without a vector (0.1.28)

**What.** `src/nearclifford/noisy.rs`: `run` keeps the groups it has
finished in a free list; `Shots::split_off` (through `extract`) copies
the leaving shots into the `alive` and `rows` vectors of the last one
instead of two fresh vectors, which were freed again when that group
finished. `src/circuit.rs`: `Noise::for_each_error_qubit` (crate-private)
calls `f(i, x, z)` for each qubit of a drawn error instead of returning a
`Vec<(bool, bool)>`; `Noise::error` is now built on it, and the noisy
near-Clifford `noise` step calls it directly, so an error no longer
allocates. Same draws, same counts for a seed. The test
`shot_rows_survive_splits_and_compaction` now splits into the buffers of
finished groups, filled with random junk first.

**Why.** Next item 1(a), passed over three times. A DHAT profile (Rust,
one thread, 24 q 10 T, 10k shots) put 50,662 heap blocks in the whole
run (circuit build and the 10k counts strings included): two per split
(9,406) from `extract` and one per error drawn from `Noise::error`. The
Next item's "~8 allocations per shot" was 0.1.25's figure; after 0.1.26
and 0.1.27 most of the remaining blocks were these and the counts
strings, which the public `BTreeMap<String, usize>` needs. Depth-first
groups make the free list bounded: it never holds more groups than were
waiting at once, and a reused buffer keeps the capacity it had then, so
peak memory does not grow (DHAT peak: 1,559,909 bytes on both builds at
24 q 10 T, 2,074,036 at 60 q p = 1e-2, 3,338,445 → 3,339,013 at 24 q
24 T).

**Measured** (4-vCPU Xeon VM; 0.1.27 from `git archive` against this
tree, both for x86-64-v3). Heap blocks (DHAT, whole example): 24 q 10 T
50,662 → 34,945; 60 q 12 T p = 1e-2 245,925 → 64,396. Instructions in
`nearclifford::run` (callgrind, one thread, 10k shots): 24 q 10 T
55.9M → 52.8M (−5.6%), 24 q 20 T 258.7M → 252.5M (−2.4%), 200 q 529.9M →
503.4M (−5.0%), 60 q p = 1e-2 203.2M → 168.0M (−17.3%). Python
(`compare_noisy_builds.py`, 7 rounds,
`results/noisy_nearclifford_before_after.csv`): at 10k shots medians of
paired ratios 0.888-1.076 (100 q one thread 0.888, 60 q p = 1e-2 four
threads 0.901, 200 q 0.927 / 0.971); the three above 1.03 rechecked: 100
q p = 1e-5 0.962 over 30 rounds (all five 100-qubit rows 0.915-0.993),
24 q 20 T one thread 0.975 over 30, 24 q 24 T four threads 1.060 over
30 and 1.017 over 60 (`..._recheck.csv`), against an A/A of the old
build on that row of 1.036 over 30 (`noisy_nearclifford_aa.csv`). One
shot (`..._1shot.csv`, 7 rounds): 0.939-1.178, the rows above 1.03 (24
q 10 T four threads 1.178, 24 q 24 T 1.118 / 1.077) at 0.963-1.027 over
40 rounds (`..._1shot_recheck.csv` holds the 24 q 24 T one; the 24 q
10 T one read 1.000 / 0.963 and was written to a scratch file). Counts
identical to 0.1.27 on 168 seeded Python runs (the six benchmark
circuits and eight random circuits with `PAULI_CHANNEL_1`,
`DEPOLARIZE2`, `PAULI_CHANNEL_2`, three-product correlated errors on two
and three qubits, resets and mid-circuit measurements; 1, 777 and 10k
shots, 1 and 4 threads, 2 seeds; 550,820 distinct outcomes) and on six
circuits of a scratch Rust port of the benchmark's generator. Examples (`compare_examples.py`, native flags;
`.text` changed in `shots`, `mps`, `nearclifford`, `stabilizer`,
`quickstart`, the other five byte-identical): 9 rounds 0.972-1.061
(`results/examples_before_after.csv`), the three at 1.03 or above (`mps
qft 100`, noiseless `nearclifford` 10k shots, stabilizer d = 21) at
0.979-1.000 over 30 (`..._recheck.csv`). Rust suite, clippy (Rust
1.100.1) and the 329 Python tests pass. Mutations: not clearing the
reused rows fails 1 test, not clearing the reused `alive` 7, the second
`DEPOLARIZE2` qubit's letter on the first 4.

**Learned.** The Next item's allocation count was stale: two earlier
runs had already removed most of the per-shot allocations it named, and
the instruction gain on the few-T row is 5.6%, not the 11% `split_off`
showed inclusive. Callgrind's inclusive cost for `split_off` (6.7M, 1,425
instructions a call) mixes in inlined callers; DHAT's block counts per
site named the real sources in one run. The largest win was on the
noisiest circuit, where each error drawn allocated.

**Release.** 0.1.28 was committed and pushed, but its Release run
(50269936354) failed before building: the macOS arm64 Python job of the
workflow's CI stage was cancelled because no GitHub-hosted runner picked
it up (the CI run of the same commit passed on macOS). Nothing was
published; not rerun (the owner's call), and qevedo.com was left alone
until a release reaches PyPI.

**Next.** Clifft's lead on few-T circuits is now mostly the group loop
(about 14M of 53M instructions on 24 q 10 T) and the counts strings
(12.5M, which the public map type needs); read Clifft's plan for what it
does per shot (Next item 1b). Clifft 0.15.0 is out (the comparison table
is 0.14's): rerun `bench_noisy_nearclifford.py` with it.

## 2026-12-16 — Counts maps filled from the largest outcome down (0.1.27)

**What.** `src/simulator.rs`: `counts_from_sorted` builds a counts map
from distinct outcomes given largest first; `record_string` writes the
bitstring of a packed record as bytes from its set bits (ignoring bits
past the classical bits). `counts_from_keys`, shared by the state-vector,
stabilizer and MPS backends, now walks its sorted keys from the end, one
run of equal keys at a time, and formats each with `record_string`
instead of a `Vec<bool>` and `char`s; `Leaves::counts` on the
near-Clifford backend hands its sorted distinct records to
`counts_from_sorted` in reverse. The map is the same; only the order of
inserts changed. Tests: `record_strings_match_bit_by_bit_strings_and_ignore_bits_past_the_end`,
`counts_from_keys_match_counts_inserted_one_shot_at_a_time` (1-128
classical bits, 1-1000 distinct keys with repeats),
`counts_from_sorted_keeps_every_outcome_given_largest_first`.

**Why.** Next item 2. The standard library's B-tree finds a key's place
in each node by comparing it with the node's keys from the left. In-order
inserts, as before, put each new key after all the others, so it was
compared with every key on its path: on the 24-qubit 10-T noisy run at
10k shots (nearly all outcomes distinct), 15.7M of 77.4M instructions
(callgrind, one thread) went to map inserts and 28% to building counts.
Inserted from the largest down, each key is smaller than all, so one
comparison per level finds its place. `BTreeMap::from_iter` (tried and
dropped on 2026-12-14) avoids the search, but its temporary list and sort
scratch moved glibc's mmap threshold and slowed one circuit 4-10%; this
allocates nothing but the map. The same in-order inserts were in the
state-vector, stabilizer and MPS counts, so one change reaches every
backend.

**Measured** (4-vCPU Xeon VM; 0.1.26 from `git archive` against this
tree). Instructions (Rust, one thread, 10k shots, x86-64-v3 builds):
24 q 10 T 77.4M → 67.1M (inserts 15.7M → 4.8M, counts 21.6M → 10.9M),
24 q 20 T 239.0M → 228.7M, 200 q 590.2M → 581.9M. Examples
(`compare_examples.py`, 9 rounds, `results/examples_before_after.csv`):
state vector `shots` 24 qubits 1M shots 0.862 → 0.686 s (median paired
0.790); near-Clifford 100 q 24 T 10k shots 0.937; every other case
0.967-1.034, the three at 1.03 or above rechecked over 25 rounds at
0.994-1.026 (`examples_before_after_recheck.csv`). Python noisy
near-Clifford (`compare_noisy_builds.py`, 7 rounds,
`results/noisy_nearclifford_before_after*.csv`): 10k shots medians
0.832-1.070, the rows above 1.03 at 0.892-1.020 over 20-40 rounds; one
shot 0.837-1.170, rechecks 0.942-1.065, inside an A/A of the old build
against itself on the same rows (0.945-1.033). Saved as written by the
script: the 40-round 60-qubit recheck (`noisy_nearclifford_before_after_recheck.csv`),
the 60-round one-shot 24 q 10 T recheck (`..._1shot_recheck.csv`) and the
A/A (`noisy_nearclifford_aa_1shot.csv`); the other rechecks were
written to scratch files and are only summarized here. Counts identical to
0.1.26 on 36 seeded Python runs (near-Clifford at p = 0, 1e-3, 1e-2 with
1, 777 and 10k shots on 1 and 4 threads; state vector with 3-70
classical bits up to 100k shots; 256,446 distinct outcomes in all). Rust
and Python suites pass (323 passed, 6 skipped); two mutations (no mask
past the classical bits; `<=` in the run search) are caught, the second
by a test that hangs.

**Release.** 0.1.26 never reached PyPI (its macOS arm64 wheel job found
no runner on 2026-12-14), so 0.1.27 also publishes 0.1.26's packed
near-Clifford records. The change's CI run lost its macOS job the
same way (no runner acquired in 15 minutes); one rerun of that job passed.
The Release run of 2af5fde (49773211829) then built all five wheels and
the sdist and published 0.1.27 to PyPI. qevedo.com commit 9288019 adds
the 0.1.26 and 0.1.27 methods entries.

**Learned.** The order of inserts into a std `BTreeMap` decides its
cost: largest first gets most of `from_iter`'s saving (−10.4M against
−14.4M instructions) with no buffers. On circuits whose outcomes are
mostly distinct, counts were a large share of a run that profiles of the
sampler alone never showed. One-shot timings under 5 ms need an A/A
before any reading above 1.03 is believed.

**Next.** `Shots::split_off`'s allocations (Next item 1a, now the largest
item at 11%); one `String` allocation per distinct outcome and the key
sort are what is left of counts (16%); re-measure the withdrawn
comparisons under the rules (Next item 4).

## 2026-12-14 — Counts from packed records on the near-Clifford backend (0.1.26)

**What.**
- *Packed leaves* (`Leaves` in `src/nearclifford/mod.rs`): the ends of a
  run's branches write their classical bits into one buffer of words
  (bit `c` at bit `c % 64` of word `c / 64`) with a count per leaf and
  one peak, instead of a `(Vec<bool>, count, peak)` per leaf. The
  noiseless tree (`branch`, `sample_frames`, `Group::leaves`) and the
  noisy path (`Shots::leaves_into`, which copies each shot's classical
  bits out of its row a word at a time and leaves out the scratch bits
  of early copies; batches joined with `reduce`) both fill it.
- *Counts* (`Leaves::counts`): records sort as `u64` keys up to 64
  classical bits, `u128` up to 128, indices above; equal runs are summed;
  one string per distinct record, written as ASCII bytes at the ones'
  positions, is inserted in order into the map.
- Same random draws in the same order, so the counts for a seed are
  0.1.25's.

**Why.** Next item 1 (Clifft's per-shot lead on few-T circuits) first:
early copies below `MIN_PEAK` = 16 still lose after 0.1.25's cheaper
groups (Rust, one thread, 10k shots: 24 q 10 T 1.40, 100 q 1.38, 200 q
2.75; was 1.9-3.6×), so the threshold stays. A callgrind profile of the
24-qubit 10-T run at 10k shots (75.2M instructions) then showed where the
per-shot time goes: about 15.8M (21%) building counts outside the sampler
(a `Vec<bool>` and a `String` per shot, a `BTreeMap` insert with string
comparisons), 8.2M (11%) in `Shots::split_off`, and only about 12% in the
dense kernels. Counts were Next item 2, the cheapest verifiable win, and
touch every near-Clifford run.

**Measured** (4-vCPU Xeon VM, x86-64-v3 builds, 0.1.25 from `git archive`
against this tree, both at version 0.1.26 for `.text` comparisons).
Counts and peaks identical to 0.1.25 on 216 seeded runs (18 circuits incl.
a mid-circuit measurement and reset, 70- and 130-qubit records, p = 0,
1e-3, 1e-2; 1, 777, 10k shots; 1 and 4 threads; 2 seeds) and 60 more with
early copies forced on and off. Instructions (Rust, one thread): 24 q 10 T
75.2M → 77.7M at 10k shots, 550M → 584M at 100k; 24 q 24 T 600M → 587M;
200 q 613M → 594M; 100 q at 1k shots 101.3M → 100.1M. Rust wall time, 16
alternated pairs: 24 q 10 T 0.785 (10k shots) and 0.649 (100k), 200 q
0.939, 24 q 20 T 0.905. Python (`compare_noisy_builds.py`,
`results/noisy_nearclifford_before_after*.csv`), 10k shots, medians of
paired ratios over 7 rounds: one thread 0.796-0.977, four threads
0.791-0.987, but three cases that read 1.048-1.535 and then 0.960-1.026
over 40-60 rounds (24 q 24 T one thread 1.026 is the highest); one shot
(10 rounds) 0.956-1.028, the three above 1.03 at 0.994-1.013 over 30-60
rounds (an A/A of one of them read 1.089). Examples
(`compare_examples.py`, the four binaries whose `.text` changed): 9 rounds
0.955-1.146, the four above 1.03 at 0.961-1.026 over 30 rounds. The Clifft
table (`bench_noisy_nearclifford.py`) was not rerun this run; it is still
0.1.25's. Tests: Rust and Python suites pass (329 Python tests); 1 new unit
test, 1 extended; three mutations (no mask on the kept bits, reversed
string, unsummed runs) each fail 9-10 tests.

**Learned.** The first version built the map with `BTreeMap::from_iter`
from a sorted list: 63.3M instructions on 24 q 10 T (−16%), fewer
mispredictions and cache misses, but 24 q 20 T on one thread read 4%
slower over 60 rounds. Code alignment (`-align-all-functions=6` on both
builds), `#[cold]` placement and a cold-heap first-call effect were ruled
out; pinning glibc's mmap threshold (`MALLOC_MMAP_THRESHOLD_=131072`) for
both builds turned it into 0.909. `from_iter`'s temporary list and sort
scratch, mmapped and freed each run, raise glibc's dynamic threshold and
change where that circuit's 128 KB dense states live. The shipped version
inserts in order (no large temporaries): more instructions, never more
than 3% slower. Allocations per shot, not instructions, set the time on
these circuits.

**Next.** `Shots::split_off`'s ~8 allocations per shot (Next item 1a); a
bulk map build without large temporaries (Next item 2); dense states at
exactly the mmap threshold (Next item 6).

## 2026-12-12 — Cheaper steps for small groups on the noisy near-Clifford path (0.1.25)

**What.**
- *No allocation per step* (`src/nearclifford/noisy.rs`, `run` and
  `Shots`): the steps that read or write one bit of each shot's row (fixed,
  frame and dense measurements, the X on a retired qubit) go through
  `Shots::for_each_live` with `bit`/`set_bit`/`xor_row` on the shot's row,
  instead of gathering columns into fresh vectors (`bits`, `write`,
  outcome and mask vectors); rotations and reset fixes fill two word
  buffers that `run` keeps for all its groups (`bits_into`); `compact`
  rewrites `alive` in place.
- *No new `Arc` per dense measurement* when the group owns its dense part
  (`Arc::get_mut`): the retired state is written into the spare buffer and
  swapped in.
- *The frame measurement's X_d without a coin-flip branch*
  (`Shots::flip_where`): a word of the row at a time over every live shot,
  the shot's random bit used as a mask.
- Same random draws in the same order, so the counts for a seed are
  0.1.24's.

**Why.** Next item 1 (Clifft's per-shot lead on few-T circuits). Before
reading Clifft's plans, a profile of where Qevedo's per-shot time goes:
callgrind of the 24-qubit 10-T circuit at 10,000 shots (one thread, a
temporary Rust example) put 99M instructions in the run, about 26M of
them in `malloc`/`free` called from the group loop (180,000 calls, 18
per shot), against 9M in the dense kernels. Most groups are one shot or a
few once the final measurements split them, and every step of such a
group gathered a column into a new vector. This is option (a) of the
item ("cheaper groups"), found by measurement rather than the guessed
noise-site skipping, and it lowers the cost that made early copies lose
below 16 active qubits.

**Measured** (4-vCPU Xeon VM, x86-64-v3 wheels, `compare_noisy_builds.py`
0.1.24 against 0.1.25, `results/noisy_nearclifford_before_after*.csv`).
Instructions, 24 qubits 10 T, 10,000 shots: 99.0M → 76.7M (first
version); 200 qubits: 672M → 613M. 10,000 shots, medians of paired ratios
over 7 rounds: one thread 0.549-0.924 on every circuit (24 q 16 T 0.549,
40 q 24 T 0.553, 24 q 20 T 0.643, 24 q 10 T 0.793, 100 q 0.857, 200 q
0.924); four threads 0.566-0.973 except two 60-qubit cases at 1.057 and
1.046 (40-round recheck: 0.862 and 0.945). 200 qubits, 30 rounds: 0.922 (one thread), 0.963
(four). One shot (10 rounds): 0.906-1.024 except three sub-millisecond
four-thread cases at 1.031-1.046 (30-round rechecks: 0.981-1.009). Counts: identical to 0.1.24
for a seed on 78 runs (13 circuits, among them 4 random dynamic circuits
with mid-circuit measurements and resets, and the T-heavy circuits with
early copies; 1, 777 and 10,000 shots; 1 and 4 threads). Example binaries
(`compare_examples.py`): nine of ten changed `.text` (the noisy code is
linked into each); 7 rounds read 0.982-1.058, and the four cases above
1.03 (state vector random 26 f32, Pauli propagation 20 steps, noisy
stabilizer d = 21, Stim detectors d = 21) read 0.979-1.008 over 30.
Against Clifft 0.14.0, rerun in full with 0.1.25 (`bench_noisy_nearclifford.py
--skip-agreement`, `results/noisy_nearclifford.csv`; the agreement file
still holds, the counts being 0.1.24's): Clifft's sampler is 1.5-9.3×
faster on the five rows with 10-16 T at 24-100 qubits (was 2.8-9.4×);
Qevedo samples 1.3-9.1× faster on the T-heavy 24-qubit rows, and at 200
qubits and on 40 qubits 24 T from 10,000 shots up; counting Clifft's
compile, Qevedo's whole run is faster at 1,000 and 10,000 shots on all
nine circuits.

**Learned.** The first version (per-shot closures, a branch on each
shot's random bit for the frame measurement's X_d) cut instructions 13%
on the 200-qubit circuit yet ran 2.4-3.2% slower there (30 paired rounds
from Python, 20 from Rust): cachegrind's branch simulation showed 941k
mispredictions on that one `if` (2.39M → 2.94M in all). Masking the row
by the bit moved the mispredictions to the end of the short row loop
(3.14M); looping over the row's words outside and the shots inside
brought them to 2.02M and the circuit to 0.927 (Rust, 20 rounds).
Allocation counts matter as much as kernels once groups are small.

**Next.** (1) Clifft's per-shot lead is still 1.5-9.3× on the few-T
circuits (see the README table): read its plan for the 24-qubit 10-T
circuit (5 active qubits against 10), and with cheaper groups retry early
copies below `hoist::MIN_PEAK` = 16. (2) The counts: building a
`BTreeMap<String, usize>` from one `Vec<bool>` per shot is now a visible
share at 10,000 distinct outcomes (`nearclifford::run`, about 10M of 77M
instructions). (3) Small-state gradients against Lightning, re-timed under
the rules.

## 2026-12-10 — Early measurements on the noisy near-Clifford path (0.1.24)

**What.**
- *Early copies of measurements* (`src/nearclifford/hoist.rs`): for each
  measurement, `Z_q` is carried back through the lowered Clifford steps
  (unsigned symplectic conjugation) while it commutes with every rotation
  and measurement it passes and has no X or Y on a reset qubit; a copy of
  the Pauli it has there is measured just before the earliest rotation
  passed, into a scratch record column. The original measurement then
  pulls back to a Pauli off the dense part and reads a fixed outcome from
  the shots' sign registers (the copy's outcome X, and every error after
  the copy). Exact: dropping the copy's result is the channel
  `ρ → (ρ + QρQ)/2`, which commutes with everything the walk passed (Pauli
  noise included) and reaches the original as a Z dephasing.
- *Measured natively*: the noisy compile's `measure` takes Pauli factors
  (`kind_of` replaces `kind`; `collapse_symbolic` for the frame case), so a
  copy costs one pull-back, not a gate ladder.
- *Only where it pays*: `noisy::sample` compiles without copies first and
  recompiles with them when the peak reaches 16 active qubits
  (`hoist::MIN_PEAK`) and shots × 2^peak ≥ 2^18 (`hoist::MIN_WORK`).
  `nearclifford::run_with_early_measurements(circuit, shots, seed,
  min_peak)` sets the threshold (0: everywhere; tests use it).
  `peak_active_qubits` reports the peak with copies, so `Backend::Auto`
  sees it.
- *The Clifft comparison re-measured under CLAUDE.md's rules*
  (`bench_noisy_nearclifford.py`): 5 interleaved rounds after a warm-up,
  median/min/max, Clifft's compile timed apart, `sample` with its best
  option (`--clifft-knobs`), 1k/10k/100k shots, 1 and 4 threads, four
  T-heavy circuits added, two T-heavy agreement circuits.

**Why.** Reproducing the audit's Clifft spot check here showed the
near-Clifford backend's worst loss: on 24 qubits with 24 T gates at
p = 10⁻³, 2.52 s against Clifft's 0.28 s on one thread, while level
without noise. Clifft's plan (`inspect()`) keeps 13 qubits active where
Qevedo kept 21: final measurements only retire dense qubits at the end,
and every group of shots split off by errors carried 2^21 amplitudes. This
beat the previous Next item 1 (adjoint gradients at 0.7-0.9× Lightning,
itself a comparison the audit says to re-time first).

**Measured** (4-vCPU Xeon VM, x86-64-v3 wheels, paired against 0.1.23,
`results/noisy_nearclifford_before_after*.csv`). 10,000 shots, one
thread, medians of paired ratios: 24 qubits 16 T 0.837, 20 T 0.157,
24 T 0.032 (2.86 → 0.087 s), 40 qubits 24 T 0.050; four threads
0.041-0.953; one shot 0.04-0.21 from 20 T up. Circuits without copies:
same counts for a seed (76 runs), times 0.983-1.025 in 40-round rechecks,
one shot 0.958-1.023; examples whose `.text` changed 0.950-1.040, the two
above 1.03 rechecked at 0.993 and 1.001 (30 rounds). Against Clifft 0.14
(`results/noisy_nearclifford.csv`): Clifft's sampler is 2.8-9.4× faster
once compiled on the six circuits with ≤ 16 T (it keeps 5 qubits active
where Qevedo keeps 10-14); Qevedo is 2.1-4.8× faster per shot on the
T-heavy 24-qubit circuits and up to 5× at 200 qubits; counting Clifft's
compile, Qevedo's whole run is faster at 1k-10k shots on all but one
circuit. Agreement with Clifft on all 7 circuits (largest |z| 3.34 over 24
qubits on the 24-T circuit, chi-square p 0.111-0.649 on 6-8 qubits).

**Learned.** Copies are not free: they split shots mid-circuit, and each
group then runs the rest of the program on its own (68 ns per program
step); on circuits peaking at 10-14 they made runs 1.9-3.6× slower,
hence the thresholds. Gate-built copies (Stim `MPP` style) tripled compile
cost; pruning "frame-only" copies raised the peak (18 instead of 15).
The noiseless path must not copy (its measurement tree multiplies:
0.06 → 124 s). A reset only blocks a copy with X or Y on its qubit: the
mutation of the reset check survived until a test put X0 X1 at a reset.
Clifft's plans stay narrower still (5 vs 10-14 on few-T circuits).

**Next.** (1) Clifft's per-shot lead on few-T circuits: read its plan
for the 24-qubit 10-T circuit, then cheaper per-group steps or better copy
placement. (2) Copies on the noiseless path where the unhoisted peak does
not fit. (3) Small-state gradients against Lightning, re-timed under the
rules.

## 2026-12-08 — Cheaper adjoint passes and a device VJP (0.1.23)

**What.**
- *Values without `O psi`* (`src/adjoint.rs` `expectation`): when no
  parameter is requested (every exact energy on the PennyLane device), each
  block of `O psi` is formed in registers and dotted with `psi` at once: no
  state-sized allocation, no write, no second read. The gradient path takes
  its values from the same pass, so a value does not depend on whether
  derivatives were asked for.
- *Pauli sums block by block, vectorised* (`BlockObservable`): strings
  grouped by `x & 3`, so each group's lane permutation is a compile-time
  shuffle (`flip_terms::<XL>`) instead of a gather through a per-string
  table; the all-Z strings summed first into one real diagonal per block;
  lane signs folded into the coefficients; passes of up to 1024 blocks on
  the calling thread.
- *One-qubit derivative dots* (`one_qubit_dot`): `Re <lambda| D |psi>` for
  `RX`, `RY`, `RZ`, `P`, `U` on fixed-size blocks with the four entries as
  constants, one loop for block qubits (pairs of blocks) and one for lane
  qubits (per-lane diagonal and off-diagonal entries).
- *Thread pools kept across calls* (`threads::shared_pool`), used by the
  Python bindings of `expectation` and `adjoint_gradient` only.
- *Device VJP* (`pennylane.py`: `supports_vjp`, `compute_vjp`,
  `execute_and_compute_vjp`): one adjoint pass on `sum_m dy_m O_m`, one
  backward state for any number of expectation values; batched cotangents
  are contracted with the Jacobian. 0.1.22 refused `device_vjp=True`.
- New benchmark case (`vjp 16 outputs, 16 qubits, 3 layers`) and
  `benchmarks/compare_pennylane_builds.py` (two builds interleaved on the
  PennyLane cases).

**Why.** Next item 1: the 12-qubit gradient was level with Lightning
(0.96×) and the item guessed at the Python overhead of a second forward
run. Profiling first (the 2026-12-06 lesson) showed the Rust calls were
half the time and slow for their size: a values-only pass took 1.5 ms at
12 qubits (105 gates on 4096 amplitudes), of which building `O psi` was
0.33 ms and a fresh thread pool 0.10-0.15 ms; derivative dots ran at
3.7 ns per amplitude where applying the same gate takes 0.6. Caching the
converted tape would have saved about 0.5 ms of 10. The VJP was the other
half of the item: QML models with one output per wire pay one backward
state per output for a Jacobian. Research (one search on adjoint
differentiation and VJPs) found nothing newer than Jones & Gacon and
PennyLane's own `adjoint_vjp`.

**Measured** (4-vCPU Xeon VM, x86-64-v3 wheels).
Paired against 0.1.22 (`compare_pennylane_builds.py`, both as wheels in
separate venvs, a fresh process per build and round, random order, 10
rounds, `pennylane_before_after.csv`), medians of new/old: 20-qubit energy
0.780, 24-qubit energy 0.659 (1.10 → 0.73 s), 12-qubit gradient 0.899,
20-qubit gradient 0.890; paths the change does not touch 0.85-0.99 (GHZ,
Clifford energy at 1000 qubits, Clifford+T, noisy), Clifford energy at
100 qubits 1.073 over 10 rounds and 1.000 over 40.
Full `bench_pennylane.py` run (`pennylane.csv`, best of 3, every result
checked): 20-qubit energy 0.0527 s against Lightning 1.322 s (25.1×), 24
qubits 0.943 s against 38.6 s (40.9×); 20-qubit gradient 0.432 s against
1.279 s (3.0×); 12-qubit gradient 0.0120 s against 0.0084 s (0.70×: the
millisecond rows moved by tens of percent between runs, so the paired
ratios above are the measure of the change); new VJP case 0.0611 s against
Lightning's 0.0511 s (0.84×) and backprop 0.4545 s. Kernel probes (one
thread, best of 50-200): RY derivative at 16 qubits 243 → 133 µs on a
block qubit, 773 → 208 µs on a lane qubit; 12-qubit values-only pass with
23 strings 772 → 573 µs (the observable now costs about nothing on top of
the forward run); 20 qubits, 39 strings: the observable 31 → 8 ms. All
ten example binaries' `.text` byte-identical to 0.1.22's (examples use
neither module).

**Learned.** Profile before trusting a Next item's guess (again). A kept
rayon pool is not free everywhere: near-Clifford sampling ran 10-15%
slower on it (three alternating runs of 200 calls; cause unknown), so the
samplers keep a fresh pool. Editable `maturin develop` installs are not a
fair "new" side against a wheel: a stabilizer case whose code did not
change read 1.09 until both sides were wheels (0.988). On this VM,
best-of-200 probe readings moved 2× between runs.

**Next.** See experiments.md: fused backward steps (4 buffers instead of
6 per one-qubit gate at 14-20 qubits), thread counts for 14-16-qubit
states, then the framework items.

## 2026-12-06 — Adjoint differentiation (0.1.22)

**What.** A new Rust module, `src/adjoint.rs` (`qvd::adjoint::gradient`):
exact expectation values of Pauli-sum observables on a unitary circuit and
their derivatives by any chosen gate parameters, by the adjoint method of
Jones & Gacon (arXiv:2009.02823) on a double-precision state vector.

- *Passes*: a fused forward pass (not cache-blocked, so every state keeps
  the identity layout); `lambda = O psi` per observable, gathered block by
  block (output lane `j` of block `b` reads lane `j ^ (x & 3)` of block
  `b ^ (x >> 2)`, signs split into a block part and a per-string lane
  table); a backward walk applying `U_i†` to psi and to each lambda, stopping
  at the first requested gate.
- *Derivatives*: `dM/dt = w (M(t+s) - M(t-s)) / 2`, `s = pi/(2w)`, with the
  parameter's frequency `w` (1/2 for rotation angles and `U`'s theta, 1 for
  phases): exact for every native gate, controlled blocks cancel to zero.
  Each derivative is `2 Re <lambda| D |psi>` in one read of both states,
  over `D`'s non-zero entries, with the four lanes of a block as the inner
  loop when every gate qubit is a block bit.
- *Python*: `qevedo.simulator.gradient(circuit, observables, parameters)`
  (binding `adjoint_gradient` in `python/src/lib.rs`).
- *PennyLane device*: `diff_method="adjoint"` and `"best"` (the default)
  use it for exact expectation values of observables with a Pauli form, and
  of observables on up to four wires decomposed from their matrix
  (`Hadamard`, `Hermitian`); shots, `qml.var`/`probs`/`state` and circuits
  above `max_statevector_qubits` fall back to parameter shift under
  `"best"`. Trainable operations without a native generator are decomposed
  first (PennyLane carries the chain rule); trainable observable parameters
  warn and get zero columns, as on Lightning. Derivatives are computed after
  the forward run (`grad_on_execution=False` by default). Tapes of exact
  expectation values now take their values from the same Rust pass without
  parameters instead of a state returned to NumPy.

**Why.** Item 1 of Next: gradients were the device's measured weakness
(67× slower than Lightning's adjoint, by parameter shift with PennyLane's
per-tape overhead), and VQE/QML users differentiate in every step. The
method is published, exact and verifiable end to end today against
`default.qubit`'s backprop and finite differences. Research this run (one
search on gradient simulation, one to confirm the citation) found GPU
batched-adjoint work (arXiv:2603.02804, 2611.28571) and adjoint-style
Pauli propagation (arXiv:2610.17755), recorded under Considered.

**Measured** (4-vCPU Xeon VM, `benchmarks/bench_pennylane.py`,
`results/pennylane.csv`, x86-64-v3 build, best of 3, PennyLane's tape
handling included, every result checked). Gradient, 12 qubits, 72
parameters: 0.549 s (0.1.21, parameter shift) → 0.0106 s, against
Lightning's adjoint 0.0102 s (0.96×) and `default.qubit`'s backprop
0.0656 s. New case, 20 qubits, 160 parameters: 0.430 s against Lightning
1.489 s (3.5×) and backprop 9.29 s. Exact VQE energy: 20 qubits 0.0759 s
against Lightning 1.80 s (23.7×; was 3.8×), 24 qubits 1.06 s against 38.9 s
(36.6×; was 6.7×). Other rows unchanged in method (GHZ 9.6-12.4×, Clifford
energies 0.92× / 1.17×, Clifford+T 240×, noisy 1911×). Paired old/new device
module in one process, 20 alternating rounds: VQE energy 20 qubits 0.193,
Clifford energy 1000 qubits 0.787, GHZ 1000 qubits 1.013. Rust examples:
`stabilizer`, `pauliprop`, `bandwidth` `.text` byte-identical; the other
eight binaries' inlining moved (`kernels::Layout::new` out of line), so
`compare_examples.py` ran 9 rounds: medians 0.857-1.016.

**Tests.** `tests/adjoint.rs` (6): derivative matrices against finite
differences; 40 random circuits (every parameterized gate, CX, CH, CCX,
dense unitaries, barriers; up to three random Pauli sums) against central
differences of the reference simulator (values 1e-12, derivatives 1e-7);
15 qubits; one and two qubits; repeated, reordered and empty parameter
lists; errors. Python: every parameterized gate family (native and
decomposed: `Rot`, `U2`, `CRot`, `IsingYY`, `PSWAP`, `MultiRZ`, excitations
...) on arbitrary wire labels with a Hamiltonian, `Hadamard` and `Hermitian`
against backprop, also with `grad_on_execution=True`; random circuits with
1 or 3 measurements and 1 or 4 parameters, including the raw Jacobian
nesting against `default.qubit`'s `compute_derivatives`; fallbacks (`probs`,
`var`, shots, too many qubits); trainable observables and `GlobalPhase`;
trainable matrices; 16 qubits against parameter shift;
`qevedo.simulator.gradient` against finite differences. Six mutations of
the Rust module and eleven of the device each fail a test. Full suites:
`cargo test --release` and 328 Python tests pass; `cargo fmt`, `clippy -D
warnings` clean. PennyLane 0.42.3 / NumPy 1.26: three failures, none in the
device (entry point; `default.qubit` 0.42's backprop reference), and the
device's Jacobian equals finite differences there to 1.5e-10.

**Learned.** Time plain evaluations after touching gradients:
`grad_on_execution=True` (Lightning's default) made every forward call with
trainable parameters run the adjoint pass (20-qubit energy 0.32 s against
0.076 s). The forward path, not the adjoint, was the slow part: 0.30 s of
NumPy for a 20-qubit Ising energy that Rust computes in 0.066 s. A test
through `qml.math.hstack([f(x)])` compared two zero Jacobians; assert the
reference is non-zero.

**Next.** Cut the small-gradient overhead (cache the converted circuit
between `execute` and `compute_derivatives`, or `compute_vjp`); mid-circuit
measurements on the device as native feedback; thermal relaxation.

## 2026-12-04 — PennyLane device (0.1.21)

**What.** A new module, `python/python/qevedo/simulator/pennylane.py`: a
PennyLane device (`qml.devices.Device`) registered as `"qevedo.simulator"`
through the `pennylane.plugins` entry point (`pyproject.toml`; extra
`[pennylane]`, PennyLane 0.42 or later; also in the `test` extra so CI runs
it). Preprocessing is PennyLane's own (`validate_device_wires`,
`defer_measurements`, `decompose`, `broadcast_expand`) plus one transform
that splits and diagonalises observables only for tapes with shots.

- *Gates*: exact native matches (`PauliX` ... `Toffoli`, `CSWAP`,
  `IsingXX`/`IsingZZ` as `rxx`/`rzz`, `U3` as `u`, `PhaseShift`, `CRX/CRY/CRZ`,
  `ControlledPhaseShift`, adjoints of S, T, SX), `GlobalPhase` kept aside,
  `QubitUnitary` on 2-4 wires as its matrix, everything else through
  PennyLane's decompositions.
- *With shots*: one `run` per tape (stabilizer, near-Clifford, state vector
  or MPS); `BitFlip`, `PhaseFlip`, `DepolarizingChannel`, `PauliError` as
  Pauli channels. `qml.counts` of wires is tallied from the simulator's
  distinct outcomes (`_Outcomes`, a `bincount` of each shot's outcome
  index); other measurements get a `(shots, wires)` array built once and
  go through PennyLane's `process_samples`. Shot vectors are slices of one
  run.
- *Without shots*: Pauli-sum `expval`/`var` on Clifford circuits above
  `propagation_above` (16) qubits, or any circuit above
  `max_statevector_qubits` (30), by exact Pauli propagation; otherwise the
  double-precision state vector, with Pauli sums evaluated directly on it
  (`_pauli_expval`: products `conj(psi_k) psi_(k^x)` once per X pattern,
  summed over the axes outside the word's Z support, then signs) and
  everything else through `default.qubit`'s `measure`.

**Why.** Item 1 of Next ("framework layers, the rest") named the PennyLane
device first: PennyLane is the main framework for variational algorithms
and quantum machine learning, and its users could not reach any of the
simulator's backends. It is verifiable end to end today against
`default.qubit`, `default.mixed` and `default.clifford`. The research for
this run (searches for 2026 near-Clifford and stabilizer samplers, and for
PennyLane plugin practice) found no new simulation method that beats what
the Next list already holds; Clifft, Tsim and arXiv:2508.20252 were already
recorded.

**Measured** (4-vCPU Xeon VM, `benchmarks/bench_pennylane.py`,
`results/pennylane.csv`, x86-64-v3 build, best of 3, PennyLane's tape
handling included, every result checked). Exact VQE energy (Ising H): 20
qubits 0.321 s against `lightning.qubit` 1.229 s (3.8×) and `default.qubit`
1.305 s; 24 qubits 6.15 s against 41.2 s (6.7×) and 61.4 s. GHZ
`qml.counts()` at 10,000 shots: 100 qubits 0.0083 s against
`default.clifford` 0.1215 s (14.6×); 1000 qubits 0.118 s against 1.539 s
(13.0×). Clifford+T (24 qubits, 16 T, sampled `<Z>` per wire): 0.0398 s,
against Lightning's exact 9.18 s and `default.qubit`'s sampled 75.5 s.
Noisy Clifford+T (10 qubits, 4 T, p = 0.001): 0.0128 s against
`default.mixed`'s exact 23.8 s. Weaknesses: a 12-qubit, 72-parameter
gradient takes 0.549 s by parameter shift against Lightning's adjoint
0.0082 s (67× slower) and `default.qubit`'s backprop 0.0693 s; exact Clifford
energies are level with `default.clifford` (0.82× at 100 qubits, 1.05× at
1000), since PennyLane's tape construction dominates both. Rust core and the
other Python modules are unchanged (only the version moves), so the
simulator's own benchmarks cannot have moved.

**Tests.** `python/tests/test_pennylane.py`, 62 tests: 48 gate families
(native, decomposed, matrices, `GlobalPhase`) and 40 random circuits on
arbitrary wire labels equal `default.qubit`'s state with phase (≤ 1e-11);
exact `expval`/`var` of Hamiltonians, `Hermitian`, `probs`, `density_matrix`;
Pauli propagation on 18 qubits (Clifford, and Clifford with 6 RY + 6 T)
against the state vector; a 300-qubit GHZ's exact values; sampled values
within 5σ (Clifford on the stabilizer backend, non-Clifford on the state
vector); samples, counts, shot vectors, seeds; noise within 5σ of
`default.mixed` and `PauliError`'s letter order; teleportation by
`qml.measure`/`qml.cond` (stays on the stabilizer backend); gradients and
Jacobians equal `default.qubit`'s; broadcasting; `StatePrep`/`BasisState`;
counts equal PennyLane's own processing. Twelve mutations (phase sign,
matrix wire order, `PauliError` order, variance formula, depolarizing as X,
`IsingXX` as `rzz`, propagation constant term, counts bin slicing, and the
bit order of samples and of counts labels, each in both versions of the
sampling path) each fail a test.
Also passes on PennyLane 0.42.3 with NumPy 1.26 (all but the
device-by-name test, which needs the installed entry point). Full Python
suite 300 passed (Stim installed, so nothing skipped); `cargo fmt`,
`clippy -D warnings` and `cargo test --release` pass.

**Learned.** `MeasurementProcess.process_state` assumes the observable's
diagonalising gates were already applied (the first version returned 0.910
for an expectation whose value is 0.297); use `default.qubit`'s `measure` or
evaluate the observable on the state. PennyLane 0.45 decomposes a two- or
three-qubit `QubitUnitary` (KAK, QSD) unless the stopping condition accepts
it, which a mutation of the matrix path showed. Profile the PennyLane layer
first: `CountsMP.process_samples` (a string per shot) was 90% of a GHZ run,
and `default.qubit`'s Hamiltonian measurement 0.94 of 1.52 s of device time
in the gradient case.

**Next.** Adjoint differentiation for the device (one forward and one
backward pass over the state vector, as Lightning; needs the state after
each gate, so a Rust entry point); mid-circuit measurements as native
feedback instead of deferral; XOR conditions and Cirq readout confusion
(the rest of Next item 1).

## 2026-12-02 — Cirq sampler and converter (0.1.20)

**What.**
- `qevedo.simulator.cirq` (new, `python/python/qevedo/simulator/cirq.py`):
  `QevedoSampler`, a `cirq.Sampler` (`run_sweep`; Cirq supplies `run`,
  `sample`, `run_batch`, `sample_expectation_values`), with `method`,
  `noise` (any `cirq.NOISE_MODEL_LIKE`, applied by `with_noise`), `seed`
  (seed or random state), `precision`, `max_bond_dimension`,
  `truncation_threshold`, `threads`, and `last_methods`; `from_cirq`
  (Qevedo circuit, measurement keys per instance, dropped global phase);
  `final_state_vector` (Cirq's big-endian order, global phase included).
- Gates: each distinct gate's matrix is matched once (`_Recipe`) to the
  simulator's native gates up to a global phase: one-qubit gates as named
  Cliffords, a phase gate or `u` (angles within 1e-12 of a multiple of π/4
  snapped); two-qubit gates as `swap`, a controlled one-qubit gate with
  either qubit as control (`cx`/`cy`/`cz`, or a phase on the control and
  `cp`, `crx`, or `crz cry crz`), `rzz` or `rxx`; `ccx`, `ccz` (H CCX H),
  `cswap`. Clifford gates not matched (ISWAP, FSim(π/2, 0), Clifford
  `MatrixGate`s) go through Cirq's decomposition or, when that uses
  non-Clifford angles, their stabilizer tableau, accepted only if every
  step is Clifford and the product equals the matrix up to the recorded
  phase. Other gates on up to four qubits run as matrices, larger ones
  through their Cirq decompositions; `CircuitOperation`s are unrolled.
- Measurements on any qubits with `invert_mask` (X, measure, X) and
  repeated keys (Cirq records, one instance per measurement); resets;
  `with_classical_controls` on a key of one measured qubit with a Pauli
  body as `Circuit.feedback`; noise channels read as Pauli channels from
  their mixture or, for Kraus-only channels, a diagonal chi matrix
  (`pauli_channel_1`, `pauli_channel_2`, `correlated_error`). Amplitude
  damping, confusion matrices, multi-qubit or non-Pauli classical control,
  Pauli-basis measurements and unresolved parameters are rejected, naming
  the operation.
- Per-gate caches of the operation kind, recipe, channel and Pauli body;
  counts decoded into shots with one `np.frombuffer`.
- `python/tests/test_cirq.py` (76 tests), `benchmarks/bench_cirq.py`,
  `results/cirq.csv`, `cirq_machine` in `machine.json`; `cirq` extra and
  `cirq-core` in the `test` extra of `pyproject.toml`; README, python/README,
  benchmarks README.

**Why.** Next item 1 named Cirq and PennyLane devices. Cirq is the second
most used Python circuit framework, and its own simulator is a NumPy state
vector: 38-19,600× slower than Qevedo here, and with no stabilizer or
near-Clifford path through the same interface (`cirq.CliffordSimulator`
runs shot by shot without noise). A sampler makes all of Qevedo's backends,
noise and feedback available to Cirq code unchanged, and it can be verified
end to end today against Cirq itself (exact states, an exact density-matrix
reference). The other candidates: XOR conditions are small and help few
circuits; thermal relaxation needs per-shot branching of the reference
shot (see experiments.md, Considered); the near-Clifford speed-ups improve
paths that already run.

**Measured** (4-vCPU Xeon VM, `cirq.Sampler.run`, conversion included,
best of 3, 0.1.20 built for x86-64-v3; every result checked):

| Circuit | Qubits | Shots | Qevedo | qsim 0.22.1 | Stim 1.16 (stimcirq) | Cirq 1.7 |
|---|---|---|---|---|---|---|
| random, 14 cycles | 20 | 1,000 | 0.0386 s | 0.0460 s | — | 1.448 s |
| random, 14 cycles | 26 | 1,000 | 2.057 s | 4.138 s | — | — |
| Clifford+T, 33 T | 24 | 1,000 | 0.1275 s | 0.538 s | — | 10.06 s |
| Clifford+T, 33 T | 40 | 1,000 | 0.1640 s | — | — | — |
| GHZ | 100 | 10,000 | 0.0063 s | — | 0.0102 s | 123.6 s (Clifford, 1 run) |
| GHZ | 1000 | 10,000 | 0.0340 s | — | 0.0801 s | — |
| teleport | 50 | 10,000 | 0.0092 s | — | 0.0098 s | 178.8 s (1 run) |
| teleport | 200 | 10,000 | 0.0213 s | — | 0.0498 s | — |
| repetition d = 15, p = 0.001 | 29 | 10,000 | 0.0235 s | — | 0.0548 s | — |
| repetition d = 31, p = 0.001 | 61 | 10,000 | 0.0844 s | — | 0.2504 s | — |

Correctness: every gate family on generic inputs and 60 random 5-qubit
circuits equal `cirq.final_state_vector` with phase (atol 1e-12 / 1e-10;
an earlier 200-circuit probe: max error 1.3e-15); 24 random noisy dynamic
circuits (Clifford and near-Clifford pools, inverted and repeated keys,
resets, feedback, eight channel kinds) within 5σ + 3 counts of an exact
branching density-matrix evaluation at 20,000 shots; Clifford circuits in
every Cirq spelling and random signed Clifford matrices run on the
stabilizer backend; a 51-qubit noisy repetition code agrees with its
closed form. Six mutations (invert mask, feedback letter, `pauli_channel_2`
letter order, phase on `crx`'s control, tableau signs, chi letter order)
each fail a test. The suite also passes on cirq-core 1.4.1 with NumPy 1.26.
Full Python suite 238 passed; Rust suite unchanged and passing. No Rust
code changed, and `qiskit.py` and `__init__.py` are untouched, so no
existing path can have slowed.

**Learned.** Qiskit's `cu` is a matrix in Qevedo's core (only the variants
in `qasm::gate` are native), and Cirq's decompositions of Clifford
matrices pass through non-Clifford angles: backend selection depends on
emitting native Clifford gates, so the converter rebuilds such gates from
their tableaux. Python conversion was the whole margin against Stim on
small circuits (teleport 50: 0.042 s before the caches and the vectorised
decoding, 0.0092 s after, Stim 0.0098 s).

**Next.** PennyLane device; XOR classical conditions (Qiskit and Cirq);
symmetric readout confusion in Cirq; thermal relaxation by per-pattern
reference shots.

## 2026-11-30 — Qiskit Aer noise models on the stabilizer and near-Clifford backends (0.1.19)

**What.**
- `qevedo.simulator.qiskit` (`_Noise`, `_pauli_products`,
  `_chi_diagonal`, `_flip_readout`): a `noise_model` option on
  `QevedoSimulator` (constructor, `set_options`, `run`), in
  `QevedoSampler`'s options and as an argument of `from_qiskit`. A Qiskit
  Aer `NoiseModel` is read duck-typed (no Aer import) from the attributes
  Aer keeps its errors in. Each error goes where Aer applies it: after
  its gate, reset or delay, before its measurement, a qubit's local error
  instead of the all-qubit one; not inside gate definitions. Errors given
  as Pauli circuits (`pauli_error`, `depolarizing_error`) are read
  directly (Qiskit labels reversed to qubit order, phases dropped, equal
  products merged); other errors through the chi matrix of their Kraus
  operators, accepted when it is diagonal (`phase_damping_error`, Kraus
  forms of Pauli mixtures), rejected otherwise with the gate and qubits
  named. One-qubit mixtures become `pauli_channel_1`, two-qubit
  `pauli_channel_2` (both inlined in the stabilizer sampler), larger ones
  `correlated_error`. A symmetric readout error measures through a
  scratch qubit (CX, X error on the copy, measure, reset), so an
  `if_test` reads the flipped bit as in Aer; an asymmetric one is applied
  to the results after the run, and rejected in circuits with `if_test`.
  Errors on gates inside `if_test` bodies, correlated readout errors and
  custom noise passes are rejected.
- `python/src/lib.rs`: `Circuit.correlated_error(qubits, [(p, "XZ"), ...])`,
  the Python side of the existing `Noise::Correlated`.
- `python/pyproject.toml`: `qiskit-aer` in the `test` extra.
- Tests: `test_noise_model_on_dynamic_clifford_circuits_matches_its_meaning`
  (24 random dynamic Clifford circuits, every `if_test` form, under random
  models of depolarizing, random Pauli, phase-damping, measurement and
  symmetric readout errors with local overrides, within total variation
  0.02 of an exact density-matrix evaluation of Aer's rules),
  `..._with_asymmetric_readout_and_t_gates` (16 random Clifford+T
  circuits on the near-Clifford backend, backend, sampler and memory),
  `..._against_aer`, `..._instructions` (where each channel lands, letter
  order, the scratch copy, a Kraus error read through chi),
  `..._rejections`, a 59-qubit noisy repetition code against its
  closed-form rates; `correlated_error` against its exact distribution on
  both noisy backends.
- `benchmarks/bench_aer_noise.py`, `results/aer_noise.csv`; README,
  python/README, DESIGN.md (section 7), benchmarks README.

**Why.** Next item 1. A Qiskit user's way to add noise is an Aer
`NoiseModel`; before this change `QevedoSimulator` had no noise option at
all, so every noisy Qiskit study (QEC memories, noisy benchmarks,
mitigation experiments on Clifford circuits) had to stay on Aer, which
simulates each noisy shot again. The simulator already samples Pauli
noise exactly at Stim's speed on the stabilizer backend and on the
near-Clifford backend; the missing piece was the exact translation of
Aer's semantics, which can be verified end to end today (against a
density-matrix reference and Aer itself). The other Next items speed up
paths that already work.

**Measured.**
- Speed (`bench_aer_noise.py`, 4-vCPU VM, `backend.run`, the same circuit
  and `NoiseModel`, defaults, best of 3, conversion included; every
  classical bit's rate within 5σ of Aer's, max |z| 1.15-3.45):

  | Circuit | Qubits | Shots | Qevedo | Aer 0.18.4 | Aer / Qevedo |
  |---|---|---|---|---|---|
  | repetition d=25, 10 rounds | 49 | 1,000 / 10,000 | 0.0065 / 0.0150 s | 0.557 / 5.09 s | 86× / 339× |
  | repetition d=50, 20 rounds | 99 | 1,000 / 10,000 | 0.0227 / 0.0818 s | 2.75 / 27.8 s | 121× / 340× |
  | repetition d=25, 10 rounds, feedback | 49 | 1,000 / 10,000 | 0.0114 / 0.0217 s | 0.862 / 8.26 s | 76× / 381× |
  | ghz 100 | 100 | 1,000 / 10,000 | 0.0032 / 0.0058 s | 0.205 / 1.78 s | 63× / 305× |
  | ghz 100, asymmetric readout | 100 | 1,000 / 10,000 | 0.0059 / 0.0355 s | 0.179 / 1.77 s | 30× / 50× |
  | clifford+T 16 qubits, 8 T | 16 | 1,000 / 10,000 | 0.0028 / 0.0049 s | 11.4 / 113 s | 4,031× / 23,303× |

  The Clifford+T ratio compares unlike methods (Aer: a 16-qubit state
  vector per noisy shot). Asymmetric readout is the slow path: per-shot
  bits in NumPy after the run.
- Correctness: as listed under the tests; six mutations (measurement
  error after the measurement, local errors ignored, labels not
  reversed, readout probabilities swapped, the readout flip on the qubit
  instead of the copy, chi labels not reversed) each fail at least one.
  Full suites: Rust (fmt, clippy with rustc 1.100.1, tests) and Python
  (162 tests) pass.
- No regression: `src/` and `examples/` are unchanged, so no backend can
  have moved; `from_qiskit` without a model, old against new module in one
  process, 40 interleaved rounds: median 1.011 on QV 28 (3477
  operations), 1.023 on GHZ 500.

**Learned.** The all-qubit error is one Python object; converting it once
per qubit pair made the first version 4× faster than Aer instead of 63×
on GHZ 100 (cProfile found it at once). An exact reference for noisy
dynamic circuits stays small as a dictionary from classical bits to
unnormalised density matrices. Asymmetric readout cannot be a Pauli
channel (Pauli channels are unital), hence the split between in-shot
symmetric flips and after-the-run asymmetric ones.

**Next.** Thermal relaxation exactly, after Garner et al.
(arXiv:2512.09189), so `NoiseModel.from_backend` models run; asymmetric
readout flips in the Rust sampler; XOR conditions in `if_test`.

## 2026-11-28 — Qiskit `if_test` and OpenQASM `if` as classical feedback (0.1.18)

**What.**
- `qevedo.simulator.qiskit` (`_append_if`, `_condition_bit`,
  `_pauli_body`): an `IfElseOp` on one classical bit or one-bit register,
  with or without `else`, whose bodies apply only one-qubit gates whose
  matrix is a Pauli up to a phase (so `x`, `y`, `z`, `id`, and a
  transpiler's `rx(pi)` or `u(pi, 0, pi)`), becomes `Circuit.feedback`.
  Conditions: `(clbit, value)`, `(register, value)`, `expr.lift`,
  `expr.logic_not` / `bit_not`, `expr.equal` / `not_equal` against 0, 1
  or a bool, and casts. The body taken on 0 is applied unconditionally,
  then the product of both bodies on each qubit as feedback on the bit:
  the Paulis multiply up to a phase conditioned on a classical bit, which
  is unobservable. `QevedoSimulator`'s target now has `if_else`, so
  `transpile` keeps the blocks.
- `qasm.rs` (`Parser::conditional`, `condition`, `pauli_body`): the same
  for OpenQASM 3's `if (c[k]) x q;`, `if (!c[k]) { ... } else ...`,
  `== 0/1`, `!= true/false`, and OpenQASM 2's `if (c == 1)` on a one-bit
  register, as Qiskit's `qasm2`/`qasm3` exporters write them; bodies may
  broadcast (`x q;`) and call user gates that expand to Paulis. Other
  `if`s are rejected with the line, the column and the reason (a
  register of several bits, a non-Pauli gate, `measure` in the body).
- Docs: README (a dynamic-circuits section and table), python/README,
  DESIGN.md (the rewrite next to the feedback frames), benchmarks README.
- `benchmarks/bench_dynamic.py` and `results/dynamic.csv`.

**Why.** Next item 1. Dynamic circuits (mid-circuit measurement and
feed-forward) are what IBM's current hardware and tutorials push, and
almost every Clifford one corrects with Paulis: teleportation, resets
by measurement, the constant-depth GHZ and long-range CNOT preparations,
syndrome rounds. Before this change the Qiskit layer and the QASM reader
rejected every one of them, although `Instruction::Feedback` (0.1.17)
already samples them exactly at Stim's speed. A small, exact change that
moves a whole class of Qiskit workloads from "fails" to "far faster
than Aer"; the other Next items speed up paths that already work.

**Measured.**
- Correctness: `conditional_programs_match_their_literal_meaning` (60
  random OpenQASM 3 programs of Clifford gates, mid-circuit measurements
  and `if`s in every form) gives the exact distribution of the `if`s
  applied as written, branch by branch, to 1e-9, and 15 of them sample
  within 5σ on the stabilizer and state-vector backends;
  `conditional_paulis_become_feedback` pins the instructions;
  teleportation of |+i> reads 0 on the stabilizer backend. Python: 30
  random Qiskit dynamic circuits (registers, every condition form, `else`)
  within total variation 0.02 of a literal `Statevector` branch walk on
  the stabilizer backend and 0.05 on the state vector; six more through
  `transpile(optimization_level=3)`, `qasm3.dumps` read back, and
  `QevedoSampler`; teleportation through `transpile`; a 200-qubit GHZ reset
  by feedback. Mutations (polarity, the unconditional 0-body, `logic_not`,
  which body the condition selects) each fail tests.
- Speed (`bench_dynamic.py`, 4-vCPU VM, `backend.run` on the same
  circuit, defaults, best of 3, every result checked):

  | Circuit | Qubits | Shots | Qevedo | Aer 0.18.4 | Aer / Qevedo |
  |---|---|---|---|---|---|
  | teleport 50 | 50 | 1,000 / 10,000 | 0.0029 / 0.0124 s | 0.082 / 0.523 s | 28× / 42× |
  | teleport 200 | 200 | 1,000 / 10,000 | 0.0103 / 0.0277 s | 0.556 / 4.03 s | 54× / 146× |
  | ghz 25 | 49 | 1,000 / 10,000 | 0.0077 / 0.0166 s | 0.185 / 1.19 s | 24× / 72× |
  | ghz 100 | 199 | 1,000 / 10,000 | 0.101 / 0.119 s | 4.63 / 28.1 s | 46× / 238× |
  | repetition d=25, 10 rounds | 49 | 1,000 / 10,000 | 0.0093 / 0.0256 s | 0.380 / 2.45 s | 41× / 96× |
  | repetition d=50, 20 rounds | 99 | 1,000 / 10,000 | 0.0393 / 0.119 s | 2.29 / 19.6 s | 58× / 164× |

- No regression: the six example binaries' `.text` is byte-identical to
  0.1.17's at the same version; `from_qiskit` (one more name test per
  instruction) on QV 28 (4341 operations) and a 500-qubit GHZ: medians
  1.007 and 1.021 of the old converter over 40 interleaved rounds.

**Learned.** Writing an `if`/`else` of Paulis as "0-body always, product
on 1" makes every form (negations, `== 0`, `else`) one rule, and the
phase argument (a phase conditioned on a measured bit is unobservable) is
what makes products of Paulis safe. A literal branch-walking interpreter
in the test, independent of the rewrite, catches polarity mistakes that a
Stim-style comparison would not exercise.

**Next.** XOR conditions (`expr.bit_xor`) as one feedback per bit; Aer
noise models on Clifford circuits; Cirq and PennyLane devices.

## 2026-11-26 — Classical feedback: `CX rec[-1] q` in the stabilizer sampler and the Stim reader (0.1.17)

**What.**
- `Instruction::Feedback { pauli, qubit, clbit }` (`circuit.rs`, with a
  small `Pauli` enum and `Circuit::feedback`): the Pauli on `qubit` when
  classical bit `clbit` reads 1 at that point. Python:
  `Circuit.feedback("X", qubit, clbit)`; `instructions()` lists it as
  `feedback_x` / `feedback_y` / `feedback_z`.
- Stabilizer sampler (`stabilizer/mod.rs`): the reference shot applies
  the Pauli on its own result; a new `Step::Feedback` XORs each shot's
  flip bits (its record XOR the reference's, already written to the
  record) into the frame's X words (Z for Z, both for Y). No random draws
  are added, so circuits without feedback draw exactly as before.
  `Tableau::from_circuit` tracks its results and applies feedback too.
- State vector: the shot-by-shot path applies the Pauli when the bit is
  set. MPS and near-Clifford reject feedback with a clear error
  (`is_supported` is false, so `Auto` sends a non-Clifford circuit with
  feedback to the state vector).
- Stim reader (`stim.rs`): `CX`/`CNOT`/`ZCX`, `CY`/`ZCY` with the record
  first, `CZ`/`ZCZ` with it on either side, `XCZ`/`YCZ` with it second;
  mixed lines (`CX rec[-1] 2 0 1`) keep their qubit pairs as gates; `CZ`
  between two records does nothing; a record as the Pauli's target is an
  error, as in Stim ("record editing"). Inverted records (`M !q`,
  `MPAD 1`) become the Pauli unconditionally plus the feedback. Flipped
  records (`M(p)`, `MPP(p)`, `MX(p)`...) in a circuit with feedback copy Z
  of the measured qubit onto a scratch qubit (`CX q s`, `X_ERROR(p) s`,
  `M s`, `R s`, sharing the herald's extra qubit), because Stim's feedback
  reads the flipped record (checked: `M(0.2) 0; CX rec[-1] 1; M 1` gives
  equal results in every Stim shot) while the reader's flips are otherwise
  applied after the run. Circuits without feedback are built as before.
  Sweep bits (`sweep[k]`) parse and read 0, as in Stim's samplers given no
  sweep data.
- `to_stim` writes feedback as `CX rec[-k] q` (`CY`, `CZ`).

**Why.** Next item 8, and the last instructions of Stim's format the
reader rejected. Teleportation, measurement-based resets
(`M; CX rec[-1] q`), lattice-surgery byproduct corrections and
cultivation-style circuits use feedback; such files failed to load at
all. The near-Clifford samplers we compare against, Clifft
(arXiv:2604.27058) and SymFT (arXiv:2607.28600), both take
measurement-controlled Paulis. The change is exact, adds no random draws
to existing circuits, and can be proved against Stim and exact
distributions today.

**Measured.**
- Rust: `feedback_sampling_matches_exact_distribution` (48 random circuits,
  1-4 qubits, mid-circuit measurements into bits written twice or never,
  resets, 5-10 feedback Paulis each, noise on a third): stabilizer (50,000
  shots) and state vector (5,000) within 5σ of the distribution summed
  exactly over every outcome and error; teleportation of the six Pauli
  eigenstates is exact on both backends and in `Tableau::from_circuit`;
  the reader's tests pin every gate's side and Pauli, inversions, `MPAD`,
  sweep bits and the errors; flipped records fed back agree with the
  target in all 200,000 shots at rates 0.2 / 0.1 / 0.3 within 5σ; a
  round trip through `to_stim` samples the same counts for a seed.
  Mutations (no frame XOR; inversions ignored; flips after the run) each
  fail a test.
- Python against Stim: `test_feedback_matches_stim_on_random_circuits`
  (200 circuits, same affine outcome space and rates) and a repetition
  code reset by feedback after `M(0.05)` (detector, observable and joint
  rates at Stim's within 5σ, 200,000 shots). `benchmarks/compare_feedback_stim.py 600 2026`: 600 random
  circuits with 1001 controlled lines, flips, inversions, `MPAD`, `MPP`,
  sweep bits and noise: 0 differences (outcome sets and rates for the
  noiseless half; rates, every pair's XOR and detector rates for the
  noisy half, 20,000 shots each).
- Speed (4-vCPU VM, x86-64-v3, both at version 0.1.16): every example
  binary's `.text` changed (the new `Instruction` variant), so all 17
  cases of `compare_examples.py` ran, 9 rounds: medians 0.938-1.083,
  best-of 0.895-1.169 (`examples_before_after_feedback.csv`). With the
  feedback step moved out of line, the cases above 1.03 at 30 rounds: MPS
  random 0.993, MPS QFT 1.043 (then 0.973 over 120 rounds; A/A of the old
  build 0.994-0.995), near-Clifford 10,000 shots 0.984, stabilizer d = 21
  1.000 with and without noise; other stabilizer and Stim cases at 15
  rounds 0.986-1.015 (`examples_before_after_feedback_recheck.csv`).
  Feedback itself costs one pass over the target's frame words per line.

**Learned.** Probe Stim for each line's meaning before coding it: which
sides may be classical, that `CZ rec rec` is nothing, that feedback reads
the flipped record. A new enum variant changes every binary, so the full
timing pass is needed; recheck only the cases above 1.03, with an A/A run
for millisecond cases.

**Next.** `if_test` with Pauli bodies from Qiskit and `if (c[k]) x q;`
in the QASM 3 reader, both onto `Instruction::Feedback`; sweep data; then
the near-Clifford frames' row gathers.

## 2026-11-24 — The rest of Stim's instruction set in the reader (0.1.16)

**What.** `stim.rs` now reads every instruction of Stim 1.16 except
classically controlled gates and sweep bits:
- 25 more Clifford gates, each a short sequence of the simulator's own
  gates (`gate_sequence` now gives each step its qubits by position, so a
  pair gate can put one-qubit gates on either qubit or reverse a CX):
  `II`, `XCX`, `XCY`, `XCZ`, `YCX`, `YCY`, `YCZ` (controls in another
  basis), `CXSWAP`, `SWAPCX`, `CZSWAP`/`SWAPCZ`, `ISWAP`, `ISWAP_DAG`,
  `SQRT_XX`, `SQRT_YY`, `SQRT_ZZ` and their `_DAG`s
  (`CX (I ⊗ S^±1) CX` between basis changes), `H_NXY`, `H_NXZ`, `H_NYZ`
  and the negated cycles `C_NXYZ`, `C_XNYZ`, `C_XYNZ`, `C_NZYX`, `C_ZNYX`,
  `C_ZYNX`.
- `MXX`, `MYY`, `MZZ` (with `!` targets and flip probabilities) as
  two-factor products through the same code as `MPP`, now split into
  `products`, `on_product` and `measure_product`.
- `SPP` and `SPP_DAG`: an S or S† on the product's last qubit between
  `MPP`'s basis changes and CX ladder; `!` swaps S and S†.
- `HERALDED_ERASE(p)` and `HERALDED_PAULI_CHANNEL_1(pI, pX, pY, pZ)`: one
  extra qubit `h` after Stim's, and per target a correlated error with
  products `X_h I`, `X_h X`, `X_h Y`, `X_h Z` (at most one happens), then
  `h` measured into the herald's record and reset. Herald and Pauli are as
  correlated as in Stim, and nothing in the samplers changed.
- `I_ERROR`, `II_ERROR` (no effect) and instruction tags
  (`X_ERROR[leak](0.1) 0`).

**Why.** Next item 8. The previous six runs all sped up the noiseless or
noisy near-Clifford frames; meanwhile whole families of error-correction
circuits failed to load at all: erasure-qubit codes (heralds), lattice
surgery and pair-measurement codes (`MXX`/`MZZ`), and circuits compiled to
iSWAP- or `SQRT_XX`-native hardware. Each is exact, cheap to run on the
existing stabilizer sampler, and can be proved against Stim today.

**Measured.**
- Rust: each new gate's images of X and Z (and of X1, Z1) equal Stim's
  tableau (`stim.Tableau.from_named_gate`, Stim 1.16), also on a reversed,
  spread-out pair; `SPP`/`SPP_DAG` on 200 random products equal
  `(1 ± i)/2 I + (1 ∓ i)/2 P` up to phase; `MXX`/`MYY`/`MZZ` parse to the
  same circuit as the `MPP`s; heralded joint rates (herald, outcome) at
  200,000 shots within 5σ of the exact values. Mutations (XCY with CX,
  the herald product `XI` as `II`) fail those tests.
- Python against Stim: 300 random circuits of all the new gates, `SPP`,
  `SPP_DAG` and pair measurements give the same affine outcome space and
  per-bit rates as Stim's sampler; a 5-round repetition code on erasure
  qubits with `HERALDED_ERASE`, `HERALDED_PAULI_CHANNEL_1` and `MZZ(0.01)`
  fires each of its 35 detectors and the observable at Stim's rate
  (200,000 shots, within 5σ).
- Speed (4-vCPU VM). Only the reader changed. Callgrind on a temporary
  example parsing Stim's generated rotated surface code three times
  (x86-64-v3 builds): d = 21 165.7M → 165.0M instructions, d = 51
  2067.8M → 2058.4M (both −0.5%). Wall-clock, interleaved before/after
  wheels: `from_stim` at d = 51 medians 0.997 (10 rounds), d = 21 0.967
  median of 20 rounds × 60 calls; `sample_detectors` d = 21, 10,000
  shots, 0.965 (10 rounds), and 1.037 in a later batch where the
  unchanged sampler also read best-of 1.117, i.e. noise.
- A first version was slower: parsing d = 51 read medians 0.153 → 0.166
  s (6 rounds) because each two-qubit target allocated a `Vec` for its
  qubits and each line a `Vec` of steps; a stack array and constant step
  tables fixed it (see experiments.md, Didn't work).

**Learned.** Stim's own tableau API gives the conventions directly, and a
brute-force search found the one-qubit decompositions in seconds. Check
`aliases` too (`SWAPCZ`).

**Next.** Classically controlled Paulis (`CX rec[-1] q`) in the
stabilizer sampler; `to_stim` writing detectors; then back to the
near-Clifford frames' row gathers.

## 2026-11-22 — Allocations and bit gathers of the noiseless near-Clifford frames (0.1.15)

**What.** In the noiseless near-Clifford sampler's final measurements
(`sample_frames` in `nearclifford/mod.rs`) and the frame it reads
(`stabilizer/tableau.rs`):
- `Tableau::row_into` gathers a row of the column-major frame into the
  caller's buffers: the bits of 64 columns collect in two registers and are
  stored once, and the column table is sliced to exactly the words read, so
  the loop has no bounds check per load. `row` and `pull_back_z_bits` use
  it.
- `Tableau::pull_back` writes its first row straight into the result (the
  product with the identity has no phase), so a one-factor Pauli, every
  measurement and most rotations, takes one gather and no scratch.
- One `Classifier` and two word buffers (`Scratch`) per `sample_frames`
  branch, instead of five allocations per measurement;
  `Group::anticommutes_into` writes into a buffer (the noisy path keeps
  `anticommutes`).
- `Group::extract` plans each mask word once (`CompressPlan`) and reuses
  the plan over all ~300 columns: full words are copied, words with at most
  six chosen shots move them one by one, denser ones go through Hacker's
  Delight's `compress` (six shift-and-mask steps).
- `retire_plan` allocates its gate list once; `set_positions` walks set
  bits with `trailing_zeros` instead of testing 64 positions.

**Why.** Next items 1 and 2 of 2026-11-20, from that run's profile:
allocation (0.78e9), `extract` (1.22e9) and row gathers (0.67e9 plus those
inside the classification) were most of the 7.69e9 instructions at 20,000
shots. A search for newer methods (cultivation samplers SOFT, PFSR and
arXiv:2509.08658; 2026 CPU state-vector papers) found nothing that applies
to this backend today, and these changes keep every random draw, so they
can be proved exactly by counts digests.

**Measured** (4-vCPU Xeon VM, x86-64-v3 builds as the wheels).
- Callgrind, 100-qubit 24-T example, 20,000 shots, one thread: 7.69e9 →
  6.03e9 instructions (−21.6%); `retire_plan` 0.34e9 → 0.08e9.
- Counts digests (a temporary example, not committed): identical to 0.1.14
  on 84 cases (7 circuits including mid-circuit measurements, resets and
  130 qubits; 1, 777 and 10,000 shots; 1 and 4 threads; 2 seeds).
- `compare_examples.py`, 100-qubit 24-T example on 4 threads, total with
  gates, 60 interleaved rounds (`examples_before_after_recheck.csv`):
  medians 0.797 at 100,000 shots (0.875 → 0.718 s best), 0.914 at 10,000,
  0.984 at 1000.
- Other binaries: state vector, Pauli propagation, kernels and bandwidth
  byte-identical `.text`. Stabilizer, Stim detectors, MPS, shots: 15-round
  medians 0.941-1.026, except Stim detectors d = 21 at 1.077 (a 50 ms run
  timed to the millisecond), which read 1.000 over 60 rounds; shots and
  the 1000-shot case read 1.065 / 1.061 best-of over 15 and 0.984 / 0.984
  medians over 60.
- Noisy near-Clifford cases (`compare_noisy_builds.py`, 9 rounds, then 40
  for the 60- and 100-qubit cases): 40-round medians 0.924-1.030, best-of
  0.913-1.182 (the 1.182 is a 10 ms case whose median is 0.980).

**Learned.** Per-line callgrind counts showed the strided row gather at
about 13 instructions per column bit, two of them a bounds check that one
up-front slice removed. After the obvious buffers went, the remaining
allocations were in an unexpected place (`retire_plan`'s growing gate
list), found from callgrind's caller tree rather than guessed.

**Next.** Fewer row gathers (the measurement pulls back the `Z_q` the
classifier just gathered), skipping zero frame columns in
`anticommutes_into`, and one pass fewer per dense measurement.

## 2026-11-20 — Nothing shipped: buffer reuse and one-pass classification on the noiseless frames

**What was tried.** Two changes to the noiseless near-Clifford sampler
(`nearclifford/mod.rs`, `dense.rs`, `stabilizer/tableau.rs`), both built,
tested (the existing suite plus new unit tests) and measured, both
dropped. No commit touches code; this entry and `experiments.md` record
them.

1. **Next item 1, the page faults of fresh dense buffers.** Every
   retirement allocates its output; the 100-qubit 24-T example at 1000
   shots, one thread, took 148k minor faults against 65k at one shot.
   - A spare buffer per state (the replaced dense part, cleared and shrunk
     to the next output size; the outcome-0 side of a split keeps the
     parent's, clones get none): faults *rose* to 211k and sampling went
     0.509 → 0.571 s (10,000 shots 0.700 → 0.854 s). glibc raises its
     mmap threshold (up to 32 MB) only when `free` returns a mapped block;
     a `realloc` that shrinks one with `mremap` does not, so later
     allocations stayed fresh mappings.
   - The same without shrinking: 148k → 129k faults, times within noise,
     peak RSS 261 → 324 MB on one thread and 260 → 503 MB on four.
   - A pool shared by one run's tree (best fit, buffers below 128 KB left
     to malloc, freed with the last state): 148k → 82k faults. Over 10
     interleaved rounds, medians against 0.1.14: 1000 shots 0.868 (one
     thread) / 0.943 (four); 10,000 shots 0.942 / 0.921; 100,000 shots
     0.988 / 0.991. Peak RSS 324 MB on one thread and 444-464 MB on four.
     Fitting buffers to within 2× of the need and evicting the largest
     over a cap of the largest buffer: RSS 324 / 377-390 MB, but no gain
     (0.953-1.102); a cap of half: 0.975-1.059.

   The faults are at the top of the tree, where buffers are 32 MB or more
   (mapped by glibc whatever the threshold): each level writes as much as
   the root state, and a sibling subtree can only reuse those pages if they
   stay resident. The speed came from handing large buffers to small
   states, and paid for it in peak memory, which also lowers the largest
   state that fits.

2. **Next item 2, classifying the pending measurements.** Counters showed
   191,727 `next_measurement` calls and 475,048 classifications at 20,000
   shots (298,781 50/50, 176,267 dense, no fixed ones; the dense part never
   empties before the last measurement), about 2,800 instructions each
   (callgrind: 1.34e9 of 7.69e9). Classifying every qubit in one pass over
   the column-major frame (`Tableau::z_rows_touching`: OR of the dormant
   columns' x words and of the active columns' x|z words, over the words
   that hold the Z rows) picked the same measurements (a new test against
   one pull-back per qubit, in both frame layouts), but the pass reads
   2 × 3 × 100 words, three rows' worth, while the scan read 2.5 rows a
   call on average. `next_measurement` took 1.80e9, 1.45e9 and 1.64e9
   instructions over three versions; 100,000 shots ran 1.06× slower.

**Also ruled out.** Next item 14 (the shift overflow in `on_positions`
past 64 active qubits) matters only in debug builds: a wrapped shift sets
some bit, so it never turns a non-identity Pauli into the identity, and a
state with more than 64 active qubits cannot run anyway.

**Learned.** Before building a pass that answers many queries at once,
count the words it reads against the words the per-query path reads
times the queries it actually makes. For memory reuse, record peak RSS on
one and four threads next to the faults and times. `/usr/bin/time` is not
on the VM; `resource.getrusage(RUSAGE_CHILDREN)` from Python gives faults,
user and system time and peak RSS.

**Next.** Allocations per measurement (malloc, free and calloc are 0.78e9
of the 7.69e9 instructions at 20,000 shots), `Group::extract` (1.22e9),
and the row gathers of the column-major frame (`Tableau::row` 0.67e9 plus
those inside the classification).

## 2026-11-18 — Fixed costs of the noiseless near-Clifford frames (0.1.14)

**What.** In `nearclifford/mod.rs`, the final measurements of a noiseless
run (per-shot Pauli frames, `sample_frames`):
- `NearClifford::next_measurement` picks the next measurement (the first
  that acts on the dense part, else the first fixed one, else the first)
  and stops scanning at the first dense one. Both `sample_frames` and the
  tree before them (`branch`) used to classify every pending measurement
  before each one. A `Classifier` reads the pulled-back bits of `Z_q`
  (`Tableau::pull_back_z_bits`, no allocation) against a mask of the
  active qubits, and passes the kind on to `measure_shots`.
- A dense measurement pulls its Pauli back once: `dense_probability_one`
  and `collapse_dense` take the Pauli `measure_shots` already has, where
  the probability and each collapse pulled it back again.
- A split writes both outcomes' dense states in one pass
  (`Dense::retired_both`, the AVX2 kernel `retired_x_into` with two
  outputs, a one-pass Z-type gather; `NearClifford::split_dense`), where
  each child's collapse read the parent. The amplitudes are computed
  exactly as `retired` computes them.
- `Group` keeps its classical bits in one allocation, and `extract` skips
  columns that are zero over the group.
- Tests: `retiring_both_outcomes_matches_retiring_each` (bit-for-bit
  against two `retired` calls: every Pauli on 4-6 positions, and a
  15-position state through the parallel ranges). Giving the outcome-1
  state the outcome-0 X flag in `split_dense` fails
  `sampling_matches_exact_distribution`.
- `compare_examples.py` gained the 10,000- and 100,000-shot noiseless
  near-Clifford cases.

**Why.** Next item 2 suspected the noiseless `Group` of the bookkeeping
that 0.1.13 removed from the noisy path. Timers on the 100-qubit 24-T
example (10,000 shots, one thread, 1.45 s of sampling) showed that past a
few hundred shots the groups split down to single shots: 98,423 dense
measurements in 9,989 groups. The split's allocations were 0.16 s, but
classifying every pending measurement before each one was 0.44 s, and
the two collapses at each split 0.41 s (each reads the parent's dense
state; near the root that is 2^23 amplitudes). Callgrind on an x86-64-v3
build then showed the repeated pull-backs (rows gathered bit by bit from
the column-major frame) and the gathers of non-zero frame columns. All of
these keep the arithmetic and the draws, so they are exact by
construction and checked by digests. Our own fixes; no paper.

**Measured** (4-vCPU VM, binaries for x86-64-v3, both builds at version
0.1.14, `compare_examples.py`, 15 rounds, 4 threads, times including the
0.1 s of gates):
- Noiseless 100-qubit 24-T example: 0.279 → 0.233 s at 1000 shots
  (0.835 best-of, 0.843 median), 0.479 → 0.298 s at 10,000 (0.622,
  0.630), 1.599 → 0.817 s at 100,000 (0.511, 0.526).
- Same counts for the same seed as 0.1.13 on 84 cases (seven circuits of
  12-100 qubits, two with mid-circuit measurements and resets; 1, 777 and
  10,000 shots; 1 and 4 threads; two seeds).
- Other examples: `bench`, `stabilizer`, `pauliprop`, `kernels`, `l2`,
  `bandwidth` byte-identical `.text`; `shots` 0.964 best-of (0.989
  median; an earlier run's 1.109 read 1.007 / 0.996 over 40 rounds),
  `mps` 0.985 and 1.018 (1.004, 1.000).
- Noisy cases (`compare_noisy_builds.py`, 20 rounds): best-of
  0.934-1.188, medians 0.928-1.128 in no direction, on a VM whose A/A run
  read 0.770-1.434; the 60-qubit cases over 40 rounds 0.971-1.017
  best-of, 0.995-1.018 median. The noisy path's kernel keeps its source.
- Tests: `cargo test --release` (all suites), the library and
  near-Clifford suites also built for plain x86-64 (scalar kernels), and
  `pytest` (147) pass; fmt and clippy (Rust 1.100) clean.

**Learned.**
- The guess was wrong again, and differently: profile first (as the
  method lessons say), and count calls as well as time.
- A dropped variant: one generic kernel for both paths. It may have cost
  nothing, but the noisy readings were too noisy to tell, so the noisy
  path keeps its own function.
- Callgrind works on x86-64-v3 builds; it is the native AVX-512 build
  that valgrind cannot run.

**Next.** Page faults of fresh dense buffers (0.11 s of the 0.52 s at
1000 shots on one thread); the rest of the fixed costs at 100,000 shots
(frame prepends, row gathers, `extract`, malloc); one pass fewer per
dense measurement.

## 2026-11-16 — Shot-major rows for the noisy near-Clifford groups (0.1.13)

**What.**
- `nearclifford/noisy.rs`: `Shots` keeps one row of bits per shot slot:
  the sign register (one bit per check), then the classical bits, then
  scratch bits for resets in progress (as many as are ever open at once,
  counted from the program; one here). Classical bits used to be columns
  over the shots, `Vec<Vec<u64>>`, one vector per bit. A split now copies
  the leaving shots' rows into a new group and compacts the staying shots
  in place (`compact`), where it used to build both sides with
  `extract`, allocating a vector per classical bit for each and gathering
  every column bit by bit. Outcomes are written with `write` (a bit per
  live shot), `bits` reads any row bit (checks and scratch alike), and a
  reset's scratch column is a counter instead of a pushed vector.
- Test: `shot_rows_survive_splits_and_compaction` (random rows spanning
  word boundaries, flips, splits with and without compaction down to
  single shots, leaves checked against a reference). Skipping the in-place
  move in `compact` fails it and five exact-distribution tests in
  `tests/nearclifford.rs`.

**Why.** Next item 1 asked where the now error-independent ~0.17 s of the
100-qubit case goes, guessing the final measurements' halving tree and its
second expectation pass. Temporary timers per program step (10,000 shots,
one thread, p = 0) showed 111 of 134 ms in dense measurements, and inside
them 95 ms deciding and splitting, 15 ms retiring and 5 ms of
expectations over 57,580 events: the bookkeeping, not the kernels. The
final measurements split each 640-shot batch by outcome down to single
shots, and every split allocated about 200 small vectors (100 classical
bits, both sides). Removing that beats any kernel work: it is 2/3 of the
time, and the change is a data layout with the same draws, so it is exact
by construction and checkable by digests. Our own fix; no paper.

**Measured** (4-vCPU VM, wheels for x86-64-v3, both builds at version
0.1.13, `compare_noisy_builds.py`, 5 rounds):
- Noisy cases 0.222-0.596 of 0.1.12's time best-of (0.271-0.596 median):
  100 qubits p = 1e-3 0.149 → 0.033 s on one thread, 0.045 → 0.020 s on 4;
  200 qubits 0.198 → 0.057 s on one; 24 qubits 0.022 → 0.009 s on one.
  Sweep (100 qubits, one thread): 0.235 without errors, 0.265 at 1e-5,
  0.267 at 1e-4.
- Same counts for the same seed as 0.1.12 on 19 cases (24-200 qubits,
  1/777/10,000 shots, 1 and 4 threads, a circuit with mid-circuit resets),
  so the agreement with Clifft measured for 0.1.12 stands.
- Against Clifft 0.13 (`bench_noisy_nearclifford.py`): faster on all 10,
  by 1.17-16.1× (1.17× and 2.05× on 24 qubits, 4 threads and one; 10.7×
  on 100 qubits on one; 16.1× on 200 qubits on 4). Sweep: 4.4-7.9× on one
  thread (the first sweep case, p = 0, read 0.044 s in-process against
  0.026 s in the paired runs).
- One shot (`--shots 1`): 0.786-1.208 best-of in 5 rounds; the 24- and
  100-qubit cases over 20 rounds: best-of 0.934-1.134, medians
  0.952-1.023. Fixed costs unchanged.
- Noiseless: `bench`, `stabilizer`, `pauliprop`, `kernels`, `l2`,
  `bandwidth` byte-identical `.text`; `shots`, `mps` (two cases),
  `nearclifford` over 15 rounds: best-of 0.938-1.062, medians
  0.964-1.000; the 1.062 (`mps random`) over 40 rounds: 1.012 best-of,
  0.989 median.
- Tests: `cargo test --release` (all suites) and `pytest` (147) pass;
  fmt and clippy (Rust 1.100) clean.

**Learned.**
- Profile before choosing among guessed bottlenecks: the guess (kernel
  passes) was a seventh of the time; allocations were two thirds.
- A split-heavy algorithm should keep per-shot state shot-major: a split
  is then a row copy.

**Next.** The remaining noisy time is mostly dense kernels and leaves:
one pass fewer per dense measurement, or SymFT-style sampling of several
dense measurements at once for small groups; the same rows on the
noiseless `Group`; AVX-512 kernels.

## 2026-11-14 — No split where a rotation brings a new qubit into the dense part (0.1.12)

**What.**
- `nearclifford/noisy.rs`: at a rotation `exp(-iθ/2 P)` that first grows
  the dense part by a dormant qubit `d` (in `|0>`, with X or Y of `P` on
  it, which is why it joined), the shots whose sign register flips the
  angle no longer split off with a dense state of their own. `Z_d`
  anticommutes with `P` and fixes `|0>` on `d`, so
  `exp(+iθ/2 P) φ|0> = Z_d exp(-iθ/2 P) φ|0>`: the group rotates with the
  majority's sign and the minority XORs the row of `Z_d` into their
  registers. `compile` records `C Z_d C†` (new `Tableau::push_forward_z`,
  sharing a helper with `push_forward_x`) as a new kind of insertion after
  the rotation's check (`Op::Rotate { grown }`); `link` and `rows` number
  it and give it a row like the other insertions; `run` flips it instead
  of calling `split_off`.
- Tests: `errors_before_a_qubit_joins_the_dense_part_match_exact_distribution`
  (3 qubits starting in X/Y eigenstates, Pauli errors before each T and
  between later gates, three error rates up to 0.9 per site, against the
  exact distribution at 100,000 shots); the register unit test now also
  checks the new rows against frames carried one insertion at a time.
  With the row flip removed, this test and three existing exact-distribution
  tests fail.

**Why.** Next item 1 asked to profile what a split-off shot costs and
choose among a pass fewer per measurement, AVX-512 and fewer copies.
Reading `run` first showed that most splits need not happen at all: in the
benchmark circuits the peak number of active qubits equals the T count, so
nearly every rotation grows the dense part, and every error before it that
anticommutes with it split a shot off, after which that shot did all later
dense work alone. Removing the split removes that work outright, which
beats making it cheaper (kernels are already 2-4× faster than scalar; a
pass fewer per measurement saves a fraction of a pass). The identity is
exact, so nothing about the distributions changes. Clifft runs one shot
at a time and has no groups to keep together; this is our own extension of
its division of the state.

**Measured** (4-vCPU VM, wheels for x86-64-v3, paired runs,
`compare_noisy_builds.py`, 5 rounds):
- Noisy cases 0.285-0.704 of 0.1.11's time best-of (0.292-0.700 median):
  100 qubits p = 1e-3 0.614 → 0.180 s on one thread, 0.214 → 0.061 s on
  4; 60 qubits p = 1e-2 0.316 → 0.102 s on one thread; 200 qubits 0.551 →
  0.291 s. Sweep (100 qubits, one thread): 0.873 at 1e-5, 0.581 at 1e-4,
  0.969 at p = 0. The time is now nearly flat in p (0.167-0.177 s from 0
  to 1e-3).
- Against Clifft 0.13 (`bench_noisy_nearclifford.py`): Qevedo faster on 8
  of 10, by 1.40-6.35× (was slower on 8 of 10 by 1.15-1.94×); Clifft
  still 1.07× (4 threads) and 1.15× (one) faster on 24 qubits.
- One shot (`--shots 1`): 0.921-1.046 best-of; the 200-qubit case,
  median 1.048 in 5 rounds, read 1.011/1.012 median over 20.
- Agreement with Clifft at 200,000 shots: chi-square p 0.209, 0.896, 0.241;
  largest |z| 2.34 and 2.43 over 24 and 60 qubits.
- Noiseless: `bench`, `stabilizer`, `pauliprop`, `kernels`, `l2`,
  `bandwidth` have byte-identical `.text` (both builds at version 0.1.12);
  `shots`, `mps`, `nearclifford` over 15 interleaved rounds: medians
  1.014, 1.028, 0.958, 1.019.

**Learned.**
- Look for splits that an exact identity removes before speeding up the
  work a split causes: one `if` saved more than the AVX2 kernels did.
- The register unit test with 70 qubits panics in a debug build
  (`on_positions` shifts by ≥ 64 when the symbolic compile has more than
  64 active qubits); it passes in release, which is how the suite runs. Not
  caused by this change; noted in experiments.md.

**Next.** Profile the now error-independent 0.17 s of the 100-qubit case
(likely the final dense measurements' halving tree and its second
expectation pass), then AVX-512 kernels; extend the no-split identity to
rotations on qubits already in the dense part where a stabilizer of the
group's state is known.

## 2026-11-12 — Sign registers instead of Pauli frames on the noisy near-Clifford path (0.1.11)

**What.**
- `nearclifford/noisy.rs`: a shot no longer carries a Pauli frame (x and z
  words over every virtual qubit, conjugated by every gathering, collapse
  and retire Clifford). A frame is only ever asked whether it anticommutes
  with a *check* (the virtual Pauli of a rotation, which picks the sign of
  its angle, or of a measurement, which flips its outcome), and it is a
  product of *insertions* at known steps (errors, the `X_d` of a 50/50
  outcome 1, the X on a retired qubit reading 1, a reset's fix), of which
  only whether each happens depends on the shot. Everything in between is
  the same in every shot and linear, so each insertion flips a fixed set
  of checks, its row. `link` turns the compiled program (`Op`) into one on
  sign registers (`Act`): a shot (`Shots`) keeps one bit per check, an
  error XORs its row (a few words), a check reads one bit per shot. This is
  how Clifft (Chase & Labib, arXiv:2604.27058) keeps sign bits of its
  expressions; Next item 1 of the last run.
- `rows` finds the rows in the physical picture, where a Pauli in the frame
  changes only with the physical Clifford gates (the prepended Cliffords
  are absorbed by `C P C†`), an error is a one-qubit Pauli and a
  measurement's check is `Z_q`. It walks the program backwards with one
  slot per check (212 on the 200-qubit benchmark circuit, against 29,000
  insertions), conjugating the checks back through the physical gates; an
  `X_q` error's row is the slots with Z on `q`. `compile` records the
  physical gates and Paulis next to the virtual ones and no longer pulls
  back two dense virtual images per noisy qubit (the tests still do, for
  their reference). `Tableau::push_forward_x` gives `C X_v C†` for the two
  insertions that are virtual by nature.
- The random draws are unchanged, so the counts for a seed are the same as
  0.1.10's (digests of five circuits identical; the Clifft agreement file
  unchanged to the digit).
- Tests: `sign_registers_match_frames_one_insertion_at_a_time` (random
  Clifford+T circuits of 5, 9 and 70 qubits with every kind of step:
  each insertion's row against a frame of its own carried the old way,
  step by step). Breaking the reverse order of the gates, dropping the
  collapse Cliffords (in the first version) or swapping two rows in
  `push_forward_x` each fails it; the exact-distribution tests failed too
  on the two of these run against them.
- `compare_noisy_builds.py --shots N` (best of 15 below 1000 shots), to
  see per-run costs.

**Why.** After 0.1.10 the frame work was half of the noisy time
(conjugations 0.28 s + frame measurements 0.41 s of about 1.4 s on the
100-qubit case), and Clifft, which keeps sign registers, was 1.6–3.4×
faster on 9 of 10 cases. It is a published technique we lacked, it could be
verified end to end (same counts for the same seed), and it removes work
rather than speeding it up.

**Measured** (4-vCPU VM, x86-64-v3 wheels for both builds).
- Before/after, 5 interleaved rounds (`results/noisy_nearclifford_before_after.csv`):
  0.24–0.77 best-of on the noisy cases (200 qubits 2.03 → 0.49 s on one
  thread, 0.59 → 0.17 s on four; 100 qubits 1.06 → 0.54 s), 0.76 without
  errors. One shot (`..._1shot.csv`): 0.64–0.78 on the noisy cases, 1.02 on
  the circuit without errors (6 ms).
- Against Clifft 0.13 (`results/noisy_nearclifford.csv`): Clifft faster on
  8 of 10 by 1.15–1.94× (was 9 of 10 by 1.6–3.4×); Qevedo 4.1× faster at
  200 qubits on 4 threads (0.20 s against 0.81 s) and 1.76× on one. Sweep,
  100 qubits, one thread, p = 0 / 1e-5 / 1e-4 / 1e-3: 0.163 / 0.190 / 0.277
  / 0.564 s against Clifft's 0.230 / 0.324 / 0.422 / 0.356 s.
- Rust examples (`results/examples_before_after*.csv`): `bench`,
  `pauliprop`, `stabilizer` byte-identical `.text` to 0.1.10 built with the
  bumped version; the changed binaries over 60 rounds: medians 0.981–1.036,
  and the 1.036 (`mps qft 100`) read 1.000 in another 60 rounds.
- `cargo test --release` (native and `-C target-cpu=x86-64`), clippy in
  both, pytest 147 passed.

**Learned.**
- The first version carried the virtual images of the insertions forwards
  (one slot per insertion). Same rows, 0.25–0.93 at 10,000 shots, but 18–30
  ms of fixed cost at 200 qubits and the dense pull-backs in `compile`:
  one shot took 1.04–1.56× 0.1.10's time. Skipping not-yet-inserted slots,
  a block transpose, parallel chunks and virtual checks carried backwards
  did not fix it; the physical picture did.
- A version bump alone changes every binary's `.text` (symbol hashes);
  compare against the old sources with the version bumped.
- 3–4% medians on unchanged hot code (`shots`, `mps`) came and went
  between 60-round runs.

**Next.**
1. What a split-off shot still costs (its own dense state): profile first.
2. One pass fewer per dense measurement.
3. AVX-512 dense kernels behind runtime detection.

## 2026-11-10 — AVX2 dense kernels on the near-Clifford backend (0.1.10)

**What.**
- `nearclifford/dense/avx2.rs` (new, built where AVX2 and FMA are enabled
  at compile time, as in the x86-64-v3 wheels): `expectation`, `rotate`
  and `retired_x`, the X-type case of `Dense::retired`, two amplitudes
  per 256-bit register as they lie in memory. With `x` split into bit 0
  and the rest (`xh`), the partners of the register at `i` are the
  register at `i ^ xh`, swapped when `x` has bit 0, so every Pauli reads
  whole registers. That matters: positions follow activation order, and
  in the 100-qubit benchmark 6 of 14 measured Paulis and 4 of 14 rotation
  Paulis have an X part at position 0, where a "contiguous below the
  lowest X bit" blocking would fall back to one amplitude at a time.
  Signs come from a per-call table of the low bits and one population
  count per block of 16, applied as sign-bit XORs. The expectation visits
  each pair once and keeps only the product its phase needs.
- `Dense::rotate`, `expectation` and `retired` dispatch to them for states
  of 32 or more amplitudes, over parallel ranges for large states (the
  same thresholds as before). The scalar loops remain for other builds
  (ARM wheels) and small states, and are the reference in the tests;
  their serial sums keep four accumulators.
- Tests: `vectorized_kernels_match_the_scalar_ones` (every Pauli with
  both signs on 5 and 6 positions, then Paulis with X parts from each of
  positions 0-3 on 15, through the parallel ranges);
  `retiring_a_large_state_matches_the_gather`; the one-pass retirement
  test now runs every Pauli on 4, 5 and 6 positions against the
  projection, gates and shrink. Three mutations of the kernels (the j = 0
  sign table's lanes, the pair-visit factor of 2, the partner register's
  swap-back) each fail a test.
- `compare_noisy_builds.py --qubits N`, to recheck short cases.

**Why.** Item 2 of Next, chosen over item 1 (sign registers) after
profiling 0.1.9 on the 100-qubit, 14-T, p = 10⁻³ circuit on one thread
(temporary timers per step kind): dense measurements took 0.90-1.0 s and
rotations 0.55 s of about 2.3 s, conjugating the frames and frame
measurements together 0.7 s. The dense work ran at 1.35 ns per amplitude
(expectation) and 2.4 ns per output amplitude (retirement) on a state that
sits in the cache, so it was compute-bound, and a smaller, self-contained
change could take most of it. The cause of the slow expectation was the
sum: one floating-point accumulator costs 2.1 ns per term (the adder's
latency), eight cost 0.3.

**Measured** (4-vCPU Xeon VM, wheels built for x86-64-v3 like the
release).
- Kernels, 2^14 amplitudes, best of 30 × 100 calls (temporary example, not
  kept), ns per amplitude, before → after: expectation 0.87-1.08 →
  0.22-0.43; rotation 1.23-1.41 → 0.38-0.47; X-type retirement 1.31-1.37
  → 0.32-0.43 per input amplitude (Z-type retirement, a copy, unchanged).
- Noisy cases, 0.1.9 against this build, 5 interleaved rounds
  (`results/noisy_nearclifford_before_after.csv`): best-of ratio 0.60-0.91
  on the noisy cases (median paired 0.65-0.91), 0.95 without errors. 100
  qubits, p = 10⁻³: 1.71 → 1.21 s on one thread, 0.52 → 0.31 s on four. The
  24-qubit case on 4 threads (22 ms) read 1.06 best-of, 0.89 median; 25
  rounds of both 24-qubit cases (`..._recheck.csv`): 0.87 and 0.90 best-of.
- Against Clifft 0.13 (`results/noisy_nearclifford.csv`): Clifft faster on
  9 of 10 cases by 1.6-3.4× (was 1.8-4.9×); Qevedo 1.10× faster at 200
  qubits on 4 threads (the 0.1.9 run had 1.23×; the 200-qubit case gained
  least, 0.90 before/after, as its peak is 12 active qubits). Sweep, 100
  qubits, one thread, p = 0 / 10⁻⁵ / 10⁻⁴ / 10⁻³: 0.217 / 0.292 / 0.417 /
  1.191 s against Clifft's 0.217 / 0.352 / 0.339 / 0.409 s (0.1.9: 0.217 /
  0.304 / 0.565 / 1.651 s).
- Same counts: the agreement file is unchanged to the digit (same seeds,
  same samples), and six circuits (four noiseless, two noisy) give
  identical counts digests in both builds for seed 7.
- Rust examples, 9 rounds (`results/examples_before_after.csv`): the
  near-Clifford example 0.44 → 0.30 s (0.686 best-of, 0.782 median); the
  `bench`, `stabilizer` and `pauliprop` binaries have byte-identical
  `.text`, so their medians (up to 1.061) are the VM's noise; `shots`
  1.010 and `mps` 0.977 / 1.000, the binaries that changed.
- Profile after (same timers): dense measurements 0.37 s, rotations 0.31
  s, conjugations 0.28 s, frame measurements 0.41 s of about 1.4 s: the
  frame work is now half the time.
- `cargo test --release` passes with AVX2 (native) and without
  (`-C target-cpu=x86-64`, the scalar path); clippy is clean in both;
  pytest 147 passed.

**Learned.**
- A scalar rewrite (blocked signs from a table, unchecked indexing, four
  accumulators) gave only 1.3-1.7×; with contiguous or XOR-scrambled
  partner loads equally fast, the loops were at scalar throughput.
- Per-register population counts for the signs held the first AVX2
  retirement at 0.64-0.66 ns per input amplitude on most Paulis; a table
  per call and one count per block of 16 brought it to 0.32-0.48.
- Summing both `Re` and `Im` products over all amplitudes (the full sum)
  took 0.42-0.47 ns per amplitude; visiting pairs once with the one product
  the phase needs, 0.22-0.35 (0.43 with `xh = 0`, which has no pairs).
- Forcing the dense kernels serial inside each batch (no nested rayon)
  changed nothing measurable (2.41 s against 2.28 s, within noise).
- The VM's timing noise in a microbenchmark is ±50% between runs; best of
  30 interleaved repetitions was stable to a few percent.

**Release.** 0.1.9 never reached PyPI (its release job hit an HTTP 504),
so 0.1.10 carries both 0.1.9's program-per-group rewrite and these kernels.

**Next.**
1. Sign registers instead of frame words (now half of the noisy time).
2. AVX-512 kernels behind runtime detection (Clifft's are AVX-512), or the
   expectation of the next dense measurement accumulated during the
   retirement that precedes it (one pass fewer per measurement).
3. Stim's format with `T` / `T_DAG` on the near-Clifford backend.

## 2026-11-08 — Noisy near-Clifford: one group at a time through a compiled program (0.1.9)

**What.**
- `nearclifford/noisy.rs` is rewritten. `compile` walks the rest of the
  circuit once with a symbolic state, since nothing that happens to the
  shared frame `C` depends on a shot, and writes a program of steps on the
  shots' Pauli frames and dense parts only: Cliffords to conjugate the
  frames, rotations (Pauli on positions, angle, the virtual Pauli whose
  anticommutation flips the sign), fixed / 50-50 / dense measurements
  with their collapse or retire Cliffords, resets, and noise runs with the
  images `C† X_q C`, `C† Z_q C` of every site. `run` takes one group at a
  time through the whole program, depth first; a split pushes the other
  part on a stack with its decision (sign or outcome) already made. The
  Clifford work is now done once per run, not once per batch.
- Consecutive noise channels of the same probability form one run of
  sites, and a shot draws one geometric gap per error across the run (the
  benchmark circuits have a channel after every gate: about 6,000 per
  circuit, mostly between Clifford gates, which the program does not
  contain).
- `Dense::retired`: the projection of a dense measurement, the Cliffords
  that turn the measured Pauli into Z on one position (applied as `G†`),
  the X for a qubit reading 1 and the removal of that qubit, as one gather
  into the half-size state. Every gate of `retire_plan` before its last H
  fixes the indices with the target bit clear, so the new amplitude is
  `(φ(a0) + λ c(a0 ^ x) φ(a0 ^ x)) / √(2 prob)` (Z-type: one amplitude of
  `φ` over `√prob`). Used by the noisy path, by `NearClifford::collapse`
  (the noiseless measurement tree and final-measurement frames) and so by
  every dense measurement. The frame still takes the plan's Cliffords one
  by one. The old `project`, `apply`, `shrink` are kept as the test-only
  reference.
- `rotate` and `expectation` visit only the indices they write (inserting
  the pair bit), and write the Pauli's coefficient as a fixed phase times
  `(-1)^{|z & i|}`, with `sign(i ^ x) = sign(i) sign(x)`, so the
  expectation is a sum of real products.
- Tests: `retiring_in_one_pass_matches_the_gates_one_by_one` (every
  Pauli on 4 positions, both eigenvalues, against project + gates + X +
  shrink); `noise_after_every_gate_matches_the_exact_distribution`
  (channels of one probability after every gate, of five kinds, so runs
  of sites, against the exact distribution; replacing the site lookup by
  the first site makes it fail at once).
- `benchmarks/compare_noisy_builds.py`: the noisy cases of two builds,
  interleaved, from two Python environments.

**Why.** Item 1 of Next. Profiling the 0.1.8 path (100 qubits, 14 T,
p = 10⁻³, one thread, timers per operation kind) showed 80% of the time in
measurements, almost all of it the final dense measurements: per group, an
expectation pass, a projection pass, up to two passes per Clifford of the
retire plan and a shrink. After fusing those, the remaining dense work
still ran at 4-10 ns per amplitude: lockstep execution streamed every
group's dense part (439 groups of 2^14 amplitudes per 640-shot batch,
112 MB) through memory for every operation. Run one group at a time, a
256 KB state stays in cache. This is Clifft's per-shot execution (Chase &
Labib, arXiv:2604.27058), kept with Qevedo's sharing of `φ` between shots
that no error has told apart.

**Measured** (4-vCPU Xeon VM).
- Before and after, 5 interleaved rounds (`results/noisy_nearclifford_before_after.csv`):
  every noisy case 1.7-4.1× faster (after/before best-of 0.250-0.587).
  100 qubits, p = 10⁻³: 6.20 → 1.55 s on one thread, 1.66 → 0.43 s on 4;
  200 qubits: 4.24 → 2.25 s and 1.12 → 0.63 s; without errors 0.31 → 0.22 s.
- Against Clifft 0.13 (`results/noisy_nearclifford.csv`): Clifft is
  still faster on 9 of 10 cases, by 1.8-4.9× (was 3.4-17.8×); at 200
  qubits on 4 threads Qevedo is 1.23× faster (0.643 s against 0.789 s).
  Sweep, 100 qubits, one thread: 0.217 / 0.304 / 0.565 / 1.651 s at p = 0,
  10⁻⁵, 10⁻⁴, 10⁻³ against Clifft's 0.213 / 0.354 / 0.347 / 0.357 s.
- Agreement with Clifft, 200,000 shots: chi-square p = 0.506, 0.999,
  0.287; per-qubit max |z| 1.67 and 2.30 on 24 and 60 qubits. Mean z² on
  the 6-qubit and 8-qubit p = 0.05 circuits was 1.78 and 2.11 (it was
  1.64 for the latter in 0.1.8, against the same Clifft sample), so both
  were rerun at 10⁶ shots with three seeds each on both sides: mean z²
  0.76 / 2.19 / 0.71 and 0.73 / 0.83 / 1.88, chi-square p 0.398 / 0.520 /
  0.391 and 0.460 / 0.286 / 0.021: consistent with agreement (one of six
  p-values below 0.05), and the exact-distribution tests pass.
- Noiseless: the same counts as the 0.1.8 wheel for the same seed (four
  random Clifford+T circuits, 5000 shots each, identical digests). The
  `nearclifford` example (100 qubits, 24 T, 1000 shots) took 0.41 s against
  1.86 s (`compare_examples.py`, 9 rounds, median ratio 0.224). All other
  example medians are at most 1.030 (statevector QFT 26 f32, code this
  change does not touch); rerun with 25 rounds, the four above 1.02 are at
  most 1.023 (`results/examples_before_after*.csv`).

**Learned.**
- Fusing the measurement alone halved the time (8.5 → 4.3 s per run of the
  profiling circuit, the 100-qubit case built in a temporary Rust example,
  not kept); making the kernels branch-free on top of it did
  nothing measurable (3.8 s): the loops were waiting on memory, not
  arithmetic. Only after the depth-first rewrite did per-element work
  matter again.
- A `&dyn Fn` per element in the kernels (to share the parallel and serial
  loops) made them slower than before; generic helpers fixed it.
- A fresh `Vec` per dense measurement above 128 KB comes from `mmap` and
  pays page faults each time; one reused buffer per batch avoids it.

**Release.** `Release 0.1.9` (297db10) is on master and its CI passed,
but the Release workflow (run 42467315708) failed in one job: the macOS
arm64 wheel could not download maturin (HTTP 504 from GitHub, three
tries). Every other wheel, the sdist and the checks passed; publishing was
skipped, so 0.1.9 is not on PyPI and qevedo.com was left unchanged.
Re-running the failed jobs of that run should publish it.

**Next.**
1. Per-shot sign registers instead of frame words: for each rotation and
   measurement, the parity of the errors that flip it, precomputed per
   noise site (Clifft's expression registers), so a split-off shot does
   O(errors) frame work instead of conjugating words over all virtual
   qubits (frame measurements and conjugation are ~25% of the time now).
2. SIMD dense kernels (rotation, expectation, `retired`); and keep the
   outcome probability in the stack entry so a split-off group does not
   recompute the expectation.
3. Stim's format on the near-Clifford backend (`T`, `T_DAG`, Clifft's
   rotation gates, detection events).

## 2026-11-06 — Pauli noise on the near-Clifford backend (0.1.8)

0.1.7 was never published: CI's newer clippy (Rust 1.99, against 1.97
here) rejected a `drain(..).collect()` in `noisy.rs`, so the Release
workflow stopped before building wheels. The fix (`mem::take`) is the
only code change in 0.1.8; it touches the noisy path only.

**What.**
- The near-Clifford backend samples every channel of `qvd::Noise`, so
  noisy circuits that are not Clifford run (before, every backend refused
  them). `Backend::Auto` sends them there when at most 28 qubits are ever
  active. New module `src/nearclifford/noisy.rs`.
- Each shot is in the state `C P_s (φ_g ⊗ |0...0>)`, after Clifft (Chase &
  Labib, arXiv:2604.27058): the Clifford frame `C` shared by a batch of
  shots, the dense part `φ_g` by a group, a Pauli frame `P_s` per shot.
  Errors multiply `C† E C` into `P_s` (geometric gaps between errors, as in
  the stabilizer sampler). A rotation acts on `φ_g` as `exp(+iθ/2 P')` in
  the shots whose frame anticommutes with `P'`, so a group splits there;
  a dense measurement with both outcomes splits it too. The X that
  retiring a qubit would prepend to `C` for outcome 1 goes into the shots'
  frames instead, so all groups of a batch share `C` and advance in
  lockstep: each Clifford, gathering and retirement is done once per batch.
  Mid-circuit measurements and resets work on this path.
- The noiseless final-measurement sampler now uses the same `Group` type
  (frames, records, an alive mask, `split_off`). Its counts are identical
  to 0.1.5's and 0.1.6's for the same seed (checked against the 0.1.5
  wheel; 0.1.6 changed only the Python layer).
  `retire_plan` and `virtual_pair` were pulled out of `NearClifford`.
- `Noise::error` picks a channel's error for a draw (the readable form of
  the stabilizer sampler's inlined loop).
- Tests: noisy non-Clifford circuits with every channel, mid-circuit
  measurement and reset, against the exact distribution summed over every
  error; 300 small circuits on the noisy path with measurements and resets
  against exact branching; a 150-qubit circuit with known flip rates;
  reproducibility across thread counts; automatic selection. The test
  helper `random_noise` moved to `tests/common`. Two tests that asserted
  the old refusal (`noise_needs_the_stabilizer_backend`, and the Python
  `test_noise_errors_and_stim_text`) now assert that the near-Clifford
  backend runs noise and the state vector and MPS still refuse it.
- `benchmarks/bench_noisy_nearclifford.py` against Clifft 0.13.

**Why.** Every previous log named this first (noisy magic-state circuits:
cultivation, distillation, injection, whose study is what Clifft, SOFT and
Tsim were built for), and the simulator's frames were already per shot for the final
measurements. It is exact and could be verified end to end today. The
other candidates (`MXX`/`MYY`/`MZZ`, `SPP`, heralded errors; detectors
without keeping every record) widen formats or save memory on what
already runs; this runs a class of circuits nothing in the simulator could.

**Measured** (4-vCPU Xeon VM, 2.1 GHz).
- Against Clifft, 10,000 shots of random Clifford+T circuits with
  depolarizing noise (`results/noisy_nearclifford.csv`): **Clifft is faster
  on every case**, 3.4-17.8×; at 200 qubits 1.5× on 4 threads (Qevedo 1.25 s,
  Clifft 0.82 s) and 5.1× on one. Without errors the two are close (100
  qubits, 14 T: 0.33 s against 0.23 s); Qevedo's time grows with the shots
  errors split off (6.73 s at p = 10⁻³), Clifft's does not (0.33-0.35 s)
  (`results/noisy_nearclifford_sweep.csv`).
- Agreement with Clifft, 200,000 shots: chi-square p-values 0.385, 0.893,
  0.861 on the whole distributions of 6- and 8-qubit circuits; per-qubit
  rates on 24 and 60 qubits, largest |z| 1.79 and 3.33, mean z² 0.84 and
  0.93.
- No regression: `compare_examples.py`, 0.1.5 (the Rust core of 0.1.6)
  against this build, 9
  rounds, then 25 for the six cases with a ratio above 1.03
  (`results/examples_before_after*.csv`). Every median paired ratio in the
  rerun is at most 1.026; best-of 1.032 (near-Clifford, 100 qubits) and
  1.030 (stabilizer d = 51).

**Learned.**
- The first build of this made the noiseless 100-qubit near-Clifford
  example 5-9% slower with identical counts and identical instruction
  counts in every hot function (callgrind); built for AVX2 it was 5%
  faster. Fat LTO with one codegen unit places code globally, and the new
  noise code moved the dense kernels. Marking the noise path `#[cold]` and
  `#[inline(never)]` brought it back, as `Frames::noise` is kept out of
  line in the stabilizer sampler. Comparisons of this kind need paired,
  randomly ordered runs: this VM drifted by ±10% between batches.
- A first version gave every group its own copy of `C`. Sharing `C` made
  the 200-qubit case 2.8× faster on 4 threads but the 60- and 100-qubit
  ones 14-40% slower (every operation sweeps all groups' frames); summed,
  15.2 s against 22.7 s on one thread. Neither is near Clifft once errors
  split the shots: the cost is per split-off shot (a copy of `φ`, frame
  words, a sweep per operation).
- A bug in the first lockstep version (each shot's flips for a 50/50
  measurement taken after the collapse had conjugated the frames) passed
  33 of the 40 exact-distribution cases; the targeted test with 300 small
  circuits catches it at once.

**Next.**
1. A per-shot path for the noisy near-Clifford backend once errors have
   split a shot off: run such shots one at a time through the operations
   precompiled once for the batch (the pulled-back Paulis, retire plans
   and error images), with only `φ` and `P_s` per shot, as Clifft does.
   Sampling the final measurements of each group in one pass over its `φ`
   (diagonalize the commuting measured Paulis, then draw basis states)
   would cut the per-shot dense work further.
2. Read Stim's format (with `T`, `T_DAG` and the rotation gates Clifft
   adds) and return detection events on the near-Clifford backend, so
   magic-state cultivation circuits run directly.
3. `MXX`/`MYY`/`MZZ`, `SPP` and heralded errors in the Stim reader, and
   `to_stim` writing detectors and observables.

## 2026-11-06 — Qiskit backend and primitives (0.1.6)

**What.** `python/python/qevedo/simulator/qiskit.py`, a new module:
- `from_qiskit(QuantumCircuit)`: every standard Qiskit gate. The 37 that the
  simulator knows by name are read directly, the others (`ecr`, `iswap`, `ryy`,
  `rzx`, `xx_plus_yy`, ...) as their exact matrices (up to 4 qubits), and
  anything else (QFT, MCX, `UnitaryGate`, `PauliEvolutionGate`, custom
  gates) through its definitions. `box` is inlined. Control flow and
  unbound parameters are rejected. The global phase is tracked so state
  vectors equal Qiskit's exactly.
- `QevedoSimulator` (`BackendV2`): a target of all standard gates with no
  coupling map (1024 qubits by default), Aer-like options (`method` takes
  Aer's names too), `memory`, register-formatted counts, and the method
  that ran in each result's metadata. Qiskit's `BackendSamplerV2` and
  `BackendEstimatorV2` work on it.
- `QevedoSampler` (`SamplerV2`): one `BitArray` per register, with
  mid-circuit measurements and resets (Qiskit's reference sampler rejects
  both). The simulator returns counts, so the shots are put in a seeded random order:
  for independent shots this has the same distribution as the order they
  were drawn in.
- `QevedoEstimator` (`EstimatorV2`): exact on the state vector up to 24
  qubits (one simulation per parameter set for all observables), Pauli
  propagation beyond that, with the dropped one-norm in
  `data.truncated_one_norm`. Gates the simulator stores as multi-qubit matrices
  go through their definitions for propagation.
- `run`, `statevector` and `expectation` accept a `QuantumCircuit`.
- New `[qiskit]` extra; Qiskit added to `[test]` so CI runs
  `tests/test_qiskit.py`.

**Why.** Roadmap item 5 in the workspace plan (the simulator as a Qiskit backend),
which is the way most users would try a simulator.

**Measured** (i9-14900K, 32 threads, shared with other jobs;
`benchmarks/bench_qiskit.py`, best of 3, through Qiskit's interfaces on
both sides). With `backend.run`, 1000 shots: Quantum Volume 20 / 24 / 26 /
28 took 0.041 / 0.264 / 1.23 / 5.91 s against Aer's 1.31 / 3.36 / 10.4 /
39.0 s (32x / 13x / 8.5x / 6.6x). QFT 24 / 28 was 20x / 8.0x faster.
Converting the circuit takes 3–12 ms. A 500-qubit Clifford circuit with 10k
shots took 0.023 s against 80 s for Aer's stabilizer method, which
simulates every shot again. With the estimator on QV 16 / 20 / 22 and 50
Pauli observables: 30x / 16x / 5.5x faster than Aer's `EstimatorV2`, with
values within 6e-17. Tests: every standard gate against `Statevector`
(phase included) on both the state-vector and propagation paths, plus
composite gates, distributions, registers, memory, seeds and broadcasting.
They pass on Qiskit 2.5.2 and 2.0.3.

**Next.**
1. Aer noise models (at least Pauli errors on Clifford circuits, into
   the simulator's channels).
2. Classical control flow (`if_test`) on the backends that already
   measure mid-circuit.
3. Cirq and PennyLane devices.

## 2026-11-04 — Pauli product measurements, PAULI_CHANNEL_2 and correlated errors (0.1.5)

**What.**
- The Stim reader takes `MPP` (products such as `X0*!Y1*Z2`, several per
  line, with a flip probability `MPP(p)`). Each product becomes the
  rotations of `MX`/`MY`, a CX ladder onto its last qubit, a Z
  measurement and the same gates undone (`Builder::mpp`). The tableau and
  the frame loop are unchanged.
- Two new channels in `qvd::Noise`: `Pauli2` (`PAULI_CHANNEL_2`, boxed)
  and `Correlated` (Pauli products with probabilities). The reader merges
  `E` and the `ELSE_CORRELATED_ERROR` lines after it (annotations may
  come between) into one `Correlated` over the union of their qubits,
  with unconditional probabilities `p_i ∏_{j<i}(1 − p_j)`. `to_stim`
  writes it back as the chain, and `PAULI_CHANNEL_2` under its own name.
  `Frames::weighted_error` (out of line) picks a Pauli for both; the
  common channels' loop did not change. `Noise::check` and
  `Noise::probabilities` replace the copies of that validation in the
  circuit builder and the bindings. `Noise` is no longer `Copy`.
- `Circuit::pauli_channel_2` in Rust and Python.
- Tests: `MPP` against the reference state vector on 200 random Clifford
  circuits, a Bell pair, flips and inversions; `PAULI_CHANNEL_2`'s order;
  ELSE chain rates; round trips through `to_stim`; reader errors. The
  exact-distribution tests (summed over every error) now draw `Pauli2`
  and `Correlated` channels too, and the rate test has a case for each.
  Python: 300 random `MPP` circuits against Stim (same affine space of
  outcomes, same per-bit rates); a toric code with all three features,
  detector by detector against Stim, and silent without noise.
- `benchmarks/bench_mpp.py` (`results/mpp*.csv`) and
  `benchmarks/compare_examples.py` (`results/examples_before_after*.csv`).

**Why.** Item 2 of the previous entry's list. These were the
instructions most likely to stop a Stim file in Qevedo's reader. `MPP` is
how Floquet codes (the honeycomb code), lattice surgery and
measurement-only surface and toric codes are written. `PAULI_CHANNEL_2`
and correlated errors are how calibrated, Pauli-twirled hardware noise
models arrive. A search of recent stabilizer-simulation work (QuaSARQ,
arXiv:2603.14641; Sdim, arXiv:2511.12777; STABSim, arXiv:2507.03092)
found no new sampling method that beats reference-plus-frames on CPUs.
So making more real circuits run, each checked exactly against Stim and
a state vector, was the most valuable change that could be verified end
to end today. Item 1 (noise on near-Clifford frames) serves fewer users.

**Measured** (4-vCPU Xeon VM at 2.1 GHz, complete runs of both scripts).
Toric-code memory with `MPP(p)`, `PAULI_CHANNEL_2` and E/ELSE chains,
p = 0.001, 10,000 shots of detection events: L = 10 / 20 / 30, Qevedo on 4
vCPUs 0.021 / 0.162 / 0.787 s, on 1 thread 0.019 / 0.173 / 0.898 s;
Stim's detector sampler 0.083 / 1.116 / 4.310 s (4.0–6.9× on 4 vCPUs,
4.4–6.5× on one thread). Agreement (200,000 shots): detection rates
within sampling error, no detection event without noise; logical error
rates |z| 0.41–0.88 except L = 5, p = 0.002 (15 against 2 failures,
z = 3.15). The long runs (`mpp_long.csv`, 4–12 million shots per simulator): logical
z = −1.90, 2.03, 0.88 and 0.91; largest detector |z| 2.81–3.39; mean
detector z² 0.99–1.05, and 1.44 over the 54 detectors of L = 3,
p = 0.01.

No regression. `compare_examples.py`, 0.1.4 against this build,
interleaved, 9 rounds: best-of ratios 0.885–1.046, every stabilizer and
detector case 0.975–1.000. Three cases came out above 1.03 (pauliprop 20
steps, 1.038; pauliprop 5 steps, 1.046 with median 1.079; mps QFT-100,
1.046, 68 against 65 ms). Rerun with 25 rounds
(`examples_before_after_recheck.csv`): 1.014, 0.977 and 0.970 (medians
1.012, 1.018, 0.986). In an earlier, unrecorded
pass, the same pauliprop cases came out 0.951 and 0.950. Their code does
not touch noise, so these are VM noise.

**Learned.**
- Two slowdowns came from data size and inlining, not from the new code
  paths. Storing the 15 probabilities inline tripled `Noise`'s size, and
  so every `Instruction`'s (to 150 bytes): noiseless d = 51 sampling came
  out 4–6% slower over 15–21 interleaved pairs. Boxing the array brought
  `Noise` back to 32 bytes and `Instruction` to 64; a test now pins both.
  Separately, `PendingNoise::add`, with the channel's clone, was inlined
  into the reference shot's loop and grew it by 1 KB; `#[inline(never)]`
  restored it.
- In a statistics check with few events, |z| ≈ 3 happens. The first long
  run (10 seeds, since replaced by the 30-seed run) gave logical z =
  −2.94 and +3.46 at L = 5 (opposite signs);
  unrecorded reruns with other seeds gave 0.83, −0.18, −1.89 and −1.65,
  and at p = 0.01 (50,000 failures) −1.8 and +1.35. Pairwise detector
  coincidences (ad hoc, all 1,485 pairs at L = 3, p = 0.01, 2 million
  shots, with and without the new channels) showed mean z² 0.91–1.03.
- My first random-circuit check compared sets of distinct outcomes,
  which fails when there are more outcomes than shots; the affine span is
  the right invariant.

**Next.**
1. Noise on the near-Clifford backend's per-shot frames (noisy
   magic-state circuits).
2. `MXX`/`MYY`/`MZZ`, `SPP` and heralded errors in the Stim reader, and
   `to_stim` writing detectors and observables.
3. Detection events without keeping every measurement record (memory at
   d = 101 is dominated by the 1.3 GB record).

## 2026-11-02 — Results into NumPy without the Python-side work, and bit-packed detection events (0.1.4)

**What.**
- `sample_detectors(..., bit_packed=True)`: shot-major uint8 arrays with
  eight detectors (or observables) per byte, detector `d` in bit `d % 8`
  of byte `d // 8`, as Stim's `sample(bit_packed=True)`; without
  `separate_observables` the detectors and observables are packed
  together, as in Stim. In Rust: `DetectorSamples::
  write_detectors_shot_major_packed`, `write_observables_shot_major_packed`
  and `write_shot_major(packed, out)` (observables appended, bool or
  packed), all from one const-generic transpose.
- `Samples::write_bytes` and `write_packed`: measurement-major records as
  one byte per shot (a 256-entry table expands each byte into eight) or
  eight shots per byte, in parallel by rows. `sample` no longer unpacks
  with NumPy.
- The binding asks Python for `numpy.empty` arrays of the final size
  before sampling (sizes follow from the circuit), checks each one's
  `__array_interface__`, and samples and writes into them in one visit to
  a thread pool built once per call. No bytearray, no copy, no
  `np.unpackbits`, no `np.concatenate`.
- `benchmarks/bench_output.py` (`results/output.csv`) and
  `benchmarks/compare_builds.py` (`results/output_before_after*.csv`).

**Why.** Item 1 of the previous entry's list. The previous entry measured
12 s for `sample` on the d = 51 code. On this machine (numpy 2.5.4) the
0.1.3 build took 1.6–2.5 s for that call, so the measured weakness was
smaller than recorded: about half the time went to unpacking in NumPy
rather than sampling. The bit-packed detector output adds a capability: at
d = 101, 10,000 shots of detection events are 10 GB as bools and do not
fit this 15 GB machine, but they are 1.3 GB packed, the layout decoders
and Stim's users already handle. A search of recent work (stabilizer
simulators on GPUs, Quantum 2026; STABSim, arXiv:2507.03092; SymPhase)
found no detector-sampling method that would beat Qevedo's current approach
on CPUs. Making the Python results as fast as the Rust ones was the most
useful step that could be verified end to end today. The other candidates
(noise on near-Clifford frames, `MPP` in the reader) are features fewer
people use.

**Measured** (4-vCPU Xeon VM at 2.1 GHz; complete runs of both scripts).
Against 0.1.3, interleaved, each case in a fresh process
(`output_before_after.csv`, best of 3 × 3 rounds), 4 threads / 1 thread:

| d = 51 | 0.1.3 | 0.1.4 | ratio |
|---|---|---|---|
| `sample` (bool) | 1.70 / 2.52 s | 0.70 / 1.39 s | 0.41 / 0.55 |
| `sample(bit_packed=True)` | 0.91 / 1.46 s | 0.68 / 1.29 s | 0.75 / 0.88 |
| `sample_detectors` (bool) | 1.76 / 2.49 s | 1.18 / 2.16 s | 0.67 / 0.87 |
| same, observables appended | 3.25 / 5.24 s | 1.13 / 1.93 s | 0.35 / 0.37 |

At d = 21 the ratios are 0.48–0.97; at d = 11 (calls of 6–25 ms, also
timed with 15 repeats in `output_before_after_small.csv`) 0.40–0.93,
except bit-packed records on one thread, 1.03 (8.1 against 8.4 ms).
Longer development checks of that case (hundreds of calls per build,
not recorded) put it at about 2%. In the 3-repeat file the same case on
4 threads reads 1.70 (6.9 against 11.7 ms). The 15-repeat run gave 0.93,
and so did the longer checks, so it was a spike on the VM, not a
regression.

Against Stim 1.16 (`output.csv`), detection events, shot-major: bool 9.0×
faster at d = 51 on 4 vCPUs (1.13 s against 10.1 s; 5.1× on one thread);
bit-packed, 13.6 s against 303 s at d = 101 (34.0 s on one thread). Raw
records at d = 51: 0.72 s against 11.8 s for Stim's shot-major sampler.

The Rust benchmark binaries: `bench`, `mps`, `nearclifford`, `pauliprop`,
`shots` and `kernels` have byte-identical machine code before and after
(`.text` compared). `stabilizer` differs only in the detector writers;
timed with the example itself, interleaved, best of 5, its cases came
out 0.94–1.02, and noisy d = 51 on one thread 1.055. Its code there is unchanged, only moved by 224 bytes,
so 20 more interleaved pairs were run on that case: median ratio 0.98,
mean paired ratio 1.017, best-of ratio 1.09. The spread (0.80–1.09 s) is
far wider than any difference. The Stim-format `detectors` mode came out
0.95–0.98.

**Learned.**
- Where the output memory comes from mattered more than the code that
  writes it. Writing into a Python bytearray made bool records at d = 21
  slower on one thread than the old NumPy unpack: the bytearray is zeroed
  by one thread in 4 KB pages, while NumPy's allocator asks for huge pages
  and does not zero. Switching to `numpy.empty` arrays took that case
  from 1.04 (a complete `compare_builds.py` run of the intermediate build)
  to 0.64–0.75.
- Building a thread pool per step (sample, then write) and visiting a pool
  twice both showed in the millisecond calls at d = 11; one pool and one
  visit per call fixed both.
- A table of per-row slices for the transpose (2 MB at d = 51, read by
  every 64-shot block) was measurably slower than computing row offsets.
- PyO3's buffer protocol is not available under `abi3-py310` (it needs the
  3.11 limited API), hence `__array_interface__`.
- Timings of a few milliseconds on this VM need hundreds of calls per
  build: several cases moved by ±15% between 3-repeat passes.

**Next.**
1. Noise on the near-Clifford backend's per-shot frames (noisy
   magic-state circuits).
2. `MPP` and `PAULI_CHANNEL_2` in the Stim reader, and `to_stim` writing
   detectors and observables.
3. Detection events without keeping every measurement record (memory at
   d = 101 is dominated by the 1.3 GB record, as large as the output).


## 2026-10-31 — Stim's circuit format and detection events (0.1.3)

**What.**
- A new module, `src/stim.rs`: `qvd::stim::parse` reads Stim's circuit
  format into a `StimCircuit`: the `Circuit` (one classical bit per
  measurement, in Stim's `rec` order, `REPEAT` blocks unrolled), the
  detectors and observables as lists of measurements, measurement flips
  (`M(p)`, `MX(p)`, `MR(p)`, ...) and inverted results (`M !q`, `MPAD 1`).
  It takes Stim's Clifford gates (including `SQRT_Y`, `H_XY`, `H_YZ`,
  `C_XYZ`, `C_ZYX`), measurements and resets in every basis, the Pauli
  channels, `DETECTOR`, `OBSERVABLE_INCLUDE`, and ignores coordinates and
  `TICK`. Anything else is an error naming the line, never skipped.
- `stabilizer::sample_detectors`: detection events and observable flips,
  relative to the reference (noiseless) shot as in Stim, bit-packed, with
  shot-major byte output (`detectors_shot_major`, written in parallel by
  walking set bits). `stabilizer::sample_stim` returns the raw records with
  flips and inversions. `M(p)` flips are drawn after the run with
  geometric gaps; the frame loop did not change.
- Python: `sample_detectors(circuit, shots)` takes Stim text, a
  `stim.Circuit` or a Qevedo `Circuit`, and returns shot-major bool arrays as
  Stim's detector sampler does (written straight into the buffer NumPy
  views); `from_stim`; `sample` accepts Stim text.
- The `stabilizer` example's `detectors <file> <shots>` mode, and
  `benchmarks/bench_detectors.py`.

**Why.** Item 1 of the previous entry's list, and what kept the noisy
stabilizer backend from being used: error-correction work starts from
Stim circuit files (Stim's generators and the tools built on them) and
ends in a decoder that takes detection events. Before this run, Qevedo could
sample a noisy circuit only after it had been rebuilt by hand in Qevedo's
API, and the user then had to compute detectors from raw records. The
method is Stim's (Gidney, *Quantum* 5, 497, 2021, arXiv:2103.02202). It
could be checked end to end today: against Stim's own generated circuits,
detector by detector and through the same decoder. A search of recent
work turned up no published detector-sampling method that beats Stim's
reference-plus-frames approach in practice, so matching Stim's interface
at Qevedo's speed was the most useful step. The other candidates (noise on
the near-Clifford frames, a compact Pauli-propagation store) improve
features that fewer people use.

**Measured** (4-vCPU Xeon VM at 2.1 GHz; `benchmarks/results/detectors*.csv`).
Stim's generated rotated surface code, p = 0.001 on all four of its noise
parameters, 10,000 shots, shot-major bool arrays from both:

| d | Qevedo, 4 threads | Qevedo, 1 thread | Stim `sample` | Stim `sample(bit_packed=True)` |
|---|---|---|---|---|
| 11 | 0.015 s | 0.013 s | 0.049 s | 0.037 s |
| 21 | 0.112 s | 0.136 s | 0.560 s | 0.359 s |
| 51 | 1.63 s | 2.32 s | 9.92 s | 12.95 s |

Detection rates agree (largest |z| 2.29–3.90 over 24–720 detectors,
200,000 shots). The decoded logical error rates differed by 2.1–2.3
standard errors in four of five codes, in both directions. A long run of
the d = 3 code (24 million shots each, `--long`) found every detector and
the observable in agreement (largest |z| 1.64). Calibrating by hand with
one million shots at d = 5, p = 0.005 gave the same: Qevedo against Stim
looked like Stim against Stim with another seed, pairwise detector
correlations included (mean z² 0.96–0.99 for both). Existing benchmarks
before and after, interleaved best of 5 (11 for the closest cases):
ratios 0.96–1.03. The binaries changed only in the reference shot, which
now also keeps each classical bit's reference value.

**Learned.**
- The first Python version unpacked bits with NumPy and transposed them.
  That took 0.69 s at d = 21, slower than Stim's 0.52 s, although the
  sampling itself took 0.09 s. Writing the shot-major bytes in Rust, then
  straight into the bytearray NumPy views without a second copy, gave
  0.11 s. At d = 51 the result is 1.3 GB, so one copy costs about as much
  as the sampling.
- `qevedo.simulator.sample` has the same problem in measurement-major form:
  12 s at d = 51 for Stim text, where the sampling takes under a second;
  the rest goes to unpacking and converting 1.4 billion bits with NumPy.
  It is not changed here.
- Stim's generated circuits put measurement noise in an `X_ERROR` before
  `M`, not `M(p)`. `M(p)` is tested separately (rates by hand in Rust; a
  d = 5 code rewritten with `MR(0.01)` and `MX(0.02)`, 2 million shots,
  against Stim).

**Next.**
1. Fast output for `sample` (measurement-major) and bit-packed shot-major
   output for `sample_detectors`, both written by Rust into the NumPy
   buffer.
2. Noise on the near-Clifford backend's per-shot frames (noisy
   magic-state circuits).
3. `to_stim` writing detectors and observables, and `MPP` and
   `PAULI_CHANNEL_2` in the reader.

## 2026-10-29 — Pauli noise in the stabilizer backend (0.1.2)

**What.** Pauli noise channels, sampled independently in every shot:
- `Instruction::Noise` with `qvd::Noise::Pauli1 { px, py, pz }` (Stim's
  `X_ERROR`, `Y_ERROR`, `Z_ERROR`, `DEPOLARIZE1`, `PAULI_CHANNEL_1`) and
  `Noise::Depolarize2(p)`; `Circuit::x_error`, `depolarize1`, ... .
- The stabilizer sampler adds the errors to each shot's Pauli frame,
  drawing geometric gaps between errors rather than a random bit per qubit
  and shot. Channels are held back until a gate touches their qubits, so a
  layer's per-gate channels become one step.
- `library::with_depolarizing_noise` (Stim's uniform circuit-level model),
  `stabilizer::to_stim`, the `--noise` and `--stim` options of the
  `stabilizer` example, and `benchmarks/bench_noise.py`.
- In Python: the channels on `Circuit`, `Circuit.to_stim`, and
  `sample(circuit, shots)`, which returns the raw measurement records as a
  NumPy array (measurement-major, like Stim's `FlipSimulator`).
- Other backends reject noisy circuits instead of ignoring the noise.

**Why.** Roadmap item 6, and the gap that kept the stabilizer backend from
its main use: error-correction studies sample noisy circuits, and before
this run Qevedo could only sample noiseless ones, so its lead over Stim held
only on a workload nobody runs. It is Stim's own method (Gidney, *Quantum*
5, 497, 2021, arXiv:2103.02202). It can be checked end to end today:
exactly against summed error combinations, and statistically against Stim
on the same file. The other candidates (a compact Pauli-propagation store,
a calibrated backend selector) improve features that already work.

**Measured** (4-vCPU Xeon VM; `benchmarks/results/noise*.csv`). Surface
codes with p = 0.001, 10,000 shots, the same Stim file in both:

| d | Qevedo, 4 threads | Qevedo, 1 thread | Stim reference + `FlipSimulator` |
|---|---|---|---|
| 11 | 0.009 s | 0.007 s | 0.008 s |
| 21 | 0.040 s | 0.050 s | 0.060 s |
| 51 | 0.54 s | 0.90 s | 1.54 s |
| 101 | 6.0 s | 14.9 s | 37.5 s |

Detection rates agree with Stim within sampling error (largest |z| over
16–288 detectors: 1.57–2.42 at d = 3 and 5. At d = 7 it was 4.19 on one
detector; four further seeds gave 2.4–3.3, each time on a different
detector). Noiseless timings, best of 5–9, interleaved against the
previous build: ratios 0.998–1.008 on the stabilizer cases. The other
benchmark binaries came out 0.96–1.03× the previous build in one
interleaved pass (best of 3–5). Their code changed only by a scan for noise
channels, and the 1.033× on the 24-qubit state vector is within the
pass-to-pass spread on this VM.

**Learned.**
- The first version put the channel inline in the step enum. That doubled
  every step, and noiseless circuits ran 5–8% slower, because the steps are
  walked in cache-sized segments. An index into a side table, with the
  noise routine kept out of line, removed the slowdown.
- A circuit written one target per line costs Stim a lot: 14 GB and a kill
  at d = 51 with noise, and 1.7× its time at d = 21 without. The recorded
  noiseless Stim times (`stabilizer.csv`, the i9) were measured that way,
  so they flatter Qevedo at d = 11 and 21. `compare_stim.py` now groups
  instructions. Re-timed fairly on the VM without noise, Qevedo and Stim are
  level at d = 11 and 21 (0.005 / 0.006 s, 0.030 / 0.039 s on one thread);
  at d = 51 and 101 Qevedo stays 1.4× and 3.0× faster on one thread. The README
  says this next to the i9 table.

**Next.**
1. A Stim-format reader with `DETECTOR`, `OBSERVABLE_INCLUDE` and `M(p)`,
   so Qevedo runs Stim's generated circuits directly and returns detection
   events (what decoders such as PyMatching take), and a logical-error-rate
   example.
2. Noise on the near-Clifford backend's per-shot frames (noisy
   magic-state circuits, as Clifft and SymFT target).
3. The compact Pauli-propagation store from the previous entry.

## 2026-10-28 — Pauli propagation for expectation values (0.1.1)

**What.** A new module, `pauliprop/`: `<0|U† O U|0>` for unitary circuits
of up to 1024 qubits by propagating the observable backwards as a sparse
sum of Pauli strings (sparse Pauli dynamics, Begušić, Gray and Chan,
arXiv:2308.05077). Cliffords collect in a frame (images of `X_q`, `Z_q`)
and never touch the sum; non-Clifford rotations split anticommuting
strings in two parallel passes over 64 hash-map shards; strings below a
coefficient threshold (and optionally beyond a term cap) are dropped, and
the dropped one-norm is reported as an error bound. Also
`library::eagle_heavy_hex` and `library::kicked_ising` (IBM's utility
circuit), the `pauliprop` example, `expectation` in Python (Pauli strings,
dicts or Qiskit `SparsePauliOp`), and benchmarks against IBM's pauli-prop.

**Why.** It was item 4 of the roadmap and the one family of questions the
simulator could not answer: expectation values of large, entangling,
non-Clifford circuits (127 qubits and up), which the state vector cannot
hold, the MPS cannot follow and the near-Clifford backend cannot afford.
It is the method of the classical reproductions of IBM's utility
experiment, can be checked end to end today (exactly at small sizes, at
Clifford points at 127 qubits, and term for term against IBM's pauli-prop),
and touches no existing hot path.

**Measured** (4-vCPU Xeon VM; `benchmarks/results/pauliprop.csv`). `<Z62>`
of the 127-qubit kicked Ising circuit at five settings: the same value,
strings and dropped one-norm as pauli-prop 0.2.1 in every case;
14.6–117× faster end to end on 4 threads, and 2.4–5.5× faster on one
thread than pauli-prop's Rust propagation alone (e.g. 20 steps, θ_h = 0.4,
threshold 10⁻⁵: 9.6 s against 191 s). All existing benchmark binaries
(`bench`, `stabilizer`, `mps`, `nearclifford`) are byte-identical before
and after the change, so no existing result can have moved.

**Learned.** Splitting a rotation into `θ - π/2` and a Clifford (Clifford
perturbation theory, arXiv:2306.04797) was implemented and removed: with
a coefficient threshold it keeps exactly the same strings (cosine and sine
swap). It only helps with truncation by perturbative order. The
dropped-one-norm bound is rigorous but far above 1 at 20 steps; the
20-step θ_h = 0.6 value is not converged at 10⁻⁵, and finer thresholds
run out of 15 GB.

**Release.** Version 0.1.1 is committed (`Release 0.1.1`, CI green), but
pushing the tag `v0.1.1` was refused by the session's git proxy (HTTP
403), so it is not on PyPI yet, and the website was left unchanged until
it is. To finish: push the tag (`git tag v0.1.1 4ba5149 && git push
origin v0.1.1`), then add the Pauli propagation result to qevedo.com.
(The first CI run of the feature commit failed on macOS and Windows only
because pip preferred the published 0.1.0 wheel over the local build of
the same version; the version bump fixed it.)

**Next.**
1. A more compact string store (sorted arrays or packed open addressing
   instead of hash maps of full strings) to reach converged 20-step
   utility values in less memory; then weight truncation and Pauli noise
   channels (Angrisani et al., arXiv:2501.13101).
2. Noise in the stabilizer and near-Clifford samplers (roadmap item 6).
3. A backend selector calibrated on the running machine (roadmap item 4).
