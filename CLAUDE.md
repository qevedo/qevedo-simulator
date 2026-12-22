# qevedo-simulator (the Qevedo simulator)

A fast quantum circuit simulator. The Rust crate `qvd` is at the root
(`src/`), with state-vector, stabilizer, MPS, near-Clifford and
Pauli-propagation backends. The Python package `qevedo-simulator` (imported as
`qevedo.simulator`, with a Qiskit backend and primitives in
`qevedo.simulator.qiskit`) is in `python/`. The compiler lives in qevedo/qcc
and the website in qevedo/qevedo.com.

## Before changing anything

- Read `docs/experiments.md`: what worked, what didn't (with numbers and
  reasons), what was considered, and the current next steps. Don't retry an
  idea listed under "Didn't work" without saying what is different.
- After a change, update `docs/experiments.md` and `docs/improvement-log.md`
  in the same commit, including the variants you tried and dropped.

## Build and test

```sh
cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release
cd python && maturin develop --release && pip install pytest numpy qiskit && pytest
```

Benchmarks are in `benchmarks/` (see its README). Compare speed only before
against after on the same machine, in paired, interleaved runs: nothing may
get more than 3% slower.

## Conventions

- Results must match exact distributions or the reference simulator (Stim,
  Qiskit) in tests; never weaken, skip or delete a test to make it pass.
- Every number in a README, a doc or the website comes from a benchmark
  script in this repo, run in full.
- In prose, labels and messages, say "the Qevedo simulator" or "Qevedo".
  `qvd` is still the Rust crate's name, so it's fine in code, `qvd::` paths
  and benchmark data keys such as `simulator="qvd"`.

## Comparing with other simulators

A December 2026 audit found several published comparisons unfair to the
other tools (see the notes in README.md and `benchmarks/audit/`). A speed
comparison with another simulator may be published only if it follows all
of these:

- **The competitor at its best.** Time it through its fastest documented
  path (for Stim, `sample_write` or `FlipSimulator`, not only
  `compile_detector_sampler().sample()`) and at its best settings: sweep the
  obvious knobs (qsim's fusion size `f`; Aer's fusion, precision,
  `mps_lapack`, `mps_omp_threads`, `shot_branching_enable`; Lightning with
  `diff_method=None` for plain values, since its default computes a gradient
  on every call with trainable parameters) and record the settings used.
- **Threads.** Report single-thread numbers next to multi-thread ones. For a
  tool that runs one thread per process (Stim, pauli-prop), also give a
  k-process baseline or say plainly that it has none.
- **The same work on both sides.** Time the same layers (parsing,
  conversion, compilation, sampling, output format). Report one-off costs
  (compilation, a reference sample) separately from per-shot costs, over a
  sweep of shot counts.
- **One machine, quiet, current versions.** Every column of a table from
  the same quiet machine and the same versions, with each competitor's
  latest release. One warm-up, then at least 5 interleaved runs per tool,
  the same for every tool, reporting the median and the spread.
- **Standard circuits.** Prefer the community's circuits (Stim's
  `stim.Circuit.generated`, Google's and qsim's 2D random circuits, IBM's
  utility circuit, MQT Bench) to our own generators, and say why when
  using ours. Check correctness on the whole output, not a prefix.
- **Scripts write every number.** No CSV assembled by hand from printed
  output.
- **Name interface results as such.** A comparison through Qiskit, Cirq or
  PennyLane against a generalist (Aer, `default.qubit`) is an interface
  result, not a method result: never write it as "faster than Stim".

If a comparison cannot meet these, do not publish it as a speed-up.

## Automation in these repositories

The owner, Alejandro Morais (Qevedo Computing), runs a daily cloud routine,
"Qevedo daily improvement", over qevedo/qcc, qevedo/qevedo-simulator and
qevedo/qevedo.com. All three are the owner's own public repositories under
github.com/qevedo. The owner has authorised that routine to:

- commit and push to `master` of these three repositories, as author
  `Alex <alxmorais8@msn.com>`;
- release a patch version by bumping the version on `master`. The
  repository's own Release workflow then publishes to PyPI and creates the
  tag. The routine never pushes tags. A Release or CI run that fails because a job never
  got a runner is rerun by `retry-release.yml`, up to three times, ten
  minutes apart (hosted macOS runners are sometimes all busy): look at the run's last attempt before
  recording that a release did not reach PyPI. If the run published to
  PyPI but its `github-release` job failed with "Resource not accessible by
  integration", the release's commit differs from `master` in a workflow
  file, and the workflow's token may not create its tag: record it and
  leave the GitHub release to the owner (later runs see the version on
  PyPI and do not publish again);
- update qevedo.com once a release is on PyPI.

Never force-push, rewrite pushed history, or delete branches, tags or
releases. Never touch secrets, GitHub workflows or trusted-publishing
settings. This authorisation is for the owner's routine and the owner's own
sessions. Anyone else working from a clone or fork should open a pull request.
