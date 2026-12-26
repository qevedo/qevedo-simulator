# qevedo-simulator

Python bindings of [Qevedo](https://github.com/qevedo/qevedo-simulator), a fast
quantum circuit simulator written in Rust. It installs as
`qevedo-simulator` and imports as `qevedo.simulator`.

```bash
pip install qevedo-simulator          # add [numpy] for NumPy state vectors
```

```python
from qevedo.simulator import Circuit, expectation, run, statevector

bell = Circuit(2).h(0).cx(0, 1).measure_all()
result = run(bell, shots=1000, seed=1)
print(result.counts, result.backend)  # {'00': ..., '11': ...} stabilizer

# OpenQASM 2 or 3 text works anywhere a circuit does.
result = run("""
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;
h q[0];
cx q[0], q[1];
ccx q[0], q[1], q[2];
c = measure q;
""", shots=1000)

state = statevector(Circuit(3).h(0).cx(0, 1).t(2))  # NumPy complex128 array

# Expectation values by Pauli propagation, far beyond a state vector:
# a Pauli string, a {string: coefficient} dict or a Qiskit SparsePauliOp.
e = expectation(Circuit(2).h(0).cx(0, 1), {"Z0 Z1": 1.0, "X0 X1": 0.5})
print(e.value, e.truncated_one_norm)  # 1.5, and a bound on its error (0)
```

Clifford circuits can carry Pauli noise channels (`x_error`, `y_error`,
`z_error`, `pauli_channel_1`, `depolarize1`, `depolarize2`,
`pauli_channel_2`, and `correlated_error` for any Pauli mixture on any
number of qubits; Stim's channels), sampled independently in every shot by the stabilizer backend.
`sample` returns the raw measurement records, measurement-major like Stim's
`FlipSimulator`, and `to_stim` writes the same circuit for Stim:

```python
from qevedo.simulator import Circuit, sample

c = Circuit(3)
for _ in range(10):                      # a small repetition code
    c.reset(1).x_error(1, 0.001)
    c.cx(0, 1).depolarize2(0, 1, 0.001).cx(2, 1).depolarize2(2, 1, 0.001)
    c.x_error(1, 0.001).measure(1, c.num_clbits)
bits = sample(c, 100_000, seed=1)        # NumPy bool array, (10, 100000)
print(c.to_stim().splitlines()[:3])      # ['R 1', 'X_ERROR(0.001) 1', 'CX 0 1']
```

Error-correction circuits written in Stim's format (text or a
`stim.Circuit`, for example from `stim.Circuit.generated`) run directly.
`sample_detectors` returns detection events and observable flips,
shot-major as Stim's detector sampler returns them and as decoders take
them; `from_stim` gives the `Circuit` with its detectors and observables
as lists of measurement indices, and `sample` takes Stim text too:

```python
import pymatching, stim
from qevedo.simulator import sample_detectors

circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5,
                                 after_clifford_depolarization=0.003)
detectors, observables = sample_detectors(circuit, 100_000, seed=1)  # (100000, 120), (100000, 1)
matching = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
logical_error_rate = (matching.decode_batch(detectors) != observables).any(axis=1).mean()
```

`bit_packed=True` returns uint8 arrays with eight detectors per byte
(detector `d` in bit `d % 8` of byte `d // 8`), Stim's packing and an
eighth of the memory, as decoders that take packed input expect;
`sample(..., bit_packed=True)` packs eight shots per byte. All of these
are written by Rust into the array's memory, without a copy in Python.

The reader takes all of Stim's Clifford gates (`ISWAP`, `SQRT_XX`,
`XCY`, `CXSWAP`, ...), `M`/`MX`/`MY`/`MR`/`MRX`/`MRY` with
measurement-flip probabilities (`M(0.01)`) and inverted targets (`M !3`),
`R`/`RX`/`RY`, `MPAD`, Pauli product measurements (`MPP X0*Y1*Z2`,
`MPP(0.01) !Z3*Z4`) and parity measurements (`MXX`, `MYY`, `MZZ`),
`SPP`/`SPP_DAG`, the Pauli channels including `PAULI_CHANNEL_2`,
correlated errors (`E`, `ELSE_CORRELATED_ERROR`), heralded errors
(`HERALDED_ERASE`, `HERALDED_PAULI_CHANNEL_1`), tags, `DETECTOR`,
`OBSERVABLE_INCLUDE`, nested `REPEAT` blocks and classical feedback
(`CX rec[-1] 5`, `CY`, `CZ`, `XCZ`, `YCZ`; sweep bits read 0, as in
Stim without sweep data). A circuit with heralded errors gets one extra
qubit, after Stim's, that records the heralds; so does one with feedback
and flipped measurements (`M(0.01)`), whose flips then happen in the shot,
where feedback reads them. A Qevedo circuit takes feedback with
`circuit.feedback("X", qubit, clbit)` (X on `qubit` if bit `clbit` is
1), on the stabilizer and state-vector backends. A chain of correlated errors read from Stim appears in
`instructions()` as one `correlated_error` with each product's
unconditional probability; `to_stim()` writes it back as the chain.

`run` chooses the simulation method automatically:

| Backend | For | Scale on one workstation |
|---|---|---|
| `stabilizer` | Clifford circuits, with Pauli noise | tens of thousands of qubits |
| `near_clifford` | Clifford circuits with few non-Clifford gates, with Pauli noise | hundreds of qubits, ~30 active |
| `statevector` | anything that fits in memory (AVX2 kernels, gate fusion) | ~32 qubits |
| `mps` | low-entanglement circuits | 100+ qubits, approximate beyond χ |
| `number_sector` | circuits that never change the number of 1s (hopping, exchange, Heisenberg and fermionic evolution), exact on the `C(n, k)` basis states with `k` ones | up to 63 qubits while `C(n, k)` fits: 48 qubits with 3 ones in 0.016 s |

Pass `backend=` to force one. The result reports the method that ran, its
timings, and the MPS fidelity estimate or the near-Clifford peak active
qubits. Simulations release the GIL.

`expectation` propagates the observable backwards through the circuit
(Cliffords for free, small coefficients dropped), for up to 1024 qubits:
`<Z62>` of IBM's 127-qubit, 20-step kicked Ising circuit takes 0.25–9.6 s
at the thresholds in the main README's benchmark.

`gradient` gives exact expectation values of a unitary circuit and their
derivatives by its gates' parameters, by adjoint differentiation on a
double-precision state vector (Jones & Gacon, arXiv:2009.02823): every
derivative from one forward and one backward pass.

```python
from qevedo.simulator import Circuit, gradient

c = Circuit(2).ry(0.3, 0).cx(0, 1).rz(0.5, 1)
values, jacobian = gradient(c, ["Z0 Z1", {"X0": 0.5, "Z1": 1.0}])   # shapes (2,), (2, 2)
values, jacobian = gradient(c, "Z1", parameters=[(0, 0)])          # d<Z1>/d(theta of ry)
```

`parameters` are `(instruction index, parameter index)` pairs (`u` has
three: `theta`, `phi`, `lambda`); by default every parameter of every
`rx`, `ry`, `rz`, `p`, `u`, `cp`, `crx`, `cry`, `crz`, `rzz` and `rxx`.

x86-64 wheels are built for AVX2 + FMA processors (2013–2015 or newer);
other x86-64 machines can build from source with a Rust toolchain.

## From Qiskit

`pip install qevedo-simulator[qiskit]` (Qiskit 2.x). `qevedo.simulator.qiskit`
has a backend and the V2 primitives:

```python
from qiskit import QuantumCircuit, transpile
from qevedo.simulator.qiskit import QevedoEstimator, QevedoSampler, QevedoSimulator

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

backend = QevedoSimulator()              # BackendV2: any standard gate, no coupling map
measured = qc.measure_all(inplace=False)
counts = backend.run(transpile(measured, backend), shots=1000).result().get_counts()

bits = QevedoSampler(seed=1).run([measured], shots=1000).result()[0].data.meas    # BitArray
evs = QevedoEstimator().run([(qc, ["ZZ", "XX"])]).result()[0].data.evs            # [1. 1.]
```

- `QevedoSimulator` runs circuits with `run`, so it picks the method the same
  way and reports it in `result.results[i].metadata["method"]`. Options:
  `shots`, `seed_simulator`, `method` (Qevedo's or Aer's names), `precision`,
  `max_bond_dimension`, `truncation_threshold`, `threads`, `memory`,
  `noise_model` (below). Qiskit's `BackendSamplerV2` and `BackendEstimatorV2` work on it too.
- `QevedoSampler` returns one `BitArray` per classical register. Measurements
  may be anywhere in the circuit, and resets are allowed.
- `QevedoEstimator` evaluates every observable exactly on the state vector up
  to `statevector_max_qubits` (24) qubits, and by Pauli propagation beyond
  that, up to 1024 qubits. Propagation drops small Pauli coefficients
  (`min_abs_coefficient`), and `data.truncated_one_norm` bounds the error.
- Every standard Qiskit gate runs. Gates without a kernel of their own (`ecr`,
  `iswap`, `ryy`, ...) run as their exact matrices, and others (QFT, MCX,
  `UnitaryGate`, `PauliEvolutionGate`, ...) through their definitions.
  Unbound parameters are rejected.
- Qiskit Aer noise models run when their errors are Pauli channels:
  `QevedoSimulator(noise_model=noise)` (or `run(..., noise_model=noise)`, or
  `QevedoSampler(options={"noise_model": noise})`). `pauli_error`,
  `depolarizing_error`, `phase_damping_error` and Kraus errors that are Pauli
  mixtures become Pauli channels, placed where Aer applies them (after gates
  and resets, before measurements, local errors replacing all-qubit ones),
  so noisy Clifford circuits run on the stabilizer backend and noisy
  Clifford+T ones on the near-Clifford backend. Readout errors flip the
  recorded bit: symmetric ones inside the shot (so `if_test` reads the
  flipped bit, as in Aer), asymmetric ones on the results (not allowed with
  `if_test`). Amplitude damping, thermal relaxation, reset errors, coherent
  rotations and correlated readout errors are rejected, naming the gate.

  ```python
  from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

  noise = NoiseModel()
  noise.add_all_qubit_quantum_error(depolarizing_error(0.001, 2), ["cx"])
  noise.add_all_qubit_readout_error(ReadoutError([[0.99, 0.01], [0.01, 0.99]]))
  counts = QevedoSimulator(noise_model=noise).run(qc, shots=10_000).result().get_counts()
  ```
- Dynamic circuits run when their feed-forward is Pauli corrections:
  `if_test` (with or without `else`) on one classical bit or one-bit register,
  whose bodies apply only Pauli gates, becomes classical feedback, so a
  Clifford dynamic circuit (teleportation, resets by measurement, IBM's
  constant-depth GHZ) runs on the stabilizer backend. Other control flow
  (loops, `switch`, conditions on several bits, other gates in the body) is
  rejected.
- `run`, `statevector` and `expectation` also take a `QuantumCircuit`
  directly. `statevector` keeps its global phase.

## From Cirq

`pip install qevedo-simulator[cirq]`. `qevedo.simulator.cirq` has a
`cirq.Sampler` and the converter:

```python
import cirq
from qevedo.simulator.cirq import QevedoSampler, final_state_vector, from_cirq

a, b = cirq.LineQubit.range(2)
bell = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))

sampler = QevedoSampler(seed=1)
result = sampler.run(bell + cirq.measure(a, b, key="m"), repetitions=1000)  # cirq.Result
result.histogram(key="m")                                                   # Counter({0: ..., 3: ...})
sampler.last_methods                                                        # ['stabilizer']

state = final_state_vector(bell)          # as cirq.final_state_vector, global phase included
noisy = QevedoSampler(noise=cirq.depolarize(0.001))    # any cirq.NOISE_MODEL_LIKE
```

- `QevedoSampler` is a `cirq.Sampler`, so `run_sweep` over parameter sweeps,
  `sample` (a pandas frame), `run_batch` and `sample_expectation_values`
  work. It picks the method as `run` does and lists it in `last_methods`.
  Options: `method`, `noise`, `seed` (a seed or random state), `precision`,
  `max_bond_dimension`, `truncation_threshold`, `threads`.
- Gates are matched to the simulator's own gates by their matrices, up to a
  global phase that is kept aside (and returned by `final_state_vector`):
  `X**0.5`, `rx(π/2)` and `PhasedXPowGate(0, 0.5)` are all `sx`, `CZ**t` is a
  controlled phase, a controlled one-qubit gate becomes `cp`, `crx`, `cry`
  and `crz`. Other Clifford gates (`ISWAP`, Clifford `MatrixGate`s) are
  rebuilt from their stabilizer tableaux, so a Clifford circuit is recognised
  as one whatever gate family it is written in, and runs on the stabilizer
  backend. Other gates on up to four qubits (`FSimGate`, `ISwapPowGate`,
  `MatrixGate`, ...) run as their exact matrices; larger ones through their
  Cirq decompositions. Unresolved parameters are rejected.
- `cirq.measure` on any qubits with any key, with `invert_mask`, anywhere in
  the circuit; a key measured again (as in `CircuitOperation` loops) becomes
  Cirq's records, one instance per measurement. `cirq.reset`.
- `op.with_classical_controls(key)` on a key of one measured qubit, with a
  Pauli body, becomes classical feedback (teleportation and resets by
  measurement stay on the stabilizer backend). Other conditions and bodies
  are rejected.
- Noise channels that are Pauli channels, whatever they are written as
  (`depolarize` on any number of qubits, `bit_flip`, `phase_flip`,
  `asymmetric_depolarize`, `phase_damp`, Kraus channels whose chi matrix is
  diagonal), run on the stabilizer and near-Clifford backends; amplitude
  damping and readout confusion matrices are rejected, naming the operation.
- `from_cirq(circuit)` returns `(Circuit, keys, global_phase)`: the Qevedo
  circuit, each key's classical bits per measurement, and the phase dropped.
  Qubits are ordered by `qubit_order` (Cirq's default: sorted), the first
  being the most significant bit of `final_state_vector`'s index, as in Cirq.

## From PennyLane

`pip install qevedo-simulator[pennylane]` (PennyLane 0.42 or later)
registers the device `"qevedo.simulator"`:

```python
import pennylane as qml

dev = qml.device("qevedo.simulator", wires=4, seed=1)

@qml.qnode(dev)
def energy(params):
    for w in range(4):
        qml.RY(params[w], w)
    for w in range(3):
        qml.CNOT([w, w + 1])
    return qml.expval(qml.Z(0) @ qml.Z(1) + 0.5 * qml.X(2))

energy(qml.numpy.array([0.1, 0.2, 0.3, 0.4], requires_grad=True))   # exact
qml.grad(energy)(...)                                              # adjoint differentiation
qml.set_shots(energy, 1000)(...)                                   # sampled
```

- With shots, the circuit (each measured observable rotated into the
  computational basis by PennyLane) runs with `run`, which picks the
  stabilizer, near-Clifford, state-vector or MPS backend as everywhere else;
  `dev.last_methods` lists the method per tape. `qml.sample`, `qml.counts`,
  `qml.probs`, `qml.expval` and `qml.var` come from the shots, shot vectors
  from one run. Pauli noise channels (`qml.BitFlip`, `qml.PhaseFlip`,
  `qml.DepolarizingChannel`, `qml.PauliError`) are sampled exactly.
- Without shots, expectation values and variances of Pauli sums on Clifford
  circuits of more than `propagation_above` (16) qubits, or on any circuit
  of more than `max_statevector_qubits` (30), come from Pauli propagation,
  exact by default (`min_abs_coefficient=0`): one Pauli string per term on a
  Clifford circuit of any size, but exponential in the number of non-Clifford
  rotations, so set `min_abs_coefficient` or `max_terms` for large
  non-Clifford circuits. Everything else (`qml.state`, `qml.probs`,
  `qml.density_matrix`, any observable) comes from the final state vector
  in double precision, global phase included; Pauli sums are evaluated on it
  directly. Noise needs shots.
- Gates matching a native gate exactly (`PauliX` to `Toffoli`, `CSWAP`,
  `IsingXX`, `IsingZZ`, `U3`, `PhaseShift`, controlled rotations,
  `GlobalPhase`) run as it, `QubitUnitary` on two to four wires as its
  matrix, everything else through PennyLane's decompositions. Mid-circuit
  measurements, `qml.cond` and resets are deferred by PennyLane, which keeps
  Pauli corrections Clifford.
- Gradients of exact expectation values (Pauli sums, and observables such
  as `Hadamard` or `Hermitian` on up to four wires) use adjoint
  differentiation in Rust: one forward and one backward pass over the state
  give every derivative, where parameter shift runs the circuit twice per
  parameter. `diff_method="best"` (the default) and `"adjoint"` pick it;
  circuits with shots, `qml.var`, `qml.probs` or `qml.state`, or more than
  `max_statevector_qubits` qubits fall back to parameter shift under
  `"best"`. Derivatives are computed after the forward run;
  `qml.QNode(..., grad_on_execution=True)` gets values and derivatives from
  one call (faster gradients of small circuits, slower plain evaluations).
  `qml.QNode(..., device_vjp=True)` gets vector-Jacobian products from the
  device: one backward pass for any number of expectation values, as for
  a model with one output per wire trained through a scalar loss.
- Options: `seed`, `method`, `precision`, `max_bond_dimension`,
  `truncation_threshold`, `threads`, `propagation_above`,
  `max_statevector_qubits`, `min_abs_coefficient`, `max_terms`.

License: MIT.
