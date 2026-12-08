"""The Qevedo simulator as a PennyLane device.

With ``qevedo-simulator`` and PennyLane installed, the device is registered
under the name ``"qevedo.simulator"``::

    import pennylane as qml

    dev = qml.device("qevedo.simulator", wires=2)

    @qml.qnode(dev)
    def circuit(theta):
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.RY(theta, wires=1)
        return qml.expval(qml.Z(0) @ qml.Z(1))

    circuit(0.3)                       # exact
    qml.set_shots(circuit, 1000)(0.3)  # sampled

(``QevedoDevice(wires=2)`` from this module is the same device.)

How a circuit runs:

- **With shots**, the circuit (after PennyLane rotates every measured
  observable into the computational basis) runs with
  ``qevedo.simulator.run``, which chooses the method as everywhere else in
  the package: the stabilizer backend for Clifford circuits (no state
  vector, so Clifford circuits of thousands of qubits run), the
  near-Clifford backend for Clifford circuits with a few non-Clifford
  rotations, the state vector, or a matrix product state. Pauli noise
  channels (``qml.BitFlip``, ``qml.PhaseFlip``, ``qml.DepolarizingChannel``,
  ``qml.PauliError``) are sampled exactly in every shot on the stabilizer
  and near-Clifford backends. ``qml.sample``, ``qml.counts``,
  ``qml.probs``, ``qml.expval`` and ``qml.var`` are computed from the
  shots by PennyLane itself, so they have PennyLane's exact semantics, except
  ``qml.counts`` of wires, which is tallied from the simulator's distinct
  outcomes (the same dictionary, without a string per shot); shot vectors
  (``shots=(100, 1000)``) are slices of one run.
- **Without shots** (exact results), there are two methods. Expectation
  values and variances of Pauli words and sums of them (Hamiltonians) on a
  Clifford circuit with more than ``propagation_above`` qubits, or on any
  circuit too large for a state vector (more than ``max_statevector_qubits``
  qubits), come from Pauli propagation (``qevedo.simulator.expectation``),
  exact unless ``min_abs_coefficient`` is raised: for a Clifford circuit
  it costs one Pauli string per term, whatever the number of qubits.
  Tapes of expectation values only (Pauli sums, and observables on up to
  four wires decomposed into Pauli strings) get their values from the Rust
  pass of the adjoint method below, without parameters: one forward run and
  one gather per Pauli string, in double precision. Everything else
  (``qml.state``, ``qml.probs``, ``qml.density_matrix``, ``qml.var``, any
  observable) is computed by PennyLane from the final state vector, which
  the simulator returns in double precision, global phase included.

Gates are read as the simulator's native gates where one matches exactly
(``PauliX``...``Toffoli``, ``CSWAP``, ``IsingXX``, ``IsingZZ``, ``U3``,
``PhaseShift``, controlled rotations; ``GlobalPhase`` as a phase), other
gates through PennyLane's decompositions, and gates without a decomposition
on up to four wires (``QubitUnitary``) as their matrices. Mid-circuit
measurements, ``qml.cond`` and resets are deferred by PennyLane
(``qml.defer_measurements``), which keeps a Clifford circuit Clifford when
the conditioned gates are Pauli corrections.

Gradients of exact expectation values of Pauli sums (Hamiltonians) come
from adjoint differentiation (Jones & Gacon, arXiv:2009.02823) in Rust: one
forward and one backward pass over a double-precision state vector give the
derivatives by every parameter, where parameter shift runs the circuit twice
per parameter. ``diff_method="best"`` (the default) and ``"adjoint"`` pick
it, for any observable with a Pauli form and for ``Hadamard``,
``Hermitian`` and other observables on up to four wires (decomposed into
Pauli strings once). Circuits with shots, other measurements
(``qml.probs``, ``qml.state``, ``qml.var``) or more than
``max_statevector_qubits`` qubits use PennyLane's parameter shift under
``"best"``, which is exact too. Derivatives are computed when
PennyLane asks for them, after the forward run; a QNode with
``grad_on_execution=True`` gets values and derivatives from one adjoint
call instead (faster gradients, slower plain evaluations). A QNode with
``device_vjp=True`` gets vector-Jacobian products from the device
(``compute_vjp``): one adjoint pass on ``sum_m dy_m O_m``, a single
backward state whatever the number of expectation values, where the
Jacobian carries one per observable.
"""

from __future__ import annotations

import cmath
from dataclasses import replace
import numpy as np
import pennylane as qml
from pennylane.devices import Device, ExecutionConfig
from pennylane.devices.modifiers import simulator_tracking, single_tape_support
from pennylane.devices.qubit import measure as _measure
from pennylane.devices.preprocess import (
    decompose,
    no_sampling,
    validate_adjoint_trainable_params,
    validate_device_wires,
    validate_measurements,
    validate_observables,
)
from pennylane.exceptions import DeviceError
from pennylane.measurements import ExpectationMP, VarianceMP
from pennylane.tape import QuantumScript
from pennylane.transforms import (
    broadcast_expand,
    defer_measurements,
    diagonalize_measurements,
    split_non_commuting,
)

try:  # PennyLane 0.44 renamed TransformProgram to CompilePipeline.
    from pennylane.transforms.core import CompilePipeline as _Pipeline
except ImportError:  # pragma: no cover - older PennyLane
    from pennylane.transforms.core import TransformProgram as _Pipeline

from qevedo.simulator import BACKENDS, Circuit
from qevedo.simulator._native import adjoint_gradient as _adjoint_gradient
from qevedo.simulator import expectation as _expectation
from qevedo.simulator import run as _run
from qevedo.simulator import statevector as _statevector

__all__ = ["QevedoDevice", "to_circuit"]

# PennyLane operation name -> (Circuit method, number of parameters). The
# conventions agree with PennyLane's matrices exactly, global phase
# included: RZ(t) = diag(e^{-it/2}, e^{it/2}), PhaseShift = diag(1, e^{it}),
# IsingZZ(t) = exp(-i t/2 ZZ), U3 = Qiskit's U, CRZ/CRX/CRY and
# ControlledPhaseShift with the control first.
_NATIVE = {
    "Identity": (None, 0),
    "PauliX": ("x", 0),
    "PauliY": ("y", 0),
    "PauliZ": ("z", 0),
    "Hadamard": ("h", 0),
    "S": ("s", 0),
    "Adjoint(S)": ("sdg", 0),
    "T": ("t", 0),
    "Adjoint(T)": ("tdg", 0),
    "SX": ("sx", 0),
    "Adjoint(SX)": ("sxdg", 0),
    "RX": ("rx", 1),
    "RY": ("ry", 1),
    "RZ": ("rz", 1),
    "PhaseShift": ("p", 1),
    "U3": ("u", 3),
    "CNOT": ("cx", 0),
    "CY": ("cy", 0),
    "CZ": ("cz", 0),
    "CH": ("ch", 0),
    "SWAP": ("swap", 0),
    "ControlledPhaseShift": ("cp", 1),
    "CRX": ("crx", 1),
    "CRY": ("cry", 1),
    "CRZ": ("crz", 1),
    "IsingZZ": ("rzz", 1),
    "IsingXX": ("rxx", 1),
    "Toffoli": ("ccx", 0),
    "CSWAP": ("cswap", 0),
}

# Pauli channels, sampled exactly by the stabilizer and near-Clifford
# backends. PennyLane's DepolarizingChannel(p) applies X, Y, Z each with
# probability p/3, as Circuit.depolarize1(p).
_CHANNELS = {"BitFlip", "PhaseFlip", "DepolarizingChannel", "PauliError"}

_OTHER = {"GlobalPhase", "Barrier"}


def _float(value) -> float:
    return float(qml.math.toarray(value))


def _supported(op: qml.operation.Operator) -> bool:
    name = op.name
    if name in _NATIVE or name in _CHANNELS or name in _OTHER:
        return True
    # Unitaries on two to four wires run as their matrices (one kernel on
    # the state vector) rather than through PennyLane's decompositions into
    # many rotations; one-qubit unitaries are decomposed into rotations, which
    # the simulator recognises as Clifford gates at multiples of pi/2. A gate
    # PennyLane cannot decompose further runs as its matrix too.
    if name == "QubitUnitary" and 2 <= len(op.wires) <= 4:
        return True
    return not op.has_decomposition and op.has_matrix and 0 < len(op.wires) <= 4


def to_circuit(tape: QuantumScript, wire_order=None) -> tuple[Circuit, float]:
    """The operations of a PennyLane tape as a Qevedo ``Circuit`` (no
    measurements), qubit ``q`` being wire ``wire_order[q]`` (default: the
    tape's wires), and the global phase kept aside, in radians.

    The tape must hold only operations the device runs directly (after its
    preprocessing): native gates, Pauli channels, ``GlobalPhase`` and
    matrices on up to four wires."""
    circuit, phase, _ = _convert(tape, wire_order)
    return circuit, phase


def _convert(tape: QuantumScript, wire_order=None) -> tuple[Circuit, float, list[int]]:
    """``to_circuit``, plus the index of each operation's first instruction
    in the circuit (a native gate is exactly one instruction there)."""
    wire_order = qml.wires.Wires(tape.wires if wire_order is None else wire_order)
    circuit = Circuit(len(wire_order))
    phase = 0.0
    starts = []
    for op in tape.operations:
        starts.append(len(circuit))
        name = op.name
        qubits = [wire_order.index(w) for w in op.wires]
        if name in _NATIVE:
            method, arity = _NATIVE[name]
            if method is not None:
                params = [_float(p) for p in op.parameters[:arity]]
                getattr(circuit, method)(*params, *qubits)
        elif name == "GlobalPhase":
            # GlobalPhase(phi) is e^{-i phi} on every wire.
            phase -= _float(op.parameters[0])
        elif name == "Barrier":
            continue
        elif name == "BitFlip":
            for q in qubits:
                circuit.x_error(q, _float(op.parameters[0]))
        elif name == "PhaseFlip":
            for q in qubits:
                circuit.z_error(q, _float(op.parameters[0]))
        elif name == "DepolarizingChannel":
            for q in qubits:
                circuit.depolarize1(q, _float(op.parameters[0]))
        elif name == "PauliError":
            letters = op.hyperparameters["operators"]
            # One letter per wire, the first on the first wire: the order of
            # Circuit.correlated_error.
            circuit.correlated_error(qubits, [(_float(op.parameters[0]), letters)])
        elif op.has_matrix and len(qubits) <= 4:
            matrix = np.asarray(qml.math.toarray(op.matrix()), dtype=np.complex128)
            # PennyLane's matrix has the first wire as its most significant
            # bit; the simulator's has qubits[0] as its least significant.
            circuit.unitary(matrix.tolist(), list(reversed(qubits)))
        else:
            raise ValueError(f"the Qevedo simulator cannot run {name} on {len(qubits)} wires")
    return circuit, phase, starts


def _pauli_terms(observable, wire_order) -> list[tuple[str, float]] | None:
    """A Pauli-sum observable as ``(sparse label, coefficient)`` terms over
    the simulator's qubit indices, or None if it is not a Pauli sum."""
    sentence = observable.pauli_rep
    if sentence is None:
        return None
    terms = []
    for word, coefficient in sentence.items():
        coefficient = complex(qml.math.toarray(coefficient))
        if abs(coefficient.imag) > 1e-12 * max(1.0, abs(coefficient)):
            return None
        label = " ".join(f"{letter}{wire_order.index(w)}" for w, letter in word.items())
        terms.append((label, coefficient.real))
    return terms


def _real(sentence) -> bool:
    for coefficient in sentence.values():
        coefficient = complex(qml.math.toarray(coefficient))
        if abs(coefficient.imag) > 1e-12 * max(1.0, abs(coefficient)):
            return False
    return True


def _pauli_expval(tensor: np.ndarray, sentence, wire_map, cache: dict) -> float:
    """``<psi| H |psi>`` for a Pauli sum ``H`` (a PennyLane ``PauliSentence``
    with real coefficients) and a state as a tensor with one axis per wire.

    A word ``P`` with X or Y on the axes ``x`` and Z or Y on the axes ``z``
    maps ``|k>`` to ``i^(#Y) (-1)^(|k & z|) |k ^ x>``, so
    ``<psi|P|psi> = i^(#Y) sum_k conj(psi_k) psi_(k^x) (-1)^(|(k^x) & z|)``.
    The products ``conj(psi_k) psi_(k^x)`` are computed once per ``x``
    (``np.flip`` over its axes) and shared by every word with the same
    ``x``; each word then sums them over the axes outside ``z`` in one pass
    and applies its signs to the ``2^|z|`` partial sums that remain. A
    nearest-neighbour Ising Hamiltonian costs one pass over the state per
    term, not a matrix per term."""
    n = tensor.ndim
    total = 0.0
    for word, coefficient in sentence.items():
        coefficient = complex(qml.math.toarray(coefficient)).real
        xs = tuple(sorted(wire_map[w] for w, letter in word.items() if letter in "XY"))
        zs = sorted(wire_map[w] for w, letter in word.items() if letter in "YZ")
        ys = sum(1 for letter in word.values() if letter == "Y")
        products = cache.get(xs)
        if products is None:
            products = np.conj(tensor) * (np.flip(tensor, axis=xs) if xs else tensor)
            cache[xs] = products
        others = tuple(a for a in range(n) if a not in zs)
        partial = products.sum(axis=others) if others else products
        # The sign is read at k ^ x: an axis in both z and x (a Y) has its
        # bit flipped.
        for i, axis in enumerate(zs):
            shape = [1] * len(zs)
            shape[i] = 2
            partial = partial * (np.array([-1.0, 1.0] if axis in xs else [1.0, -1.0]).reshape(shape))
        value = complex(np.sum(partial)) * (1j**ys)
        total += coefficient * value.real
    return total


def _squared(observable):
    sentence = observable.pauli_rep
    return (sentence @ sentence).operation()


# Operations whose trainable parameters adjoint differentiation handles: the
# native gates with parameters (each one instruction whose parameters are
# the operation's, in order) and GlobalPhase, which does not change any
# expectation value. Anything else with a trainable parameter is decomposed
# first, as default.qubit does, and PennyLane carries the derivatives
# through the decomposition.
_DIFFERENTIABLE = {name for name, (method, arity) in _NATIVE.items() if arity} | {"GlobalPhase"}


def _adjoint_stopping_condition(op: qml.operation.Operator) -> bool:
    if not _supported(op) or op.name in _CHANNELS:
        return False
    return op.name in _DIFFERENTIABLE or not any(qml.math.requires_grad(d) for d in op.data)


def _adjoint_sentence(obs):
    """The observable as a PennyLane ``PauliSentence`` with real
    coefficients, or None. Observables without a Pauli form (``Hadamard``,
    ``Hermitian``, products with them) on up to four wires are decomposed
    from their matrix (at most 256 strings)."""
    sentence = obs.pauli_rep
    if sentence is None and obs.has_matrix and 0 < len(obs.wires) <= 4:
        matrix = np.asarray(qml.math.toarray(qml.matrix(obs, wire_order=obs.wires)), dtype=np.complex128)
        if not np.allclose(matrix, matrix.conj().T, atol=1e-10):
            return None
        sentence = qml.pauli.pauli_decompose(matrix, wire_order=obs.wires, pauli=True)
    if sentence is None or not _real(sentence):
        return None
    return sentence


def _adjoint_observable(obs) -> bool:
    return _adjoint_sentence(obs) is not None


def _adjoint_measurements_supported(tape: QuantumScript) -> bool:
    return all(
        isinstance(mp, ExpectationMP) and mp.obs is not None and _adjoint_observable(mp.obs)
        for mp in tape.measurements
    )


def _check_adjoint_measurements(tape: QuantumScript) -> None:
    if not _adjoint_measurements_supported(tape):
        raise DeviceError(
            "adjoint differentiation on the Qevedo simulator needs expectation values of "
            "Pauli words, sums of them (Hamiltonians), or observables on up to four wires; "
            "use diff_method='parameter-shift' for other measurements"
        )


@qml.transform
def _validate_adjoint(tape: QuantumScript):
    """Adjoint differentiation here: expectation values only (see
    ``_adjoint_sentence`` for the observables)."""
    _check_adjoint_measurements(tape)
    return (tape,), lambda results: results[0]


def _rust_observables(tape: QuantumScript, wire_order):
    """The tape's observables as ``(sparse label, coefficient)`` lists over
    the simulator's qubits, for ``qvd::adjoint``, and each one's identity
    term (a constant) kept apart."""
    observables, constants = [], []
    for mp in tape.measurements:
        terms = []
        for word, coefficient in _adjoint_sentence(mp.obs).items():
            label = " ".join(f"{letter}{wire_order.index(w)}" for w, letter in word.items())
            terms.append((label, complex(qml.math.toarray(coefficient)).real))
        constants.append(sum(c for label, c in terms if not label))
        observables.append([(label, c) for label, c in terms if label])
    return observables, constants


def _jacobian_format(jacobian: np.ndarray):
    """A ``(measurements, parameters)`` Jacobian in PennyLane's nesting: a
    scalar for one of each, a tuple over the longer side when the other has
    one entry, else a tuple of tuples (default.qubit's convention)."""
    jacobian = np.squeeze(jacobian)
    if jacobian.ndim == 0:
        return np.array(jacobian)
    if jacobian.ndim == 1:
        return tuple(np.array(j) for j in jacobian)
    return tuple(tuple(np.array(j) for j in row) for row in jacobian)


@qml.transform
def _rotate_for_sampling(tape: QuantumScript):
    """Tapes with shots: split into groups of qubit-wise commuting
    observables, each rotated into the computational basis. Exact tapes are
    left alone (one state serves every observable)."""
    if not tape.shots:
        return (tape,), lambda results: results[0]
    tapes, combine = split_non_commuting(tape)
    rotated = []
    for t in tapes:
        (r,), _ = diagonalize_measurements(t)
        rotated.append(r)
    return tuple(rotated), combine


def _accepts_measurement(mp) -> bool:
    return isinstance(mp, qml.measurements.SampleMeasurement) or isinstance(
        mp, qml.measurements.StateMeasurement
    )


@simulator_tracking
@single_tape_support
class QevedoDevice(Device):
    """PennyLane device on the Qevedo simulator (``qml.device("qevedo.simulator")``).

    Args:
        wires: number of wires or wire labels (``None``: those of each circuit).
        shots: default shots; ``None`` for exact results.
        seed: seed of the device's random number generator.
        method: ``"auto"``, ``"statevector"``, ``"stabilizer"``, ``"mps"``
            or ``"near_clifford"``, for circuits with shots (as
            ``qevedo.simulator.run``'s ``backend``).
        precision: ``"single"`` or ``"double"``, the state vector's
            precision for circuits with shots (exact results always use a
            double-precision state).
        max_bond_dimension, truncation_threshold: the MPS's, for circuits
            with shots.
        threads: a thread count or placement (``None``: all cores).
        propagation_above: exact expectation values of Pauli sums on a
            Clifford circuit of more than this many qubits come from Pauli
            propagation instead of a state vector.
        max_statevector_qubits: exact results of larger circuits come from
            Pauli propagation (expectation values and variances of Pauli
            sums only).
        min_abs_coefficient, max_terms: truncation of Pauli propagation
            (``0`` and ``None``: exact).
    """

    name = "qevedo.simulator"

    def __init__(
        self,
        wires=None,
        shots=None,
        *,
        seed=None,
        method: str = "auto",
        precision: str = "single",
        max_bond_dimension: int = 256,
        truncation_threshold: float = 1e-16,
        threads: int | str | None = None,
        propagation_above: int = 16,
        max_statevector_qubits: int = 30,
        min_abs_coefficient: float = 0.0,
        max_terms: int | None = None,
    ):
        super().__init__(wires=wires, shots=shots)
        if method not in BACKENDS:
            raise ValueError(f"unknown method {method!r} (one of {', '.join(BACKENDS)})")
        self._rng = np.random.default_rng(seed)
        self._method = method
        self._run_options = {
            "precision": precision,
            "max_bond_dimension": max_bond_dimension,
            "truncation_threshold": truncation_threshold,
            "threads": threads,
        }
        self._threads = threads
        self._propagation_above = propagation_above
        self._max_statevector_qubits = max_statevector_qubits
        self._min_abs_coefficient = min_abs_coefficient
        self._max_terms = max_terms
        #: The method each tape of the last ``execute`` ran on
        #: (``"pauli_propagation"`` for exact Pauli expectation values).
        self.last_methods: list[str] = []

    def preprocess_transforms(self, execution_config: ExecutionConfig | None = None):
        adjoint = execution_config is not None and execution_config.gradient_method == "adjoint"
        program = _Pipeline()
        program.add_transform(validate_device_wires, wires=self.wires, name=self.name)
        if adjoint:
            # This program runs before PennyLane's autodiff boundary, so
            # trainable parameters are visible here: decompose every
            # trainable operation the adjoint pass cannot differentiate.
            program.add_transform(no_sampling, name="adjoint + " + self.name)
            program.add_transform(_validate_adjoint)
        program.add_transform(defer_measurements, allow_postselect=False)
        program.add_transform(_rotate_for_sampling)
        program.add_transform(
            decompose,
            stopping_condition=_adjoint_stopping_condition if adjoint else _supported,
            skip_initial_state_prep=False,
            name=self.name,
        )
        if adjoint:
            # PennyLane's rule for every adjoint device: no trainable state
            # preparation, and a warning for trainable observable parameters
            # (their columns are zero, as on default.qubit and Lightning).
            program.add_transform(validate_adjoint_trainable_params)
        program.add_transform(validate_measurements, analytic_measurements=_accepts_measurement, name=self.name)
        program.add_transform(validate_observables, stopping_condition=lambda obs: True, name=self.name)
        program.add_transform(broadcast_expand)
        return program

    def execute(self, circuits, execution_config: ExecutionConfig | None = None):
        self.last_methods = []
        return tuple(self._execute(tape) for tape in circuits)

    # -- derivatives ------------------------------------------------------

    def _adjoint_possible(self, circuit: QuantumScript | None) -> bool:
        """Whether the adjoint pass can differentiate ``circuit`` (any
        circuit when None): exact, small enough for a state vector, and
        measuring expectation values the pass reads."""
        wires = self.wires if self.wires is not None else (circuit.wires if circuit is not None else ())
        if len(wires) > self._max_statevector_qubits:
            return False
        if circuit is None:
            return True
        return not circuit.shots and _adjoint_measurements_supported(circuit)

    def supports_derivatives(self, execution_config: ExecutionConfig | None = None, circuit=None) -> bool:
        if execution_config is None:
            return self._adjoint_possible(circuit)
        if execution_config.gradient_method in {"adjoint", "best", "device"}:
            return self._adjoint_possible(circuit)
        return False

    def setup_execution_config(
        self, config: ExecutionConfig | None = None, circuit: QuantumScript | None = None
    ) -> ExecutionConfig:
        config = config or ExecutionConfig()
        method = config.gradient_method
        # The base class resolves everything but the gradient method (it
        # would turn "best" into the generic "device").
        config = super().setup_execution_config(replace(config, gradient_method=None), circuit)
        if method in {"adjoint", "best", "device"} and self._adjoint_possible(circuit):
            # Derivatives on the backward pass only, unless the QNode asks
            # for grad_on_execution=True. Lightning's default (True) runs the
            # whole adjoint pass on every forward call with trainable
            # parameters: here a 20-qubit Ising energy then takes 0.32 s
            # instead of 0.076 s (24 qubits: 7.7 s instead of about 1.2 s),
            # while separate derivatives cost a gradient one more forward
            # run (12 qubits: 11.4 ms instead of 7.3 ms; 20: 0.41 s instead
            # of 0.33 s).
            grad_on_execution = False if config.grad_on_execution is None else config.grad_on_execution
            return replace(
                config,
                gradient_method="adjoint",
                use_device_gradient=True,
                grad_on_execution=grad_on_execution,
            )
        return replace(config, gradient_method=method)

    def compute_derivatives(self, circuits, execution_config: ExecutionConfig | None = None):
        return tuple(self._adjoint(tape)[1] for tape in circuits)

    def execute_and_compute_derivatives(self, circuits, execution_config: ExecutionConfig | None = None):
        self.last_methods = []
        results = tuple(self._adjoint(tape) for tape in circuits)
        return tuple(r[0] for r in results), tuple(r[1] for r in results)

    def supports_vjp(self, execution_config: ExecutionConfig | None = None, circuit=None) -> bool:
        return self.supports_derivatives(execution_config, circuit)

    def compute_vjp(self, circuits, cotangents, execution_config: ExecutionConfig | None = None):
        return tuple(self._vjp(tape, dy) for tape, dy in zip(circuits, cotangents))

    def execute_and_compute_vjp(self, circuits, cotangents, execution_config: ExecutionConfig | None = None):
        results = self.execute(circuits, execution_config)
        return results, tuple(self._vjp(tape, dy) for tape, dy in zip(circuits, cotangents))

    def _adjoint_inputs(self, tape: QuantumScript):
        """The circuit, the ``(instruction, parameter)`` pairs to
        differentiate with the Jacobian column of each, and the observables
        of one exact tape of Pauli-sum expectation values, for
        ``qvd::adjoint``."""
        if tape.shots:
            raise DeviceError("adjoint differentiation needs exact results (shots=None)")
        _check_adjoint_measurements(tape)
        wire_order = tape.wires
        circuit, _, starts = _convert(tape, wire_order)
        if circuit.has_noise():
            raise DeviceError("adjoint differentiation cannot differentiate noise channels")
        # Map PennyLane's trainable parameters (indices into the parameters
        # of all operations, then of the observables) to (instruction,
        # parameter) pairs. GlobalPhase and observable parameters get a zero
        # column: the first changes no expectation value, and PennyLane's
        # adjoint rule does not differentiate the second (it warns, in
        # preprocessing; Lightning returns zeros there too).
        trainable = list(tape.trainable_params)
        column = {index: c for c, index in enumerate(trainable)}
        requests, columns = [], []
        index = 0
        for op, start in zip(tape.operations, starts):
            for k in range(len(op.data)):
                if index in column:
                    if op.name in _NATIVE and _NATIVE[op.name][1]:
                        requests.append((start, k))
                        columns.append(column[index])
                    elif op.name != "GlobalPhase":
                        raise DeviceError(
                            f"adjoint differentiation cannot differentiate {op.name} on the Qevedo simulator"
                        )
                index += 1
        observables, constants = _rust_observables(tape, wire_order)
        return circuit, requests, columns, len(trainable), observables, constants

    def _adjoint(self, tape: QuantumScript):
        """Values and Jacobian of one exact tape of Pauli-sum expectation
        values, by the Rust adjoint pass (``qvd::adjoint``)."""
        circuit, requests, columns, trainable, observables, constants = self._adjoint_inputs(tape)
        if circuit.num_qubits == 0:
            values, partial = [0.0] * len(observables), [[] for _ in observables]
        else:
            values, partial = _adjoint_gradient(circuit, requests, observables, threads=self._threads)
        jacobian = np.zeros((len(observables), trainable))
        if requests:
            jacobian[:, columns] = np.asarray(partial).reshape(len(observables), len(requests))
        self.last_methods.append("adjoint")
        values = tuple(np.float64(v + c) for v, c in zip(values, constants))
        return (values[0] if len(values) == 1 else values), _jacobian_format(jacobian)

    def _vjp(self, tape: QuantumScript, cotangent):
        """``sum_m cotangent_m d<O_m>/dx`` for one exact tape, by one adjoint
        pass on the single observable ``sum_m cotangent_m O_m``.

        The Jacobian costs one backward state (``O_m psi``, carried back
        through the circuit and dotted at every parameter) per measured
        observable; the derivative is linear in the observable, so a
        vector-Jacobian product needs only one, whatever the number of
        expectation values (as Lightning's adjoint VJP). PennyLane asks for
        it when the QNode has ``device_vjp=True``. Batched cotangents (one
        row of the Jacobian at a time, e.g. from ``jax.jacobian``) are
        contracted with the Jacobian instead."""
        circuit, requests, columns, trainable, observables, _ = self._adjoint_inputs(tape)
        dy = np.asarray(qml.math.toarray(cotangent), dtype=float)
        count = len(observables)
        if dy.size != count:
            # Batched: (batch,) for one measurement, (measurements, batch)
            # for several.
            _, jacobian = self._adjoint(tape)
            jacobian = np.asarray(jacobian, dtype=float).reshape(count, trainable)
            rows = dy.reshape(count, -1)
            return tuple(np.asarray(jacobian.T @ rows))
        self.last_methods.append("adjoint")
        weights = dy.reshape(count)
        combined = [(label, c * w) for terms, w in zip(observables, weights) for label, c in terms if w != 0]
        vjp = np.zeros(trainable)
        if requests and combined and circuit.num_qubits:
            _, partial = _adjoint_gradient(circuit, requests, [combined], threads=self._threads)
            # Each trainable parameter is one (instruction, parameter)
            # pair, so the columns are distinct.
            vjp[columns] = np.asarray(partial[0])
        return tuple(np.float64(v) for v in vjp)

    # -- one tape ---------------------------------------------------------

    def _execute(self, tape: QuantumScript):
        wire_order = tape.wires
        circuit, phase = to_circuit(tape, wire_order)
        if tape.shots:
            return self._sampled(tape, circuit, wire_order)
        if circuit.has_noise():
            raise ValueError(
                "noise channels need shots on the Qevedo simulator "
                "(it samples them exactly; for exact noisy results use default.mixed)"
            )
        if self._use_propagation(tape, circuit):
            self.last_methods.append("pauli_propagation")
            return self._propagated(tape, circuit, wire_order)
        self.last_methods.append("statevector")
        if circuit.num_qubits and _adjoint_measurements_supported(tape):
            # Expectation values only: the Rust pass of the adjoint method
            # without parameters (one forward run, one gather per Pauli
            # string, one dot product) instead of returning the state to
            # NumPy, reordering it and summing there: 0.066 s against about
            # 0.30 s for a 20-qubit Ising energy.
            observables, constants = _rust_observables(tape, wire_order)
            values, _ = _adjoint_gradient(circuit, [], observables, threads=self._threads)
            results = tuple(np.float64(v + c) for v, c in zip(values, constants))
            return results[0] if len(results) == 1 else results
        state = self._state(circuit, phase)
        # default.qubit's own exact measurement functions, on wires renamed
        # to the state's axes 0..n-1 (an observable is applied to the state,
        # Hamiltonians as sums, so nothing needs rotating first).
        wire_map = {w: i for i, w in enumerate(wire_order)}
        tensor = state.reshape([2] * len(wire_order)) if len(wire_order) else state
        cache = {}
        results = tuple(self._exact(mp, tensor, wire_map, cache) for mp in tape.measurements)
        return results[0] if len(results) == 1 else results

    @staticmethod
    def _exact(mp, tensor, wire_map, cache):
        # Pauli sums (Hamiltonians) directly on the state; the rest through
        # default.qubit's measurement functions.
        if isinstance(mp, (ExpectationMP, VarianceMP)) and mp.obs is not None:
            sentence = mp.obs.pauli_rep
            if sentence is not None and _real(sentence):
                mean = _pauli_expval(tensor, sentence, wire_map, cache)
                if isinstance(mp, ExpectationMP):
                    return np.float64(mean)
                second = _pauli_expval(tensor, sentence @ sentence, wire_map, cache)
                return np.float64(max(second - mean * mean, 0.0))
        return _measure(mp.map_wires(wire_map), tensor)

    def _state(self, circuit: Circuit, phase: float) -> np.ndarray:
        n = circuit.num_qubits
        if n == 0:
            return np.array([cmath.exp(1j * phase)], dtype=np.complex128)
        state = np.asarray(_statevector(circuit, threads=self._threads), dtype=np.complex128)
        # The simulator's index has qubit 0 as its lowest bit; PennyLane's
        # has the first wire as its highest.
        if n > 1:
            state = state.reshape([2] * n).transpose(list(reversed(range(n)))).reshape(-1)
        return state * cmath.exp(1j * phase)

    def _use_propagation(self, tape: QuantumScript, circuit: Circuit) -> bool:
        n = circuit.num_qubits
        if n <= self._propagation_above:
            return False
        for mp in tape.measurements:
            if not isinstance(mp, (ExpectationMP, VarianceMP)) or mp.obs is None or mp.obs.pauli_rep is None:
                if n > self._max_statevector_qubits:
                    raise ValueError(
                        f"exact {type(mp).__name__} of {n} qubits: a state vector of more than "
                        f"{self._max_statevector_qubits} qubits is refused (raise max_statevector_qubits), "
                        "and Pauli propagation gives expectation values and variances of Pauli sums only"
                    )
                return False
        if n > self._max_statevector_qubits:
            return True
        from qevedo.simulator import choose_backend

        return choose_backend(circuit) == "stabilizer"

    def _expval(self, circuit: Circuit, observable, wire_order) -> float:
        terms = _pauli_terms(observable, wire_order)
        constant = sum(c for label, c in terms if not label)
        terms = [(label, c) for label, c in terms if label]
        if not terms:
            return constant
        result = _expectation(
            circuit,
            terms,
            min_abs_coefficient=self._min_abs_coefficient,
            max_terms=self._max_terms,
            threads=self._threads,
        )
        return constant + result.value

    def _propagated(self, tape: QuantumScript, circuit: Circuit, wire_order):
        results = []
        for mp in tape.measurements:
            mean = self._expval(circuit, mp.obs, wire_order)
            if isinstance(mp, VarianceMP):
                second = self._expval(circuit, _squared(mp.obs), wire_order)
                results.append(np.float64(max(second - mean * mean, 0.0)))
            else:
                results.append(np.float64(mean))
        return results[0] if len(results) == 1 else tuple(results)

    def _sampled(self, tape: QuantumScript, circuit: Circuit, wire_order):
        n = circuit.num_qubits
        total = tape.shots.total_shots
        for q in range(n):
            circuit.measure(q, q)
        if n:
            seed = int(self._rng.integers(2**63))
            out = _run(circuit, total, backend=self._method, seed=seed, **self._run_options)
            self.last_methods.append(out.backend)
            outcomes = _Outcomes(out.counts, n, self._rng)
        else:
            self.last_methods.append("none")
            outcomes = _Outcomes({"": total}, 0, self._rng)
        results = []
        for lower, upper in tape.shots.bins():
            measured = []
            for mp in tape.measurements:
                if _plain_counts(mp):
                    measured.append(outcomes.counts(lower, upper, mp, wire_order))
                else:
                    measured.append(mp.process_samples(outcomes.samples()[lower:upper], wire_order))
            results.append(tuple(measured))
        if len(tape.measurements) == 1:
            results = [r[0] for r in results]
        return tuple(results) if tape.shots.has_partitioned_shots else results[0]


def _plain_counts(mp) -> bool:
    return (
        isinstance(mp, qml.measurements.CountsMP)
        and mp.obs is None
        and mp.mv is None
        and not mp.all_outcomes
    )


class _Outcomes:
    """The shots of one run, as the simulator's distinct outcomes and, per
    shot, the index of its outcome, in uniformly random order (a random
    order of independent draws has the distribution of the order they were
    drawn in).

    ``counts`` answers ``qml.counts`` from the distinct outcomes alone, one
    string per outcome instead of one per shot: PennyLane's own
    ``CountsMP.process_samples`` joins a string per shot, 90% of the time of
    10,000 shots of a 100-qubit GHZ state, and grouping the shot rows with
    ``np.unique(axis=0)`` took 1.36 of 1.68 s at 1000 qubits. ``samples``
    builds the ``(shots, wires)`` array PennyLane's other measurements need,
    once, on first use."""

    def __init__(self, counts: dict[str, int], num_bits: int, rng):
        self.keys = list(counts)
        labels = np.repeat(np.arange(len(self.keys)), [counts[k] for k in self.keys])
        self.labels = labels[rng.permutation(len(labels))]
        self.num_bits = num_bits
        self._samples = None

    def samples(self) -> np.ndarray:
        if self._samples is None:
            n = self.num_bits
            if n == 0:
                rows = np.zeros((len(self.keys), 0), dtype=np.int64)
            else:
                # '0' and '1' are bytes 48 and 49; classical bit 0 (qubit 0,
                # the first wire) is the last character.
                raw = np.frombuffer("".join(self.keys).encode("ascii"), dtype=np.uint8)
                rows = (raw.reshape(len(self.keys), n)[:, ::-1] - np.uint8(48)).astype(np.int64)
            self._samples = rows[self.labels]
        return self._samples

    def counts(self, lower: int, upper: int, mp, wire_order) -> dict:
        """``qml.counts(wires=...)`` of shots ``lower:upper``, as PennyLane
        returns it: sorted bitstring keys, the first wire on the left, NumPy
        integer counts, observed outcomes only."""
        n = self.num_bits
        columns = [wire_order.index(w) for w in mp.wires] if mp.wires else list(range(n))
        tally = np.bincount(self.labels[lower:upper], minlength=len(self.keys))
        out: dict[str, int] = {}
        for key, count in zip(self.keys, tally.tolist()):
            if count:
                label = "".join(key[n - 1 - c] for c in columns)
                out[label] = out.get(label, 0) + count
        return {label: np.int64(out[label]) for label in sorted(out)}
