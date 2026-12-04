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
  Everything else (``qml.state``, ``qml.probs``, ``qml.density_matrix``,
  any observable) is computed by PennyLane from the final state vector,
  which the simulator returns in double precision, global phase included.

Gates are read as the simulator's native gates where one matches exactly
(``PauliX``...``Toffoli``, ``CSWAP``, ``IsingXX``, ``IsingZZ``, ``U3``,
``PhaseShift``, controlled rotations; ``GlobalPhase`` as a phase), other
gates through PennyLane's decompositions, and gates without a decomposition
on up to four wires (``QubitUnitary``) as their matrices. Mid-circuit
measurements, ``qml.cond`` and resets are deferred by PennyLane
(``qml.defer_measurements``), which keeps a Clifford circuit Clifford when
the conditioned gates are Pauli corrections. Gradients use PennyLane's
parameter shift (``diff_method="best"`` picks it), which is exact.
"""

from __future__ import annotations

import cmath
import numpy as np
import pennylane as qml
from pennylane.devices import Device, ExecutionConfig
from pennylane.devices.modifiers import simulator_tracking, single_tape_support
from pennylane.devices.qubit import measure as _measure
from pennylane.devices.preprocess import (
    decompose,
    validate_device_wires,
    validate_measurements,
    validate_observables,
)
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
    wire_order = qml.wires.Wires(tape.wires if wire_order is None else wire_order)
    circuit = Circuit(len(wire_order))
    phase = 0.0
    for op in tape.operations:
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
    return circuit, phase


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
        program = _Pipeline()
        program.add_transform(validate_device_wires, wires=self.wires, name=self.name)
        program.add_transform(defer_measurements, allow_postselect=False)
        program.add_transform(_rotate_for_sampling)
        program.add_transform(
            decompose,
            stopping_condition=_supported,
            skip_initial_state_prep=False,
            name=self.name,
        )
        program.add_transform(validate_measurements, analytic_measurements=_accepts_measurement, name=self.name)
        program.add_transform(validate_observables, stopping_condition=lambda obs: True, name=self.name)
        program.add_transform(broadcast_expand)
        return program

    def execute(self, circuits, execution_config: ExecutionConfig | None = None):
        self.last_methods = []
        return tuple(self._execute(tape) for tape in circuits)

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
