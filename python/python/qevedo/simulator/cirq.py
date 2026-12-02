"""The Qevedo simulator inside Cirq: a ``cirq.Sampler`` and a converter.

With ``qevedo-simulator`` and Cirq installed::

    import cirq
    from qevedo.simulator.cirq import QevedoSampler, final_state_vector

    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.measure(a, b, key="m"))

    sampler = QevedoSampler()
    result = sampler.run(circuit, repetitions=1000)    # a cirq.Result
    counts = result.histogram(key="m")

    state = final_state_vector(cirq.Circuit(cirq.H(a), cirq.CNOT(a, b)))

The sampler runs circuits with ``qevedo.simulator.run``, so it chooses the
method the same way as the Python API and the Qiskit backend: the
stabilizer backend for Clifford circuits, the near-Clifford backend for
Clifford circuits with a few non-Clifford rotations, the state vector, or a
matrix product state. Everything else of ``cirq.Sampler`` comes with it:
``run_sweep`` over parameter sweeps, ``sample`` (a pandas frame),
``run_batch`` and ``sample_expectation_values``.

What is read, exactly (the converter keeps the unitary, global phase
included, and ``final_state_vector`` returns it):

- **Gates.** Each gate's matrix is matched to the simulator's own gates up to
  a global phase, which is kept aside: one-qubit gates as ``x``, ``y``,
  ``z``, ``h``, ``s``, ``sdg``, ``sx``, ``sxdg``, a phase gate or ``u``;
  two-qubit gates as ``swap``, a controlled one-qubit gate with either qubit
  as control (``cx``, ``cy``, ``cz``, or a phase and ``cp``, ``crx``,
  ``cry``, ``crz``), ``rzz`` or ``rxx``; ``CCX``, ``CCZ`` and ``CSWAP``. So
  Cirq's many spellings of one gate (``X**0.5``, ``rx(pi/2)``,
  ``PhasedXPowGate``, ``CZ**1``, ``CXPowGate``) all land on the same native
  gate, and a Clifford circuit is recognised as one whatever gate family it
  is written in. Other Clifford gates (``ISWAP``, ``FSimGate(π/2, 0)``,
  Clifford ``MatrixGate``s) are decomposed by Cirq or rebuilt from their
  stabilizer tableaux into those. Other gates on up to four qubits
  (``FSimGate``, ``ISwapPowGate``, ``MatrixGate``, ...) run as their exact
  matrices, and larger ones through their Cirq decompositions.
- **Measurements, resets.** ``cirq.measure`` on any number of qubits with
  any key, ``invert_mask`` included, anywhere in the circuit; repeated keys
  (a key measured again, as in ``CircuitOperation`` loops) become Cirq's
  records, one instance per measurement. ``cirq.reset``.
- **Classical control.** ``op.with_classical_controls(key)`` on a key of one
  measured qubit, with a body that is a Pauli up to phase (the corrections
  of teleportation and measurement-based resets), becomes the simulator's
  classical feedback, so a Clifford dynamic circuit stays on the stabilizer
  backend. Other conditions and bodies are rejected.
- **Noise.** Channels that are Pauli channels, whatever they are written
  as: ``cirq.depolarize`` (on any number of qubits), ``bit_flip``,
  ``phase_flip``, ``asymmetric_depolarize``, ``phase_damp``, ``PauliString``
  mixtures, and any mixture or Kraus channel whose Pauli transfer is
  diagonal. A noise model given as ``noise=`` (anything Cirq takes as
  ``cirq.NOISE_MODEL_LIKE``) is applied with ``Circuit.with_noise``. Noisy
  circuits run on the stabilizer and near-Clifford backends. Channels that
  are not Pauli channels (amplitude damping, generalized amplitude damping,
  readout confusion matrices) are rejected, naming the operation.

Qubits are ordered by ``qubit_order`` (Cirq's default: sorted), the first
being the most significant bit of ``final_state_vector``'s index, as in
Cirq.
"""

from __future__ import annotations

import cmath
import itertools
import math
from collections.abc import Sequence

import cirq
import numpy as np

from qevedo.simulator import BACKENDS, Circuit
from qevedo.simulator import run as _run
from qevedo.simulator import statevector as _qvd_statevector

__all__ = ["QevedoSampler", "from_cirq", "final_state_vector"]

_ATOL = 1e-9
# Largest gate kept as one matrix; larger ones go through their decompositions.
_MAX_MATRIX_QUBITS = 4

_I2 = np.eye(2, dtype=complex)
_PAULIS = {
    "I": _I2,
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
_S = np.diag([1, 1j])
_SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
# One-qubit gates with a name of their own, tried before the general `u`.
# All Clifford: the backends read them without an angle to round.
_NAMED_1Q = [
    ("x", _PAULIS["X"]),
    ("y", _PAULIS["Y"]),
    ("z", _PAULIS["Z"]),
    ("h", np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)),
    ("s", _S),
    ("sdg", _S.conj()),
    ("sx", _SX),
    ("sxdg", _SX.conj().T),
]
# Controlled gates with a name of their own, by the target's matrix.
_NAMED_CONTROLLED = [("cx", _PAULIS["X"]), ("cy", _PAULIS["Y"]), ("cz", _PAULIS["Z"])]
_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
_H2 = np.kron(_NAMED_1Q[3][1], _NAMED_1Q[3][1])
_CCX = cirq.unitary(cirq.CCX)
_CCZ = cirq.unitary(cirq.CCZ)
_CSWAP = cirq.unitary(cirq.CSWAP)
# Stim's code of each Pauli letter, the order of `pauli_channel_2`.
_CODE = {"I": 0, "X": 1, "Y": 2, "Z": 3}


def _phase_to(u: np.ndarray, v: np.ndarray) -> float | None:
    """``g`` with ``u = e^{ig} v`` if there is one (to ``_ATOL``), else None."""
    overlap = np.vdot(v, u) / u.shape[0]
    if abs(abs(overlap) - 1) > 1e-7:
        return None
    g = cmath.phase(overlap)
    return g if np.allclose(u, cmath.exp(1j * g) * v, atol=1e-7) else None


def _euler(u: np.ndarray) -> tuple[float, float, float, float]:
    """``(θ, φ, λ, γ)`` with ``u = e^{iγ} U(θ, φ, λ)``, Qiskit's ``U``:
    ``[[cos θ/2, -e^{iλ} sin θ/2], [e^{iφ} sin θ/2, e^{i(φ+λ)} cos θ/2]]``."""
    a, b, c, d = u[0, 0], u[0, 1], u[1, 0], u[1, 1]
    theta = 2 * math.atan2(abs(c), abs(a))
    if abs(c) < _ATOL:
        # Diagonal: e^{iγ} diag(1, e^{i(φ+λ)}); put it all in λ.
        gamma = cmath.phase(a)
        return 0.0, 0.0, cmath.phase(d / a), gamma
    if abs(a) < _ATOL:
        # Anti-diagonal: -e^{iγ}e^{iλ} = b, e^{iγ}e^{iφ} = c; take λ = 0.
        gamma = cmath.phase(-b)
        return theta, cmath.phase(c) - gamma, 0.0, gamma
    gamma = cmath.phase(a)
    phi = cmath.phase(c) - gamma
    lam = cmath.phase(-b) - gamma
    return theta, phi, lam, gamma


def _snap(angle: float) -> float:
    """An angle within 1e-12 of a multiple of π/4 set to it exactly, so that
    Clifford and T angles from floating-point matrices are read as such."""
    k = round(angle / (math.pi / 4))
    return k * (math.pi / 4) if abs(angle - k * (math.pi / 4)) < 1e-12 else angle


def _zero(angle: float, period: float = 4 * math.pi) -> bool:
    """Whether an angle is a multiple of ``period`` (4π for controlled
    rotations, whose 2π turn is a Z on the control)."""
    return abs(math.remainder(angle, period)) < 1e-12


def _product(letters: str) -> np.ndarray:
    """The Pauli product of ``letters``, the first on the most significant bit."""
    p = np.array([[1]], dtype=complex)
    for letter in letters:
        p = np.kron(p, _PAULIS[letter])
    return p


def _pauli_letters(u: np.ndarray) -> str | None:
    """The Pauli product (one letter per qubit, Cirq's big-endian order)
    that ``u`` is up to phase, or None."""
    k = round(math.log2(u.shape[0]))
    for letters in itertools.product("IXYZ", repeat=k):
        if _phase_to(u, _product("".join(letters))) is not None:
            return "".join(letters)
    return None


class _Recipe:
    """One gate as the simulator's gates on local qubits ``0..k-1`` (Cirq's
    order of the operation's qubits) and the global phase it drops.

    ``steps`` holds ``("gate", name, qubits, params)`` and
    ``("unitary", matrix, qubits, None)``. Recipes are made once per distinct
    gate in a circuit, so a gate repeated a thousand times is matched once.
    """

    def __init__(self):
        self.phase = 0.0
        self.steps: list[tuple] = []

    def gate(self, name: str, qubits: list[int], params: Sequence[float] = ()) -> None:
        self.steps.append(("gate", name, qubits, list(params)))

    def one_qubit(self, u: np.ndarray, q: int) -> None:
        g = _phase_to(u, _I2)
        if g is not None:
            self.phase += g
            return
        for name, v in _NAMED_1Q:
            g = _phase_to(u, v)
            if g is not None:
                self.phase += g
                self.gate(name, [q])
                return
        theta, phi, lam, gamma = _euler(u)
        self.phase += gamma
        if theta == 0.0:
            self.gate("p", [q], [_snap(lam)])
        else:
            self.gate("u", [q], [_snap(theta), _snap(phi), _snap(lam)])

    def controlled(self, u: np.ndarray, c: int, t: int) -> bool:
        """``u`` (big-endian on ``(c, t)``) as ``e^{iγ}`` times a controlled
        one-qubit gate with control ``c``, if it is one."""
        blocks = u.reshape(2, 2, 2, 2)  # [c_out, t_out, c_in, t_in]
        if not (np.allclose(blocks[0, :, 1, :], 0, atol=1e-7) and np.allclose(blocks[1, :, 0, :], 0, atol=1e-7)):
            return False
        gamma = _phase_to(blocks[0, :, 0, :], _I2)
        if gamma is None:
            return False
        v = blocks[1, :, 1, :] * cmath.exp(-1j * gamma)
        self.phase += gamma
        for name, w in _NAMED_CONTROLLED:
            g = _phase_to(v, w)
            if g is not None and abs(g) < 1e-9:
                self.gate(name, [c, t])
                return True
        # Only gates the backends know as gates (cp, crx, cry, crz): Qiskit's
        # cu would be a matrix, which the stabilizer and near-Clifford
        # backends cannot read.
        if abs(v[0, 1]) < _ATOL and abs(v[1, 0]) < _ATOL:
            # Controlled diag(e^{ia}, e^{ib}) = p(a) on the control, then cp(b - a).
            a = cmath.phase(v[0, 0])
            self._phase_gate(c, a)
            self.gate("cp", [c, t], [_snap(cmath.phase(v[1, 1] / v[0, 0]))])
            return True
        # v = e^{iα} RZ(φ) RY(θ) RZ(λ), Qiskit's U up to phase; the
        # controlled version is p(α) on the control and controlled rotations
        # (one crx when v is an X rotation).
        theta, phi, lam, gamma = _euler(v)
        alpha = gamma + (phi + lam) / 2
        if _zero(phi + math.pi / 2) and _zero(lam - math.pi / 2):
            # RZ(-π/2) RY(θ) RZ(π/2) = RX(θ).
            self._phase_gate(c, alpha)
            self.gate("crx", [c, t], [_snap(theta)])
            return True
        self._phase_gate(c, alpha)
        for name, angle in (("crz", lam), ("cry", theta), ("crz", phi)):
            if not _zero(angle):
                self.gate(name, [c, t], [_snap(angle)])
        return True

    def _phase_gate(self, q: int, angle: float) -> None:
        if not _zero(angle, 2 * math.pi):
            self.gate("p", [q], [_snap(angle)])

    def two_qubit(self, u: np.ndarray) -> bool:
        g = _phase_to(u, _SWAP)
        if g is not None:
            self.phase += g
            self.gate("swap", [0, 1])
            return True
        # Control on either qubit (swapping the factors for the second).
        if self.controlled(u, 0, 1) or self.controlled(_SWAP @ u @ _SWAP, 1, 0):
            return True
        # rzz(θ) = diag(e^{-iθ/2}, e^{iθ/2}, e^{iθ/2}, e^{-iθ/2}); rxx the same in X.
        for name, w in (("rzz", u), ("rxx", _H2 @ u @ _H2)):
            d = np.diag(w)
            if np.allclose(w, np.diag(d), atol=1e-7) and abs(d[0] - d[3]) < 1e-7 and abs(d[1] - d[2]) < 1e-7:
                theta = cmath.phase(d[1] / d[0])
                self.phase += cmath.phase(d[0]) + theta / 2
                self.gate(name, [0, 1], [_snap(theta)])
                return True
        return False

    def three_qubit(self, u: np.ndarray) -> bool:
        for name, v in (("ccx", _CCX), ("cswap", _CSWAP)):
            g = _phase_to(u, v)
            if g is not None:
                self.phase += g
                self.gate(name, [0, 1, 2])
                return True
        g = _phase_to(u, _CCZ)
        if g is not None:
            self.phase += g
            self.gate("h", [2])
            self.gate("ccx", [0, 1, 2])
            self.gate("h", [2])
            return True
        return False

    def decomposed(self, op: cirq.Operation, parts, u: np.ndarray | None, recipe_of) -> bool:
        """``op`` (on ``LineQubit``s ``0..k-1``) as ``parts``, operations on
        the same qubits (by default Cirq's decomposition)."""
        if parts is None:
            parts = cirq.decompose_once(op, default=None)
        if not parts:
            return False
        if u is not None:
            # Decompositions may drop a global phase; put it back.
            d = cirq.Circuit(parts).unitary(qubit_order=op.qubits, qubits_that_should_be_present=op.qubits)
            g = _phase_to(u, d)
            if g is None:
                return False
            self.phase += g
        index = {q: i for i, q in enumerate(op.qubits)}
        for part in parts:
            sub = recipe_of(part.with_qubits(*cirq.LineQubit.range(len(part.qubits))))
            self.phase += sub.phase
            local = [index[q] for q in part.qubits]
            for kind, what, qubits, params in sub.steps:
                self.steps.append((kind, what, [local[q] for q in qubits], params))
        return True


def _unitary_recipe(op: cirq.Operation, recipe_of) -> _Recipe:
    """The recipe of a unitary operation on ``LineQubit``s ``0..k-1``."""
    recipe = _Recipe()
    k = len(op.qubits)
    if k == 0:
        recipe.phase = cmath.phase(complex(cirq.unitary(op)[0, 0]))
        return recipe
    if k > _MAX_MATRIX_QUBITS:
        if not recipe.decomposed(op, None, None, recipe_of):
            raise ValueError(f"cannot simulate {op!r}: a gate on {k} qubits with no decomposition")
        return recipe
    u = cirq.unitary(op)
    if k == 1:
        recipe.one_qubit(u, 0)
        return recipe
    if (k == 2 and recipe.two_qubit(u)) or (k == 3 and recipe.three_qubit(u)):
        return recipe
    # A Clifford gate the matching missed (ISWAP, a Clifford MatrixGate):
    # Cirq's decomposition into smaller gates keeps the circuit on the
    # stabilizer backend.
    if cirq.has_stabilizer_effect(op):
        for parts in (cirq.decompose_once(op, default=None), _clifford_parts(u, op.qubits)):
            attempt = _Recipe()
            if parts and attempt.decomposed(op, parts, u, recipe_of) and _all_clifford(attempt):
                return attempt
    # Qevedo's matrices index qubits little-endian, Cirq's big-endian.
    recipe.steps.append(("unitary", u.tolist(), list(reversed(range(k))), None))
    return recipe


def _clifford_parts(u: np.ndarray, qubits: Sequence[cirq.Qid]) -> list[cirq.Operation] | None:
    """A Clifford unitary as Cirq's H, S and CZ-type gates, through its
    tableau: the image ``u P u†`` of each ``X_j`` and ``Z_j``, as a signed
    Pauli product. Cirq's own decompositions of Clifford gates (a Clifford
    ``MatrixGate``, ``FSimGate(π/2, 0)``) can go through non-Clifford angles."""
    k = len(qubits)
    xs = np.zeros((2 * k, k), dtype=bool)
    zs = np.zeros((2 * k, k), dtype=bool)
    rs = np.zeros(2 * k, dtype=bool)
    for row, (letter, j) in enumerate([("X", j) for j in range(k)] + [("Z", j) for j in range(k)]):
        p = _product("I" * j + letter + "I" * (k - j - 1))
        image = u @ p @ u.conj().T
        letters = _pauli_letters(image)
        if letters is None:
            return None
        sign = _phase_to(image, _product(letters))
        rs[row] = abs(sign) > 1  # 0 or π
        xs[row] = [c in "XY" for c in letters]
        zs[row] = [c in "ZY" for c in letters]
    tableau = cirq.CliffordTableau(k, rs=rs, xs=xs, zs=zs)
    return cirq.decompose_clifford_tableau_to_operations(list(qubits), tableau)


def _all_clifford(recipe: _Recipe) -> bool:
    """Whether every step is a gate the stabilizer backend reads."""
    for kind, name, _, params in recipe.steps:
        if kind != "gate" or name in ("t", "tdg", "ch", "crx", "cry", "crz", "ccx", "cswap"):
            return False
        # A controlled phase is Clifford at multiples of π, the rest at π/2.
        if any(not _zero(angle, math.pi if name == "cp" else math.pi / 2) for angle in params):
            return False
    return True


def _hashable(gate: cirq.Gate | None) -> cirq.Gate | None:
    """The gate as a cache key, or None for gates that cannot be one
    (``KrausChannel`` and other gates holding arrays are unhashable)."""
    try:
        hash(gate)
    except TypeError:
        return None
    return gate


class _Converter:
    """Builds one Qevedo ``Circuit`` from a resolved Cirq circuit."""

    def __init__(self, qubits: Sequence[cirq.Qid]):
        self.index = {q: i for i, q in enumerate(qubits)}
        self.out = Circuit(len(qubits))
        self.phase = 0.0
        self.clbits = 0
        # key -> list of clbit lists, one per measurement instance.
        self.keys: dict[str, list[list[int]]] = {}
        self._recipes: dict = {}
        self._channels: dict = {}
        self._kinds: dict = {}
        self._bodies: dict = {}

    def recipe(self, op: cirq.Operation) -> _Recipe:
        """``op``'s recipe, cached by its gate."""
        gate = _hashable(op.gate)
        if gate is None:
            local = op.with_qubits(*cirq.LineQubit.range(len(op.qubits)))
            return _unitary_recipe(local, self.recipe)
        recipe = self._recipes.get(gate)
        if recipe is None:
            recipe = _unitary_recipe(gate.on(*cirq.LineQubit.range(len(op.qubits))), self.recipe)
            self._recipes[gate] = recipe
        return recipe

    def unitary(self, op: cirq.Operation) -> None:
        recipe = self.recipe(op)
        self.phase += recipe.phase
        qs = [self.index[q] for q in op.qubits]
        for kind, what, local, params in recipe.steps:
            qubits = [qs[q] for q in local]
            if kind == "gate":
                self.out.gate(what, qubits, params)
            else:
                self.out.unitary(what, qubits)

    def measurement(self, op: cirq.Operation, gate: cirq.MeasurementGate) -> None:
        if gate.confusion_map:
            raise ValueError(f"cannot simulate {op!r}: confusion matrices are not Pauli channels")
        qs = [self.index[q] for q in op.qubits]
        invert = gate.full_invert_mask()
        bits = list(range(self.clbits, self.clbits + len(qs)))
        self.clbits += len(qs)
        for q, c, flip in zip(qs, bits, invert):
            # X, measure, X: records the flipped value and leaves the state
            # as measuring without the flip would.
            if flip:
                self.out.gate("x", [q])
            self.out.measure(q, c)
            if flip:
                self.out.gate("x", [q])
        self.keys.setdefault(str(gate.mkey), []).append(bits)

    def controlled(self, op: cirq.ClassicallyControlledOperation) -> None:
        conditions = list(op.classical_controls)
        body = op.without_classical_controls()
        if len(conditions) != 1 or type(conditions[0]) is not cirq.KeyCondition:
            raise ValueError(f"cannot simulate {op!r}: only a condition on one measurement key is supported")
        condition = conditions[0]
        instances = self.keys.get(str(condition.key))
        if not instances:
            raise ValueError(f"cannot simulate {op!r}: key {condition.key} is not measured before it")
        bits = instances[condition.index] if -len(instances) <= condition.index < len(instances) else None
        if bits is None or len(bits) != 1:
            raise ValueError(
                f"cannot simulate {op!r}: the condition must read one measured qubit "
                "(a key of several qubits is true when any of them is, which is not classical feedback)"
            )
        gate = _hashable(body.gate)
        letters = self._bodies.get(gate, False) if gate is not None else False
        if letters is False:
            letters = _pauli_letters(cirq.unitary(body)) if len(body.qubits) <= 3 and cirq.has_unitary(body) else None
            if gate is not None:
                self._bodies[gate] = letters
        if letters is None:
            raise ValueError(f"cannot simulate {op!r}: a classically controlled body must be a Pauli")
        # A phase under a condition is a phase of one branch only, which no
        # measurement sees; it is not added to the circuit's.
        for q, letter in zip(body.qubits, letters):
            if letter != "I":
                self.out.feedback(letter, self.index[q], bits[0])

    def noise(self, op: cirq.Operation) -> None:
        gate = _hashable(op.gate)
        products = self._channels.get(gate) if gate is not None else None
        if products is None:
            products = _pauli_channel(op)
            if products is None:
                raise ValueError(f"cannot simulate {op!r}: it is not a Pauli channel")
            products = [(p, letters) for p, letters in products if p > 1e-15 and set(letters) != {"I"}]
            if gate is not None:
                self._channels[gate] = products
        if not products:
            return
        qs = [self.index[q] for q in op.qubits]
        if len(qs) == 1:
            p = {letters: prob for prob, letters in products}
            self.out.pauli_channel_1(qs[0], p.get("X", 0.0), p.get("Y", 0.0), p.get("Z", 0.0))
        elif len(qs) == 2:
            probabilities = [0.0] * 15
            for prob, letters in products:
                probabilities[4 * _CODE[letters[0]] + _CODE[letters[1]] - 1] += prob
            self.out.pauli_channel_2(qs[0], qs[1], probabilities)
        else:
            self.out.correlated_error(qs, products)

    def operation(self, op: cirq.Operation) -> None:
        op = op.untagged
        if isinstance(op, cirq.ClassicallyControlledOperation):
            self.controlled(op)
            return
        # What an operation is depends on its gate alone; classify each
        # distinct gate once (Cirq's protocol checks cost microseconds each).
        gate = _hashable(op.gate)
        kind = self._kinds.get(gate) if gate is not None else None
        if kind is None:
            kind = _kind(op)
            if gate is not None:
                self._kinds[gate] = kind
        if kind == "unitary":
            self.unitary(op)
        elif kind == "noise":
            self.noise(op)
        elif kind == "measure":
            self.measurement(op, op.gate)
        elif kind == "reset":
            self.out.reset(self.index[op.qubits[0]])
        elif kind == "subcircuit":
            for part in op.mapped_circuit(deep=True).all_operations():
                self.operation(part)
        elif kind == "decompose":
            parts = cirq.decompose_once(op, default=None)
            if not parts:
                raise ValueError(f"cannot simulate {op!r}")
            for part in parts:
                self.operation(part)
        elif kind != "identity":
            raise ValueError(f"cannot simulate {op!r}: {kind}")


def _kind(op: cirq.Operation) -> str:
    """How the converter reads an (untagged, unconditional) operation."""
    gate = op.gate
    if isinstance(gate, cirq.MeasurementGate):
        return "measure"
    if isinstance(gate, cirq.ResetChannel):
        return "reset"
    if isinstance(gate, cirq.IdentityGate):
        return "identity"
    if isinstance(op, cirq.CircuitOperation):
        return "subcircuit"
    if cirq.is_measurement(op):
        return "only computational-basis measurements are supported"
    if cirq.has_unitary(op):
        return "unitary"
    if cirq.has_mixture(op) or cirq.has_kraus(op):
        return "noise"
    return "decompose"


def _pauli_channel(op: cirq.Operation) -> list[tuple[float, str]] | None:
    """A channel as ``[(probability, letters)]`` if it is a Pauli channel."""
    k = len(op.qubits)
    if cirq.has_mixture(op):
        out = []
        for p, u in cirq.mixture(op):
            letters = _pauli_letters(np.asarray(u)) if k <= 3 else None
            if letters is None:
                break
            out.append((float(p), letters))
        else:
            return out
    if k > 3 or not cirq.has_kraus(op):
        return None
    # A channel is a Pauli channel when its chi matrix in the Pauli basis is
    # diagonal; the diagonal is then the probabilities.
    labels = ["".join(t) for t in itertools.product("IXYZ", repeat=k)]
    basis = [_product(letters) for letters in labels]
    d = 2**k
    coefficients = np.array([[np.trace(p.conj().T @ m) / d for p in basis] for m in cirq.kraus(op)])
    chi = coefficients.T @ coefficients.conj()
    if not np.allclose(chi, np.diag(np.diag(chi)), atol=1e-9):
        return None
    return [(float(chi[i, i].real), labels[i]) for i in range(len(labels))]


def _prepare(circuit: cirq.AbstractCircuit, resolver, noise) -> cirq.Circuit:
    if noise is not None:
        circuit = cirq.Circuit(circuit).with_noise(noise)
    circuit = cirq.resolve_parameters(circuit, resolver or cirq.ParamResolver())
    if cirq.is_parameterized(circuit):
        raise ValueError(f"unresolved parameters: {sorted(map(str, cirq.parameter_names(circuit)))}")
    return circuit


def from_cirq(
    circuit: cirq.AbstractCircuit,
    *,
    qubit_order: cirq.QubitOrderOrList = cirq.QubitOrder.DEFAULT,
    param_resolver: cirq.ParamResolverOrSimilarType = None,
    noise: cirq.NOISE_MODEL_LIKE = None,
) -> tuple[Circuit, dict[str, list[list[int]]], float]:
    """A Cirq circuit as a Qevedo ``Circuit``.

    Returns ``(circuit, keys, global_phase)``: ``keys`` maps each
    measurement key to its classical bits, one list per time the key is
    measured (one, unless the key repeats); ``global_phase`` is the phase
    ``g`` with Cirq's unitary equal to ``e^{ig}`` times the converted
    circuit's.
    """
    circuit = _prepare(circuit, param_resolver, noise)
    qubits = cirq.QubitOrder.as_qubit_order(qubit_order).order_for(circuit.all_qubits())
    converter = _Converter(qubits)
    for op in circuit.all_operations():
        converter.operation(op)
    return converter.out, converter.keys, converter.phase


def final_state_vector(
    circuit: cirq.AbstractCircuit,
    *,
    qubit_order: cirq.QubitOrderOrList = cirq.QubitOrder.DEFAULT,
    param_resolver: cirq.ParamResolverOrSimilarType = None,
    threads: int | str | None = None,
) -> np.ndarray:
    """The final state of a circuit without measurements or noise, from
    ``|0...0>``, as ``cirq.final_state_vector`` returns it (complex128,
    the first qubit of ``qubit_order`` the most significant), global phase
    included."""
    converted, keys, phase = from_cirq(circuit, qubit_order=qubit_order, param_resolver=param_resolver)
    if keys or converted.has_noise():
        raise ValueError("final_state_vector takes circuits without measurements or noise")
    n = converted.num_qubits
    state = np.asarray(_qvd_statevector(converted, threads=threads), dtype=np.complex128)
    # Qevedo's index has qubit 0 as its lowest bit, Cirq's as its highest.
    state = state.reshape([2] * n).transpose(list(reversed(range(n)))).reshape(-1) if n > 1 else state
    return state * cmath.exp(1j * phase)


class QevedoSampler(cirq.Sampler):
    """``cirq.Sampler`` on the Qevedo simulator.

    ``method`` is one of ``"auto"``, ``"statevector"``, ``"stabilizer"``,
    ``"mps"`` and ``"near_clifford"``; ``precision``, ``max_bond_dimension``,
    ``truncation_threshold`` and ``threads`` go to ``qevedo.simulator.run``.
    ``noise`` is a Cirq noise model (or anything ``cirq.NOISE_MODEL_LIKE``)
    applied to every circuit; ``seed`` is a seed or random state, as Cirq's
    simulators take.

    Shots come back in a uniformly random order: the simulator draws them
    independently and returns counts, and a random order of independent
    draws has the distribution of the order they were drawn in.
    """

    def __init__(
        self,
        *,
        method: str = "auto",
        noise: cirq.NOISE_MODEL_LIKE = None,
        seed: cirq.RANDOM_STATE_OR_SEED_LIKE = None,
        precision: str = "single",
        max_bond_dimension: int = 256,
        truncation_threshold: float = 1e-16,
        threads: int | str | None = None,
    ):
        if method not in BACKENDS:
            raise ValueError(f"unknown method {method!r} (one of {', '.join(BACKENDS)})")
        self._method = method
        self._noise = noise
        self._rng = cirq.value.parse_random_state(seed)
        self._options = {
            "precision": precision,
            "max_bond_dimension": max_bond_dimension,
            "truncation_threshold": truncation_threshold,
            "threads": threads,
        }
        #: The method each circuit of the last call ran on.
        self.last_methods: list[str] = []

    def run_sweep(
        self,
        program: cirq.AbstractCircuit,
        params: cirq.Sweepable,
        repetitions: int = 1,
    ) -> Sequence[cirq.Result]:
        self.last_methods = []
        results = []
        for resolver in cirq.to_resolvers(params):
            results.append(self._run_one(program, resolver, repetitions))
        return results

    def _run_one(self, program, resolver, repetitions: int) -> cirq.ResultDict:
        converted, keys, _ = from_cirq(program, param_resolver=resolver, noise=self._noise)
        if not keys:
            raise ValueError("circuit has no measurements to sample")
        seed = int(self._rng.randint(2**63, dtype=np.int64))
        out = _run(converted, repetitions, backend=self._method, seed=seed, **self._options)
        self.last_methods.append(out.backend)
        shots = _shots(out.counts, converted.num_clbits, repetitions, self._rng)
        records = {key: np.stack([shots[:, bits] for bits in instances], axis=1) for key, instances in keys.items()}
        return cirq.ResultDict(params=resolver, records=records)


def _shots(counts: dict[str, int], num_clbits: int, repetitions: int, rng) -> np.ndarray:
    """Counts as a ``(shots, num_clbits)`` uint8 array, column ``c`` being
    classical bit ``c``, in uniformly random order."""
    if num_clbits == 0:
        return np.zeros((repetitions, 0), dtype=np.uint8)
    keys = list(counts)
    # The keys' characters as one byte array: '0' and '1' are 48 and 49, and
    # classical bit 0 is the last character.
    rows = np.frombuffer("".join(keys).encode("ascii"), dtype=np.uint8).reshape(len(keys), num_clbits)
    rows = rows[:, ::-1] - np.uint8(48)
    shots = np.repeat(rows, [counts[k] for k in keys], axis=0)
    return shots[rng.permutation(len(shots))]
