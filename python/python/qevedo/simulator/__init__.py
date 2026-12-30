"""The Qevedo simulator: a fast quantum circuit simulator, as ``qevedo.simulator``.

Build circuits with :class:`Circuit` (or read OpenQASM 2/3 with
:meth:`Circuit.from_qasm`, or pass a Qiskit ``QuantumCircuit``; for a
Qiskit backend and primitives see :mod:`qevedo.simulator.qiskit`), then
sample them with :func:`run` or get the final state with :func:`statevector`, draw raw measurement records of
noisy Clifford circuits with :func:`sample`, or compute expectation values of
circuits far too large for a state vector with :func:`expectation`. ``run`` chooses the method
automatically: the stabilizer backend for Clifford circuits, the
near-Clifford backend when few non-Clifford gates are ever active, the
state vector when it fits in memory, and a matrix product state otherwise.

    >>> from qevedo.simulator import Circuit, run
    >>> bell = Circuit(2).h(0).cx(0, 1).measure_all()
    >>> result = run(bell, shots=1000, seed=1)
    >>> sorted(result.counts)
    ['00', '11']
    >>> result.backend
    'stabilizer'
"""

from __future__ import annotations

import platform as _platform

def _check_cpu() -> None:
    # x86-64 wheels use AVX2 + FMA kernels; fail clearly instead of crashing
    # on an older processor.
    if _platform.machine().lower() not in ("x86_64", "amd64"):
        return
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((line for line in f if line.startswith("flags")), "")
    except OSError:
        return
    if flags and not {"avx2", "fma"} <= set(flags.split()):
        raise ImportError(
            "qevedo.simulator's x86-64 wheels need a processor with AVX2 and FMA "
            "(Intel Haswell or AMD Excavator, 2013-2015, or newer); "
            "build from source with `pip install --no-binary qevedo-simulator qevedo-simulator`"
        )


_check_cpu()

from qevedo.simulator._native import (  # noqa: E402
    Circuit,
    ExpectationResult,
    RunResult,
    __version__,
    adjoint_gradient as _adjoint_gradient,
    choose_backend as _choose_backend,
    circuit_from_stim as _circuit_from_stim,
    expectation as _expectation,
    run as _run,
    sample_bytes as _sample_bytes,
    statevector_bytes as _statevector_bytes,
    stim_detector_bytes as _stim_detector_bytes,
    stim_sample_bytes as _stim_sample_bytes,
    uses_avx2,
)

__all__ = [
    "Circuit",
    "ExpectationResult",
    "RunResult",
    "run",
    "sample",
    "sample_detectors",
    "from_stim",
    "statevector",
    "expectation",
    "gradient",
    "choose_backend",
    "uses_avx2",
    "__version__",
]

BACKENDS = ("auto", "statevector", "stabilizer", "mps", "near_clifford", "number_sector", "sweep")


def _is_qiskit(circuit) -> bool:
    return type(circuit).__module__.split(".")[0] == "qiskit"


def _circuit(circuit: Circuit | str) -> Circuit:
    if isinstance(circuit, str):
        return Circuit.from_qasm(circuit)
    if _is_qiskit(circuit):
        from qevedo.simulator.qiskit import from_qiskit

        return from_qiskit(circuit)[0]
    if not isinstance(circuit, Circuit):
        raise TypeError("expected a qevedo.simulator.Circuit, a Qiskit QuantumCircuit or OpenQASM text")
    return circuit


def run(
    circuit: Circuit | str,
    shots: int = 1024,
    *,
    backend: str = "auto",
    seed: int | None = None,
    precision: str = "single",
    max_bond_dimension: int = 256,
    truncation_threshold: float = 1e-16,
    threads: int | str | None = None,
) -> RunResult:
    """Sample ``shots`` shots of a circuit (a Qevedo ``Circuit``, a Qiskit
    ``QuantumCircuit``, or OpenQASM 2/3 text).

    ``backend`` is one of ``"auto"``, ``"statevector"``, ``"stabilizer"``,
    ``"mps"``, ``"near_clifford"``, ``"number_sector"`` (circuits that,
    after preparing a basis state with ``k`` ones, never change the number
    of 1s, simulated exactly on the ``C(n, k)`` basis states with ``k``
    ones; ``"auto"`` picks it when that is at least 4 times smaller than
    the state vector, and instead of the MPS unless the circuit is a
    chain of neighbouring pairs) and ``"sweep"`` (circuits measured at the
    end: each qubit is measured as soon as its last gate has run and its
    place reused, so a shot needs a state of only the qubits alive at once,
    the "band", reported as ``peak_active_qubits``; exact, one pass per
    shot, for wide shallow circuits; never chosen by ``"auto"``). ``precision`` (``"single"`` or
    ``"double"``) applies to the state vector. ``max_bond_dimension`` and
    ``truncation_threshold`` control the MPS: at most that many singular
    values per bond, and the smallest are dropped while the sum of their
    squares stays below the threshold. ``threads`` is a thread count or a
    placement (``"pcores"``, ``"pthreads"``, ``"cores"``, ``"all"``);
    ``None`` uses all cores. The simulation runs without holding the GIL.

    The result has ``counts`` (bitstrings with classical bit 0 on the
    right, as in Qiskit), ``backend`` (the method that ran), timings, and
    method-specific statistics: ``fidelity`` and ``max_bond_dimension`` for
    the MPS, ``peak_active_qubits`` for the near-Clifford backend and the
    sweep's band.

    Pauli noise channels (``x_error``, ``depolarize1``, ...) are sampled
    independently in every shot by the stabilizer backend (Clifford
    circuits) and the near-Clifford backend (others; ``"auto"`` picks it
    for noisy non-Clifford circuits).
    """
    return _run(
        _circuit(circuit),
        shots,
        backend=backend,
        seed=seed,
        precision=precision,
        max_bond_dimension=max_bond_dimension,
        truncation_threshold=truncation_threshold,
        threads=threads,
    )


def statevector(circuit: Circuit | str, *, threads: int | str | None = None):
    """The final state of a circuit without measurements, in double
    precision: a NumPy array of complex128 if NumPy is installed, a list of
    complex numbers otherwise. Index bit ``q`` is qubit ``q`` (Qiskit's
    order). A Qiskit circuit's global phase is kept."""
    if _is_qiskit(circuit):
        from qevedo.simulator.qiskit import _statevector

        return _statevector(circuit, threads)
    raw = _statevector_bytes(_circuit(circuit), threads=threads)
    try:
        import numpy as np
    except ImportError:
        import struct

        values = struct.unpack(f"<{len(raw) // 8}d", raw)
        return [complex(values[i], values[i + 1]) for i in range(0, len(values), 2)]
    return np.frombuffer(raw, dtype="<c16").copy()


def sample(
    circuit: Circuit | str,
    shots: int,
    *,
    seed: int | None = None,
    threads: int | str | None = None,
    bit_packed: bool = False,
):
    """Shots of a Clifford circuit on the stabilizer backend, as raw
    measurement results rather than counts: the input decoders and
    error-correction studies need.

    Pauli noise channels (``x_error``, ``depolarize1``, ``depolarize2``,
    ...) are sampled independently in every shot. The result is
    measurement-major, as Stim's ``FlipSimulator``: a NumPy bool array of
    shape ``(num_clbits, shots)``, or with ``bit_packed=True`` a uint8
    array of shape ``(num_clbits, ceil(shots / 8))`` with shot ``s`` in
    bit ``s % 8`` of byte ``s // 8``. Needs NumPy.

    ``circuit`` may also be Stim's text format or a ``stim.Circuit``:
    measurement ``m`` is then row ``m``, and measurement flips (``M(p)``)
    and inverted results (``M !q``) are applied. For detection events, see
    ``sample_detectors``.
    """
    import numpy as np

    alloc = _byte_array(np)
    if _is_stim(circuit):
        raw, rows = _stim_sample_bytes(
            alloc, str(circuit), shots, seed=seed, threads=threads, bit_packed=bit_packed
        )
    else:
        circuit = _circuit(circuit)
        raw = _sample_bytes(
            alloc, circuit, shots, seed=seed, threads=threads, bit_packed=bit_packed
        )
        rows = circuit.num_clbits
    # Rust wrote the final layout into the array: reshape it, no copy.
    if bit_packed:
        return raw.reshape(rows, (shots + 7) // 8)
    return raw.view(np.bool_).reshape(rows, shots)


def _byte_array(np):
    # The allocator Rust calls for its output once it knows the size: a flat
    # uint8 array, uninitialised (every byte is written), from NumPy's
    # allocator (huge pages for large arrays).
    return lambda length: np.empty(length, dtype=np.uint8)


def _is_stim(circuit) -> bool:
    # A stim.Circuit, or text in Stim's format: OpenQASM ends every
    # statement with ';', Stim never uses one.
    if type(circuit).__module__.split(".")[0] == "stim":
        return True
    return isinstance(circuit, str) and ";" not in circuit


def _stim_text(circuit) -> str:
    if isinstance(circuit, Circuit):
        return circuit.to_stim()
    return str(circuit)


def from_stim(text) -> tuple[Circuit, list[list[int]], list[list[int]]]:
    """Read a circuit in Stim's format (text, or a ``stim.Circuit``).

    Returns the ``Circuit`` (measurement ``m``, in Stim's order, is
    classical bit ``m``; ``REPEAT`` blocks are unrolled), the detectors and
    the observables, each a list of measurement indices. A circuit with
    heralded errors has one extra qubit, after Stim's, that records the
    heralds; so does one with classical feedback (``CX rec[-1] q``) and
    flipped measurements (``M(p)``). Sweep bits read 0. Fails on
    instructions Qevedo cannot run (a record as a gate's target), naming
    the line.
    """
    return _circuit_from_stim(str(text))


def sample_detectors(
    circuit,
    shots: int,
    *,
    seed: int | None = None,
    threads: int | str | None = None,
    separate_observables: bool = True,
    bit_packed: bool = False,
):
    """Detection events and observable flips of a noisy error-correction
    circuit, as Stim's detector sampler returns them.

    ``circuit`` is Stim's text format, a ``stim.Circuit`` (for example from
    ``stim.Circuit.generated``), or a Qevedo ``Circuit`` (exported with
    ``to_stim``, so without detectors). A detector fires when the parity of
    its measurements differs from the noiseless circuit's.

    The arrays are shot-major, as Stim's and as decoders take them
    (``pymatching.Matching.decode_batch``): with ``separate_observables``
    a pair ``(detectors, observables)`` of NumPy bool arrays of shapes
    ``(shots, num_detectors)`` and ``(shots, num_observables)``; without,
    one array with the observables appended after the detectors.

    With ``bit_packed=True`` the arrays are uint8 with eight detectors (or
    observables) per byte, detector ``d`` in bit ``d % 8`` of byte
    ``d // 8``, of shapes ``(shots, ceil(num_detectors / 8))`` and so on,
    as Stim's ``sample(bit_packed=True)``; without ``separate_observables``
    the detectors and observables are packed together, as in Stim. An
    eighth of the memory: a distance-101 surface code's 10,000 shots take
    1.3 GB instead of 10 GB.
    """
    import numpy as np

    raw_d, raw_o, nd, no = _stim_detector_bytes(
        _byte_array(np),
        _stim_text(circuit),
        shots,
        seed=seed,
        threads=threads,
        bit_packed=bit_packed,
        append_observables=not separate_observables,
    )

    # Shot-major bytes from Rust, already in the final layout: no copy.
    def view(raw, count):
        if bit_packed:
            return raw.reshape(shots, (count + 7) // 8)
        return raw.view(np.bool_).reshape(shots, count)

    if separate_observables:
        return view(raw_d, nd), view(raw_o, no)
    return view(raw_d, nd + no)


def _terms(observable) -> list[tuple[str, float]]:
    if isinstance(observable, str):
        items = [(observable, 1.0)]
    elif isinstance(observable, dict):
        items = list(observable.items())
    elif hasattr(observable, "to_list"):  # Qiskit's SparsePauliOp
        items = observable.to_list()
    else:
        items = list(observable)
    terms = []
    for label, coefficient in items:
        coefficient = complex(coefficient)
        if abs(coefficient.imag) > 1e-12 * max(1.0, abs(coefficient)):
            raise ValueError("observables must be Hermitian: real coefficients only")
        terms.append((str(label), coefficient.real))
    return terms


def expectation(
    circuit: Circuit | str,
    observable,
    *,
    min_abs_coefficient: float = 1e-5,
    max_terms: int | None = None,
    threads: int | str | None = None,
    noise_model=None,
    max_cone_qubits: int = 24,
) -> ExpectationResult:
    """``<0...0| U† O U |0...0>`` for a unitary circuit ``U`` on the
    observable's light cone and by Pauli propagation, for any number of
    qubits up to 1024, or ``Tr(O C(ρ0))`` for a circuit ``C`` with Pauli
    noise channels.

    The value depends only on the gates that can change the observable as
    it is carried back through the circuit. Each qubit carries the Paulis
    the observable can have there; a gate that commutes with all of them
    (a diagonal gate where only Z can be, a gate outside the observable's
    reach) is dropped, as are controlled gates on qubits still in ``|0>``.
    When what is left acts on at most ``max_cone_qubits`` qubits and holds a
    non-Clifford rotation, it runs on a double-precision state vector of
    those qubits: exact, with no truncation, whatever the circuit's width.
    The whole observable is tried first, then each term; the result's
    ``cone_terms`` and ``cone_qubits`` say how many terms took this route
    and the widest cone. ``max_cone_qubits=0`` turns it off (a 24-qubit
    cone takes 256 MB).

    A circuit that never changes the number of 1s (exchange, Givens
    rotations, hopping, Heisenberg or Fermi-Hubbard evolution from a basis
    state, as Qiskit's ``PauliEvolutionGate`` writes them) is read off its
    number sector instead: the ``C(n, k)`` basis states with its ``k`` ones,
    every term exact (``sector_states`` in the result). It is used when the
    sector fits within a state vector of ``max_cone_qubits`` qubits and the
    cone does not, or when it is at least 4 times smaller than the cone's
    state vector; up to 63 qubits.

    The observable ``O`` is a Pauli string, a ``{string: coefficient}``
    dict, a list of ``(string, coefficient)`` pairs, or a Qiskit
    ``SparsePauliOp``. Strings are sparse (``"Z62"``, ``"X0 Y3 Z7"``) or
    dense labels with qubit 0 on the right (``"IXZ"``, Qiskit's order).

    The observable is propagated backwards through the circuit; Clifford
    gates are absorbed into a frame for free, and every other rotation can
    double the number of Pauli strings. Strings whose coefficient falls
    below ``min_abs_coefficient`` are dropped (0 keeps all: exact, and
    exponential in the number of rotations), and at most ``max_terms`` of
    the largest are kept. The result's ``truncated_one_norm``, the sum of
    the dropped magnitudes, bounds the error of ``value``.

    Pauli noise channels (``x_error``, ``depolarize1``, ``depolarize2``,
    ``pauli_channel_1``/``2``, correlated errors, or Stim's noise
    instructions) are exact and add no strings: each scales every string by
    ``1 - 2 Σ p_E`` over the errors ``E`` it anticommutes with, so strings
    of high weight fade and noisy circuits keep fewer of them. For a Qiskit
    circuit, ``noise_model`` (a Qiskit Aer ``NoiseModel`` of Pauli errors)
    places its gate errors as ``QevedoSimulator`` does; measurements and
    resets are not taken.
    """
    if _is_qiskit(circuit):
        from qevedo.simulator.qiskit import _convert_noisy

        circuit = _convert_noisy(circuit, noise_model, propagation=True)[0]
    elif noise_model is not None:
        raise ValueError("noise_model applies to Qiskit circuits; add noise channels to a Circuit directly")
    return _expectation(
        _circuit(circuit),
        _terms(observable),
        min_abs_coefficient=min_abs_coefficient,
        max_terms=max_terms,
        threads=threads,
        max_cone_qubits=max_cone_qubits,
    )


def gradient(
    circuit: Circuit | str,
    observables,
    parameters=None,
    *,
    threads: int | str | None = None,
):
    """Exact expectation values ``<0...0| U† O U |0...0>`` of a unitary
    circuit and their derivatives by its gates' parameters, by adjoint
    differentiation (Jones & Gacon, arXiv:2009.02823) on a double-precision
    state vector.

    ``observables`` is one observable or a list of them, each in any form
    :func:`expectation` takes (a Pauli string, a ``{string: coefficient}``
    dict, ``(string, coefficient)`` pairs, a Qiskit ``SparsePauliOp``).
    ``parameters`` lists ``(instruction index, parameter index)`` pairs
    (``Circuit.instructions()`` gives the indices; ``u`` has parameters
    0, 1, 2 for ``theta``, ``phi``, ``lambda``, the other rotations one);
    ``None`` takes every parameter of every gate, in order.

    Returns ``(values, jacobian)``: NumPy arrays of shape ``(m,)`` and
    ``(m, p)`` for ``m`` observables and ``p`` parameters (lists without
    NumPy). One forward and one backward pass over the circuit give every
    derivative, where parameter shift runs the circuit twice per parameter.
    """
    circuit = _circuit(circuit)
    if isinstance(observables, (str, dict)) or hasattr(observables, "to_list"):
        observables = [observables]
    elif observables and isinstance(observables[0], tuple) and isinstance(observables[0][0], str):
        observables = [observables]  # one observable as (string, coefficient) pairs
    terms = [_terms(o) for o in observables]
    if parameters is None:
        parameters = [
            (i, k)
            for i, (name, _, params) in enumerate(circuit.instructions())
            if name in _DIFFERENTIABLE
            for k in range(len(params))
        ]
    values, jacobian = _adjoint_gradient(
        circuit, [(int(i), int(k)) for i, k in parameters], terms, threads=threads
    )
    try:
        import numpy as np
    except ImportError:
        return values, jacobian
    return np.array(values), np.array(jacobian, dtype=float).reshape(len(values), len(parameters))


# Gates with parameters that gradient() can differentiate, by the names
# Circuit.instructions() gives.
_DIFFERENTIABLE = {"rx", "ry", "rz", "p", "u1", "u", "u3", "cp", "cu1", "crx", "cry", "crz", "rzz", "rxx"}


def choose_backend(
    circuit: Circuit | str,
    *,
    backend: str = "auto",
    precision: str = "single",
    max_bond_dimension: int = 256,
    truncation_threshold: float = 1e-16,
) -> str:
    """The method :func:`run` would use for this circuit."""
    return _choose_backend(
        _circuit(circuit),
        backend=backend,
        precision=precision,
        max_bond_dimension=max_bond_dimension,
        truncation_threshold=truncation_threshold,
    )
