"""Noisy circuits with a Qiskit Aer noise model: the Qevedo simulator's
Qiskit backend against Qiskit Aer, both given the same `NoiseModel`.

Both run the same `QuantumCircuit` through `backend.run` with
`noise_model=` and no transpiling. Each simulator uses its defaults: Aer's
"automatic" method (the stabilizer method for the Clifford circuits, which
it runs once per shot with noise; the state vector for the Clifford+T one),
Qevedo's "auto" (its stabilizer backend, with errors in Pauli frames, for
the Clifford circuits; the near-Clifford backend for the Clifford+T one).
Times are the best of three runs and include converting the circuit and
the noise model.

The noise is the usual circuit-level model of error-correction studies:
two-qubit depolarizing errors after every CX (and one-qubit ones after
H), an X error after every reset, and readout errors. Readout errors are
symmetric except in "ghz 100, asymmetric readout", where Qevedo applies
them to the results after the run; in the circuits with `if_test` (the
"feedback" case) Qevedo measures through a scratch qubit so that the
feedback reads the flipped bit, as in Aer.

Every result is checked against Aer's: each classical bit's rate of 1s
must agree within 5 standard errors (the largest deviation, in standard
errors, is in the `max_z` column), so both sample the same distribution
bit by bit.

    pip install "qevedo-simulator[qiskit]" qiskit-aer
    python benchmarks/bench_aer_noise.py            # -> results/aer_noise.csv
"""

import argparse
import csv
import os
import time

import numpy as np
import qiskit
import qiskit_aer
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, pauli_error

import qevedo.simulator
from qevedo.simulator.qiskit import QevedoSimulator


def circuit_noise(p, readout=None):
    """Depolarizing p after CX, p/10 after H and T, X with p after reset, and
    readout errors flipping 0 and 1 with `readout` (default (p, p))."""
    model = NoiseModel()
    model.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cx"])
    model.add_all_qubit_quantum_error(depolarizing_error(p / 10, 1), ["h", "t"])
    model.add_all_qubit_quantum_error(pauli_error([("X", p), ("I", 1 - p)]), ["reset"])
    p01, p10 = readout or (p, p)
    model.add_all_qubit_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]))
    return model


def repetition(d, rounds, feedback=False):
    """A repetition-code memory: rounds of ZZ checks on d data qubits, the
    ancillas reset after each measurement (by `reset`, or with `feedback`
    by an `if_test` X on the result), then the data measured."""
    data = QuantumRegister(d, "data")
    anc = QuantumRegister(d - 1, "anc")
    regs = [ClassicalRegister(d - 1, f"r{r}") for r in range(rounds)]
    final = ClassicalRegister(d, "final")
    qc = QuantumCircuit(data, anc, *regs, final)
    for r in range(rounds):
        for i in range(d - 1):
            qc.cx(data[i], anc[i])
            qc.cx(data[i + 1], anc[i])
        for i in range(d - 1):
            qc.measure(anc[i], regs[r][i])
            if feedback:
                with qc.if_test((regs[r][i], 1)):
                    qc.x(anc[i])
            else:
                qc.reset(anc[i])
    qc.measure(data, final)
    return qc


def ghz(n):
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    qc.measure(range(n), range(n))
    return qc


def clifford_t(n, layers, seed=7):
    """Layers of H on every qubit, a CX ladder and T on two qubits:
    non-Clifford, with 2 * layers T gates."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n, n)
    for _ in range(layers):
        for q in range(n):
            qc.h(q)
        for q in range(0, n - 1, 2):
            qc.cx(q, q + 1)
        for q in rng.choice(n, 2, replace=False):
            qc.t(int(q))
        for q in range(1, n - 1, 2):
            qc.cx(q, q + 1)
    qc.measure(range(n), range(n))
    return qc


P = 0.001
CASES = {
    "repetition d=25, 10 rounds": lambda: (repetition(25, 10), circuit_noise(P)),
    "repetition d=50, 20 rounds": lambda: (repetition(50, 20), circuit_noise(P)),
    "repetition d=25, 10 rounds, feedback": lambda: (repetition(25, 10, feedback=True), circuit_noise(P)),
    "ghz 100": lambda: (ghz(100), circuit_noise(P)),
    "ghz 100, asymmetric readout": lambda: (ghz(100), circuit_noise(P, readout=(0.01, 0.03))),
    "clifford+T 16 qubits, 8 T": lambda: (clifford_t(16, 4), circuit_noise(P)),
}


def best(f, repeats):
    times, out = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t)
    return min(times), out


def bit_rates(counts, shots):
    """The rate of 1s of every classical bit, bit 0 first."""
    total = None
    for key, n in counts.items():
        bits = np.frombuffer(key.replace(" ", "")[::-1].encode(), dtype=np.uint8).astype(np.int64) - ord("0")
        total = bits * n if total is None else total + bits * n
    return total / shots


def max_z(a, b, shots):
    var = np.maximum((a * (1 - a) + b * (1 - b)) / shots, 1 / shots**2)
    return float(np.max(np.abs(a - b) / np.sqrt(var)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shots", type=int, nargs="+", default=[1000, 10_000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", help="run the cases whose name contains this")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "aer_noise.csv"))
    args = parser.parse_args()
    rows = []
    for name, build in CASES.items():
        if args.only and args.only not in name:
            continue
        qc, model = build()
        simulators = {"qvd": QevedoSimulator(noise_model=model), "qiskit-aer": AerSimulator(noise_model=model)}
        for shots in args.shots:
            times, rates, methods = {}, {}, {}
            for sim, backend in simulators.items():
                seconds, result = best(lambda: backend.run(qc, shots=shots, seed_simulator=1).result(), args.repeats)
                times[sim] = seconds
                rates[sim] = bit_rates(result.get_counts(), shots)
                methods[sim] = result.results[0].metadata.get("method", "")
            z = max_z(rates["qvd"], rates["qiskit-aer"], shots)
            for sim in simulators:
                rows.append(
                    {
                        "simulator": sim,
                        "case": name,
                        "qubits": qc.num_qubits,
                        "clbits": qc.num_clbits,
                        "shots": shots,
                        "seconds": f"{times[sim]:.4f}",
                        "method": methods[sim],
                        "max_z": f"{z:.2f}",
                        "check": "pass" if z < 5 else "FAIL",
                        "version": qevedo.simulator.__version__ if sim == "qvd" else qiskit_aer.__version__,
                    }
                )
                print(
                    f"{name:<38} {shots:>6} shots  {sim:<10} {times[sim]:9.4f} s  {methods[sim]:<14}",
                    flush=True,
                )
            ratio = times["qiskit-aer"] / times["qvd"]
            print(f"{'':<38} Aer / Qevedo: {ratio:.1f}x   max |z| {z:.2f}  {rows[-1]['check']}", flush=True)
    if not args.only:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.out} (qiskit {qiskit.__version__}, qiskit-aer {qiskit_aer.__version__})")


if __name__ == "__main__":
    main()
