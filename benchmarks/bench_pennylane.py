"""PennyLane QNodes: the Qevedo simulator's device against PennyLane's own.

Every device runs the same QNode through `qml.QNode(..., device)`, so every
time includes PennyLane's construction and preprocessing of the tape:

- qvd: `qml.device("qevedo.simulator")` (state vector, stabilizer,
  near-Clifford or Pauli propagation, as the device chooses), all cores;
- default.qubit: PennyLane's NumPy state vector (backprop for gradients);
- lightning.qubit: PennyLane Lightning's C++ state vector (adjoint
  differentiation for gradients), OpenMP on all cores;
- default.clifford: PennyLane's stabilizer device on Stim (Clifford cases);
- default.mixed: PennyLane's density-matrix device (noisy cases).

A device whose first run takes over `--limit` seconds is recorded once, as
"limit", and not repeated. Times are the best of `--repeats` runs. Every
result is checked against a reference:

- vqe: a hardware-efficient ansatz (RY, RZ on every wire, a CNOT ladder,
  `layers` times) and a transverse-field Ising Hamiltonian; the energy
  equals lightning.qubit's to 1e-8;
- gradient: the same energy's gradient over every parameter (adjoint
  differentiation on Qevedo and lightning.qubit, backprop on default.qubit)
  equals lightning.qubit's to 1e-7;
- vjp: the same ansatz returning `<Z>` on every wire, differentiated
  through a weighted sum of the outputs with `device_vjp=True` (Qevedo,
  lightning.qubit; backprop on default.qubit); equals lightning.qubit's to
  1e-7;
- ghz: `qml.counts()` of a GHZ state: only all-0 and all-1, each within 5σ
  of half the shots;
- clifford energy: random Clifford layers (H, S, X or Y on every wire,
  CNOT or CZ on random pairs) and the Ising Hamiltonian above, exact;
  equals default.clifford's to 1e-9;
- clifford+t: random H, S, CNOT and a few T gates, sampled `<Z>` on every
  wire within 5σ of lightning.qubit's exact values;
- noisy: a Clifford+T circuit with `qml.DepolarizingChannel` after every
  gate, sampled `<Z>` on every wire within 5σ of default.mixed's exact
  values.

    pip install "qevedo-simulator[pennylane]" pennylane-lightning stim
    python benchmarks/bench_pennylane.py      # -> results/pennylane.csv
"""

import argparse
import csv
import math
import os
import time

import numpy as np
import pennylane as qml

import qevedo.simulator


def ansatz(params, wires, layers):
    for layer in range(layers):
        for i, w in enumerate(wires):
            qml.RY(params[layer, i, 0], w)
            qml.RZ(params[layer, i, 1], w)
        for a, b in zip(wires[:-1], wires[1:]):
            qml.CNOT([a, b])


def ising(wires):
    terms = [qml.Z(a) @ qml.Z(b) for a, b in zip(wires[:-1], wires[1:])] + [qml.X(w) for w in wires]
    coefficients = [1.0] * (len(wires) - 1) + [0.7] * len(wires)
    return qml.Hamiltonian(coefficients, terms)


def vqe_case(n, layers, gradient=False):
    wires = list(range(n))
    H = ising(wires)
    params = qml.numpy.array(np.random.default_rng(n).uniform(-np.pi, np.pi, (layers, n, 2)), requires_grad=True)

    def qfunc(p):
        ansatz(p, wires, layers)
        return qml.expval(H)

    if gradient:
        diff = {"qvd": "adjoint", "default.qubit": "backprop", "lightning.qubit": "adjoint"}

        def call(dev, name):
            return qml.grad(qml.QNode(qfunc, dev, diff_method=diff[name]))(params)

        tolerance = 1e-7
    else:

        def call(dev, name):
            return qml.QNode(qfunc, dev)(params)

        tolerance = 1e-8

    def check(results):
        reference = results["lightning.qubit"]
        return {k: bool(np.allclose(v, reference, atol=tolerance)) for k, v in results.items()}

    return n, None, call, check, ["qvd", "default.qubit", "lightning.qubit"]


def vjp_case(n, layers):
    """A model with one expectation value per wire, trained through a
    weighted sum of them: the gradient is a vector-Jacobian product, which
    Qevedo and Lightning compute on the device (``device_vjp=True``) with
    one backward state for all outputs."""
    wires = list(range(n))
    rng = np.random.default_rng(n + 1)
    params = qml.numpy.array(rng.uniform(-np.pi, np.pi, (layers, n, 2)), requires_grad=True)
    weights = rng.normal(size=n)

    def qfunc(p):
        ansatz(p, wires, layers)
        return tuple(qml.expval(qml.Z(w)) for w in wires)

    diff = {"qvd": "adjoint", "default.qubit": "backprop", "lightning.qubit": "adjoint"}

    def call(dev, name):
        qnode = qml.QNode(qfunc, dev, diff_method=diff[name], device_vjp=name != "default.qubit")
        return qml.grad(lambda p: qml.math.sum(qml.math.stack(qnode(p)) * weights))(params)

    def check(results):
        reference = results["lightning.qubit"]
        return {k: bool(np.allclose(v, reference, atol=1e-7)) for k, v in results.items()}

    return n, None, call, check, ["qvd", "default.qubit", "lightning.qubit"]


def ghz_case(n, shots):
    def qfunc():
        qml.Hadamard(0)
        for i in range(n - 1):
            qml.CNOT([i, i + 1])
        return qml.counts()

    def call(dev, name):
        return qml.set_shots(qml.QNode(qfunc, dev), shots)()

    def check(results):
        out = {}
        for k, counts in results.items():
            keys = {str(key) for key in counts}
            zeros = counts.get("0" * n, 0)
            out[k] = keys <= {"0" * n, "1" * n} and abs(zeros - shots / 2) < 5 * math.sqrt(shots / 4)
        return out

    return n, shots, call, check, ["qvd", "default.clifford"]


def clifford_layers(wires, depth, rng):
    n = len(wires)
    for _ in range(depth):
        for w in wires:
            # default.clifford reads named Clifford gates only.
            [qml.Hadamard, qml.S, qml.PauliX, qml.PauliY][int(rng.integers(4))](w)
        order = rng.permutation(n)
        for i in range(0, n - 1, 2):
            gate = qml.CNOT if rng.random() < 0.5 else qml.CZ
            gate([wires[order[i]], wires[order[i + 1]]])


def clifford_energy_case(n, depth):
    wires = list(range(n))
    H = ising(wires)

    def qfunc():
        clifford_layers(wires, depth, np.random.default_rng(n))
        return qml.expval(H)

    def call(dev, name):
        return qml.QNode(qfunc, dev)()

    def check(results):
        reference = results["default.clifford"]
        return {k: bool(abs(v - reference) < 1e-9) for k, v in results.items()}

    return n, None, call, check, ["qvd", "default.clifford"]


def clifford_t_ops(wires, gates, t_count, rng, noise=0.0):
    n = len(wires)
    positions = set(rng.choice(gates, t_count, replace=False).tolist())
    for w in wires:
        qml.Hadamard(w)
    for g in range(gates):
        if g in positions:
            w = wires[int(rng.integers(n))]
            qml.T(w)
            touched = [w]
        else:
            kind = rng.random()
            if kind < 0.4:
                a, b = rng.choice(n, 2, replace=False)
                qml.CNOT([wires[a], wires[b]])
                touched = [wires[a], wires[b]]
            elif kind < 0.7:
                w = wires[int(rng.integers(n))]
                qml.Hadamard(w)
                touched = [w]
            else:
                w = wires[int(rng.integers(n))]
                qml.S(w)
                touched = [w]
        if noise:
            for w in touched:
                qml.DepolarizingChannel(noise, w)


def sampled_z_case(n, gates, t_count, shots, noise, devices, reference):
    wires = list(range(n))

    def qfunc():
        clifford_t_ops(wires, gates, t_count, np.random.default_rng(n), noise)
        return [qml.expval(qml.Z(w)) for w in wires]

    def call(dev, name):
        node = qml.QNode(qfunc, dev)
        return np.array(qml.set_shots(node, shots)() if name != reference else node())

    def check(results):
        exact = results[reference]
        sigma = np.sqrt(np.maximum(1 - exact**2, 0) / shots)
        out = {}
        for k, v in results.items():
            out[k] = True if k == reference else bool(np.all(abs(v - exact) <= 5 * sigma + 2 / shots))
        return out

    return n, shots, call, check, devices


CASES = {
    "vqe energy 20 qubits, 4 layers": lambda: vqe_case(20, 4),
    "vqe energy 24 qubits, 4 layers": lambda: vqe_case(24, 4),
    "vqe gradient 12 qubits, 3 layers": lambda: vqe_case(12, 3, gradient=True),
    "vqe gradient 20 qubits, 4 layers": lambda: vqe_case(20, 4, gradient=True),
    "vjp 16 outputs, 16 qubits, 3 layers": lambda: vjp_case(16, 3),
    "ghz 100 qubits": lambda: ghz_case(100, 10_000),
    "ghz 1000 qubits": lambda: ghz_case(1000, 10_000),
    "clifford energy 100 qubits, depth 10": lambda: clifford_energy_case(100, 10),
    "clifford energy 1000 qubits, depth 10": lambda: clifford_energy_case(1000, 10),
    "clifford+t 24 qubits, 16 T": lambda: sampled_z_case(
        24, 400, 16, 10_000, 0.0, ["qvd", "lightning.qubit", "default.qubit"], "lightning.qubit"
    ),
    "noisy clifford+t 10 qubits, 4 T": lambda: sampled_z_case(
        10, 100, 4, 10_000, 0.001, ["qvd", "default.mixed"], "default.mixed"
    ),
}


def make_device(name, wires, threads):
    if name == "qvd":
        return qml.device("qevedo.simulator", wires=wires, seed=1, threads=threads)
    if name == "default.qubit":
        return qml.device("default.qubit", wires=wires, seed=1)
    if name == "default.clifford":
        return qml.device("default.clifford", wires=wires, seed=1)
    if name == "default.mixed":
        return qml.device("default.mixed", wires=wires, seed=1)
    return qml.device(name, wires=wires)


def versions():
    from importlib.metadata import version

    return {
        "qvd": qevedo.simulator.__version__,
        "default.qubit": qml.__version__,
        "default.clifford": qml.__version__,
        "default.mixed": qml.__version__,
        "lightning.qubit": version("pennylane_lightning"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=float, default=120.0, help="seconds after which a device is not repeated")
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--only", help="run the cases whose name contains this")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "pennylane.csv"))
    args = parser.parse_args()
    known = versions()
    rows = []
    for name, build in CASES.items():
        if args.only and args.only not in name:
            continue
        qubits, shots, call, check, devices = build()
        results, times, methods = {}, {}, {}
        case_rows = []
        for device in devices:
            dev = make_device(device, qubits, args.threads)
            best, status, result = math.inf, "ok", None
            for _ in range(args.repeats):
                start = time.perf_counter()
                result = call(dev, device)
                seconds = time.perf_counter() - start
                best = min(best, seconds)
                if seconds > args.limit:
                    status = "limit"
                    break
            results[device], times[device] = result, best
            methods[device] = ",".join(sorted(set(dev.last_methods))) if device == "qvd" else ""
            case_rows.append(
                {
                    "simulator": device,
                    "case": name,
                    "qubits": qubits,
                    "shots": shots or "exact",
                    "seconds": f"{best:.4f}",
                    "runs": 1 if status == "limit" else args.repeats,
                    "method": methods[device],
                    "check": "",
                    "version": known[device],
                }
            )
        verdicts = check(results)
        for row in case_rows:
            row["check"] = "pass" if verdicts[row["simulator"]] else "FAIL"
            print(f"{name:<40} {row['simulator']:<17} {float(row['seconds']):9.4f} s  {row['method']:<18} {row['check']}", flush=True)
        others = [d for d in devices if d != "qvd"]
        print("    " + ", ".join(f"{d} / Qevedo: {times[d] / times['qvd']:.1f}x" for d in others), flush=True)
        rows.extend(case_rows)
    if not args.only:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.out} (pennylane {qml.__version__}, lightning {known['lightning.qubit']})")


if __name__ == "__main__":
    main()
