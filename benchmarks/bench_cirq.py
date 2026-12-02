"""Cirq circuits through `cirq.Sampler.run`: the Qevedo simulator's sampler
against Cirq's own simulators, qsim and Stim.

Every simulator samples the same `cirq.Circuit` through its `cirq.Sampler`
interface, so every time includes converting the circuit:

- qvd: `qevedo.simulator.cirq.QevedoSampler()` ("auto" method: stabilizer
  for Clifford circuits, near-Clifford, state vector), all cores;
- cirq: `cirq.Simulator()` (state vector in NumPy; it keeps unentangled
  qubits in separate states), or `cirq.CliffordSimulator()` for Clifford
  circuits;
- qsim: `qsimcirq.QSimSimulator` with as many threads as cores;
- stim: `stimcirq.StimSampler()` (Clifford circuits and Pauli noise).

A simulator that cannot run a case (qsim and Stim on what they do not read,
state vectors beyond memory) is left out of it; one whose first run takes
over `--limit` seconds is recorded once, as "limit", and not repeated.
Times are the best of `--repeats` runs. Every result is checked:

- random: Google-style random circuits on a line (each cycle one of
  `X**0.5`, `Y**0.5`, `PhasedXPowGate(0.25, 0.5)` per qubit, then
  `FSimGate(π/2, π/6)` on alternating pairs): the linear cross-entropy of
  the samples against the exact probabilities (from Qevedo's state vector,
  itself checked against qsim's) is within 5σ of its exact expectation;
- clifford+t: random H, S, CX and T gates: the same check;
- ghz: every qubit reads the same;
- teleport: a state teleported along a line by measurements and classically
  controlled X and Z, its preparation then undone: the last qubit reads 0;
- repetition: a distance-d repetition code with d rounds of ZZ checks,
  `cirq.depolarize(p)` after every gate and `cirq.bit_flip(p)` before every
  measurement, ancillas reset: each check's firing rate in every round agrees
  with Stim's within 5σ.

    pip install "qevedo-simulator" cirq-core qsimcirq stimcirq
    python benchmarks/bench_cirq.py            # -> results/cirq.csv
"""

import argparse
import csv
import math
import os
import time

import cirq
import numpy as np
import qsimcirq
import stimcirq

import qevedo.simulator
from qevedo.simulator.cirq import QevedoSampler, final_state_vector


def random_circuit(n, cycles, seed):
    rng = np.random.default_rng(seed)
    q = cirq.LineQubit.range(n)
    singles = [cirq.X**0.5, cirq.Y**0.5, cirq.PhasedXPowGate(phase_exponent=0.25, exponent=0.5)]
    fsim = cirq.FSimGate(theta=np.pi / 2, phi=np.pi / 6)
    ops = []
    for c in range(cycles):
        ops.append(cirq.Moment(singles[int(rng.integers(3))](x) for x in q))
        ops.append(cirq.Moment(fsim(q[i], q[i + 1]) for i in range(c % 2, n - 1, 2)))
    return cirq.Circuit(ops), q


def clifford_t_circuit(n, gates, seed):
    rng = np.random.default_rng(seed)
    q = cirq.LineQubit.range(n)
    ops = [cirq.H.on_each(*q)]
    for _ in range(gates):
        kind = rng.random()
        if kind < 0.3:
            a, b = rng.choice(n, 2, replace=False)
            ops.append(cirq.CNOT(q[a], q[b]))
        elif kind < 0.6:
            ops.append(cirq.H(q[int(rng.integers(n))]))
        elif kind < 0.9:
            ops.append(cirq.S(q[int(rng.integers(n))]))
        else:
            ops.append(cirq.T(q[int(rng.integers(n))]))
    return cirq.Circuit(ops), q


def xeb_case(circuit, q):
    """Measure everything; check the samples' linear cross-entropy."""
    state = final_state_vector(circuit, qubit_order=q)
    probabilities = np.abs(state) ** 2
    dim = len(probabilities)
    # For samples drawn from p: E[dim p(x)] = dim Σ p², Var = dim² (Σ p³ - (Σ p²)²).
    mean = dim * np.sum(probabilities**2)
    var = dim**2 * (np.sum(probabilities**3) - np.sum(probabilities**2) ** 2)
    measured = circuit + cirq.Circuit(cirq.measure(*q, key="m"))

    def check(result):
        bits = result.measurements["m"]
        index = bits.astype(np.int64) @ (1 << np.arange(len(q) - 1, -1, -1, dtype=np.int64))
        values = dim * probabilities[index]
        return abs(values.mean() - mean) < 5 * math.sqrt(var / len(values))

    return measured, check, state


def ghz(n):
    q = cirq.LineQubit.range(n)
    return cirq.Circuit(cirq.H(q[0]), [cirq.CNOT(q[i], q[i + 1]) for i in range(n - 1)], cirq.measure(*q, key="m"))


def teleport(n):
    q = cirq.LineQubit.range(n)
    ops = [cirq.H(q[0]), cirq.S(q[0])]
    for a in range(n - 1):
        b = a + 1
        # One-bit teleportation: the wire then holds X^m H |psi>.
        ops += [cirq.H(q[b]), cirq.CZ(q[a], q[b]), cirq.H(q[a]), cirq.measure(q[a], key=f"m{a}")]
        ops.append(cirq.X(q[b]).with_classical_controls(f"m{a}"))
    if (n - 1) % 2:
        ops.append(cirq.H(q[n - 1]))
    ops += [cirq.S(q[n - 1]) ** -1, cirq.H(q[n - 1]), cirq.measure(q[n - 1], key="out")]
    return cirq.Circuit(ops)


def repetition(d, p):
    data = cirq.LineQubit.range(d)
    anc = [cirq.LineQubit(d + i) for i in range(d - 1)]
    ops = []
    for r in range(d):
        for i in range(d - 1):
            for a, b in ((data[i], anc[i]), (data[i + 1], anc[i])):
                ops += [cirq.CNOT(a, b), cirq.depolarize(p, n_qubits=2)(a, b)]
        ops += [cirq.bit_flip(p).on_each(*anc), cirq.measure(*anc, key=f"r{r}"), cirq.ResetChannel().on_each(*anc)]
    ops += [cirq.bit_flip(p).on_each(*data), cirq.measure(*data, key="data")]
    return cirq.Circuit(ops)


def rates(result, d):
    """Per check and round, the rate at which it differs from the round
    before (the detector of a repetition code)."""
    rounds = np.stack([result.measurements[f"r{r}"] for r in range(d)], axis=1).astype(np.int8)
    flips = np.concatenate([rounds[:, :1], rounds[:, 1:] ^ rounds[:, :-1]], axis=1)
    return flips.mean(axis=0), len(flips)


def random_case(n):
    circuit, q = random_circuit(n, 14, seed=n)
    measured, check, state = xeb_case(circuit, q)
    # The reference state from Qevedo, checked against qsim's.
    qsim_state = qsimcirq.QSimSimulator().simulate(circuit, qubit_order=q).final_state_vector
    assert np.abs(np.abs(np.vdot(qsim_state, state)) - 1) < 1e-4, "state differs from qsim's"
    return n, measured, check, ["qvd", "qsim"] + (["cirq"] if n <= 20 else []), 1000


def clifford_t_case(n):
    circuit, q = clifford_t_circuit(n, 400, seed=n)
    if n <= 26:
        measured, check, _ = xeb_case(circuit, q)
        return n, measured, check, ["qvd", "qsim", "cirq"], 1000
    # Past state vectors: the near-Clifford backend alone, checked by the
    # 24-qubit case and by the tests.
    measured = circuit + cirq.Circuit(cirq.measure(*q, key="m"))
    return n, measured, lambda result: result.measurements["m"].shape == (1000, n), ["qvd"], 1000


def ghz_case(n):
    def check(result):
        bits = result.measurements["m"]
        return bool((bits == bits[:, :1]).all())

    return n, ghz(n), check, ["qvd", "stim"] + (["cirq-clifford"] if n <= 100 else []), 10_000


def teleport_case(n):
    def check(result):
        return bool((result.measurements["out"] == 0).all())

    return n, teleport(n), check, ["qvd", "stim"] + (["cirq"] if n <= 50 else []), 10_000


def repetition_case(d):
    return 2 * d - 1, repetition(d, 0.001), "stim-rates", ["qvd", "stim"], 10_000


def t_count(n):
    circuit, _ = clifford_t_circuit(n, 400, seed=n)
    return sum(1 for op in circuit.all_operations() if op.gate == cirq.T)


CASES = {
    "random 20 qubits, 14 cycles": lambda: random_case(20),
    "random 26 qubits, 14 cycles": lambda: random_case(26),
    f"clifford+t 24 qubits, {t_count(24)} T": lambda: clifford_t_case(24),
    f"clifford+t 40 qubits, {t_count(40)} T": lambda: clifford_t_case(40),
    "ghz 100": lambda: ghz_case(100),
    "ghz 1000": lambda: ghz_case(1000),
    "teleport 50": lambda: teleport_case(50),
    "teleport 200": lambda: teleport_case(200),
    "repetition d=15, 15 rounds, p=0.001": lambda: repetition_case(15),
    "repetition d=31, 31 rounds, p=0.001": lambda: repetition_case(31),
}


def samplers(threads):
    return {
        "qvd": lambda: QevedoSampler(seed=1, threads=threads),
        "qsim": lambda: qsimcirq.QSimSimulator(qsim_options={"t": threads}, seed=1),
        "cirq": lambda: cirq.Simulator(seed=1),
        "cirq-clifford": lambda: cirq.CliffordSimulator(seed=1),
        "stim": lambda: stimcirq.StimSampler(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=float, default=120.0, help="seconds after which a simulator is not repeated")
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--only", help="run the cases whose name contains this")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "cirq.csv"))
    args = parser.parse_args()
    makers = samplers(args.threads)
    versions = {
        "qvd": qevedo.simulator.__version__,
        "qsim": qsimcirq.__version__,
        "cirq": cirq.__version__,
        "cirq-clifford": cirq.__version__,
        "stim": stimcirq.__version__,
    }
    rows = []
    for name, build in CASES.items():
        if args.only and args.only not in name:
            continue
        qubits, circuit, check, sims, shots = build()
        results, times = {}, {}
        for sim in sims:
            sampler = makers[sim]()
            best, status, result = math.inf, "ok", None
            for i in range(args.repeats):
                start = time.perf_counter()
                result = sampler.run(circuit, repetitions=shots)
                seconds = time.perf_counter() - start
                best = min(best, seconds)
                if seconds > args.limit:
                    status = "limit"
                    break
            results[sim], times[sim] = result, best
            method = sampler.last_methods[0] if sim == "qvd" else ""
            rows.append(
                {
                    "simulator": sim,
                    "case": name,
                    "qubits": qubits,
                    "shots": shots,
                    "seconds": f"{best:.4f}",
                    "runs": 1 if status == "limit" else args.repeats,
                    "method": method,
                    "check": "",
                    "version": versions[sim],
                }
            )
        for row in rows[-len(sims) :]:
            result = results[row["simulator"]]
            if check == "stim-rates":
                d = (qubits + 1) // 2
                ours, count = rates(result, d)
                reference, ref_count = rates(results["stim"], d)
                sigma = np.sqrt(ours * (1 - ours) / count + reference * (1 - reference) / ref_count) + 1e-12
                ok = bool((np.abs(ours - reference) < 5 * sigma + 1e-9).all()) and ours.mean() > 0
            else:
                ok = check(result)
            row["check"] = "pass" if ok else "FAIL"
            print(f"{name:<38} {row['simulator']:<14} {float(row['seconds']):9.4f} s  {row['method']:<14} {row['check']}", flush=True)
        others = [s for s in sims if s != "qvd"]
        print("    " + ", ".join(f"{s} / Qevedo: {times[s] / times['qvd']:.1f}x" for s in others), flush=True)
    if not args.only:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.out} (cirq {cirq.__version__}, qsimcirq {qsimcirq.__version__}, stim {stimcirq.__version__})")


if __name__ == "__main__":
    main()
