//! Gradients of expectation values by adjoint differentiation (Jones &
//! Gacon, "Efficient calculation of gradients in classical simulations of
//! variational quantum algorithms", arXiv:2009.02823).
//!
//! For a circuit `U = U_N ... U_1` and an observable `O`, the value is
//! `f = <psi_N| O |psi_N>` with `psi_i = U_i ... U_1 |0>`. A parameter `t`
//! of gate `i` enters only through `U_i`, so
//!
//! ```text
//! df/dt = 2 Re <lambda_i| (dU_i/dt) |psi_(i-1)>,   lambda_i = U_(i+1)† ... U_N† O |psi_N>.
//! ```
//!
//! One forward pass gives `psi_N`; `lambda_N = O psi_N` is one more state.
//! Walking back from the last gate, `psi_(i-1) = U_i† psi_i` and
//! `lambda_(i-1) = U_i† lambda_i` each cost one gate application, and each
//! parameter of gate `i` costs one derivative matrix applied to a copy of
//! `psi_(i-1)` and one inner product. So every derivative of every
//! observable comes from about three passes over the circuit, against two
//! circuit runs per parameter by parameter shift; the memory is two states
//! plus one per observable. Exact in floating point: no shifts or finite
//! differences.
//!
//! The derivative matrices are exact too. Every parameter of the native
//! gates enters its matrix as a single frequency `w`: the rotation angles of
//! `RX`, `RY`, `RZ`, `RZZ`, `RXX`, their controlled forms and `U`'s `theta`
//! as `cos(t/2)`, `sin(t/2)`, `e^{±it/2}` (`w = 1/2`), and the phases of `P`,
//! `CP` and `U`'s `phi` and `lambda` as `e^{it}` (`w = 1`). For an entry
//! `a cos(w t) + b sin(w t)` the derivative is
//! `w (M(t + s) - M(t - s)) / 2` with `s = pi / (2w)`, the shift rule
//! applied to the matrix instead of the expectation value, and it holds
//! entry by entry, so the identity block of a controlled gate cancels to
//! zero as it must.

use rayon::prelude::*;

use crate::circuit::{Circuit, Gate, Instruction};
use crate::matrix::{C64, Matrix};
use crate::pauliprop::Observable;
use crate::simd::Real;
use crate::simulator::{Options, Stats, apply_ops, gate_op};
use crate::state::StateVector;

// The block loops below spell out four lanes per block.
const _: () = assert!(<f64 as Real>::LANES == 4);

/// The values and derivatives of [`gradient`].
#[derive(Clone, Debug, Default)]
pub struct Gradient {
    /// `<psi| O_m |psi>` for each observable.
    pub values: Vec<f64>,
    /// `jacobian[m][k]`: the derivative of observable `m`'s value by the
    /// `k`-th requested parameter.
    pub jacobian: Vec<Vec<f64>>,
}

/// The gate's parameters, in the order of its constructor.
pub fn parameters(gate: &Gate) -> Vec<f64> {
    use Gate::*;
    match *gate {
        RX(t) | RY(t) | RZ(t) | P(t) | CP(t) | CRX(t) | CRY(t) | CRZ(t) | RZZ(t) | RXX(t) => {
            vec![t]
        }
        U(a, b, c) => vec![a, b, c],
        _ => Vec::new(),
    }
}

/// The gate with parameter `k` replaced by `value`.
fn with_parameter(gate: &Gate, k: usize, value: f64) -> Gate {
    use Gate::*;
    match (gate, k) {
        (RX(_), 0) => RX(value),
        (RY(_), 0) => RY(value),
        (RZ(_), 0) => RZ(value),
        (P(_), 0) => P(value),
        (CP(_), 0) => CP(value),
        (CRX(_), 0) => CRX(value),
        (CRY(_), 0) => CRY(value),
        (CRZ(_), 0) => CRZ(value),
        (RZZ(_), 0) => RZZ(value),
        (RXX(_), 0) => RXX(value),
        (U(_, b, c), 0) => U(value, *b, *c),
        (U(a, _, c), 1) => U(*a, value, *c),
        (U(a, b, _), 2) => U(*a, *b, value),
        _ => unreachable!("checked by derivative()"),
    }
}

/// `dM/dt` for parameter `k` of `gate` (index bit j = qubit j of the gate),
/// or `None` if the gate has no such parameter.
pub fn derivative(gate: &Gate, k: usize) -> Option<Matrix> {
    let values = parameters(gate);
    let t = *values.get(k)?;
    // The frequency of the parameter in the matrix entries (see the module
    // comment): half-angles for rotations and U's theta, whole phases for
    // P, CP and U's phi and lambda.
    let w = match (gate, k) {
        (Gate::P(_) | Gate::CP(_), _) | (Gate::U(..), 1 | 2) => 1.0,
        _ => 0.5,
    };
    let s = std::f64::consts::FRAC_PI_2 / w;
    let plus = with_parameter(gate, k, t + s).matrix();
    let minus = with_parameter(gate, k, t - s).matrix();
    let entries = plus
        .entries()
        .iter()
        .zip(minus.entries())
        .map(|(a, b)| (a - b) * (w / 2.0))
        .collect();
    Some(Matrix::new(entries))
}

/// `2 Re <a|b>` for two states in the same layout. The blocked layout puts
/// each amplitude's real and imaginary parts at the same offsets in both
/// buffers, and `Re(conj(a) b) = a.re b.re + a.im b.im`, so this is the dot
/// product of the raw buffers. Eight accumulators per chunk: a single one
/// makes the sum latency-bound (about 2 ns per term against 0.3).
fn real_dot_twice(a: &StateVector<f64>, b: &StateVector<f64>) -> f64 {
    debug_assert_eq!(a.layout(), b.layout());
    let total: f64 = a
        .raw()
        .par_chunks(1 << 14)
        .zip(b.raw().par_chunks(1 << 14))
        .map(|(x, y)| {
            let mut acc = [0.0f64; 8];
            let mut xs = x.chunks_exact(8);
            let mut ys = y.chunks_exact(8);
            for (x8, y8) in (&mut xs).zip(&mut ys) {
                for j in 0..8 {
                    acc[j] += x8[j] * y8[j];
                }
            }
            let tail: f64 = xs
                .remainder()
                .iter()
                .zip(ys.remainder())
                .map(|(p, q)| p * q)
                .sum();
            acc.iter().sum::<f64>() + tail
        })
        .sum();
    2.0 * total
}

/// `2 Re <lambda| D |psi>` for a matrix `D` on `qubits` (index bit j =
/// `qubits[j]`), in one read of both states: no copy of `psi`, no write.
/// Taking a derivative as copy, apply and dot moves six state-sized
/// buffers through memory (read and write for the copy and the apply, two
/// reads for the dot); this moves two. The sum runs over groups of `2^k`
/// amplitudes that differ only on `qubits`, and only over `D`'s non-zero
/// entries (half of a controlled gate's derivative is zero, a rotation
/// about Z's is diagonal).
fn real_dot_matrix_twice(
    lambda: &StateVector<f64>,
    matrix: &Matrix,
    qubits: &[usize],
    psi: &StateVector<f64>,
) -> f64 {
    let k = qubits.len();
    let dim = 1usize << k;
    let entries: Vec<(usize, usize, C64)> = (0..dim)
        .flat_map(|r| (0..dim).map(move |c| (r, c)))
        .map(|(r, c)| (r, c, matrix.entries()[r * dim + c]))
        .filter(|&(_, _, d)| d != C64::new(0.0, 0.0))
        .collect();
    let offset: Vec<usize> = (0..dim)
        .map(|sub| (0..k).map(|j| ((sub >> j) & 1) << qubits[j]).sum())
        .collect();
    let mut sorted = qubits.to_vec();
    sorted.sort_unstable();
    let (l, p) = (lambda.raw(), psi.raw());
    let lanes = <f64 as Real>::LANES;
    let lane_bits = <f64 as Real>::LANE_BITS as usize;
    if sorted[0] >= lane_bits {
        // Every gate qubit is a block bit: the amplitudes of a group sit at
        // the same lane of 2^k whole blocks, so the sum runs over groups of
        // blocks with the lanes as the inner, vectorisable loop (four
        // accumulators, one per lane).
        let block_offset: Vec<usize> = offset
            .iter()
            .map(|o| (o >> lane_bits) * 2 * lanes)
            .collect();
        let block_qubits: Vec<usize> = sorted.iter().map(|q| q - lane_bits).collect();
        let groups = psi.blocks() >> k;
        let range = |start: usize, end: usize| -> f64 {
            let mut acc = [0.0f64; 4];
            for g in start..end {
                let mut base = g;
                for &q in &block_qubits {
                    base = ((base >> q) << (q + 1)) | (base & ((1 << q) - 1));
                }
                let base = base * 2 * lanes;
                for &(r, c, d) in &entries {
                    let lr = base + block_offset[r];
                    let pr = base + block_offset[c];
                    let (l_re, l_im) = (&l[lr..lr + 4], &l[lr + 4..lr + 8]);
                    let (p_re, p_im) = (&p[pr..pr + 4], &p[pr + 4..pr + 8]);
                    for j in 0..4 {
                        let dp_re = d.re * p_re[j] - d.im * p_im[j];
                        let dp_im = d.re * p_im[j] + d.im * p_re[j];
                        acc[j] += l_re[j] * dp_re + l_im[j] * dp_im;
                    }
                }
            }
            acc.iter().sum()
        };
        const CHUNK: usize = 1 << 10;
        let total: f64 = if groups <= CHUNK {
            range(0, groups)
        } else {
            (0..groups.div_ceil(CHUNK))
                .into_par_iter()
                .map(|chunk| range(chunk * CHUNK, ((chunk + 1) * CHUNK).min(groups)))
                .sum()
        };
        return 2.0 * total;
    }
    let groups = psi.len() >> k;
    let range = |start: usize, end: usize| -> f64 {
        let mut total = 0.0;
        for g in start..end {
            // The group's base index: g with a zero bit inserted at each
            // gate qubit, lowest first.
            let mut base = g;
            for &q in &sorted {
                base = ((base >> q) << (q + 1)) | (base & ((1 << q) - 1));
            }
            for &(r, c, d) in &entries {
                let (lr, li) = offsets(base | offset[r]);
                let (pr, pi) = offsets(base | offset[c]);
                // Re(conj(l) d p).
                let (dp_re, dp_im) = (d.re * p[pr] - d.im * p[pi], d.re * p[pi] + d.im * p[pr]);
                total += l[lr] * dp_re + l[li] * dp_im;
            }
        }
        total
    };
    const CHUNK: usize = 1 << 12;
    let total = if groups <= CHUNK {
        range(0, groups)
    } else {
        (0..groups.div_ceil(CHUNK))
            .into_par_iter()
            .map(|chunk| range(chunk * CHUNK, ((chunk + 1) * CHUNK).min(groups)))
            .sum()
    };
    2.0 * total
}

/// The physical offsets of amplitude `i`'s real and imaginary parts in a
/// state with the identity layout.
#[inline]
fn offsets(i: usize) -> (usize, usize) {
    let lanes = <f64 as Real>::LANES;
    let re = (i >> <f64 as Real>::LANE_BITS) * 2 * lanes + (i & (lanes - 1));
    (re, re + lanes)
}

/// `O |psi>` for a Pauli sum `O`, into a new state with `psi`'s (identity)
/// layout. A string `P = i^(#Y) X^x Z^z` (with `Y = iXZ`) maps `|k>` to
/// `i^(#Y) (-1)^|k & z| |k ^ x>`, so amplitude `j` of `P psi` is
/// `i^(#Y) (-1)^|(j ^ x) & z| psi_(j ^ x)`. Each output block of four
/// amplitudes (`j = 4b + lane`) sums every string's contribution once:
/// the source is block `b ^ (x >> 2)` at lane `lane ^ (x & 3)`, and the
/// sign splits into a block part and a lane part, so the inner loop is over
/// four lanes with a per-string table of lane signs.
fn apply_observable(
    psi: &StateVector<f64>,
    observable: &Observable,
) -> std::io::Result<StateVector<f64>> {
    let n = psi.num_qubits();
    let mut out = StateVector::<f64>::zero(n)?;
    let lanes = <f64 as Real>::LANES;
    let lane_bits = <f64 as Real>::LANE_BITS;
    let lane_mask = lanes - 1;
    // Per string: coefficient times i^(#Y), the block parts of x and z, the
    // source lane of each output lane and its lane sign.
    struct Term {
        c: C64,
        xb: usize,
        zb: usize,
        source: [usize; 4],
        sign: [f64; 4],
    }
    let terms: Vec<Term> = observable
        .iter()
        .map(|(c, factors)| {
            let (mut x, mut z, mut ys) = (0usize, 0usize, 0u32);
            for &(q, letter) in factors {
                match letter {
                    'X' => x ^= 1 << q,
                    'Z' => z ^= 1 << q,
                    _ => {
                        x ^= 1 << q;
                        z ^= 1 << q;
                        ys += 1;
                    }
                }
            }
            let phase = [
                C64::new(1.0, 0.0),
                C64::new(0.0, 1.0),
                C64::new(-1.0, 0.0),
                C64::new(0.0, -1.0),
            ][(ys % 4) as usize];
            let mut source = [0; 4];
            let mut sign = [1.0; 4];
            for lane in 0..lanes {
                source[lane] = lane ^ (x & lane_mask);
                if (source[lane] & z & lane_mask).count_ones() & 1 == 1 {
                    sign[lane] = -1.0;
                }
            }
            Term {
                c: phase * *c,
                xb: x >> lane_bits,
                zb: z >> lane_bits,
                source,
                sign,
            }
        })
        .collect();
    let source = psi.raw();
    let block = 2 * lanes;
    // States of fewer than four amplitudes are padded to one block. Since
    // `x < 2^n`, a padding lane's source is a padding lane, zero in `psi`,
    // so the padding stays zero.
    out.raw_mut()
        .par_chunks_mut(block)
        .with_min_len(1 << 10)
        .enumerate()
        .for_each(|(b, data)| {
            let (mut re, mut im) = ([0.0f64; 4], [0.0f64; 4]);
            for t in terms.iter() {
                let sb = b ^ t.xb;
                let flip = if (sb & t.zb).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                let src = &source[sb * block..sb * block + block];
                for lane in 0..4 {
                    let s = t.sign[lane] * flip;
                    let (pr, pi) = (src[t.source[lane]] * s, src[4 + t.source[lane]] * s);
                    re[lane] += t.c.re * pr - t.c.im * pi;
                    im[lane] += t.c.re * pi + t.c.im * pr;
                }
            }
            data[..4].copy_from_slice(&re);
            data[4..].copy_from_slice(&im);
        });
    Ok(out)
}

/// One gate of the circuit and the derivatives requested of it, taken
/// after the backward pass has undone the gate.
struct Step<'a> {
    gate: &'a Gate,
    qubits: &'a [usize],
    /// `(column, parameter index)` pairs requested for this gate.
    requests: Vec<(usize, usize)>,
}

/// Values and derivatives of `<0| U† O_m U |0>` for each observable `O_m`,
/// by adjoint differentiation, in double precision.
///
/// `parameters` lists `(instruction index, parameter index)` pairs:
/// instruction `i` of `circuit` must be a gate with a parameter at that
/// index (`RX`, `RY`, `RZ`, `P`, `CP`, `CRX`, `CRY`, `CRZ`, `RZZ`, `RXX`:
/// parameter 0; `U`: 0, 1 or 2 for `theta`, `phi`, `lambda`). The same
/// pair may appear more than once. The circuit must be unitary (gates and
/// barriers only).
pub fn gradient(
    circuit: &Circuit,
    parameters: &[(usize, usize)],
    observables: &[Observable],
) -> Result<Gradient, String> {
    let n = circuit.num_qubits;
    if n > 34 {
        return Err("a state vector of more than 34 qubits does not fit in memory".into());
    }
    for observable in observables {
        for (_, factors) in observable {
            for &(q, letter) in factors {
                if q >= n {
                    return Err(format!(
                        "observable acts on qubit {q} of a {n}-qubit circuit"
                    ));
                }
                if !matches!(letter, 'X' | 'Y' | 'Z') {
                    return Err(format!("unknown Pauli letter {letter:?}"));
                }
            }
        }
    }
    let mut steps: Vec<Option<Step>> = circuit
        .instructions
        .iter()
        .map(|instruction| match instruction {
            Instruction::Gate { gate, qubits } => Ok(Some(Step {
                gate,
                qubits,
                requests: Vec::new(),
            })),
            Instruction::Barrier { .. } => Ok(None),
            other => Err(format!(
                "adjoint differentiation needs a unitary circuit, found {other:?}"
            )),
        })
        .collect::<Result<_, String>>()?;
    for (column, &(index, k)) in parameters.iter().enumerate() {
        let step = steps
            .get_mut(index)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("instruction {index} is not a gate"))?;
        if derivative(step.gate, k).is_none() {
            return Err(format!(
                "instruction {index} ({:?}) has no parameter {k}",
                step.gate
            ));
        }
        step.requests.push((column, k));
    }

    // Forward pass, fused but not cache-blocked: blocking relabels qubits,
    // and the backward pass and the inner products below assume every state
    // keeps the identity layout.
    let options = Options {
        region_bits: None,
        ..Options::default()
    };
    let ops: Vec<_> = steps
        .iter()
        .flatten()
        .map(|step| gate_op(step.gate, step.qubits))
        .collect();
    let mut psi = StateVector::<f64>::zero(n).map_err(|e| e.to_string())?;
    apply_ops(&mut psi, &ops, &options, &mut Stats::default());

    let mut lambdas = Vec::with_capacity(observables.len());
    let mut values = Vec::with_capacity(observables.len());
    for observable in observables {
        let lambda = apply_observable(&psi, observable).map_err(|e| e.to_string())?;
        values.push(real_dot_twice(&psi, &lambda) / 2.0);
        lambdas.push(lambda);
    }
    let mut jacobian = vec![vec![0.0; parameters.len()]; observables.len()];

    // Backward pass. Nothing before the first requested gate matters, so
    // the walk stops there.
    let Some(first) = steps
        .iter()
        .position(|s| s.as_ref().is_some_and(|s| !s.requests.is_empty()))
    else {
        return Ok(Gradient { values, jacobian });
    };
    for step in steps[first..].iter().rev().flatten() {
        let mut undo = gate_op(step.gate, step.qubits);
        undo.matrix = undo.matrix.adjoint();
        psi.apply(&undo.matrix, &undo.targets, &undo.controls);
        for &(column, k) in &step.requests {
            let d = derivative(step.gate, k).expect("checked above");
            for (m, lambda) in lambdas.iter().enumerate() {
                jacobian[m][column] = real_dot_matrix_twice(lambda, &d, step.qubits, &psi);
            }
        }
        for lambda in &mut lambdas {
            lambda.apply(&undo.matrix, &undo.targets, &undo.controls);
        }
    }
    Ok(Gradient { values, jacobian })
}
