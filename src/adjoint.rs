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
    if let [q] = *qubits {
        return 2.0 * one_qubit_dot(lambda, matrix, q, psi);
    }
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

/// `sum_(g in 0..count) f(start, end)` over ranges of `chunk` items, in
/// parallel only when there is more than one chunk: below that, handing
/// the work to the pool costs more than the work (a 12-qubit state is 1024
/// blocks).
fn sum_ranges(count: usize, chunk: usize, f: impl Fn(usize, usize) -> f64 + Sync) -> f64 {
    if count <= chunk {
        return f(0, count);
    }
    (0..count.div_ceil(chunk))
        .into_par_iter()
        .map(|c| f(c * chunk, ((c + 1) * chunk).min(count)))
        .sum()
}

/// `Re <lambda| D |psi>` for a one-qubit matrix `D` (row-major `d00, d01,
/// d10, d11`) on qubit `q`: the derivative of every one-qubit gate (`RX`,
/// `RY`, `RZ`, `P`, `U`), so most of a variational circuit's parameters.
///
/// The general loop of [`real_dot_matrix_twice`] spent 3.7 ns per amplitude
/// on `RY` at 16 qubits (an `apply` of the same gate takes 0.6): per group
/// it rebuilt the base index bit by bit, walked a `Vec` of entries and
/// bounds-checked eight slices. Here the pair of amplitudes `(0, 1)` on `q`
/// is fixed, so each lane computes `D p` for both rows with the four
/// entries as constants, on fixed-size arrays the compiler keeps in
/// registers.
///
/// - `q` a block bit (`q >= 2`): the pair is lane `j` of blocks `b` and
///   `b + 2^(q-2)`, so the inner loop is the four lanes of two blocks.
/// - `q` a lane bit (`q < 2`): the pair is lanes `j` and `j ^ 2^q` of one
///   block, so each lane takes `c0[j] p[j] + c1[j] p[j ^ m]`, with `c0`
///   the diagonal entry of lane `j`'s row and `c1` the other one.
fn one_qubit_dot(lambda: &StateVector<f64>, d: &Matrix, q: usize, psi: &StateVector<f64>) -> f64 {
    debug_assert_eq!(lambda.layout(), psi.layout());
    let e = d.entries();
    let (l, p) = (lambda.raw(), psi.raw());
    let lane_bits = <f64 as Real>::LANE_BITS as usize;
    const BLOCK: usize = 8;
    if q >= lane_bits {
        let shift = q - lane_bits;
        let stride = 1usize << shift;
        let [d00, d01, d10, d11] = [e[0], e[1], e[2], e[3]];
        let range = |start: usize, end: usize| -> f64 {
            let mut acc = [0.0f64; 4];
            for g in start..end {
                // Block pair g: a zero bit inserted at `shift`.
                let b0 = ((g >> shift) << (shift + 1)) | (g & (stride - 1));
                let b1 = b0 | stride;
                let l0: &[f64; BLOCK] = l[b0 * BLOCK..][..BLOCK].try_into().unwrap();
                let l1: &[f64; BLOCK] = l[b1 * BLOCK..][..BLOCK].try_into().unwrap();
                let p0: &[f64; BLOCK] = p[b0 * BLOCK..][..BLOCK].try_into().unwrap();
                let p1: &[f64; BLOCK] = p[b1 * BLOCK..][..BLOCK].try_into().unwrap();
                for j in 0..4 {
                    let (ar, ai, br, bi) = (p0[j], p0[4 + j], p1[j], p1[4 + j]);
                    // Row 0 and row 1 of D p, then Re(conj(l) . D p).
                    let r0 = d00.re * ar - d00.im * ai + d01.re * br - d01.im * bi;
                    let i0 = d00.re * ai + d00.im * ar + d01.re * bi + d01.im * br;
                    let r1 = d10.re * ar - d10.im * ai + d11.re * br - d11.im * bi;
                    let i1 = d10.re * ai + d10.im * ar + d11.re * bi + d11.im * br;
                    acc[j] += l0[j] * r0 + l0[4 + j] * i0 + l1[j] * r1 + l1[4 + j] * i1;
                }
            }
            acc.iter().sum()
        };
        return sum_ranges(psi.blocks() / 2, 1 << 10, range);
    }
    // Lane qubit. States of fewer than four amplitudes are padded to one
    // block with zeros, and a padding lane's partner is a padding lane, so
    // the padding adds nothing.
    let m = 1usize << q;
    let mut c0 = [C64::new(0.0, 0.0); 4];
    let mut c1 = [C64::new(0.0, 0.0); 4];
    for j in 0..4 {
        let bit = (j >> q) & 1;
        c0[j] = e[bit * 2 + bit];
        c1[j] = e[bit * 2 + (1 - bit)];
    }
    let range = |start: usize, end: usize| -> f64 {
        let mut acc = [0.0f64; 4];
        for b in start..end {
            let lb: &[f64; BLOCK] = l[b * BLOCK..][..BLOCK].try_into().unwrap();
            let pb: &[f64; BLOCK] = p[b * BLOCK..][..BLOCK].try_into().unwrap();
            for j in 0..4 {
                let (ar, ai) = (pb[j], pb[4 + j]);
                let (br, bi) = (pb[j ^ m], pb[4 + (j ^ m)]);
                let r = c0[j].re * ar - c0[j].im * ai + c1[j].re * br - c1[j].im * bi;
                let i = c0[j].re * ai + c0[j].im * ar + c1[j].re * bi + c1[j].im * br;
                acc[j] += lb[j] * r + lb[4 + j] * i;
            }
        }
        acc.iter().sum()
    };
    sum_ranges(psi.blocks(), 1 << 11, range)
}

/// The physical offsets of amplitude `i`'s real and imaginary parts in a
/// state with the identity layout.
#[inline]
fn offsets(i: usize) -> (usize, usize) {
    let lanes = <f64 as Real>::LANES;
    let re = (i >> <f64 as Real>::LANE_BITS) * 2 * lanes + (i & (lanes - 1));
    (re, re + lanes)
}

/// A Pauli sum prepared for block-wise evaluation on a state in the
/// identity layout.
///
/// A string `P = i^(#Y) X^x Z^z` (with `Y = iXZ`) maps `|k>` to
/// `i^(#Y) (-1)^|k & z| |k ^ x>`, so amplitude `j` of `P psi` is
/// `i^(#Y) (-1)^|(j ^ x) & z| psi_(j ^ x)`. With `j = 4b + lane`, the source
/// is block `b ^ (x >> 2)` at lane `lane ^ (x & 3)`, and the sign splits
/// into a block part (the parity of `(b ^ (x >> 2)) & (z >> 2)`) and a lane
/// part, which is folded into the term's coefficients once.
///
/// The first version kept one list of strings and read each source lane
/// through a per-string table (`src[t.source[lane]]`), a gather the
/// compiler could not vectorise: building `O psi` cost as much as the whole
/// forward pass (20 qubits, 39 Ising terms: 31 ms against 30). Here the
/// strings are grouped by `x & 3`, so each group's lane permutation is a
/// constant, and the strings with `x = 0` (all-Z, the diagonal part, half
/// of an Ising or chemistry Hamiltonian) are summed first into one real
/// diagonal per block, applied with a single complex-by-real product.
struct BlockObservable {
    /// Strings with `x = 0`: block part of `z` and the lane signs times
    /// the (real) coefficient.
    diagonal: Vec<(usize, [f64; 4])>,
    /// The other strings by `x & 3`: block parts of `x` and `z`, and the
    /// real and imaginary parts of coefficient times `i^(#Y)` times the
    /// lane sign.
    flips: [Vec<FlipTerm>; 4],
}

struct FlipTerm {
    xb: usize,
    zb: usize,
    re: [f64; 4],
    im: [f64; 4],
}

impl BlockObservable {
    fn new(observable: &Observable) -> BlockObservable {
        let lanes = <f64 as Real>::LANES;
        let lane_bits = <f64 as Real>::LANE_BITS;
        let lane_mask = lanes - 1;
        let mut diagonal = Vec::new();
        let mut flips: [Vec<FlipTerm>; 4] = Default::default();
        for (c, factors) in observable {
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
            ][(ys % 4) as usize]
                * *c;
            // The lane part of the sign, at the source lane of each output
            // lane.
            let xl = x & lane_mask;
            let sign = |lane: usize| -> f64 {
                if ((lane ^ xl) & z & lane_mask).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                }
            };
            let (xb, zb) = (x >> lane_bits, z >> lane_bits);
            if x == 0 && phase.im == 0.0 {
                diagonal.push((zb, std::array::from_fn(|lane| phase.re * sign(lane))));
            } else {
                flips[xl].push(FlipTerm {
                    xb,
                    zb,
                    re: std::array::from_fn(|lane| phase.re * sign(lane)),
                    im: std::array::from_fn(|lane| phase.im * sign(lane)),
                });
            }
        }
        BlockObservable { diagonal, flips }
    }

    /// Block `b` of `O psi`, as (real parts, imaginary parts) of its four
    /// lanes, from `psi`'s raw blocked data.
    #[inline(always)]
    fn block(&self, source: &[f64], b: usize) -> ([f64; 4], [f64; 4]) {
        const BLOCK: usize = 8;
        let own: &[f64; BLOCK] = source[b * BLOCK..][..BLOCK].try_into().unwrap();
        let mut d = [0.0f64; 4];
        for &(zb, sign) in &self.diagonal {
            let flip = parity_sign(b & zb);
            for lane in 0..4 {
                d[lane] += flip * sign[lane];
            }
        }
        let mut re: [f64; 4] = std::array::from_fn(|lane| d[lane] * own[lane]);
        let mut im: [f64; 4] = std::array::from_fn(|lane| d[lane] * own[4 + lane]);
        flip_terms::<0>(&self.flips[0], source, b, &mut re, &mut im);
        flip_terms::<1>(&self.flips[1], source, b, &mut re, &mut im);
        flip_terms::<2>(&self.flips[2], source, b, &mut re, &mut im);
        flip_terms::<3>(&self.flips[3], source, b, &mut re, &mut im);
        (re, im)
    }
}

/// `+1.0` or `-1.0` by the parity of `bits`.
#[inline(always)]
fn parity_sign(bits: usize) -> f64 {
    1.0 - 2.0 * (bits.count_ones() & 1) as f64
}

/// Add the strings of one `x & 3` group to block `b` of `O psi`: the lane
/// permutation `lane ^ XL` is a constant, so the loads become shuffles.
#[inline(always)]
fn flip_terms<const XL: usize>(
    terms: &[FlipTerm],
    source: &[f64],
    b: usize,
    re: &mut [f64; 4],
    im: &mut [f64; 4],
) {
    const BLOCK: usize = 8;
    for t in terms {
        let sb = b ^ t.xb;
        let src: &[f64; BLOCK] = source[sb * BLOCK..][..BLOCK].try_into().unwrap();
        let flip = parity_sign(sb & t.zb);
        for lane in 0..4 {
            let (pr, pi) = (src[lane ^ XL] * flip, src[4 + (lane ^ XL)] * flip);
            re[lane] += t.re[lane] * pr - t.im[lane] * pi;
            im[lane] += t.re[lane] * pi + t.im[lane] * pr;
        }
    }
}

/// Blocks per parallel task in the observable passes (12 qubits is one
/// task, run on the calling thread).
const OBSERVABLE_CHUNK: usize = 1 << 10;

/// `O |psi>` for a Pauli sum `O`, into a new state with `psi`'s (identity)
/// layout, block by block (see [`BlockObservable`]).
fn apply_observable(
    psi: &StateVector<f64>,
    observable: &Observable,
) -> std::io::Result<StateVector<f64>> {
    let n = psi.num_qubits();
    let mut out = StateVector::<f64>::zero(n)?;
    let prepared = BlockObservable::new(observable);
    let source = psi.raw();
    const BLOCK: usize = 8;
    // States of fewer than four amplitudes are padded to one block. Since
    // `x < 2^n`, a padding lane's source is a padding lane, zero in `psi`,
    // so the padding stays zero.
    let fill = |first: usize, data: &mut [f64]| {
        for (i, block) in data.chunks_exact_mut(BLOCK).enumerate() {
            let (re, im) = prepared.block(source, first + i);
            block[..4].copy_from_slice(&re);
            block[4..].copy_from_slice(&im);
        }
    };
    let raw = out.raw_mut();
    if raw.len() <= OBSERVABLE_CHUNK * BLOCK {
        fill(0, raw);
    } else {
        raw.par_chunks_mut(OBSERVABLE_CHUNK * BLOCK)
            .enumerate()
            .for_each(|(c, data)| fill(c * OBSERVABLE_CHUNK, data));
    }
    Ok(out)
}

/// `<psi| O |psi>` for a Pauli sum `O`, in one read of `psi` and no write:
/// each block of `O psi` is formed in registers and dotted with `psi`'s
/// block at once. For the values-only pass (no parameters requested) this
/// replaces building `O psi` (a state-sized allocation and write) and
/// reading both states again for the dot product.
fn expectation(psi: &StateVector<f64>, observable: &Observable) -> f64 {
    let prepared = BlockObservable::new(observable);
    let source = psi.raw();
    const BLOCK: usize = 8;
    let range = |start: usize, end: usize| -> f64 {
        let mut acc = [0.0f64; 4];
        for b in start..end {
            let (re, im) = prepared.block(source, b);
            let own: &[f64; BLOCK] = source[b * BLOCK..][..BLOCK].try_into().unwrap();
            for lane in 0..4 {
                acc[lane] += own[lane] * re[lane] + own[4 + lane] * im[lane];
            }
        }
        acc.iter().sum()
    };
    sum_ranges(psi.blocks(), OBSERVABLE_CHUNK, range)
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

    // Values only: no lambdas to keep, so no `O psi` states at all.
    if !steps
        .iter()
        .any(|s| s.as_ref().is_some_and(|s| !s.requests.is_empty()))
    {
        let values = observables.iter().map(|o| expectation(&psi, o)).collect();
        return Ok(Gradient {
            values,
            jacobian: vec![Vec::new(); observables.len()],
        });
    }

    let mut lambdas = Vec::with_capacity(observables.len());
    let mut values = Vec::with_capacity(observables.len());
    for observable in observables {
        // The value by the same pass as without parameters, so a value
        // does not depend on whether derivatives were asked for (summing
        // `<psi|lambda>` instead differs in the last bit).
        values.push(expectation(&psi, observable));
        lambdas.push(apply_observable(&psi, observable).map_err(|e| e.to_string())?);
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
