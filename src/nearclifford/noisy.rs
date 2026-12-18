//! Noisy circuits on the near-Clifford backend: groups of shots that share
//! one Clifford frame.
//!
//! Each shot is in the state `C P_s (φ_g ⊗ |0...0>)`: the frame `C` and the
//! active qubits are the same for every shot, the dense part `φ_g` belongs
//! to the shot's group `g`, and the Pauli frame `P_s` (errors, and
//! outcomes) to the shot alone (see the parent module). This is Clifft's
//! division of the state (Chase & Labib, arXiv:2604.27058): a Clifford
//! frame computed once, a Pauli frame per shot, and dense states only for
//! what differs.
//!
//! Nothing that happens to `C` depends on a shot: Clifford gates, the CX
//! gates that gather a rotation's dormant X parts, and the Cliffords that
//! collapse or retire a measured qubit are the same whatever the outcomes
//! and errors (an outcome-1 X goes into the shots' frames instead of `C`).
//! So [`compile`] walks the circuit once with a symbolic state and writes a
//! program for the groups, of steps that touch only `P_s` and `φ_g`:
//!
//! - the Cliffords prepended to `C`, which conjugate every `P_s`;
//! - a rotation `exp(-iθ/2 P')` on `φ_g`, which is `exp(+iθ/2 P')` in the
//!   shots whose frame anticommutes with `P'`: a group with shots of both
//!   kinds splits in two there, unless the rotation brings a new qubit into
//!   the dense part (see [`Op::Rotate`]), where the minority instead takes
//!   a Z on that qubit into its frame;
//! - a measurement: fixed, 50/50 in the frame, or on the dense part, where
//!   each shot's outcome is drawn from its group's `φ_g` and a group with
//!   both outcomes splits;
//! - a noise channel, with the images `C† X_q C` and `C† Z_q C` of its
//!   qubits' Paulis, which its errors multiply into `P_s`.
//!
//! [`run`] then takes one group at a time through the whole program, depth
//! first: when it splits, one part goes on and the other waits on a stack.
//! An earlier version moved all groups through each operation in lockstep;
//! once errors had split most shots off, every operation then streamed all
//! groups' dense parts through memory (112 MB per batch at 14 active
//! qubits), at 4-10 ns per amplitude. One group's dense part (256 KB at 14
//! active qubits) stays in the cache from one step to the next, as in
//! Clifft's per-shot execution.
//!
//! The groups do not carry the frames `P_s` themselves. Each frame is
//! only ever asked whether it anticommutes with a rotation's or a
//! measurement's virtual Pauli (a check), and the answer is linear in the
//! Paulis that went into it, so [`link`] works out once which checks each
//! possible insertion flips, and a shot keeps one sign bit per check (its
//! register): an error XORs a row of bits into it, as Clifft keeps sign
//! bits of its expressions, and the conjugations leave the shots' work.
//!
//! Shots run in batches whose number depends only on the shot count, each
//! batch with its own random stream, in parallel. The counts depend on the
//! seed, not on the number of threads.
//!
//! Everything here is cold and out of line: placed among the dense kernels,
//! this code moved those kernels' machine code, and noiseless sampling of a
//! 23-active-qubit circuit ran 5-9% slower with the same instruction counts.

use std::sync::Arc;

use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg64;
use rayon::prelude::*;

use super::dense::{Dense, Pauli};
use super::{Group, Kind, Leaves, NearClifford, Step, decompose, retire_plan};
use crate::circuit::{Instruction, Noise};
use crate::stabilizer::Clifford;

/// A virtual Pauli without its sign: x and z bit words over the virtual
/// qubits. A shot's frame anticommutes with it where [`Group::anticommutes`]
/// says so.
type Check = (Vec<u64>, Vec<u64>);

/// A physical Pauli without its sign, and where it acts: after how many of
/// the program's physical Clifford gates (see [`compile`]), and x and z bit
/// words over the physical qubits. [`rows`] works with these.
type Physical = (usize, Vec<u64>, Vec<u64>);

/// A step of the program, as compiled against the shots' Pauli frames (see
/// the module documentation); [`link`] turns it into [`Act`]s on sign
/// registers. The virtual Paulis (`check`, the Cliffords, `d`,
/// `x_retired`) are only read by the tests, whose reference carries frames
/// the old way; they cost one pull-back per check, which `compile` needs
/// anyway, unlike the virtual images of every error (`Site`).
#[derive(Debug)]
#[cfg_attr(not(test), allow(dead_code))]
enum Op<'a> {
    /// Conjugate every shot's frame by these Cliffords, which were
    /// prepended to `C` in this order.
    Conjugate(Vec<Clifford>),
    /// `exp(-iθ/2 p)` on the dense part; `-θ` in the shots whose frame
    /// anticommutes with `check`.
    ///
    /// If `grown`, the dense part first grows by a qubit in `|0>`: the
    /// virtual qubit `d`, whose Z after the rotation is the physical Pauli
    /// given (`C Z_d C†`). Then the two signs need no split. `p` has X or
    /// Y on the new position (that is why the qubit joined), so `Z_d`
    /// anticommutes with it, and `Z_d` leaves the new qubit's `|0>` alone:
    /// `exp(+iθ/2 p) φ|0> = Z_d exp(-iθ/2 p) Z_d φ|0> = Z_d exp(-iθ/2 p)
    /// φ|0>`. A shot that needs the other sign is the group's state with
    /// `Z_d` in its frame. In the benchmark circuits almost every rotation
    /// is of this kind (the peak number of active qubits equals the T
    /// count), so errors before a rotation no longer give the shots they
    /// strike dense parts of their own.
    Rotate {
        grown: Option<(usize, Physical)>,
        p: Pauli,
        theta: f64,
        check: Check,
        physical: Physical,
    },
    /// A measurement whose outcome is `fixed`, flipped in the shots whose
    /// frame anticommutes with `check`.
    MeasureFixed {
        clbit: usize,
        check: Check,
        physical: Physical,
        fixed: bool,
    },
    /// A 50/50 measurement that collapses `C` (with the Cliffords
    /// `collapse`) onto effective outcome 0; shots with effective outcome 1
    /// carry `X_d` in their frame (`x_d`: `C X_d C†` after the collapse).
    MeasureFrame {
        clbit: usize,
        check: Check,
        physical: Physical,
        collapse: Vec<Clifford>,
        d: usize,
        x_d: Physical,
    },
    /// A measurement of `p` on the dense part, then the Cliffords `retire`
    /// that make it Z on one position, whose qubit (`x_retired` on the
    /// virtual qubits) is removed; it reads 1 where the effective outcome
    /// differs from `negative`, which an X in the shots' frames fixes
    /// (`x_physical`: that X as `C X C†`).
    MeasureDense {
        clbit: usize,
        check: Check,
        physical: Physical,
        p: Pauli,
        retire: Vec<Clifford>,
        negative: bool,
        x_retired: Vec<u64>,
        x_physical: Physical,
    },
    /// A scratch record column for the outcome of a reset.
    Scratch,
    /// The end of a reset: the shots whose scratch column reads 1 multiply
    /// their frame by `C† X_q C` (physically `X_q`).
    ResetFix(Check, Physical),
    /// Noise channels of one probability `p`, with nothing between them.
    Noise { p: f64, sites: Vec<Site<'a>> },
}

/// Where a noise channel can strike: one target of the channel (one qubit,
/// or a group of [`Noise::arity`] qubits), after `at` physical Clifford
/// gates. Its errors are `X_q` and `Z_q` on those physical qubits, which is
/// all [`rows`] needs; the tests also keep their virtual images `C† X_q C`
/// and `C† Z_q C`, which are dense and cost a pull-back each.
#[derive(Debug)]
struct Site<'a> {
    channel: &'a Noise,
    qubits: &'a [usize],
    at: usize,
    #[cfg(test)]
    images: Vec<(Check, Check)>,
}

/// The program for `instructions` (the rest of a circuit with noise
/// channels) from `base`, the peak number of active qubits, and the
/// physical Clifford gates in order (which the program itself does not
/// need: they never touch a shot's frame).
fn compile<'a>(
    base: &NearClifford,
    instructions: &'a [Instruction],
    copies: &[(usize, Vec<(usize, char)>)],
    clbits: usize,
) -> Result<(Vec<Op<'a>>, usize, Vec<Clifford>), String> {
    let mut frame = base.clone();
    frame.dense = Arc::new(Dense::new());
    frame.symbolic = true;
    frame.log = Some(Vec::new());
    let mut ops = Vec::new();
    let mut gates = Vec::new();
    let words = base.n.div_ceil(64);
    let physical = |factors: &[(usize, char)], at: usize| {
        let (mut x, mut z) = (vec![0u64; words], vec![0u64; words]);
        for &(q, c) in factors {
            if c != 'Z' {
                x[q / 64] |= 1 << (q % 64);
            }
            if c != 'X' {
                z[q / 64] |= 1 << (q % 64);
            }
        }
        (at, x, z)
    };
    // Early copies of measurements (see `hoist`): copy `k` measures its
    // Pauli just before its instruction, into record column `clbits + k`.
    let mut next = copies.iter().enumerate().peekable();
    for (index, instruction) in instructions.iter().enumerate() {
        while let Some((k, (_, factors))) = next.next_if(|(_, (at, _))| *at == index) {
            let pauli = physical(factors, gates.len());
            measure(&mut frame, &mut ops, factors, clbits + k, pauli);
        }
        match instruction {
            Instruction::Gate { gate, qubits } => {
                let steps = decompose(gate, qubits).ok_or_else(|| {
                    format!("{gate:?} is not supported by the near-Clifford backend")
                })?;
                for step in steps {
                    match step {
                        Step::Clifford(g) => {
                            frame.frame.apply(g);
                            gates.push(g);
                        }
                        Step::Rotation(factors, theta) => {
                            let (dormant, pulled) = frame.gather_dormant(&factors);
                            conjugate(&mut frame, &mut ops);
                            let grown = dormant.map(|d| {
                                frame.active.push(d);
                                frame.peak = frame.peak.max(frame.active.len());
                                let (x, z) = frame.frame.push_forward_z(d);
                                (d, (gates.len(), x, z))
                            });
                            let p = frame.on_positions(&pulled);
                            debug_assert!(
                                grown.is_none()
                                    || frame.active.len() > 64
                                    || p.x >> (frame.active.len() - 1) & 1 == 1,
                                "a new qubit joins the dense part through an X part"
                            );
                            // An identity is a global phase in every shot.
                            if !p.is_identity() || grown.is_some() {
                                ops.push(Op::Rotate {
                                    grown,
                                    p,
                                    theta,
                                    check: (pulled.1, pulled.2),
                                    physical: physical(&factors, gates.len()),
                                });
                            }
                        }
                    }
                }
            }
            &Instruction::Measure { qubit, clbit } => {
                let z = physical(&[(qubit, 'Z')], gates.len());
                measure(&mut frame, &mut ops, &[(qubit, 'Z')], clbit, z);
            }
            &Instruction::Reset { qubit } => {
                ops.push(Op::Scratch);
                let z = physical(&[(qubit, 'Z')], gates.len());
                measure(&mut frame, &mut ops, &[(qubit, 'Z')], usize::MAX, z);
                let (_, x, z) = frame.frame.pull_back(&[(qubit, 'X')]);
                let fix = physical(&[(qubit, 'X')], gates.len());
                ops.push(Op::ResetFix((x, z), fix));
            }
            Instruction::Noise { channel, qubits } => {
                let p = channel.probability();
                if p <= 0.0 {
                    continue;
                }
                #[cfg(test)]
                let image = |q: usize| {
                    let (_, xx, xz) = frame.frame.pull_back(&[(q, 'X')]);
                    let (_, zx, zz) = frame.frame.pull_back(&[(q, 'Z')]);
                    ((xx, xz), (zx, zz))
                };
                let at = gates.len();
                let new = qubits.chunks(channel.arity()).map(|target| Site {
                    channel,
                    qubits: target,
                    at,
                    #[cfg(test)]
                    images: target.iter().map(|&q| image(q)).collect(),
                });
                // Consecutive channels of the same probability make one run
                // of sites, so a shot draws one gap per error rather than
                // one per channel (a circuit with noise after every gate has
                // thousands of them).
                match ops.last_mut() {
                    Some(Op::Noise { p: last, sites }) if *last == p => sites.extend(new),
                    _ => ops.push(Op::Noise {
                        p,
                        sites: new.collect(),
                    }),
                }
            }
            Instruction::Barrier { .. } => {}
            Instruction::Feedback { .. } => unreachable!("rejected by run"),
        }
    }
    Ok((ops, frame.peak_active_qubits(), gates))
}

/// Move the Cliffords prepended to the frame since the last call into the
/// program.
fn conjugate(frame: &mut NearClifford, ops: &mut Vec<Op>) {
    let log = std::mem::take(frame.log.as_mut().expect("logging"));
    if !log.is_empty() {
        ops.push(Op::Conjugate(log));
    }
}

/// Compile a measurement of the physical Pauli with these `factors` (`Z_q`
/// for a measurement of qubit `q`) into record column `clbit`
/// (`usize::MAX`: the newest scratch column); `physical` is that Pauli.
fn measure(
    frame: &mut NearClifford,
    ops: &mut Vec<Op>,
    factors: &[(usize, char)],
    clbit: usize,
    physical: Physical,
) {
    let at = physical.0;
    let kind = frame.kind_of(factors);
    let (dormant, pulled) = frame.gather_dormant(factors);
    conjugate(frame, ops);
    let p = frame.on_positions(&pulled);
    let check = (pulled.1, pulled.2);
    match kind {
        Kind::Fixed => ops.push(Op::MeasureFixed {
            clbit,
            check,
            physical,
            fixed: p.negative,
        }),
        Kind::Frame => {
            // Each shot's flips are against the measured Pauli as it was
            // pulled back, so they come before the collapse conjugates the
            // frames.
            frame.collapse_symbolic(factors);
            let collapse = std::mem::take(frame.log.as_mut().expect("logging"));
            let d = dormant.expect("a dormant X part");
            let (x, z) = frame.frame.push_forward_x(d);
            ops.push(Op::MeasureFrame {
                clbit,
                check,
                physical,
                collapse,
                d,
                x_d: (at, x, z),
            });
        }
        Kind::Dense => {
            let (gates, target, negative) = retire_plan(p);
            for g in gates {
                frame.prepend(frame.virtual_gate(g));
            }
            let retire = std::mem::take(frame.log.as_mut().expect("logging"));
            let retired = frame.active.remove(target);
            let mut x_retired = vec![0u64; frame.n.div_ceil(64)];
            x_retired[retired / 64] |= 1 << (retired % 64);
            let (x, z) = frame.frame.push_forward_x(retired);
            ops.push(Op::MeasureDense {
                clbit,
                check,
                physical,
                p,
                retire,
                negative,
                x_retired,
                x_physical: (at, x, z),
            });
        }
    }
}

/// The words of a shot's sign register that an insertion flips: pairs of
/// a word index and the bits to flip in it, in increasing order of word.
type Row = Vec<(usize, u64)>;

/// A step of the program in terms of sign registers (see [`link`]): every
/// `check` is now the index of a bit in each shot's register, and every
/// Pauli that went into the shots' frames is now the row of register bits
/// it flips.
#[derive(Debug)]
enum Act<'a> {
    /// As [`Op::Rotate`]: `-θ` in the shots whose register bit `check` is
    /// set. If the dense part grows first, `grown` is the row of the Z on
    /// the new qubit, which the shots of the minority sign flip instead of
    /// splitting off.
    Rotate {
        grown: Option<Row>,
        p: Pauli,
        theta: f64,
        check: usize,
    },
    /// As [`Op::MeasureFixed`].
    MeasureFixed {
        clbit: usize,
        check: usize,
        fixed: bool,
    },
    /// As [`Op::MeasureFrame`]: shots with effective outcome 1 flip `row`
    /// (the bits that `X_d` after the collapse flips).
    MeasureFrame {
        clbit: usize,
        check: usize,
        row: Row,
    },
    /// As [`Op::MeasureDense`]: where the retired qubit reads 1, every shot
    /// of the group flips `row` (the bits that the X on the retired qubit
    /// flips).
    MeasureDense {
        clbit: usize,
        check: usize,
        p: Pauli,
        negative: bool,
        row: Row,
    },
    /// As [`Op::Scratch`].
    Scratch,
    /// As [`Op::ResetFix`]: the shots whose scratch column reads 1 flip
    /// `row`.
    ResetFix(Row),
    /// As [`Op::Noise`], with the rows of `C† X_q C` and `C† Z_q C` for each
    /// qubit of each site.
    Noise { p: f64, sites: Vec<Hit<'a>> },
}

/// A noise site in terms of sign registers: for each of its qubits, the
/// rows that an X and a Z error there flip.
#[derive(Debug)]
struct Hit<'a> {
    channel: &'a Noise,
    rows: Vec<(Row, Row)>,
}

/// The program `ops` in terms of sign registers, and the number of checks
/// (bits per register).
///
/// A shot's Pauli frame matters only through whether it anticommutes with
/// each check: the virtual Pauli of a rotation, which picks the sign of
/// its angle, or of a measurement, which flips its outcome. And the frame
/// is a product of Paulis put in at known steps: the errors at noise sites,
/// the `X_d` of a 50/50 measurement with effective outcome 1, the X on a
/// retired qubit reading 1, the fix of a reset. Only whether each one is
/// put in depends on the shot. Everything that happens to a Pauli once it
/// is in the frame, the conjugations by the Cliffords prepended to `C`, is
/// the same in every shot and linear, and so is the symplectic product with
/// a check. So each insertion flips a fixed set of checks, its row, and a
/// shot's frame can be replaced by the XOR of the rows of what was put in:
/// one bit per check, its sign register. This is how Clifft (Chase & Labib,
/// arXiv:2604.27058) keeps a shot's frame as sign bits of its expressions.
/// Per shot the frame work is then a few words per error and one bit per
/// check: no conjugations, no products with the checks' supports.
///
/// The rows come from [`rows`].
fn link<'a>(ops: &[Op<'a>], gates: &[Clifford], n: usize) -> (Vec<Act<'a>>, usize) {
    // Number the checks and the insertions in program order; the rows,
    // which need every later check, replace the insertion numbers below.
    enum Pending<'a> {
        Act(Act<'a>),
        Rotate(Pauli, f64, usize, Option<usize>),
        Frame(usize, usize, usize),
        Dense(usize, usize, Pauli, bool, usize),
        Reset(usize),
        Noise(f64, Vec<(&'a Noise, Vec<(usize, usize)>)>),
    }
    let (mut checks, mut insertions) = (0usize, 0usize);
    let count = |counter: &mut usize| {
        *counter += 1;
        *counter - 1
    };
    let mut pending = Vec::with_capacity(ops.len());
    for op in ops {
        pending.push(match op {
            Op::Conjugate(_) => continue,
            &Op::Rotate {
                ref grown,
                p,
                theta,
                ..
            } => {
                // The Z on the new qubit comes after the rotation's check.
                let k = count(&mut checks);
                let z = grown.as_ref().map(|_| count(&mut insertions));
                Pending::Rotate(p, theta, k, z)
            }
            &Op::MeasureFixed { clbit, fixed, .. } => Pending::Act(Act::MeasureFixed {
                clbit,
                check: count(&mut checks),
                fixed,
            }),
            &Op::MeasureFrame { clbit, .. } => {
                let k = count(&mut checks);
                Pending::Frame(clbit, k, count(&mut insertions))
            }
            &Op::MeasureDense {
                clbit, p, negative, ..
            } => {
                let k = count(&mut checks);
                Pending::Dense(clbit, k, p, negative, count(&mut insertions))
            }
            Op::Scratch => Pending::Act(Act::Scratch),
            Op::ResetFix(..) => Pending::Reset(count(&mut insertions)),
            Op::Noise { p, sites } => Pending::Noise(
                *p,
                sites
                    .iter()
                    .map(|site| {
                        let pairs = site
                            .qubits
                            .iter()
                            .map(|_| {
                                let ix = count(&mut insertions);
                                (ix, count(&mut insertions))
                            })
                            .collect();
                        (site.channel, pairs)
                    })
                    .collect(),
            ),
        });
    }
    let mut rows = rows(ops, gates, n, checks, insertions);
    let mut take = |i: usize| std::mem::take(&mut rows[i]);
    let acts = pending
        .into_iter()
        .map(|p| match p {
            Pending::Act(act) => act,
            Pending::Rotate(p, theta, check, z) => Act::Rotate {
                grown: z.map(&mut take),
                p,
                theta,
                check,
            },
            Pending::Frame(clbit, check, i) => Act::MeasureFrame {
                clbit,
                check,
                row: take(i),
            },
            Pending::Dense(clbit, check, p, negative, i) => Act::MeasureDense {
                clbit,
                check,
                p,
                negative,
                row: take(i),
            },
            Pending::Reset(i) => Act::ResetFix(take(i)),
            Pending::Noise(p, sites) => Act::Noise {
                p,
                sites: sites
                    .into_iter()
                    .map(|(channel, pairs)| Hit {
                        channel,
                        rows: pairs.into_iter().map(|(a, b)| (take(a), take(b))).collect(),
                    })
                    .collect(),
            },
        })
        .collect();
    (acts, checks)
}

/// The rows of the `insertions` of `ops` (numbered in program order, as
/// in [`link`]), over its `checks`; `gates` are the physical Clifford gates
/// of the circuit, in order.
///
/// Insertion `i` flips check `k` if `k` comes later and the two Paulis
/// anticommute once `i` is carried to `k`. That holds in either picture:
/// conjugating both by `C` turns the virtual frame Paulis into physical
/// ones, and in the physical picture a Pauli put in the frame changes only
/// with the physical Clifford gates (`G C P = (G C) P`), not with the
/// Cliffords prepended to `C`, which `C P C†` absorbs. Physically an error
/// is a one-qubit Pauli and a measurement's check is `Z_q`, while their
/// virtual images span most virtual qubits. And there are far fewer checks
/// than insertions (212 against 29,000 on the 200-qubit benchmark
/// circuit), so this carries the checks backwards rather than the
/// insertions forwards. It walks the program from the end with one slot
/// per check of a [`Group`]: slot `k` takes the check's physical Pauli
/// where the check is and is conjugated back through each earlier physical
/// gate (on the symplectic part, all that anticommutation sees, each gate
/// here is its own inverse); at an insertion, the slots' columns give its
/// row: for `X_q`, which slots have Z on `q`. Carrying the virtual images
/// forwards, one slot per insertion, gave the same rows but made one-shot
/// runs 1.04-1.56× slower than the frames.
fn rows(ops: &[Op], gates: &[Clifford], n: usize, checks: usize, insertions: usize) -> Vec<Row> {
    /// The walk's state: the checks' slots, conjugated back to just after
    /// the first `cursor` gates, the next check and insertion (counting
    /// down), and the rows so far.
    struct Back<'g> {
        gates: &'g [Clifford],
        slots: Group,
        cursor: usize,
        k: usize,
        i: usize,
        rows: Vec<Row>,
    }
    impl Back<'_> {
        fn rewind(&mut self, at: usize) {
            for &g in self.gates[at..self.cursor].iter().rev() {
                self.slots.conjugate(g);
            }
            self.cursor = at;
        }
        fn check(&mut self, (at, x, z): &Physical) {
            self.rewind(*at);
            self.k -= 1;
            self.slots.multiply_shot(self.k, x, z);
        }
        fn insertion(&mut self, (at, x, z): &Physical) {
            self.rewind(*at);
            self.i -= 1;
            self.rows[self.i] = sparse(&self.slots.anticommutes(x, z));
        }
    }
    fn sparse(bits: &[u64]) -> Row {
        bits.iter()
            .enumerate()
            .filter(|&(_, &b)| b != 0)
            .map(|(w, &b)| (w, b))
            .collect()
    }
    let mut back = Back {
        gates,
        slots: Group::new(n, checks.max(1), &[]),
        cursor: gates.len(),
        k: checks,
        i: insertions,
        rows: vec![Vec::new(); insertions],
    };
    for op in ops.iter().rev() {
        match op {
            Op::Conjugate(_) | Op::Scratch => {}
            Op::Rotate {
                physical, grown, ..
            } => {
                if let Some((_, z)) = grown {
                    back.insertion(z);
                }
                back.check(physical);
            }
            Op::MeasureFixed { physical, .. } => back.check(physical),
            Op::MeasureFrame { physical, x_d, .. } => {
                back.insertion(x_d);
                back.check(physical);
            }
            Op::MeasureDense {
                physical,
                x_physical,
                ..
            } => {
                back.insertion(x_physical);
                back.check(physical);
            }
            Op::ResetFix(_, fix) => back.insertion(fix),
            Op::Noise { sites, .. } => {
                for site in sites.iter().rev() {
                    back.rewind(site.at);
                    for &q in site.qubits.iter().rev() {
                        // Z_q flips the checks with X on q, X_q those with Z.
                        let column = back.slots.column(q);
                        let i = back.i;
                        back.rows[i - 1] = sparse(&back.slots.x[column.clone()]);
                        back.rows[i - 2] = sparse(&back.slots.z[column]);
                        back.i -= 2;
                    }
                }
            }
        }
    }
    debug_assert_eq!((back.k, back.i), (0, 0));
    back.rows
}

/// Run `instructions` (the rest of a circuit with noise channels) for
/// `shots` shots from `base`, whose dense part is shared by all of them at
/// the start, and return one leaf per shot.
#[cold]
#[inline(never)]
pub(super) fn sample(
    base: &NearClifford,
    instructions: &[Instruction],
    shots: usize,
    clbits: usize,
    seed: u64,
    (min_peak, min_work): (usize, f64),
) -> Result<Leaves, String> {
    let (mut ops, mut peak, mut gates) = compile(base, instructions, &[], clbits)?;
    // Where the dense part reaches `min_peak` qubits and the run has at
    // least `min_work` amplitudes' worth of dense work (shots times the
    // peak state), early copies of the measurements (see `hoist`), whose
    // outcomes take record columns after the circuit's own (the caller
    // drops them).
    let mut copies = Vec::new();
    if peak >= min_peak && shots as f64 * 2f64.powi(peak as i32) >= min_work {
        copies = super::hoist::copies(base.n, instructions);
        if !copies.is_empty() {
            (ops, peak, gates) = compile(base, instructions, &copies, clbits)?;
        }
    }
    // The leaves keep the circuit's own `clbits` bits of each record.
    let (keep, clbits) = (clbits, clbits + copies.len());
    let (acts, checks) = link(&ops, &gates, base.n);
    // The most resets in progress at once (each `Scratch` is closed by its
    // `ResetFix` after the measurement in between, so at most one).
    let scratch = acts
        .iter()
        .scan(0usize, |open, act| {
            match act {
                Act::Scratch => *open += 1,
                Act::ResetFix(_) => *open -= 1,
                _ => {}
            }
            Some(*open)
        })
        .max()
        .unwrap_or(0);
    // At most a sixteenth of the shots in larger runs, so that batches
    // spread over the threads, and at least 256.
    let batch = shots.div_ceil(16).next_multiple_of(64).max(256);
    let batches: Vec<(usize, u64)> = {
        let mut rng = Pcg64::seed_from_u64(seed);
        (0..shots.div_ceil(batch))
            .map(|i| (batch.min(shots - i * batch), rng.random()))
            .collect()
    };
    let leaves = batches
        .into_par_iter()
        .map(|(shots, seed)| {
            let group = Shots::new(checks, shots, clbits, scratch);
            run(&acts, base.dense.clone(), group, (peak, keep), seed)
        })
        .reduce(
            || Leaves::new(keep),
            |mut a, b| {
                a.append(b);
                a
            },
        );
    Ok(leaves)
}

/// The shots of a group: which are still in it, and one row of bits per
/// slot holding the shot's sign register (one bit per check, [`link`]),
/// its classical bits, and scratch bits for the outcomes of resets in
/// progress.
///
/// Rows are shot-major, so that a split, which happens at almost every
/// dense measurement once the final measurements start, copies a few words
/// per shot. Classical bits used to be columns over the shots, one `Vec`
/// per bit: a split of a group then allocated two vectors per classical
/// bit (the leaving shots, and the staying ones compacted) and gathered
/// every column bit by bit, which took 95 of the 145 ms of the 100-qubit
/// benchmark circuit at 10,000 shots, against 20 ms of dense kernels.
struct Shots {
    words: usize,
    alive: Vec<u64>,
    /// Words per row.
    width: usize,
    /// The rows, one after another, one per slot (`words * 64` of them).
    rows: Vec<u64>,
    /// The row bit of classical bit 0 (the number of checks); classical bit
    /// `c` is bit `first + c`, and scratch bit `j` is bit `first + clbits +
    /// j`.
    first: usize,
    clbits: usize,
    /// Resets in progress: scratch bits in use.
    scratch: usize,
}

impl Shots {
    /// `shots` (at least one) error-free shots with `clbits` classical bits
    /// at 0, and room for `scratch` resets in progress at once.
    fn new(checks: usize, shots: usize, clbits: usize, scratch: usize) -> Shots {
        let words = shots.div_ceil(64);
        let width = (checks + clbits + scratch).div_ceil(64).max(1);
        Shots {
            words,
            alive: super::valid(shots),
            width,
            rows: vec![0; words * 64 * width],
            first: checks,
            clbits,
            scratch: 0,
        }
    }

    fn count(&self) -> usize {
        popcount(&self.alive)
    }

    /// Per live shot, bit `k` of its row (for a check: whether its frame
    /// anticommutes with it), written into `out`, one word per word of
    /// slots. `run` keeps one such buffer for all its groups.
    fn bits_into(&self, k: usize, out: &mut Vec<u64>) {
        let (w, b) = (k / 64, k % 64);
        out.clear();
        out.resize(self.words, 0);
        for s in super::set_bits(&self.alive) {
            out[s / 64] |= (self.rows[s * self.width + w] >> b & 1) << (s % 64);
        }
    }

    #[cfg(test)]
    fn bits(&self, k: usize) -> Vec<u64> {
        let mut out = Vec::new();
        self.bits_into(k, &mut out);
        out
    }

    /// Call `f` with the slot and the row of every live shot, in order.
    /// The steps that read and write single bits of each shot's row (the
    /// measurements) go through this rather than through columns gathered
    /// into vectors: most groups hold one shot or a few, and allocating
    /// and freeing those vectors at every step was a third of the run.
    fn for_each_live(&mut self, mut f: impl FnMut(usize, &mut [u64])) {
        for w in 0..self.words {
            let mut live = self.alive[w];
            while live != 0 {
                let s = w * 64 + live.trailing_zeros() as usize;
                live &= live - 1;
                f(s, &mut self.rows[s * self.width..(s + 1) * self.width]);
            }
        }
    }

    /// Set bit `k` of every live shot's row to that shot's bit in `bits`.
    #[cfg(test)]
    fn write(&mut self, k: usize, bits: &[u64]) {
        let (w, b) = (k / 64, k % 64);
        for s in super::set_bits(&self.alive) {
            let word = &mut self.rows[s * self.width + w];
            *word = *word & !(1 << b) | (bits[s / 64] >> (s % 64) & 1) << b;
        }
    }

    /// The row bit of classical bit `clbit`, or of the newest scratch bit
    /// for `usize::MAX`.
    fn record(&self, clbit: usize) -> usize {
        if clbit == usize::MAX {
            self.first + self.clbits + self.scratch - 1
        } else {
            self.first + clbit
        }
    }

    /// Flip `row` in the register of shot `s`.
    fn flip(&mut self, s: usize, row: &Row) {
        xor_row(&mut self.rows[s * self.width..(s + 1) * self.width], row);
    }

    /// Flip `row` in the registers of the shots in `mask`.
    fn flip_all(&mut self, mask: &[u64], row: &Row) {
        if row.is_empty() {
            return;
        }
        for s in super::set_bits(mask) {
            self.flip(s, row);
        }
    }

    /// [`Shots::flip_all`] for a mask of coin flips (a 50/50 measurement's
    /// effective outcomes): a word of the row at a time, over every live
    /// shot, with the shot's bit of `mask` as a mask rather than a branch.
    /// Shot by shot, a branch on the coin mispredicted half the time (the
    /// 200-qubit benchmark circuit ran 3% slower than with the old column
    /// steps, on 13% fewer instructions), and a masked pass over the row
    /// for every shot mispredicted the end of that short loop instead
    /// (3.1M mispredictions against the column steps' 2.4M; this form
    /// 2.0M).
    fn flip_where(&mut self, mask: &[u64], row: &Row) {
        for &(w, bits) in row {
            for (word, &m) in mask.iter().enumerate() {
                let mut live = self.alive[word];
                while live != 0 {
                    let b = live.trailing_zeros() as usize;
                    live &= live - 1;
                    self.rows[(word * 64 + b) * self.width + w] ^=
                        bits & (m >> b & 1).wrapping_neg();
                }
            }
        }
    }

    /// A compact copy of the shots in `mask` (which must be alive), in
    /// order, written into the buffers of `free`'s last group if it has one
    /// (see [`Shots::split_off`]).
    fn extract(&self, mask: &[u64], free: &mut Vec<Shots>) -> Shots {
        let count = popcount(mask);
        let words = count.div_ceil(64);
        let (mut alive, mut rows) = free
            .pop()
            .map_or_else(Default::default, |old| (old.alive, old.rows));
        rows.clear();
        rows.reserve(words * 64 * self.width);
        for s in super::set_bits(mask) {
            rows.extend_from_slice(&self.rows[s * self.width..(s + 1) * self.width]);
        }
        rows.resize(words * 64 * self.width, 0);
        alive.clear();
        alive.resize(words, u64::MAX);
        if !count.is_multiple_of(64) {
            alive[words - 1] = (1 << (count % 64)) - 1;
        }
        Shots {
            words,
            alive,
            rows,
            ..*self
        }
    }

    /// Move the live shots to the front, in order.
    fn compact(&mut self) {
        let width = self.width;
        let mut count = 0;
        for s in super::set_bits(&self.alive) {
            if s != count {
                self.rows
                    .copy_within(s * width..(s + 1) * width, count * width);
            }
            count += 1;
        }
        self.words = count.div_ceil(64);
        self.rows.truncate(self.words * 64 * width);
        // As `valid(count)`, in place.
        self.alive.truncate(self.words);
        for (w, a) in self.alive.iter_mut().enumerate() {
            *a = if (w + 1) * 64 <= count {
                u64::MAX
            } else {
                (1 << (count % 64)) - 1
            };
        }
    }

    /// As [`Group::split_off`], the leaving shots copied into the buffers
    /// of a finished group from `free` when there is one. `run` keeps the
    /// groups it has finished there: a split happens at most dense
    /// measurements once the final ones start, and a fresh pair of vectors
    /// for each (freed again when the group finishes) was 11% of the
    /// instructions of a 24-qubit 10-T run at 10,000 shots, in `malloc` and
    /// `free`. Groups run depth first, so the list holds at most as many
    /// groups as were ever waiting on the stack at once, and a reused
    /// buffer keeps the capacity it had then: no more memory than before.
    fn split_off(&mut self, mask: &[u64], compact: bool, free: &mut Vec<Shots>) -> Shots {
        let other = self.extract(mask, free);
        for (a, m) in self.alive.iter_mut().zip(mask) {
            *a &= !m;
        }
        if compact || (self.words > 1 && self.count() * 4 < self.words * 64 * 3) {
            self.compact();
        }
        other
    }

    /// Add one leaf per live shot to `leaves`: the first `keep` of its
    /// classical bits, copied from its row a word at a time.
    #[inline(never)]
    fn leaves_into(&self, keep: usize, leaves: &mut Leaves) {
        debug_assert!(keep <= self.clbits && leaves.words == keep.div_ceil(64));
        let (word, shift) = (self.first / 64, self.first % 64);
        for s in super::set_bits(&self.alive) {
            let row = &self.rows[s * self.width..(s + 1) * self.width];
            let record = leaves.push(1);
            for (j, out) in record.iter_mut().enumerate() {
                // Row bits `first + 64 j ..`: the rest of one word and, if
                // the classical bits are not word-aligned, the start of the
                // next.
                let mut w = row[word + j] >> shift;
                if shift > 0 && word + j + 1 < row.len() {
                    w |= row[word + j + 1] << (64 - shift);
                }
                let left = keep - 64 * j;
                if left < 64 {
                    w &= (1 << left) - 1;
                }
                *out = w;
            }
        }
    }
}

/// A group waiting to go on from step `pc`, where it split off: with the
/// sign of its rotation, or the effective outcome of its measurement, at
/// `pc` already decided (and the step's work before the split done).
struct Task {
    pc: usize,
    dense: Arc<Dense>,
    group: Shots,
    decided: Option<bool>,
}

/// Take the shots of `group`, in state `dense`, through the program, one
/// group at a time (depth first), and return one leaf per shot with the
/// first `keep` of its classical bits.
fn run(
    acts: &[Act],
    dense: Arc<Dense>,
    group: Shots,
    (peak, keep): (usize, usize),
    seed: u64,
) -> Leaves {
    let mut rng = Pcg64::seed_from_u64(seed);
    let mut leaves = Leaves::new(keep);
    leaves.peak = peak;
    // The allocation that the next dense measurement writes into: the one
    // its state leaves behind, when no other group shares it.
    let mut spare = Vec::new();
    // Word buffers for the steps' masks over the shots, reused by every
    // group (see `Shots::for_each_live`).
    let (mut flips, mut effective) = (Vec::new(), Vec::new());
    // Finished groups, whose buffers the next splits copy into.
    let mut free = Vec::new();
    let mut stack = vec![Task {
        pc: 0,
        dense,
        group,
        decided: None,
    }];
    while let Some(Task {
        mut pc,
        mut dense,
        mut group,
        mut decided,
    }) = stack.pop()
    {
        while pc < acts.len() {
            let mut split = |dense: &Arc<Dense>, group: Shots, decided: bool| {
                stack.push(Task {
                    pc,
                    dense: dense.clone(),
                    group,
                    decided: Some(decided),
                })
            };
            match &acts[pc] {
                &Act::Rotate {
                    ref grown,
                    ref p,
                    theta,
                    check,
                } => {
                    // Whether this group's shots see -θ; a group whose shots
                    // disagree splits, the smaller side leaving (sharing the
                    // dense part until it rotates), unless the dense part
                    // grows here.
                    let flipped = decided.take().unwrap_or_else(|| {
                        if grown.is_some() {
                            Arc::make_mut(&mut dense).grow();
                        }
                        group.bits_into(check, &mut flips);
                        let (count, n_flipped) = (group.count(), popcount(&flips));
                        if n_flipped == 0 || n_flipped == count {
                            return n_flipped != 0;
                        }
                        // The minority: the flipped shots, or the others.
                        let leaving = 2 * n_flipped <= count;
                        if !leaving {
                            for (f, a) in flips.iter_mut().zip(&group.alive) {
                                *f = a & !*f;
                            }
                        }
                        if let Some(row) = grown {
                            // The whole group takes the majority's sign, and
                            // the minority the Z on the new qubit, which
                            // turns that sign into theirs (see `Op::Rotate`).
                            group.flip_all(&flips, row);
                            return !leaving;
                        }
                        split(&dense, group.split_off(&flips, false, &mut free), leaving);
                        !leaving
                    });
                    if !p.is_identity() {
                        let sign = if flipped { -1.0 } else { 1.0 };
                        Arc::make_mut(&mut dense).rotate(*p, sign * theta);
                    }
                }
                &Act::MeasureFixed {
                    clbit,
                    check,
                    fixed,
                } => {
                    let record = group.record(clbit);
                    group.for_each_live(|_, register| {
                        let outcome = bit(register, check) ^ fixed;
                        set_bit(register, record, outcome);
                    });
                }
                &Act::MeasureFrame {
                    clbit,
                    check,
                    ref row,
                } => {
                    // One random word per word of slots, as the draws were
                    // made before (the same counts for a seed).
                    effective.clear();
                    effective.extend(group.alive.iter().map(|a| rng.random::<u64>() & a));
                    let record = group.record(clbit);
                    // Outcomes, then the shots' X_d. In either order: the
                    // row holds later checks only (see `link`), never this
                    // step's check or a record bit.
                    debug_assert!(row.iter().all(|&(w, bits)| {
                        bits == 0 || w * 64 + 63 - (bits.leading_zeros() as usize) < group.first
                    }));
                    group.for_each_live(|s, register| {
                        let one = effective[s / 64] >> (s % 64) & 1 == 1;
                        set_bit(register, record, one ^ bit(register, check));
                    });
                    group.flip_where(&effective, row);
                }
                &Act::MeasureDense {
                    clbit,
                    check,
                    ref p,
                    negative,
                    ref row,
                } => {
                    // P(effective outcome 1) in this group's dense part.
                    let one = ((1.0 - dense.expectation(*p)) / 2.0).clamp(0.0, 1.0);
                    let outcome = decided.take().unwrap_or_else(|| {
                        // Draw each shot's effective outcome; a group with
                        // both splits, the shots of outcome 1 leaving.
                        effective.clear();
                        effective.resize(group.words, 0);
                        let record = group.record(clbit);
                        group.for_each_live(|s, register| {
                            let drawn = rng.random::<f64>() < one;
                            effective[s / 64] |= (drawn as u64) << (s % 64);
                            set_bit(register, record, drawn ^ bit(register, check));
                        });
                        let (count, n_ones) = (group.count(), popcount(&effective));
                        if n_ones == 0 || n_ones == count {
                            return n_ones != 0;
                        }
                        split(&dense, group.split_off(&effective, true, &mut free), true);
                        false
                    });
                    let (eigenvalue, probability) = if outcome {
                        (-1.0, one)
                    } else {
                        (1.0, 1.0 - one)
                    };
                    // φ is then an eigenstate of ±Z on the retired position.
                    // For -1, X there in φ and in every shot's frame (rather
                    // than in `C`) leaves the state alone and the qubit in
                    // |0>.
                    let flip = outcome ^ negative;
                    let buffer = std::mem::take(&mut spare);
                    if let Some(state) = Arc::get_mut(&mut dense) {
                        // The group's own state: the old amplitudes become
                        // the spare, with no new `Arc`.
                        let new = state.retired(*p, eigenvalue, probability, flip, buffer);
                        spare = std::mem::replace(&mut state.amps, new.amps);
                    } else {
                        dense = Arc::new(dense.retired(*p, eigenvalue, probability, flip, buffer));
                    }
                    if flip {
                        group.for_each_live(|_, register| xor_row(register, row));
                    }
                }
                // The reset's measurement writes the new scratch bit of every
                // live shot, so it needs no clearing.
                Act::Scratch => group.scratch += 1,
                Act::ResetFix(row) => {
                    group.bits_into(group.record(usize::MAX), &mut flips);
                    group.scratch -= 1;
                    group.flip_all(&flips, row);
                }
                Act::Noise { p, sites } => noise(&mut group, &mut rng, *p, sites),
            }
            pc += 1;
        }
        group.leaves_into(keep, &mut leaves);
        free.push(group);
    }
    leaves
}

/// A run of noise channels of probability `p` on every live shot of
/// `group`. As in the stabilizer sampler, the gap to the next error is
/// drawn (geometrically distributed), here over the trials of every site of
/// the run and every shot slot (site-major), rather than a draw per shot
/// and site. An error `E` flips, in the shot's register, the rows of the X
/// and Z parts of `C† E C`.
fn noise(group: &mut Shots, rng: &mut Pcg64, p: f64, sites: &[Hit]) {
    // ln(1 - p); -inf when p = 1, where every trial is an error.
    let log_miss = (-p).ln_1p();
    let slots = group.words * 64;
    let trials = sites.len() * slots;
    let mut next = 0usize;
    loop {
        if log_miss > f64::NEG_INFINITY {
            // P(gap >= k) = (1 - p)^k for u uniform in (0, 1].
            let u = 1.0 - rng.random::<f64>();
            next = next.saturating_add((u.ln() / log_miss) as usize);
        }
        if next >= trials {
            break;
        }
        let (site, s) = (&sites[next / slots], next % slots);
        next += 1;
        if group.alive[s / 64] >> (s % 64) & 1 == 0 {
            continue;
        }
        let k = if matches!(site.channel, Noise::Depolarize2(_)) {
            rng.random_range(1..16)
        } else {
            0
        };
        let rows = &site.rows;
        site.channel
            .for_each_error_qubit(rng.random::<f64>() * p, k, |i, ex, ez| {
                // One pair of rows per qubit of the site (as `zip` did).
                if let Some((x, z)) = rows.get(i) {
                    if ex {
                        group.flip(s, x);
                    }
                    if ez {
                        group.flip(s, z);
                    }
                }
            });
    }
}

fn popcount(words: &[u64]) -> usize {
    words.iter().map(|w| w.count_ones() as usize).sum()
}

/// Bit `k` of a shot's row.
fn bit(register: &[u64], k: usize) -> bool {
    register[k / 64] >> (k % 64) & 1 == 1
}

/// Set bit `k` of a shot's row to `value`.
fn set_bit(register: &mut [u64], k: usize, value: bool) {
    let word = &mut register[k / 64];
    *word = *word & !(1 << (k % 64)) | (value as u64) << (k % 64);
}

/// Flip `row` in a shot's register.
fn xor_row(register: &mut [u64], row: &Row) {
    for &(w, bits) in row {
        register[w] ^= bits;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{Circuit, Gate};
    use rand::RngExt;

    /// For each insertion of `ops`, in the order [`link`] numbers them, the
    /// checks it flips, found the slow way: a frame of its own holding only
    /// that Pauli, conjugated step by step, multiplied with every later
    /// check.
    fn rows_one_by_one(ops: &[Op], n: usize) -> Vec<Vec<usize>> {
        let mut rows = Vec::new();
        for target in 0.. {
            let mut frame = Group::new(n, 1, &[]);
            let (mut next, mut k, mut row) = (0usize, 0usize, Vec::new());
            let mut check = |frame: &Group, (x, z): &Check, k: &mut usize| {
                if frame.anticommutes(x, z)[0] & 1 == 1 {
                    row.push(*k);
                }
                *k += 1;
            };
            let mut insert = |frame: &mut Group, x: &[u64], z: &[u64]| {
                if next == target {
                    frame.multiply_shot(0, x, z);
                }
                next += 1;
            };
            let x_on = |d: usize| {
                let mut x = vec![0u64; n.div_ceil(64)];
                x[d / 64] |= 1 << (d % 64);
                x
            };
            for op in ops {
                match op {
                    Op::Conjugate(cliffords) => cliffords.iter().for_each(|&g| frame.conjugate(g)),
                    Op::Rotate {
                        check: c, grown, ..
                    } => {
                        check(&frame, c, &mut k);
                        if let Some((d, _)) = grown {
                            insert(&mut frame, &[], &x_on(*d));
                        }
                    }
                    Op::MeasureFixed { check: c, .. } => check(&frame, c, &mut k),
                    Op::MeasureFrame {
                        check: c,
                        collapse,
                        d,
                        ..
                    } => {
                        check(&frame, c, &mut k);
                        collapse.iter().for_each(|&g| frame.conjugate(g));
                        insert(&mut frame, &x_on(*d), &[]);
                    }
                    Op::MeasureDense {
                        check: c,
                        retire,
                        x_retired,
                        ..
                    } => {
                        check(&frame, c, &mut k);
                        retire.iter().for_each(|&g| frame.conjugate(g));
                        insert(&mut frame, x_retired, &[]);
                    }
                    Op::Scratch => {}
                    Op::ResetFix((x, z), _) => insert(&mut frame, x, z),
                    Op::Noise { sites, .. } => {
                        for site in sites {
                            for (x, z) in &site.images {
                                insert(&mut frame, &x.0, &x.1);
                                insert(&mut frame, &z.0, &z.1);
                            }
                        }
                    }
                }
            }
            if target >= next {
                break;
            }
            rows.push(row);
        }
        rows
    }

    /// The rows of `acts`, in insertion order.
    fn rows_of(acts: &[Act]) -> Vec<Vec<usize>> {
        let bits = |row: &Row| {
            row.iter()
                .flat_map(|&(w, b)| {
                    super::super::set_bits(&[b])
                        .map(move |i| w * 64 + i)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let mut rows = Vec::new();
        for act in acts {
            match act {
                Act::MeasureFrame { row, .. }
                | Act::MeasureDense { row, .. }
                | Act::ResetFix(row)
                | Act::Rotate {
                    grown: Some(row), ..
                } => rows.push(bits(row)),
                Act::Noise { sites, .. } => {
                    for site in sites {
                        for (x, z) in &site.rows {
                            rows.push(bits(x));
                            rows.push(bits(z));
                        }
                    }
                }
                _ => {}
            }
        }
        rows
    }

    #[test]
    fn sign_registers_match_frames_one_insertion_at_a_time() {
        // Random Clifford+T circuits with every kind of step: noise of one
        // and two qubits between gates, mid-circuit measurements that are
        // fixed, 50/50 or on the dense part, resets, and final measurements.
        // Over 70 qubits, so that the frames and registers take two words.
        let mut rng = Pcg64::seed_from_u64(5);
        let (mut measured, mut grown) = (0, 0);
        for (case, n) in [5usize, 9, 70].into_iter().enumerate() {
            let mut circuit = Circuit::new(n);
            circuit.num_clbits = n + 8;
            for layer in 0..12 {
                for q in 0..n {
                    let gate = [Gate::H, Gate::S, Gate::T, Gate::SX, Gate::I]
                        [rng.random_range(0..5)]
                    .clone();
                    circuit.gate(gate, &[q]);
                    if rng.random::<f64>() < 0.5 {
                        circuit.depolarize1(q, 0.01);
                    }
                }
                for q in (layer % 2..n - 1).step_by(2) {
                    circuit.cx(q, q + 1);
                    circuit.depolarize2(q, q + 1, 0.02);
                }
                if layer % 4 == 3 {
                    let q = rng.random_range(0..n);
                    circuit.measure(q, n + layer / 4);
                    circuit.reset(rng.random_range(0..n));
                    circuit.x_error(q, 0.1);
                }
            }
            circuit.measure_all();
            let (ops, _, gates) =
                compile(&NearClifford::new(n), &circuit.instructions, &[], 0).unwrap();
            let expected = rows_one_by_one(&ops, n);
            assert!(expected.iter().any(|r| !r.is_empty()), "case {case}");
            let (acts, checks) = link(&ops, &gates, n);
            assert_eq!(rows_of(&acts), expected, "case {case}");
            // The measurements' and resets' own insertions (physical images
            // of virtual Paulis, from the tableau) flip later checks too.
            measured += acts
                .iter()
                .filter(|act| match act {
                    Act::MeasureFrame { row, .. }
                    | Act::MeasureDense { row, .. }
                    | Act::ResetFix(row) => !row.is_empty(),
                    _ => false,
                })
                .count();
            // So do the Zs on qubits that join the dense part at a rotation.
            grown += acts
                .iter()
                .filter(
                    |act| matches!(act, Act::Rotate { grown: Some(row), .. } if !row.is_empty()),
                )
                .count();
            // Over 64 checks, so that rows take two words.
            assert!(n < 64 || checks > 64, "case {case}");
        }
        assert!(measured > 0 && grown > 0);
    }

    #[test]
    fn shot_rows_survive_splits_and_compaction() {
        // Groups of random rows (sign bits, classical bits and a scratch
        // bit spanning word boundaries), split by random masks with and
        // without compaction, again and again: every shot keeps its row,
        // in order, and the classical bits come out as written.
        let mut rng = Pcg64::seed_from_u64(11);
        for (checks, clbits, shots) in [(3usize, 5usize, 1usize), (60, 7, 70), (130, 100, 200)] {
            let mut group = Shots::new(checks, shots, clbits, 1);
            group.scratch = 1;
            let bits = checks + clbits + 1;
            // The reference: each shot's bits, by its original index.
            let mut reference: Vec<Vec<bool>> = (0..shots)
                .map(|_| (0..bits).map(|_| rng.random::<bool>()).collect())
                .collect();
            let mut columns = vec![vec![0u64; group.words]; bits];
            for (s, shot) in reference.iter().enumerate() {
                for (column, &bit) in columns.iter_mut().zip(shot) {
                    column[s / 64] |= (bit as u64) << (s % 64);
                }
            }
            for (k, column) in columns.iter().enumerate() {
                group.write(k, column);
            }
            // Flip a row in some shots, as an error or a fix would.
            let row: Row = vec![(0, 0b101), ((bits - 1) / 64, 1 << ((bits - 1) % 64))];
            let mask: Vec<u64> = group
                .alive
                .iter()
                .map(|a| rng.random::<u64>() & a)
                .collect();
            group.flip_all(&mask, &row);
            for s in super::super::set_bits(&mask) {
                for k in [0, 2, bits - 1] {
                    reference[s][k] ^= true;
                }
            }
            assert_eq!(group.record(usize::MAX), bits - 1);
            // Split until single shots, each part checked against the
            // reference rows of the shots it holds.
            let mut stack = vec![(group, (0..shots).collect::<Vec<usize>>())];
            let mut free = Vec::new();
            while let Some((mut group, ids)) = stack.pop() {
                let live: Vec<usize> = super::super::set_bits(&group.alive).collect();
                assert_eq!(live.len(), ids.len());
                let columns: Vec<Vec<u64>> = (0..bits).map(|k| group.bits(k)).collect();
                for (&slot, &id) in live.iter().zip(&ids) {
                    for (column, &bit) in columns.iter().zip(&reference[id]) {
                        assert_eq!(column[slot / 64] >> (slot % 64) & 1 == 1, bit);
                    }
                }
                // Leaves with all the classical bits, or all but the last
                // (as when early measurements' scratch bits follow them).
                for keep in [clbits, clbits - 1] {
                    let mut leaves = Leaves::new(keep);
                    group.leaves_into(keep, &mut leaves);
                    assert_eq!(leaves.len(), ids.len());
                    for (leaf, &id) in ids.iter().enumerate() {
                        let record = leaves.record(leaf);
                        let bits: Vec<bool> = (0..keep)
                            .map(|c| record[c / 64] >> (c % 64) & 1 == 1)
                            .collect();
                        assert_eq!(bits, reference[id][checks..checks + keep]);
                        // Nothing past the kept bits.
                        assert!(
                            (keep..record.len() * 64).all(|c| record[c / 64] >> (c % 64) & 1 == 0)
                        );
                    }
                }
                if ids.len() == 1 {
                    // Finished, as in `run`: later splits copy into its
                    // buffers, which are filled with junk first so that
                    // anything a split fails to overwrite shows.
                    group.rows.iter_mut().for_each(|w| *w = rng.random());
                    group.alive.iter_mut().for_each(|w| *w = rng.random());
                    free.push(group);
                    continue;
                }
                let mask: Vec<u64> = group
                    .alive
                    .iter()
                    .map(|a| rng.random::<u64>() & a)
                    .collect();
                let leaving = popcount(&mask);
                if leaving == 0 || leaving == ids.len() {
                    stack.push((group, ids));
                    continue;
                }
                let (mut gone, mut kept) = (Vec::new(), Vec::new());
                for (&slot, &id) in live.iter().zip(&ids) {
                    if mask[slot / 64] >> (slot % 64) & 1 == 1 {
                        gone.push(id);
                    } else {
                        kept.push(id);
                    }
                }
                let other = group.split_off(&mask, rng.random::<bool>(), &mut free);
                stack.push((other, gone));
                stack.push((group, kept));
            }
        }
    }

    #[test]
    fn per_shot_measurement_steps_match_the_column_steps() {
        // The measurement steps as `run` does them, one live shot at a time
        // (`for_each_live` with `bit`, `set_bit`, `xor_row`), against the
        // column form they replaced (`bits`, `write`, `flip_all`), on groups
        // with dead slots (as splits leave them) and rows across words.
        let mut rng = Pcg64::seed_from_u64(5);
        for (checks, clbits, shots) in [(3usize, 2usize, 1usize), (70, 9, 150), (130, 64, 300)] {
            let mut ours = Shots::new(checks, shots, clbits, 0);
            let bits = checks + clbits;
            for k in 0..bits {
                let column: Vec<u64> = ours.alive.iter().map(|a| rng.random::<u64>() & a).collect();
                ours.write(k, &column);
            }
            for a in ours.alive.iter_mut() {
                *a &= !(rng.random::<u64>() & rng.random::<u64>());
            }
            let mut theirs = Shots {
                alive: ours.alive.clone(),
                rows: ours.rows.clone(),
                ..ours
            };
            for step in 0..60 {
                let check = rng.random_range(0..checks);
                let record = checks + rng.random_range(0..clbits);
                // Rows hold check bits only (they come from `rows`), never
                // a record bit.
                let row: Row = (0..checks.div_ceil(64))
                    .map(|w| {
                        let valid = if (w + 1) * 64 <= checks {
                            u64::MAX
                        } else {
                            (1 << (checks % 64)) - 1
                        };
                        (w, rng.random::<u64>() & valid)
                    })
                    .collect();
                let effective: Vec<u64> =
                    ours.alive.iter().map(|a| rng.random::<u64>() & a).collect();
                match step % 3 {
                    // A fixed outcome, flipped by the check.
                    0 => {
                        let fixed = rng.random::<bool>();
                        ours.for_each_live(|_, register| {
                            let outcome = bit(register, check) ^ fixed;
                            set_bit(register, record, outcome);
                        });
                        let mask = if fixed { u64::MAX } else { 0 };
                        let outcomes: Vec<u64> =
                            theirs.bits(check).iter().map(|f| f ^ mask).collect();
                        theirs.write(record, &outcomes);
                    }
                    // A 50/50 measurement in the frame.
                    1 => {
                        ours.for_each_live(|s, register| {
                            let one = effective[s / 64] >> (s % 64) & 1 == 1;
                            set_bit(register, record, one ^ bit(register, check));
                        });
                        ours.flip_where(&effective, &row);
                        let flips = theirs.bits(check);
                        theirs.flip_all(&effective, &row);
                        let outcomes: Vec<u64> =
                            effective.iter().zip(&flips).map(|(e, f)| e ^ f).collect();
                        theirs.write(record, &outcomes);
                    }
                    // A row flipped in every live shot.
                    _ => {
                        ours.for_each_live(|_, register| xor_row(register, &row));
                        let alive = theirs.alive.clone();
                        theirs.flip_all(&alive, &row);
                    }
                }
                for s in super::super::set_bits(&ours.alive) {
                    let width = ours.width;
                    assert_eq!(
                        ours.rows[s * width..(s + 1) * width],
                        theirs.rows[s * width..(s + 1) * width]
                    );
                }
            }
        }
    }
}
