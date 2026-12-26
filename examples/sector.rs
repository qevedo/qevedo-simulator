//! Times the number-sector backend's passes on two circuit families.
//!
//!     cargo run --release --example sector [rounds]
//!
//! `hopping n k`: X on `k` random qubits, then 10 layers of random
//! disjoint pairs with `RXX(a) RYY(a) RZZ(b)` (the circuits of
//! `benchmarks/bench_sector.py`); `chain n k`: the same exchange on
//! neighbouring pairs, even then odd, 10 steps. Prints the median time of
//! `Plan::simulate` over the rounds and the norm of the result.

use std::time::Instant;

use qvd::sector::Plan;
use qvd::{C64, Circuit, Gate, Matrix, Options};
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg64;

fn ryy(theta: f64) -> Matrix {
    let (c, s) = ((theta / 2.0).cos(), (theta / 2.0).sin());
    let z = C64::new(0.0, 0.0);
    let (cc, is) = (C64::new(c, 0.0), C64::new(0.0, s));
    Matrix::new(vec![
        cc, z, z, is, z, cc, -is, z, z, -is, cc, z, is, z, z, cc,
    ])
}

fn exchange(c: &mut Circuit, rng: &mut Pcg64, a: usize, b: usize) {
    let t = rng.random::<f64>() * 3.0;
    let u = rng.random::<f64>() * 3.0;
    c.gate(Gate::RXX(t), &[a, b]);
    c.gate(Gate::Unitary(ryy(t)), &[a, b]);
    c.gate(Gate::RZZ(u), &[a, b]);
}

fn circuit(chain: bool, n: usize, k: usize) -> Circuit {
    let mut rng = Pcg64::seed_from_u64((100 + n + k) as u64);
    let mut c = Circuit::new(n);
    let mut order: Vec<usize> = (0..n).collect();
    if chain {
        for j in 0..k {
            c.x(j * n / k);
        }
    } else {
        order.shuffle(&mut rng);
        for &q in &order[..k] {
            c.x(q);
        }
    }
    for layer in 0..10 {
        if chain {
            for start in [0, 1] {
                for a in (start..n - 1).step_by(2) {
                    exchange(&mut c, &mut rng, a, a + 1);
                }
            }
        } else {
            let _ = layer;
            order.shuffle(&mut rng);
            for p in order.chunks_exact(2) {
                exchange(&mut c, &mut rng, p[0], p[1]);
            }
        }
    }
    c
}

fn main() {
    let rounds: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(5);
    // An optional case number runs that case alone (for profiling).
    let only: Option<usize> = std::env::args().nth(2).and_then(|a| a.parse().ok());
    let fused = Options::default().max_fused_qubits;
    for (case, (chain, n, k)) in [
        (false, 20, 10),
        (false, 24, 12),
        (false, 32, 4),
        (false, 40, 4),
        (false, 48, 3),
        (true, 24, 12),
        (true, 48, 3),
    ]
    .into_iter()
    .enumerate()
    {
        if only.is_some_and(|o| o != case) {
            continue;
        }
        let c = circuit(chain, n, k);
        let plan = Plan::for_circuit(&c, fused, u64::MAX, false).expect("conserving");
        let mut times = Vec::new();
        let mut norm = 0.0;
        for _ in 0..rounds {
            let t = Instant::now();
            let s = plan.simulate();
            times.push(t.elapsed().as_secs_f64());
            norm = s.amplitudes().iter().map(|a| a.norm_sqr()).sum::<f64>();
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{} n={n} k={k} dim={} passes={} median={:.4}s min={:.4}s norm-1={:.1e}",
            if chain { "chain" } else { "hopping" },
            plan.dimension(),
            plan.passes(),
            times[rounds / 2],
            times[0],
            norm - 1.0
        );
    }
}
