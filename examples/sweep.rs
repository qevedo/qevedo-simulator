//! Times the sweep sampler on a circuit read from OpenQASM.
//!
//!     cargo run --release --example sweep <file.qasm> [shots] [rounds] [f32|f64]
//!
//! Prints the plan (band, gates, the diagonal tail dropped, fused gates
//! and measurements per shot, planning time) and the median time of
//! `Plan::sample` over the rounds.

use std::time::Instant;

use qvd::sweep::Plan;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("a QASM file");
    let shots: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(100);
    let rounds: usize = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(3);
    let double = args.get(4).is_some_and(|a| a == "f64");
    let source = std::fs::read_to_string(path).expect("readable");
    let circuit = qvd::qasm::parse(&source).expect("valid OpenQASM");
    let start = Instant::now();
    let plan = Plan::for_circuit(&circuit, 4).expect("a circuit measured at the end");
    let planning = start.elapsed().as_secs_f64();
    println!(
        "qubits {} gates {} dropped {} band {} kernels {} plan {planning:.4}s",
        circuit.num_qubits,
        plan.gates,
        plan.dropped,
        plan.band(),
        plan.kernels(),
    );
    let mut times = Vec::new();
    for round in 0..rounds {
        let start = Instant::now();
        let records = if double {
            plan.sample::<f64>(shots, round as u64).expect("memory")
        } else {
            plan.sample::<f32>(shots, round as u64).expect("memory")
        };
        times.push(start.elapsed().as_secs_f64());
        assert_eq!(records.len(), shots);
    }
    times.sort_by(f64::total_cmp);
    println!("shots {shots} median={:.4}s", times[times.len() / 2]);
}
