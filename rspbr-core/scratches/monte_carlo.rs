use cli_table::{print_stdout, Cell, Table};
use cli_table::format::Justify;
use rand::RngExt;
use rand::SeedableRng;
use rand_pcg::Pcg64;

fn main() {
    // function f we know the closed-form integral of
    let f = |x: f64| x.sin();

    const EXPECTED: f64 = 2.0;
    const FROM: f64 = 0.0;
    const TO: f64 = std::f64::consts::PI;

    let table = vec![10, 100, 1000, 10000, 100000, 1000000]
        .iter().map(|samples| {
        let result = monte_carlo(f, FROM, TO, *samples);
        vec![
            samples.cell().justify(Justify::Right),
            result.cell().justify(Justify::Left),
            (result - EXPECTED).abs().cell().justify(Justify::Left),
        ]
    }).collect::<Vec<_>>()
        .table()
        .title(vec!["Samples".cell(), "Result".cell(), "Error".cell()]);

    print_stdout(table).expect("Table should be printable");
}

fn monte_carlo(f: fn(f64) -> f64, from: f64, to: f64, samples: usize) -> f64 {
    let mut rng = Pcg64::seed_from_u64(0);
    let samples_f = samples as f64;
    (0..samples)
        .map(|_| {
            let x = rng.random_range(from..to);
            f(x)
        })
        .sum::<f64>()
        * ((to - from) / samples_f)
}
