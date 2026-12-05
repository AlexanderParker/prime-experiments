//! The far check: where it runs, and what a formula with no value there scores.
//!
//! `evolve.py` re-evaluates a formula at n**n (n = last index tested). For a formula matching
//! four or more primes that point is 12^12 or beyond, any arithmetic on n passes the 1e9 value
//! limit, and the fitness collapses to 0.0. The port checks at n = 10 * stop_limit instead,
//! and gives a formula with no value there no score at all.

use ga5::eval::evaluate;
use ga5::fitness::calculate_fitness;
use ga5::parse::parse_expression;

/// Cubic through (1,2) (2,3) (3,5) (4,7): matches exactly the first four primes.
const FOUR_PRIMES: &str = "(((2 + (n - 1)) + (((n - 1) * (n - 2)) / 2)) - ((((n - 1) * (n - 2)) * (n - 3)) / 6))";

#[test]
fn formula_matching_four_primes_scores_below_zero() {
    let node = parse_expression(FOUR_PRIMES).unwrap();
    let values: Vec<_> = (1..=5).map(|n| evaluate(&node, f64::from(n)).and_then(|value| value.as_float())).collect();
    assert_eq!(values, [Some(2.0), Some(3.0), Some(5.0), Some(7.0), Some(8.0)]);

    let fitness = calculate_fitness(&node, 100, 2.0);

    assert_eq!(fitness.matches, 4);
    assert_eq!(fitness.match_score, 30.0);
    // -match_score * 10 + 29 nodes + mismatch |8 - 11| = 3; no lookahead matches.
    // evolve.py with the far check moved gives the same -268.0; unchanged it gives 0.0.
    assert_eq!(fitness.complexity, 29);
    assert_eq!(fitness.fitness, -300.0 + 29.0 + 3.0);
}

#[test]
fn formula_with_no_value_at_the_far_point_scores_infinity() {
    // Defined for n <= 500 only; the far point for stop_limit 100 is n = 1000. evolve.py
    // scores such a formula 0.0, which puts it ahead of every formula that matches nothing.
    let node = parse_expression("((n + 1) + (0 * acos((n / 500))))").unwrap();
    assert_eq!(evaluate(&node, 2.0).and_then(|value| value.as_float()), Some(3.0));
    assert_eq!(evaluate(&node, 1000.0), None);

    let fitness = calculate_fitness(&node, 100, 2.0);

    assert_eq!(fitness.matches, 2);
    assert_eq!(fitness.fitness, f64::INFINITY);
}

#[test]
fn formula_matching_nothing_scores_infinity() {
    let node = parse_expression("(n * 3)").unwrap();

    let fitness = calculate_fitness(&node, 100, 2.0);

    assert_eq!(fitness.matches, 0);
    assert_eq!(fitness.fitness, f64::INFINITY);
}
