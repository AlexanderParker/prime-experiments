//! Checking one formula against the primes, row by row (what `test.py` prints).

use ga5::parse::parse_expression;
use ga5::review::{TestRow, test_expression, test_row};
use ga5::value::Value;

fn float(value: f64) -> Option<Value> {
    Some(Value::Float(value))
}

fn big(digits: &str) -> Option<Value> {
    Some(Value::Big(digits.parse().unwrap()))
}

#[test]
fn each_row_compares_the_formula_with_the_prime() {
    let node = parse_expression("(1 - neg(n))").unwrap();

    let table = test_expression(&node, 5);

    let row = |n, result: f64, expected, is_prime| TestRow {
        n,
        result: float(result),
        expected,
        diff: float(result - expected as f64),
        is_prime: Some(is_prime),
    };
    assert_eq!(
        table.rows,
        [
            row(1, 2.0, 2, true),
            row(2, 3.0, 3, true),
            row(3, 4.0, 5, false),
            row(4, 5.0, 7, true),
            row(5, 6.0, 11, false)
        ]
    );
    assert_eq!(table.leading_matches, 2);
    assert_eq!(table.total_matches, 2);
}

#[test]
fn one_row_can_be_worked_out_alone() {
    let node = parse_expression("(1 - neg(n))").unwrap();

    let row = test_row(&node, 4);

    assert_eq!(row, TestRow { n: 4, result: float(5.0), expected: 7, diff: float(-2.0), is_prime: Some(true) });
    assert!(!row.matched());
    assert!(test_row(&node, 2).matched());
}

#[test]
fn a_formula_with_no_value_at_n_has_an_empty_row_there() {
    let node = parse_expression("(n / (n - 3))").unwrap();

    let table = test_expression(&node, 4);

    assert_eq!(table.rows[2], TestRow { n: 3, result: None, expected: 5, diff: None, is_prime: None });
    assert_eq!(table.rows[3].result, float(4.0));
}

#[test]
fn a_value_that_is_not_a_whole_number_is_not_prime() {
    let node = parse_expression("(n / 2)").unwrap();

    let table = test_expression(&node, 4);

    assert_eq!(table.rows[0].result, float(0.5));
    assert_eq!(table.rows[0].is_prime, Some(false));
    // n = 4 gives 2, a prime, though not the fourth prime.
    assert_eq!(table.rows[3].is_prime, Some(true));
    assert_eq!(table.total_matches, 0);
}

#[test]
fn matches_after_the_first_miss_count_in_the_total_only() {
    // 2, 3, 4, 7: misses at n = 3, matches again at n = 4.
    let node = parse_expression("((n + 1) + ((((n - 1) * (n - 2)) * (n - 3)) / 3))").unwrap();

    let table = test_expression(&node, 4);

    let values: Vec<_> = table.rows.iter().map(|r| r.result.clone()).collect();
    assert_eq!(values, [float(2.0), float(3.0), float(4.0), float(7.0)]);
    assert_eq!(table.leading_matches, 2);
    assert_eq!(table.total_matches, 3);
}

#[test]
fn a_big_value_is_shown_in_full_with_its_exact_difference() {
    // 1, 2^62, 3^63.
    let node = parse_expression("(n ** (n + 60))").unwrap();

    let table = test_expression(&node, 3);

    assert_eq!(table.rows[0].result, float(1.0));
    assert_eq!(table.rows[1].result, big("4611686018427387904"));
    assert_eq!(table.rows[1].diff, big("4611686018427387901"));
    assert_eq!(table.rows[2].result, big("1144561273430837494885949696427"));
    assert_eq!(table.rows[2].diff, big("1144561273430837494885949696422"));
    assert_eq!(table.total_matches, 0);
}

#[test]
fn primality_is_tested_up_to_64_bits_and_left_open_beyond() {
    // 2^61 - 1 is prime; 2^62 - 1 is not; 2^64 - 1 is the last value tested.
    let node = parse_expression("((2 ** (n + 60)) - 1)").unwrap();

    let table = test_expression(&node, 5);

    assert_eq!(table.rows[0].result, big("2305843009213693951"));
    let primality: Vec<_> = table.rows.iter().map(|r| r.is_prime).collect();
    assert_eq!(primality, [Some(true), Some(false), Some(false), Some(false), None]);
}

#[test]
fn a_negative_big_value_is_not_prime() {
    let node = parse_expression("(0 - (2 ** (n + 70)))").unwrap();

    let table = test_expression(&node, 1);

    assert_eq!(table.rows[0].result, big("-2361183241434822606848"));
    assert_eq!(table.rows[0].is_prime, Some(false));
}

#[test]
fn the_table_stops_at_the_end_of_the_prime_table() {
    let node = parse_expression("(1 - neg(n))").unwrap();
    assert_eq!(test_expression(&node, 1_000_000).rows.len(), ga5::primes::MAX_INDEX);
    assert_eq!(test_expression(&node, 0).rows.len(), 0);
}
