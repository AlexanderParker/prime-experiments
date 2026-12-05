//! Check one formula against the primes, row by row. Port of `test.py`.

use crate::ast::Node;
use crate::eval::evaluate;
use crate::primes::{MAX_INDEX, is_prime, nth_prime};
use crate::value::Value;

#[derive(Clone, Debug, PartialEq)]
pub struct TestRow {
    pub n: usize,
    /// The formula's value at n; `None` where it has none.
    pub result: Option<Value>,
    /// The n-th prime.
    pub expected: u64,
    /// `result - expected`.
    pub diff: Option<Value>,
    /// Whether the value is itself a prime (any prime, not only the n-th). `None` where there
    /// is no value, and for a whole number past 64 bits, which is not tested.
    pub is_prime: Option<bool>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TestTable {
    pub rows: Vec<TestRow>,
    /// Primes reproduced in a row from n = 1.
    pub leading_matches: usize,
    /// Primes reproduced anywhere in the table.
    pub total_matches: usize,
}

impl TestRow {
    /// Whether the value is the n-th prime.
    pub fn matched(&self) -> bool {
        self.result == Some(Value::Float(self.expected as f64))
    }
}

/// Evaluate `node` at one n, from 1 to the prime table's length.
pub fn test_row(node: &Node, n: usize) -> TestRow {
    let result = evaluate(node, n as f64);
    let expected = nth_prime(n);
    TestRow {
        n,
        expected,
        diff: result.as_ref().and_then(|value| difference(value, expected)),
        is_prime: result.as_ref().and_then(primality),
        result,
    }
}

/// Evaluate `node` at n = 1..=count (at most the prime table's length).
pub fn test_expression(node: &Node, count: usize) -> TestTable {
    let mut rows = Vec::new();
    let (mut leading_matches, mut total_matches) = (0, 0);
    let mut leading = true;
    for n in 1..=count.min(MAX_INDEX) {
        let row = test_row(node, n);
        let matched = row.matched();
        total_matches += usize::from(matched);
        leading &= matched;
        leading_matches += usize::from(leading);
        rows.push(row);
    }
    TestTable { rows, leading_matches, total_matches }
}

/// `value - expected`: exact for a big number, and the plain float difference otherwise.
fn difference(value: &Value, expected: u64) -> Option<Value> {
    match value {
        Value::Float(value) => Some(Value::Float(value - expected as f64)),
        Value::Big(_) => value.sub(&Value::Float(expected as f64)),
    }
}

/// Whether a value is a prime; `None` for a whole number past 64 bits.
fn primality(value: &Value) -> Option<bool> {
    match value.to_u64() {
        Some(whole) => Some(is_prime(whole)),
        None => (!value.is_whole() || value.is_negative()).then_some(false),
    }
}
