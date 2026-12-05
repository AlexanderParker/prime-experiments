//! The few random draws the search needs, named after what Python's `random` module calls them.

use rand::{Rng, RngExt};

/// A float in [0, 1), like `random.random()`.
pub fn unit<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    rng.random::<f64>()
}

/// A whole number in 0..count.
pub fn below<R: Rng + ?Sized>(rng: &mut R, count: usize) -> usize {
    rng.random_range(0..count)
}

/// One item of a non-empty slice, like `random.choice()`.
pub fn pick<'a, T, R: Rng + ?Sized>(rng: &mut R, items: &'a [T]) -> &'a T {
    &items[below(rng, items.len())]
}

/// A float between `low` and `high`, like `random.uniform()`.
pub fn uniform<R: Rng + ?Sized>(rng: &mut R, low: f64, high: f64) -> f64 {
    low + (high - low) * unit(rng)
}
