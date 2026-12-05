//! The target sequence: the n-th prime.

use std::sync::OnceLock;

use num_bigint::BigInt;

use crate::value::Value;

/// Largest index `nth_prime` answers for.
pub const MAX_INDEX: usize = 100_000;

/// The 100,000th prime; the sieve runs to here.
const SIEVE_LIMIT: usize = 1_299_709;

static TABLE: OnceLock<Vec<u64>> = OnceLock::new();

fn table() -> &'static [u64] {
    TABLE.get_or_init(|| {
        let mut composite = vec![false; SIEVE_LIMIT + 1];
        let mut primes = Vec::with_capacity(MAX_INDEX);
        for candidate in 2..=SIEVE_LIMIT {
            if composite[candidate] {
                continue;
            }
            primes.push(candidate as u64);
            let mut multiple = candidate * candidate;
            while multiple <= SIEVE_LIMIT {
                composite[multiple] = true;
                multiple += candidate;
            }
        }
        primes
    })
}

/// The n-th prime, counting from `nth_prime(1) == 2`.
///
/// Panics outside `1..=MAX_INDEX`.
pub fn nth_prime(n: usize) -> u64 {
    assert!((1..=MAX_INDEX).contains(&n), "prime index {n} outside 1..={MAX_INDEX}");
    table()[n - 1]
}

/// The first twelve primes. As Miller-Rabin bases they settle every 64-bit number.
const WITNESSES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

/// Whether `value` is prime. Quick for any 64-bit number.
pub fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    for prime in WITNESSES {
        if value % prime == 0 {
            return value == prime;
        }
    }

    // Miller-Rabin: write value - 1 as odd * 2^twos.
    let twos = (value - 1).trailing_zeros();
    let odd = (value - 1) >> twos;
    'witnesses: for witness in WITNESSES {
        let mut power = power_mod(witness, odd, value);
        if power == 1 || power == value - 1 {
            continue;
        }
        for _ in 1..twos {
            power = multiply_mod(power, power, value);
            if power == value - 1 {
                continue 'witnesses;
            }
        }
        return false;
    }
    true
}

fn multiply_mod(a: u64, b: u64, modulus: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(modulus)) as u64
}

fn power_mod(base: u64, exponent: u64, modulus: u64) -> u64 {
    let mut result = 1;
    let mut square = base % modulus;
    let mut remaining = exponent;
    while remaining > 0 {
        if remaining & 1 == 1 {
            result = multiply_mod(result, square, modulus);
        }
        square = multiply_mod(square, square, modulus);
        remaining >>= 1;
    }
    result
}

/// How many primes are at most `bound`. A bound past the table counts the whole table.
pub fn count_up_to(bound: f64) -> usize {
    table().partition_point(|prime| (*prime as f64) <= bound)
}

static PRIMORIALS: OnceLock<Vec<Value>> = OnceLock::new();

/// The product of the primes at most `bound` (1 when there are none).
///
/// No value for a negative bound, or where the product is past the size limit on whole
/// numbers.
pub fn primorial(bound: f64) -> Option<&'static Value> {
    if bound.is_nan() || bound < 0.0 {
        return None;
    }
    // Entry k is the product of the first k primes, for every k within the size limit. The
    // table of primes reaches far past the last of them.
    let products = PRIMORIALS.get_or_init(|| {
        let mut products = Vec::new();
        let mut product = BigInt::from(1);
        for prime in table() {
            let Some(value) = Value::whole(product.clone()) else { break };
            products.push(value);
            product *= *prime;
        }
        products
    });
    products.get(count_up_to(bound))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_primes_are_in_order() {
        let first: Vec<u64> = (1..=10).map(nth_prime).collect();
        assert_eq!(first, [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]);
    }

    #[test]
    fn known_landmarks() {
        assert_eq!(nth_prime(100), 541);
        assert_eq!(nth_prime(1000), 7919);
        assert_eq!(nth_prime(10_000), 104_729);
        assert_eq!(nth_prime(MAX_INDEX), 1_299_709);
    }

    #[test]
    fn primality_test_agrees_with_the_table() {
        let from_test: Vec<u64> = (0..=541).filter(|v| is_prime(*v)).collect();
        let from_table: Vec<u64> = (1..=100).map(nth_prime).collect();
        assert_eq!(from_test, from_table);
    }

    #[test]
    fn primality_test_agrees_with_the_table_over_ten_thousand_primes() {
        let from_test: Vec<u64> = (0..=104_729).filter(|v| is_prime(*v)).collect();
        let from_table: Vec<u64> = (1..=10_000).map(nth_prime).collect();
        assert_eq!(from_test, from_table);
    }

    #[test]
    fn primality_of_values_up_to_the_largest_64_bit_number() {
        // The largest prime below 2^64, and its even neighbour.
        assert!(is_prime(18_446_744_073_709_551_557));
        assert!(!is_prime(18_446_744_073_709_551_556));
        assert!(!is_prime(u64::MAX));
        // 2^61 - 1 is prime; 2^53 + 1 is 3 * 3002399751580331.
        assert!(is_prime(2_305_843_009_213_693_951));
        assert!(!is_prime(9_007_199_254_740_993));
        // Composites that pass the test to several small bases.
        assert!(!is_prime(3_215_031_751));
        assert!(!is_prime(341_550_071_728_321));
        assert!(!is_prime(3_825_123_056_546_413_051));
    }

    #[test]
    fn counts_the_primes_up_to_a_bound() {
        assert_eq!(count_up_to(-5.0), 0);
        assert_eq!(count_up_to(1.99), 0);
        assert_eq!(count_up_to(2.0), 1);
        assert_eq!(count_up_to(2.5), 1);
        assert_eq!(count_up_to(3.0), 2);
        assert_eq!(count_up_to(100.0), 25);
        assert_eq!(count_up_to(7918.9), 999);
        assert_eq!(count_up_to(7919.0), 1000);
        assert_eq!(count_up_to(1e12), MAX_INDEX);
        assert_eq!(count_up_to(f64::NAN), 0);
    }

    #[test]
    fn primorial_is_the_product_of_the_primes_up_to_the_bound() {
        let text = |bound: f64| primorial(bound).map(ToString::to_string);
        // The values from 23 on are the ones the range proof lists.
        let expected = [
            (0.0, "1"),
            (1.99, "1"),
            (2.0, "2"),
            (3.0, "6"),
            (4.5, "6"),
            (5.0, "30"),
            (7.0, "210"),
            (11.0, "2310"),
            (13.0, "30030"),
            (23.0, "223092870"),
            (29.0, "6469693230"),
            (31.0, "200560490130"),
            (41.0, "304250263527210"),
        ];
        for (bound, product) in expected {
            assert_eq!(text(bound).as_deref(), Some(product), "primorial of {bound}");
        }
    }

    #[test]
    fn primorial_has_no_value_below_zero_or_past_the_size_limit() {
        use crate::value::WHOLE_BITS_LIMIT;

        assert_eq!(primorial(-1.0), None);
        assert_eq!(primorial(f64::NAN), None);
        assert_eq!(primorial(1e6), None);
        assert_eq!(primorial(f64::INFINITY), None);

        let bits = |value: Option<&Value>| match value {
            Some(Value::Big(product)) => product.bits(),
            other => panic!("not a big number: {other:?}"),
        };
        // The far point of the default stop limit (1000) is n = 10,000.
        let far = bits(primorial(10_000.0));
        assert!((14_000..14_500).contains(&far), "{far} bits");
        // The largest one kept is within the limit, and one more prime (17 bits) would pass it.
        let largest = bits((2..).map(|bound| primorial(f64::from(bound))).take_while(Option::is_some).last().flatten());
        assert!(largest <= WHOLE_BITS_LIMIT);
        assert!(largest + 17 > WHOLE_BITS_LIMIT);
    }

    #[test]
    #[should_panic(expected = "outside")]
    fn index_zero_is_rejected() {
        nth_prime(0);
    }
}
