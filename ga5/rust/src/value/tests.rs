use super::*;

fn float(value: f64) -> Value {
    Value::Float(value)
}

fn big(digits: &str) -> Value {
    Value::Big(digits.parse().unwrap())
}

/// 2^64.
const TWO_TO_64: &str = "18446744073709551616";

/// 2^53 - 1, the largest whole number kept as a float.
const LARGEST_FLOAT_WHOLE: f64 = 9_007_199_254_740_991.0;

#[test]
fn results_near_a_whole_number_snap_to_it() {
    assert_eq!(clean(2.999_999_999_9), 3.0);
    assert_eq!(clean(2.999_999_9), 2.999_999_9);
    assert_eq!(clean(-0.000_000_000_01).to_bits(), 0.0_f64.to_bits());
}

#[test]
fn whole_sums_past_the_float_limit_stay_exact() {
    // 2^53 + 1 is a whole number no float holds.
    assert_eq!(float(LARGEST_FLOAT_WHOLE).add(&float(2.0)), Some(big("9007199254740993")));
    assert_eq!(float(-LARGEST_FLOAT_WHOLE).sub(&float(2.0)), Some(big("-9007199254740993")));
    assert_eq!(float(LARGEST_FLOAT_WHOLE).add(&float(1.0)), Some(big("9007199254740992")));
}

#[test]
fn whole_products_past_the_float_limit_stay_exact() {
    // 3 * 3002399751580331 = 2^53 + 1; as floats the product rounds to 2^53.
    assert_eq!(float(3.0).mul(&float(3_002_399_751_580_331.0)), Some(big("9007199254740993")));
    assert_eq!(float(4_294_967_296.0).mul(&float(4_294_967_296.0)), Some(big(TWO_TO_64)));
    assert_eq!(big(TWO_TO_64).mul(&big(TWO_TO_64)), Some(big("340282366920938463463374607431768211456")));
}

#[test]
fn small_results_are_floats_as_before() {
    assert_eq!(float(2.0).add(&float(3.0)), Some(float(5.0)));
    assert_eq!(float(0.1).add(&float(0.2)), Some(float(0.1 + 0.2)));
    assert_eq!(float(7.0).div(&float(2.0)), Some(float(3.5)));
    assert_eq!(float(2.5).mul(&float(4.0)), Some(float(10.0)));
}

#[test]
fn a_big_result_that_shrinks_comes_back_as_a_float() {
    let huge = big(TWO_TO_64);
    assert_eq!(huge.sub(&huge), Some(float(0.0)));
    assert_eq!(huge.div(&float(4_294_967_296.0)), Some(float(4_294_967_296.0)));
    assert_eq!(huge.sub(&big("18446744073709551611")), Some(float(5.0)));
    assert_eq!(huge.neg().add(&huge), Some(float(0.0)));
}

#[test]
fn a_fractional_result_past_the_float_limit_has_no_value() {
    assert_eq!(float(LARGEST_FLOAT_WHOLE).mul(&float(2.5)), None);
    assert_eq!(big(TWO_TO_64).mul(&float(0.5)), None);
    assert_eq!(big(TWO_TO_64).add(&float(0.5)), None);
    // A fraction of a big number that lands back in float range is a float.
    assert_eq!(big(TWO_TO_64).mul(&float(1e-10)), Some(float(18_446_744_073_709_551_616.0 * 1e-10)));
}

#[test]
fn division_by_zero_has_no_value() {
    assert_eq!(float(1.0).div(&float(0.0)), None);
    assert_eq!(big(TWO_TO_64).div(&float(0.0)), None);
    assert_eq!(float(0.0).div(&big(TWO_TO_64)), Some(float(0.0)));
}

#[test]
fn division_of_big_whole_numbers_is_exact_when_it_divides() {
    let ten_to_30 = big("1000000000000000000000000000000");
    assert_eq!(ten_to_30.div(&big("1000000000000000000000")), Some(float(1e9)));
    assert_eq!(ten_to_30.div(&float(1e9)), Some(big("1000000000000000000000")));
    assert_eq!(ten_to_30.neg().div(&float(1e9)), Some(big("-1000000000000000000000")));
}

#[test]
fn division_of_big_whole_numbers_is_a_float_when_it_does_not_divide() {
    let ten_to_30 = big("1000000000000000000000000000000");
    let quotient = ten_to_30.div(&big("300000000000000000000000000000")).unwrap().as_float().unwrap();
    assert!((quotient - 10.0 / 3.0).abs() < 1e-12, "{quotient}");

    // Both far outside float range: 2^5000 / (3 * 2^4998) = 4/3.
    let numerator = float(2.0).pow(&float(5000.0)).unwrap();
    let denominator = float(2.0).pow(&float(4998.0)).unwrap().mul(&float(3.0)).unwrap();
    let quotient = numerator.div(&denominator).unwrap().as_float().unwrap();
    assert!((quotient - 4.0 / 3.0).abs() < 1e-12, "{quotient}");

    // A quotient past the float limit that is not whole has no value.
    assert_eq!(ten_to_30.div(&float(7.0)), None);
}

#[test]
fn whole_powers_are_exact() {
    assert_eq!(float(10.0).pow(&float(3.0)), Some(float(1000.0)));
    assert_eq!(float(2.0).pow(&float(100.0)), Some(big("1267650600228229401496703205376")));
    assert_eq!(float(-3.0).pow(&float(41.0)), Some(big("-36472996377170786403")));
    assert_eq!(float(1001.0).pow(&float(2.0)), Some(float(1_002_001.0)));
    assert_eq!(big(TWO_TO_64).pow(&float(2.0)), Some(big("340282366920938463463374607431768211456")));
}

#[test]
fn whole_powers_stop_at_the_size_limit() {
    assert!(matches!(float(2.0).pow(&float(65_535.0)), Some(Value::Big(power)) if power.bits() == WHOLE_BITS_LIMIT));
    assert_eq!(float(2.0).pow(&float(65_536.0)), None);
    assert_eq!(float(3.0).pow(&float(1e12)), None);
    assert_eq!(float(2.0).pow(&big(TWO_TO_64)), None);
    assert_eq!(big(TWO_TO_64).pow(&float(2000.0)), None);
}

#[test]
fn powers_of_zero_and_one_never_grow() {
    assert_eq!(float(0.0).pow(&float(0.0)), Some(float(1.0)));
    assert_eq!(float(0.0).pow(&float(5.0)), Some(float(0.0)));
    assert_eq!(float(1.0).pow(&big(TWO_TO_64)), Some(float(1.0)));
    assert_eq!(float(-1.0).pow(&big(TWO_TO_64)), Some(float(1.0)));
    assert_eq!(float(-1.0).pow(&big("18446744073709551617")), Some(float(-1.0)));
    assert_eq!(float(-1.0).pow(&float(7.0)), Some(float(-1.0)));
}

#[test]
fn a_negative_power_has_no_value() {
    assert_eq!(float(2.0).pow(&float(-1.0)), None);
    assert_eq!(float(2.5).pow(&float(-1.0)), None);
    assert_eq!(big(TWO_TO_64).pow(&float(-2.0)), None);
}

#[test]
fn fractional_powers_keep_the_original_guards() {
    assert_eq!(float(2.5).pow(&float(2.0)), Some(float(6.25)));
    assert_eq!(float(4.0).pow(&float(0.5)), Some(float(2.0)));
    assert_eq!(float(1000.5).pow(&float(2.0)), None);
    assert_eq!(float(2.5).pow(&float(101.0)), None);
    assert_eq!(float(-8.0).pow(&float(0.5)), None);
    assert_eq!(big(TWO_TO_64).pow(&float(0.5)), None);
    assert_eq!(float(2.5).pow(&big(TWO_TO_64)), None);
}

#[test]
fn roots_of_big_perfect_powers_are_exact() {
    let ten_to_40 = float(10.0).pow(&float(40.0)).unwrap();
    assert_eq!(ten_to_40.nroot(&float(2.0)), Some(big("100000000000000000000")));
    assert_eq!(ten_to_40.nroot(&float(4.0)), Some(float(1e10)));
    assert_eq!(ten_to_40.neg().nroot(&float(5.0)), Some(float(-1e8)));
    assert_eq!(ten_to_40.nroot(&float(1.0)), Some(ten_to_40.clone()));
}

#[test]
fn roots_of_other_big_numbers_are_floats() {
    let ten_to_40 = float(10.0).pow(&float(40.0)).unwrap();
    let root = ten_to_40.nroot(&float(3.0)).unwrap().as_float().unwrap();
    assert!((root / 10.0_f64.powf(40.0 / 3.0) - 1.0).abs() < 1e-12, "{root}");
    let root = ten_to_40.nroot(&float(3.2)).unwrap().as_float().unwrap();
    assert!((root / 10.0_f64.powf(12.5) - 1.0).abs() < 1e-12, "{root}");
    // The square root of 10^40 + 1 is past the float limit and not whole.
    assert_eq!(ten_to_40.add(&float(1.0)).unwrap().nroot(&float(2.0)), None);
}

#[test]
fn roots_follow_the_sign_and_degree_rules() {
    let ten_to_40 = float(10.0).pow(&float(40.0)).unwrap();
    assert_eq!(float(27.0).nroot(&float(3.0)), Some(float(3.0)));
    assert_eq!(float(-27.0).nroot(&float(3.0)), Some(float(-3.0)));
    assert_eq!(float(-4.0).nroot(&float(2.0)), None);
    assert_eq!(float(4.0).nroot(&float(21.0)), None);
    assert_eq!(float(4.0).nroot(&float(0.0)), None);
    assert_eq!(ten_to_40.neg().nroot(&float(2.0)), None);
    assert_eq!(ten_to_40.nroot(&float(21.0)), None);
    assert_eq!(float(4.0).nroot(&ten_to_40), None);
}

#[test]
fn logarithms_reach_past_float_range() {
    let two_to_200 = float(2.0).pow(&float(200.0)).unwrap();
    let two_to_5000 = float(2.0).pow(&float(5000.0)).unwrap();
    assert_eq!(float(8.0).log(&float(2.0)), Some(float(3.0)));
    assert_eq!(two_to_200.log(&float(2.0)), Some(float(200.0)));
    assert_eq!(two_to_5000.log(&float(2.0)), Some(float(5000.0)));
    assert_eq!(two_to_5000.log(&two_to_200), Some(float(25.0)));
    assert_eq!(two_to_200.log(&two_to_200), Some(float(1.0)));
}

#[test]
fn logarithms_need_positive_arguments_and_a_base_other_than_one() {
    let two_to_200 = float(2.0).pow(&float(200.0)).unwrap();
    assert_eq!(two_to_200.neg().log(&float(2.0)), None);
    assert_eq!(two_to_200.log(&float(1.0)), None);
    assert_eq!(two_to_200.log(&float(0.0)), None);
    assert_eq!(float(8.0).log(&two_to_200.neg()), None);
    assert_eq!(float(0.0).log(&float(2.0)), None);
}

#[test]
fn sign_operations_are_exact() {
    assert_eq!(big(TWO_TO_64).neg(), big("-18446744073709551616"));
    assert_eq!(big("-18446744073709551616").abs(), big(TWO_TO_64));
    assert_eq!(float(-2.5).abs(), float(2.5));
    assert_eq!(float(2.5).neg(), float(-2.5));
}

#[test]
fn a_leaf_past_the_float_limit_is_the_whole_number_the_float_stands_for() {
    assert_eq!(Value::leaf(2.5), Some(float(2.5)));
    assert_eq!(Value::leaf(LARGEST_FLOAT_WHOLE), Some(float(LARGEST_FLOAT_WHOLE)));
    assert_eq!(Value::leaf(1e20), Some(big("100000000000000000000")));
    assert_eq!(Value::leaf(-1e20), Some(big("-100000000000000000000")));
    assert_eq!(Value::leaf(f64::NAN), None);
    assert_eq!(Value::leaf(f64::INFINITY), None);
}

#[test]
fn a_whole_number_is_a_float_below_the_float_limit_and_big_from_there_on() {
    assert_eq!(Value::whole("9007199254740991".parse().unwrap()), Some(float(LARGEST_FLOAT_WHOLE)));
    assert_eq!(Value::whole("9007199254740992".parse().unwrap()), Some(big("9007199254740992")));
    assert_eq!(Value::whole("-9007199254740992".parse().unwrap()), Some(big("-9007199254740992")));
    assert_eq!(Value::whole("0".parse().unwrap()), Some(float(0.0)));
}

#[test]
fn a_64_bit_integer_keeps_every_digit() {
    assert_eq!(Value::from_i64(7), float(7.0));
    assert_eq!(Value::from_i64(-9_007_199_254_740_991), float(-LARGEST_FLOAT_WHOLE));
    assert_eq!(Value::from_i64(9_007_199_254_740_993), big("9007199254740993"));
    assert_eq!(Value::from_i64(i64::MIN), big("-9223372036854775808"));
}

#[test]
fn the_nearest_float_of_a_huge_number_is_infinite() {
    assert_eq!(big(TWO_TO_64).to_f64(), 18_446_744_073_709_551_616.0);
    assert_eq!(float(2.0).pow(&float(5000.0)).unwrap().to_f64(), f64::INFINITY);
    assert_eq!(float(2.0).pow(&float(5000.0)).unwrap().neg().to_f64(), f64::NEG_INFINITY);
}

#[test]
fn whole_numbers_know_themselves() {
    assert!(float(7.0).is_whole());
    assert!(!float(7.5).is_whole());
    assert!(big(TWO_TO_64).is_whole());
    assert!(float(0.0).is_zero());
    assert!(!big(TWO_TO_64).is_zero());
    assert_eq!(float(7.0).to_u64(), Some(7));
    assert_eq!(float(7.5).to_u64(), None);
    assert_eq!(float(-7.0).to_u64(), None);
    assert_eq!(big("18446744073709551615").to_u64(), Some(u64::MAX));
    assert_eq!(big(TWO_TO_64).to_u64(), None);
}

#[test]
fn values_print_as_plain_numbers() {
    assert_eq!(float(7.0).to_string(), "7");
    assert_eq!(float(-3.0).to_string(), "-3");
    assert_eq!(float(0.5).to_string(), "0.5");
    assert_eq!(float(LARGEST_FLOAT_WHOLE).to_string(), "9007199254740991");
    assert_eq!(big(TWO_TO_64).to_string(), TWO_TO_64);
    assert_eq!(big("-18446744073709551616").to_string(), "-18446744073709551616");
}

/// -(2^64).
const MINUS_TWO_TO_64: &str = "-18446744073709551616";

/// 3 * 2^64 + 5.
const THREE_TIMES_TWO_TO_64_PLUS_5: &str = "55340232221128654853";

fn is_positive_zero(value: &Value) -> bool {
    matches!(value, Value::Float(zero) if zero.to_bits() == 0.0_f64.to_bits())
}

#[test]
fn floor_and_ceiling_are_the_whole_numbers_either_side_of_a_fraction() {
    assert_eq!(float(2.5).floor(), float(2.0));
    assert_eq!(float(-2.5).floor(), float(-3.0));
    assert_eq!(float(2.1).ceil(), float(3.0));
    assert_eq!(float(-2.9).ceil(), float(-2.0));
}

#[test]
fn rounding_gives_the_nearest_whole_number() {
    assert_eq!(float(2.4).round(), float(2.0));
    assert_eq!(float(2.6).round(), float(3.0));
    assert_eq!(float(-2.6).round(), float(-3.0));
}

#[test]
fn a_half_rounds_to_the_even_neighbour() {
    assert_eq!(float(0.5).round(), float(0.0));
    assert_eq!(float(1.5).round(), float(2.0));
    assert_eq!(float(2.5).round(), float(2.0));
    assert_eq!(float(-1.5).round(), float(-2.0));
}

#[test]
fn rounding_to_zero_from_below_gives_plain_zero() {
    assert!(is_positive_zero(&float(-0.5).ceil()));
    assert!(is_positive_zero(&float(-0.4).round()));
}

#[test]
fn a_whole_number_is_its_own_floor_ceiling_and_rounding() {
    for value in [float(7.0), float(-7.0), float(0.0), big(TWO_TO_64), big(MINUS_TWO_TO_64)] {
        assert_eq!(value.floor(), value);
        assert_eq!(value.ceil(), value);
        assert_eq!(value.round(), value);
    }
}

#[test]
fn whole_square_root_is_the_largest_whole_number_whose_square_fits() {
    let roots: Vec<_> = (0..=17).map(|value| float(f64::from(value)).isqrt().unwrap()).collect();
    let expected = [0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4].map(|root| float(f64::from(root)));
    assert_eq!(roots, expected);
    assert_eq!(float(2.99).isqrt(), Some(float(1.0)));
    assert_eq!(float(0.5).isqrt(), Some(float(0.0)));
}

#[test]
fn whole_square_root_is_exact_next_to_the_largest_square_a_float_holds() {
    // 94906265^2 = 9007199136250225, the last square below 2^53.
    assert_eq!(float(9_007_199_136_250_225.0).isqrt(), Some(float(94_906_265.0)));
    assert_eq!(float(9_007_199_136_250_224.0).isqrt(), Some(float(94_906_264.0)));
    assert_eq!(float(LARGEST_FLOAT_WHOLE).isqrt(), Some(float(94_906_265.0)));
}

#[test]
fn whole_square_root_of_a_big_number_is_exact() {
    // 10^40 and the number before it.
    assert_eq!(big("10000000000000000000000000000000000000000").isqrt(), Some(big("100000000000000000000")));
    assert_eq!(big("9999999999999999999999999999999999999999").isqrt(), Some(big("99999999999999999999")));
    assert_eq!(big(TWO_TO_64).isqrt(), Some(float(4_294_967_296.0)));
}

#[test]
fn whole_square_root_of_a_long_number_is_exact_around_a_square() {
    // Roots of 1,110, 5,615 and 30,185 bits.
    for (base, power) in [(3_u32, 700_u32), (7, 2000), (5, 13_000)] {
        let root = BigInt::from(base).pow(power);
        let square = &root * &root;
        let next_square = (&root + 1) * (&root + 1);
        let isqrt = |value: BigInt| Value::Big(value).isqrt().unwrap();
        assert_eq!(isqrt(square.clone()), Value::Big(root.clone()), "{base}^{power} squared");
        assert_eq!(isqrt(&square - 1), Value::Big(&root - 1), "one below {base}^{power} squared");
        assert_eq!(isqrt(&square + 1), Value::Big(root.clone()), "one above {base}^{power} squared");
        assert_eq!(isqrt(&next_square - 1), Value::Big(root.clone()), "one below the next square");
        assert_eq!(isqrt(next_square), Value::Big(&root + 1), "the next square");
    }
}

#[test]
fn whole_square_root_of_a_long_number_squares_to_just_below_it() {
    for digits in [700_u32, 1300, 3000, 9000, 19_000] {
        let value: BigInt = BigInt::from(10_u32).pow(digits) + 12_345_u32;
        let Some(Value::Big(root)) = Value::Big(value.clone()).isqrt() else { panic!("10^{digits}: no big root") };
        assert!(&root * &root <= value, "10^{digits}: root too large");
        assert!((&root + 1) * (&root + 1) > value, "10^{digits}: root too small");
    }
}

#[test]
fn whole_square_root_of_a_negative_number_has_no_value() {
    assert_eq!(float(-1.0).isqrt(), None);
    assert_eq!(float(-0.5).isqrt(), None);
    assert_eq!(big(MINUS_TWO_TO_64).isqrt(), None);
}

#[test]
fn remainder_takes_the_sign_of_the_divisor() {
    assert_eq!(float(7.0).modulo(&float(3.0)), Some(float(1.0)));
    assert_eq!(float(-7.0).modulo(&float(3.0)), Some(float(2.0)));
    assert_eq!(float(7.0).modulo(&float(-3.0)), Some(float(-2.0)));
    assert_eq!(float(-7.0).modulo(&float(-3.0)), Some(float(-1.0)));
    assert!(is_positive_zero(&float(-6.0).modulo(&float(3.0)).unwrap()));
    assert!(is_positive_zero(&float(6.0).modulo(&float(-3.0)).unwrap()));
}

#[test]
fn whole_quotient_rounds_towards_minus_infinity() {
    assert_eq!(float(7.0).floor_div(&float(3.0)), Some(float(2.0)));
    assert_eq!(float(-7.0).floor_div(&float(3.0)), Some(float(-3.0)));
    assert_eq!(float(7.0).floor_div(&float(-3.0)), Some(float(-3.0)));
    assert_eq!(float(-7.0).floor_div(&float(-3.0)), Some(float(2.0)));
    assert_eq!(float(6.0).floor_div(&float(3.0)), Some(float(2.0)));
    assert!(is_positive_zero(&float(0.0).floor_div(&float(-3.0)).unwrap()));
}

#[test]
fn whole_quotient_of_whole_numbers_is_not_snapped_up() {
    // 19999999999 / 10000000000 is within 1e-9 of 2, and its whole quotient is still 1.
    assert_eq!(float(19_999_999_999.0).floor_div(&float(10_000_000_000.0)), Some(float(1.0)));
    assert_eq!(float(19_999_999_999.0).modulo(&float(10_000_000_000.0)), Some(float(9_999_999_999.0)));
    assert_eq!(float(LARGEST_FLOAT_WHOLE).floor_div(&float(2.0)), Some(float(4_503_599_627_370_495.0)));
    assert_eq!(float(LARGEST_FLOAT_WHOLE).modulo(&float(2.0)), Some(float(1.0)));
}

#[test]
fn remainder_and_whole_quotient_of_fractions() {
    assert_eq!(float(5.5).floor_div(&float(2.0)), Some(float(2.0)));
    assert_eq!(float(5.5).modulo(&float(2.0)), Some(float(1.5)));
    assert_eq!(float(-5.5).floor_div(&float(2.0)), Some(float(-3.0)));
    assert_eq!(float(-5.5).modulo(&float(2.0)), Some(float(0.5)));
    assert_eq!(float(5.5).modulo(&float(-2.0)), Some(float(-0.5)));
    assert_eq!(float(7.0).floor_div(&float(2.5)), Some(float(2.0)));
    assert_eq!(float(7.0).modulo(&float(2.5)), Some(float(2.0)));
}

#[test]
fn a_fraction_that_divides_to_within_the_tolerance_leaves_no_remainder() {
    // 1 / 0.1 is 10 here as everywhere else, though the float 0.1 is a hair above a tenth.
    assert_eq!(float(1.0).floor_div(&float(0.1)), Some(float(10.0)));
    assert!(is_positive_zero(&float(1.0).modulo(&float(0.1)).unwrap()));
    assert_eq!(float(0.3).floor_div(&float(0.1)), Some(float(3.0)));
    assert!(is_positive_zero(&float(0.3).modulo(&float(0.1)).unwrap()));
}

#[test]
fn remainder_and_whole_quotient_by_zero_have_no_value() {
    assert_eq!(float(7.0).modulo(&float(0.0)), None);
    assert_eq!(float(7.0).floor_div(&float(0.0)), None);
    assert_eq!(big(TWO_TO_64).modulo(&float(0.0)), None);
    assert_eq!(big(TWO_TO_64).floor_div(&float(0.0)), None);
}

#[test]
fn remainder_of_big_numbers_is_exact() {
    assert_eq!(big(TWO_TO_64).modulo(&float(1000.0)), Some(float(616.0)));
    assert_eq!(big(MINUS_TWO_TO_64).modulo(&float(1000.0)), Some(float(384.0)));
    assert_eq!(float(1000.0).modulo(&big(TWO_TO_64)), Some(float(1000.0)));
    assert_eq!(float(-1000.0).modulo(&big(TWO_TO_64)), Some(big("18446744073709550616")));
    assert_eq!(big(THREE_TIMES_TWO_TO_64_PLUS_5).modulo(&big(TWO_TO_64)), Some(float(5.0)));
    assert_eq!(big(THREE_TIMES_TWO_TO_64_PLUS_5).neg().modulo(&big(TWO_TO_64)), Some(big("18446744073709551611")));
}

#[test]
fn whole_quotient_of_big_numbers_is_exact() {
    assert_eq!(big(TWO_TO_64).floor_div(&float(1000.0)), Some(big("18446744073709551")));
    assert_eq!(big(MINUS_TWO_TO_64).floor_div(&float(1000.0)), Some(big("-18446744073709552")));
    assert_eq!(big(TWO_TO_64).floor_div(&float(4_294_967_296.0)), Some(float(4_294_967_296.0)));
    assert_eq!(big(THREE_TIMES_TWO_TO_64_PLUS_5).floor_div(&big(TWO_TO_64)), Some(float(3.0)));
    assert_eq!(big(THREE_TIMES_TWO_TO_64_PLUS_5).neg().floor_div(&big(TWO_TO_64)), Some(float(-4.0)));
    assert_eq!(float(5.0).floor_div(&big(TWO_TO_64)), Some(float(0.0)));
    assert_eq!(float(-5.0).floor_div(&big(TWO_TO_64)), Some(float(-1.0)));
}

#[test]
fn a_big_number_and_a_fraction_divide_as_floats() {
    // 2^64 / 2.5 is past the float limit; 2.5 / 2^64 is not.
    assert_eq!(big(TWO_TO_64).floor_div(&float(2.5)), None);
    assert_eq!(big(TWO_TO_64).modulo(&float(2.5)), None);
    assert_eq!(float(2.5).floor_div(&big(TWO_TO_64)), Some(float(0.0)));
    assert_eq!(float(2.5).modulo(&big(TWO_TO_64)), Some(float(2.5)));
}

#[test]
fn greatest_common_divisor_of_whole_numbers() {
    assert_eq!(float(12.0).gcd(&float(18.0)), Some(float(6.0)));
    assert_eq!(float(-12.0).gcd(&float(18.0)), Some(float(6.0)));
    assert_eq!(float(12.0).gcd(&float(-18.0)), Some(float(6.0)));
    assert_eq!(float(17.0).gcd(&float(5.0)), Some(float(1.0)));
    assert_eq!(float(0.0).gcd(&float(5.0)), Some(float(5.0)));
    assert_eq!(float(5.0).gcd(&float(0.0)), Some(float(5.0)));
    assert_eq!(float(0.0).gcd(&float(0.0)), Some(float(0.0)));
}

#[test]
fn greatest_common_divisor_of_big_numbers() {
    // 2^64 and 3 * 2^40 share 2^40.
    assert_eq!(big(TWO_TO_64).gcd(&float(3_298_534_883_328.0)), Some(float(1_099_511_627_776.0)));
    assert_eq!(float(3_298_534_883_328.0).gcd(&big(MINUS_TWO_TO_64)), Some(float(1_099_511_627_776.0)));
    // 6 * 10^20 and 4 * 10^20.
    assert_eq!(big("600000000000000000000").gcd(&big("400000000000000000000")), Some(big("200000000000000000000")));
    assert_eq!(big("400000000000000000000").gcd(&big("-600000000000000000000")), Some(big("200000000000000000000")));
    assert_eq!(big(MINUS_TWO_TO_64).gcd(&float(0.0)), Some(big(TWO_TO_64)));
    assert_eq!(float(0.0).gcd(&big(MINUS_TWO_TO_64)), Some(big(TWO_TO_64)));
    // 3 * 2^64 + 5 leaves 5 modulo 2^64, and a power of 2 shares nothing with 5.
    assert_eq!(big(THREE_TIMES_TWO_TO_64_PLUS_5).gcd(&big(TWO_TO_64)), Some(float(1.0)));
    // 1000 = 2^3 * 5^3.
    assert_eq!(big(TWO_TO_64).gcd(&float(1000.0)), Some(float(8.0)));
    assert_eq!(float(1000.0).gcd(&big(TWO_TO_64)), Some(float(8.0)));
}

#[test]
fn a_fraction_has_no_greatest_common_divisor() {
    assert_eq!(float(2.5).gcd(&float(5.0)), None);
    assert_eq!(float(5.0).gcd(&float(2.5)), None);
    assert_eq!(big(TWO_TO_64).gcd(&float(2.5)), None);
}

#[test]
fn inverse_modulo_a_whole_number() {
    assert_eq!(float(3.0).modinv(&float(7.0)), Some(float(5.0)));
    assert_eq!(float(271.0).modinv(&float(383.0)), Some(float(106.0)));
    assert_eq!(float(1.0).modinv(&float(383.0)), Some(float(1.0)));
    assert_eq!(float(382.0).modinv(&float(383.0)), Some(float(382.0)));
    // 38 = 3 mod 7.
    assert_eq!(float(38.0).modinv(&float(7.0)), Some(float(5.0)));
}

#[test]
fn every_inverse_times_its_number_leaves_one() {
    for modulus in 2..=60_i32 {
        for number in -70..=70_i32 {
            let (a, m) = (float(f64::from(number)), float(f64::from(modulus)));
            let coprime = a.gcd(&m) == Some(float(1.0));
            match a.modinv(&m) {
                Some(inverse) => {
                    assert!(coprime, "{number} has an inverse modulo {modulus}");
                    assert!(inverse >= float(0.0) && inverse < m, "inverse of {number} modulo {modulus}");
                    assert_eq!(a.mul(&inverse).unwrap().modulo(&m), Some(float(1.0)), "{number} modulo {modulus}");
                }
                None => assert!(!coprime, "{number} has no inverse modulo {modulus}"),
            }
        }
    }
}

#[test]
fn the_inverse_takes_the_sign_of_the_modulus() {
    assert_eq!(float(-271.0).modinv(&float(383.0)), Some(float(277.0)));
    assert_eq!(float(271.0).modinv(&float(-383.0)), Some(float(-277.0)));
    assert_eq!(float(-271.0).modinv(&float(-383.0)), Some(float(-106.0)));
}

#[test]
fn a_number_sharing_a_factor_with_the_modulus_has_no_inverse() {
    assert_eq!(float(2.0).modinv(&float(4.0)), None);
    assert_eq!(float(0.0).modinv(&float(7.0)), None);
    assert_eq!(float(7.0).modinv(&float(7.0)), None);
    assert_eq!(big(TWO_TO_64).modinv(&float(4.0)), None);
}

#[test]
fn the_inverse_modulo_one_is_zero_and_modulo_zero_there_is_none() {
    assert_eq!(float(5.0).modinv(&float(1.0)), Some(float(0.0)));
    assert!(is_positive_zero(&float(5.0).modinv(&float(-1.0)).unwrap()));
    assert_eq!(big(TWO_TO_64).modinv(&float(1.0)), Some(float(0.0)));
    assert_eq!(big(MINUS_TWO_TO_64).modinv(&float(1.0)), Some(float(0.0)));
    assert_eq!(big(TWO_TO_64).modinv(&float(-1.0)), Some(float(0.0)));
    assert_eq!(float(-5.0).modinv(&float(1.0)), Some(float(0.0)));
    assert_eq!(float(2.5).modinv(&float(1.0)), None);
    assert_eq!(float(5.0).modinv(&float(0.0)), None);
    assert_eq!(big(TWO_TO_64).modinv(&float(0.0)), None);
}

#[test]
fn inverse_of_and_modulo_big_numbers() {
    // 3 * 12297829382473034411 = 2 * 2^64 + 1.
    assert_eq!(float(3.0).modinv(&big(TWO_TO_64)), Some(big("12297829382473034411")));
    assert_eq!(float(3.0).modinv(&big(MINUS_TWO_TO_64)), Some(big("-6148914691236517205")));
    // 2^64 = 1 mod 3.
    assert_eq!(big(TWO_TO_64).modinv(&float(3.0)), Some(float(1.0)));
}

#[test]
fn a_fraction_has_no_inverse() {
    assert_eq!(float(2.5).modinv(&float(7.0)), None);
    assert_eq!(float(3.0).modinv(&float(7.5)), None);
    assert_eq!(float(2.5).modinv(&big(TWO_TO_64)), None);
}

#[test]
fn values_are_ordered_across_floats_and_big_numbers() {
    assert!(float(2.0) < float(3.0));
    assert!(float(2.5) > float(-3.0));
    assert!(float(3.0) <= float(3.0));
    assert!(big(TWO_TO_64) > float(LARGEST_FLOAT_WHOLE));
    assert!(big(MINUS_TWO_TO_64) < float(-LARGEST_FLOAT_WHOLE));
    assert!(big(MINUS_TWO_TO_64) < big(TWO_TO_64));
    assert!(big(TWO_TO_64) < big(THREE_TIMES_TWO_TO_64_PLUS_5));
    assert!(big(TWO_TO_64) <= big(TWO_TO_64));
}

#[test]
fn a_truth_is_one_and_a_falsehood_zero() {
    assert_eq!(Value::from(true), float(1.0));
    assert_eq!(Value::from(false), float(0.0));
}
