//! Number formatting that matches Python's, so CSV files written here read the same as
//! those written by the Python scripts.

/// A float as Python's `repr` prints it: `-45.0`, `0.5624953012027749`, `1e-05`, `inf`.
pub fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0.0");
    }

    // Shortest digits that read back as the same float, with a decimal exponent.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent form");
    let exponent: i32 = exponent.parse().expect("integer exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();

    // Position of the decimal point relative to the first digit.
    let point = exponent + 1;
    if -4 < point && point <= 16 {
        let count = digits.len() as i32;
        let body = if point <= 0 {
            format!("0.{}{digits}", "0".repeat((-point) as usize))
        } else if point < count {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        } else {
            format!("{digits}{}.0", "0".repeat((point - count) as usize))
        };
        format!("{sign}{body}")
    } else {
        let (first, rest) = digits.split_at(1);
        let fraction = if rest.is_empty() { String::new() } else { format!(".{rest}") };
        format!("{sign}{first}{fraction}e{exponent:+03}")
    }
}

/// A bool as Python's `str` prints it.
pub fn bool_repr(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}
