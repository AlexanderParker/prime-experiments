//! The numbers a formula can take.
//!
//! Most values are floats, as in the Python original. A whole number too large for a float to
//! hold exactly is kept as a big integer instead, so arithmetic on whole numbers stays exact
//! at any size up to `WHOLE_BITS_LIMIT`: sums, differences and products, quotients that
//! divide, whole powers, roots of perfect powers, whole quotients and remainders, greatest
//! common divisors, inverses modulo a whole number, and whole square roots.
//!
//! Everything else is worked out in floats, and has no value once the result reaches
//! `FLOAT_LIMIT`: from there on a float cannot tell a whole number from a fraction.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{FromPrimitive, One, Signed, ToPrimitive, Zero};

use crate::pyfmt::float_repr;

/// 2^53. Every whole number below this magnitude is exact as a float.
pub const FLOAT_LIMIT: f64 = 9_007_199_254_740_992.0;

/// Largest size of a whole number, in bits: about 19,700 decimal digits.
pub const WHOLE_BITS_LIMIT: u64 = 65_536;

/// How close to a whole number a float must be to count as that number.
pub const WHOLE_TOLERANCE: f64 = 1e-9;

/// A number of this many bits is well inside the range of floats.
const FLOAT_RANGE_BITS: u64 = 1000;

/// Snap a float within `WHOLE_TOLERANCE` of a whole number to that number.
pub fn clean(value: f64) -> f64 {
    let rounded = value.round_ties_even();
    if (value - rounded).abs() < WHOLE_TOLERANCE {
        // Adding zero turns -0.0 into 0.0.
        rounded + 0.0
    } else {
        value
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// A real number below `FLOAT_LIMIT` in magnitude. A whole one is exact.
    Float(f64),
    /// A whole number of magnitude `FLOAT_LIMIT` or more, at most `WHOLE_BITS_LIMIT` bits long.
    Big(BigInt),
}

impl Value {
    /// A result worked out in floats: no value when it is not a number or is past the float
    /// limit. A result within `WHOLE_TOLERANCE` of a whole number snaps to it.
    pub fn computed(result: f64) -> Option<Value> {
        if result.is_nan() || result.abs() >= FLOAT_LIMIT { None } else { Some(Value::Float(clean(result))) }
    }

    /// The value of a leaf: the variable, or a literal. A float at or past `FLOAT_LIMIT` is
    /// taken as the whole number it stands for.
    pub fn leaf(value: f64) -> Option<Value> {
        if value.abs() < FLOAT_LIMIT { Some(Value::Float(value)) } else { Value::whole(BigInt::from_f64(value)?) }
    }

    /// A whole number given as a 64-bit integer.
    pub fn from_i64(value: i64) -> Value {
        if (value.unsigned_abs() as f64) < FLOAT_LIMIT {
            Value::Float(value as f64)
        } else {
            Value::Big(BigInt::from(value))
        }
    }

    /// A whole number. No value past the size limit.
    pub fn whole(value: BigInt) -> Option<Value> {
        match value.bits() {
            0..=53 => Some(Value::Float(value.to_f64()?)),
            bits if bits <= WHOLE_BITS_LIMIT => Some(Value::Big(value)),
            _ => None,
        }
    }

    /// The float, unless the value is a big whole number.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Value::Float(value) => Some(*value),
            Value::Big(_) => None,
        }
    }

    /// The nearest float; infinite for a number past the range of floats.
    pub fn to_f64(&self) -> f64 {
        match self {
            Value::Float(value) => *value,
            Value::Big(value) => value.to_f64().unwrap_or(f64::NAN),
        }
    }

    /// The value as an unsigned 64-bit number, when it is a whole number in that range.
    pub fn to_u64(&self) -> Option<u64> {
        match self {
            Value::Float(value) => (*value >= 0.0 && value.fract() == 0.0).then_some(*value as u64),
            Value::Big(value) => value.to_u64(),
        }
    }

    pub fn is_whole(&self) -> bool {
        match self {
            Value::Float(value) => value.fract() == 0.0,
            Value::Big(_) => true,
        }
    }

    pub fn is_zero(&self) -> bool {
        matches!(self, Value::Float(value) if *value == 0.0)
    }

    pub fn is_negative(&self) -> bool {
        match self {
            Value::Float(value) => *value < 0.0,
            Value::Big(value) => value.is_negative(),
        }
    }

    fn is_positive(&self) -> bool {
        match self {
            Value::Float(value) => *value > 0.0,
            Value::Big(value) => value.is_positive(),
        }
    }

    fn is_even(&self) -> bool {
        match self {
            Value::Float(value) => value % 2.0 == 0.0,
            Value::Big(value) => value.is_even(),
        }
    }

    /// The value as a big integer, when it is a whole number.
    fn integer(&self) -> Option<Cow<'_, BigInt>> {
        match self {
            Value::Float(value) => (value.fract() == 0.0).then(|| Cow::Owned(BigInt::from(*value as i64))),
            Value::Big(value) => Some(Cow::Borrowed(value)),
        }
    }

    /// The natural logarithm of a positive value.
    fn ln(&self) -> f64 {
        match self {
            Value::Float(value) => value.ln(),
            Value::Big(value) => ln_magnitude(value),
        }
    }

    pub fn neg(&self) -> Value {
        match self {
            Value::Float(value) => Value::Float(clean(-value)),
            Value::Big(value) => Value::Big(-value),
        }
    }

    pub fn abs(&self) -> Value {
        match self {
            Value::Float(value) => Value::Float(clean(value.abs())),
            Value::Big(value) => Value::Big(value.abs()),
        }
    }

    pub fn add(&self, other: &Value) -> Option<Value> {
        self.arithmetic(other, |a, b| a + b, |a, b| a + b)
    }

    pub fn sub(&self, other: &Value) -> Option<Value> {
        self.arithmetic(other, |a, b| a - b, |a, b| a - b)
    }

    pub fn mul(&self, other: &Value) -> Option<Value> {
        self.arithmetic(other, |a, b| a * b, |a, b| a * b)
    }

    /// A sum, difference or product: in floats while that is exact, and in big integers for
    /// whole numbers past it.
    fn arithmetic(
        &self,
        other: &Value,
        in_floats: impl Fn(f64, f64) -> f64,
        exactly: impl Fn(&BigInt, &BigInt) -> BigInt,
    ) -> Option<Value> {
        if let (Value::Float(a), Value::Float(b)) = (self, other) {
            let result = in_floats(*a, *b);
            // Below the limit the float result of two whole numbers is the exact one.
            if result.abs() < FLOAT_LIMIT {
                return Value::computed(result);
            }
        }
        match (self.integer(), other.integer()) {
            (Some(a), Some(b)) => Value::whole(exactly(&a, &b)),
            _ => Value::computed(in_floats(self.to_f64(), other.to_f64())),
        }
    }

    pub fn div(&self, other: &Value) -> Option<Value> {
        if other.is_zero() {
            return None;
        }
        if let (Value::Float(a), Value::Float(b)) = (self, other) {
            return Value::computed(a / b);
        }
        match (self.integer(), other.integer()) {
            (Some(a), Some(b)) => {
                let (quotient, remainder) = a.div_rem(&b);
                if remainder.is_zero() { Value::whole(quotient) } else { Value::computed(ratio(&a, &b)) }
            }
            _ => Value::computed(self.to_f64() / other.to_f64()),
        }
    }

    /// The value to the power `exponent`.
    ///
    /// A whole number to a whole power of zero or more is exact. Otherwise the original's
    /// float rules hold: an exponent from 0 to 100 and a base of at most 1000 in magnitude.
    pub fn pow(&self, exponent: &Value) -> Option<Value> {
        if self.is_whole() && exponent.is_whole() {
            return self.whole_power(exponent);
        }
        // A big number is past both bounds.
        let (Value::Float(base), Value::Float(power)) = (self, exponent) else { return None };
        if !(0.0..=100.0).contains(power) || base.abs() > 1000.0 {
            return None;
        }
        Value::computed(base.powf(*power))
    }

    fn whole_power(&self, exponent: &Value) -> Option<Value> {
        if exponent.is_negative() {
            return None;
        }
        if let Value::Float(base) = self
            && base.abs() <= 1.0
        {
            // The powers of 0, 1 and -1 never grow, whatever the exponent.
            let result = if *base == 0.0 {
                if exponent.is_zero() { 1.0 } else { 0.0 }
            } else if *base == 1.0 || exponent.is_even() {
                1.0
            } else {
                -1.0
            };
            return Some(Value::Float(result));
        }
        // From a base of 2 up, a power this large is past the size limit.
        let Value::Float(power) = exponent else { return None };
        if *power > WHOLE_BITS_LIMIT as f64 {
            return None;
        }
        let power = *power as u32;
        if let Value::Float(base) = self {
            let result = float_power(*base, power);
            if result.abs() < FLOAT_LIMIT {
                return Some(Value::Float(result));
            }
        }
        let base = self.integer()?;
        if (base.bits() - 1) * u64::from(power) >= WHOLE_BITS_LIMIT {
            return None;
        }
        Value::whole(base.pow(power))
    }

    /// The `degree`-th root, for a degree above 0 and at most 20. A negative value has odd
    /// roots only. The root of a big perfect power is exact.
    pub fn nroot(&self, degree: &Value) -> Option<Value> {
        // A big degree is past 20.
        let Value::Float(degree) = degree else { return None };
        let degree = *degree;
        if degree <= 0.0 || degree > 20.0 {
            return None;
        }
        let negative = self.is_negative();
        if negative && degree % 2.0 == 0.0 {
            return None;
        }
        let magnitude = match self {
            Value::Float(value) => value.abs().powf(1.0 / degree),
            Value::Big(value) => {
                if degree.fract() == 0.0 {
                    let root = value.magnitude().nth_root(degree as u32);
                    if root.pow(degree as u32) == *value.magnitude() {
                        return Value::whole(BigInt::from_biguint(value.sign(), root));
                    }
                }
                (ln_magnitude(value) / degree).exp()
            }
        };
        Value::computed(if negative { -magnitude } else { magnitude })
    }

    /// The logarithm of the value to `base`: both positive, and the base not 1.
    pub fn log(&self, base: &Value) -> Option<Value> {
        if !self.is_positive() || !base.is_positive() || matches!(base, Value::Float(b) if *b == 1.0) {
            return None;
        }
        Value::computed(self.ln() / base.ln())
    }

    /// The largest whole number at most the value.
    pub fn floor(&self) -> Value {
        self.to_whole(f64::floor)
    }

    /// The smallest whole number at least the value.
    pub fn ceil(&self) -> Value {
        self.to_whole(f64::ceil)
    }

    /// The whole number nearest the value. A half goes to the even neighbour, as in Python.
    pub fn round(&self) -> Value {
        self.to_whole(f64::round_ties_even)
    }

    /// A fraction taken to a whole number; a big number is whole already.
    fn to_whole(&self, rounding: impl Fn(f64) -> f64) -> Value {
        match self {
            // Adding zero turns -0.0 into 0.0.
            Value::Float(value) => Value::Float(rounding(*value) + 0.0),
            Value::Big(_) => self.clone(),
        }
    }

    /// The largest whole number whose square is at most the value. A negative value has none.
    pub fn isqrt(&self) -> Option<Value> {
        if self.is_negative() {
            return None;
        }
        match self {
            Value::Float(value) => {
                // The float root can be one off next to a large square; whole arithmetic settles it.
                let whole = *value as u64;
                let mut root = (whole as f64).sqrt() as u64;
                while root * root > whole {
                    root -= 1;
                }
                while (root + 1) * (root + 1) <= whole {
                    root += 1;
                }
                Some(Value::Float(root as f64))
            }
            Value::Big(value) => Value::whole(BigInt::from(long_isqrt(value.magnitude()))),
        }
    }

    /// The largest whole number at most the quotient. Whole numbers divide exactly; with a
    /// fraction on either side it is the floor of the quotient as `div` gives it.
    pub fn floor_div(&self, other: &Value) -> Option<Value> {
        if other.is_zero() {
            return None;
        }
        if let (Value::Float(a), Value::Float(b)) = (self, other)
            && a.fract() == 0.0
            && b.fract() == 0.0
        {
            // Exact: a less its remainder is a multiple of b, and no larger than a.
            let remainder = a % b;
            let quotient = (a - remainder) / b;
            let rounds_down = remainder != 0.0 && (remainder < 0.0) != (*b < 0.0);
            let quotient = if rounds_down { quotient - 1.0 } else { quotient };
            // Adding zero turns -0.0 into 0.0.
            return Some(Value::Float(quotient + 0.0));
        }
        match (self.integer(), other.integer()) {
            (Some(a), Some(b)) => Value::whole(a.div_floor(&b)),
            _ => Some(self.div(other)?.floor()),
        }
    }

    /// The remainder: the value less `other` times their whole quotient. It is zero or has the
    /// sign of `other`.
    pub fn modulo(&self, other: &Value) -> Option<Value> {
        if other.is_zero() {
            return None;
        }
        if let (Value::Float(a), Value::Float(b)) = (self, other)
            && a.fract() == 0.0
            && b.fract() == 0.0
        {
            let remainder = a % b;
            let wrong_side = remainder != 0.0 && (remainder < 0.0) != (*b < 0.0);
            let remainder = if wrong_side { remainder + b } else { remainder };
            return Some(Value::Float(remainder + 0.0));
        }
        if let (Some(a), Some(b)) = (self.integer(), other.integer()) {
            return Value::whole(a.mod_floor(&b));
        }
        let remainder = self.sub(&other.mul(&self.floor_div(other)?)?)?;
        // A quotient that snapped up to a whole number leaves a hair on the far side of zero.
        let wrong_side = !remainder.is_zero() && remainder.is_negative() != other.is_negative();
        Some(if wrong_side { Value::Float(0.0) } else { remainder })
    }

    /// The greatest common divisor of two whole numbers, never negative. A fraction has none.
    pub fn gcd(&self, other: &Value) -> Option<Value> {
        if let (Value::Float(a), Value::Float(b)) = (self, other) {
            if a.fract() != 0.0 || b.fract() != 0.0 {
                return None;
            }
            let (mut a, mut b) = (a.abs() as u64, b.abs() as u64);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            return Some(Value::Float(a as f64));
        }
        let (a, b) = (self.integer()?, other.integer()?);
        // One division first. The library's method takes time in the square of the larger
        // number's size, even when the other is small.
        let (larger, smaller) = if a.bits() >= b.bits() { (a, b) } else { (b, a) };
        if smaller.is_zero() {
            return Value::whole(larger.abs());
        }
        Value::whole(smaller.gcd(&larger.mod_floor(&smaller)))
    }

    /// The inverse of the value modulo `modulus`: the whole number x with `value * x` leaving
    /// 1 modulo `modulus`, from 0 up to the modulus (down to it, for a negative modulus). There
    /// is one exactly when the two whole numbers share no factor.
    pub fn modinv(&self, modulus: &Value) -> Option<Value> {
        if modulus.is_zero() {
            return None;
        }
        if let (Value::Float(a), Value::Float(m)) = (self, modulus) {
            if a.fract() != 0.0 || m.fract() != 0.0 {
                return None;
            }
            let size = m.abs() as i64;
            let inverse = inverse_modulo(*a as i64, size)?;
            let inverse = if *m < 0.0 && inverse != 0 { inverse - size } else { inverse };
            return Some(Value::Float(inverse as f64));
        }
        let (a, modulus) = (self.integer()?, modulus.integer()?);
        if modulus.magnitude().is_one() {
            // Modulo 1 every whole number is 0. The library gives 1 here for a negative number.
            return Some(Value::Float(0.0));
        }
        Value::whole(a.modinv(&modulus)?)
    }
}

/// The whole square root of a long number.
///
/// The library repeats a division at full length until the root settles. Here the root of the
/// leading half of the bits comes first, at a fraction of the cost: it is the leading half of
/// the root, so one division at half length and a squaring or two finish it.
fn long_isqrt(value: &BigUint) -> BigUint {
    /// Up to this length the library's own method is as quick.
    const SPLIT_BITS: u64 = 4096;
    let bits = value.bits();
    if bits <= SPLIT_BITS {
        return value.sqrt();
    }
    let shift = bits / 4;
    let leading = long_isqrt(&(value >> (2 * shift)));
    // One step of Newton's method from `leading << shift`, which is below the root by less
    // than one part in 2^shift. Dividing by it is dividing the value's leading bits by `leading`.
    let quotient = (value >> shift) / &leading;
    let mut root: BigUint = ((leading << shift) + quotient) >> 1_u32;
    // The step lands on the root or a step or two above it, never below.
    while &root * &root > *value {
        root -= 1_u32;
    }
    root
}

/// The inverse of `value` modulo `modulus`, from 0 up to it, for a modulus of 1 or more.
fn inverse_modulo(value: i64, modulus: i64) -> Option<i64> {
    // Extended Euclid: each remainder is its coefficient times `value`, modulo `modulus`.
    let (mut previous, mut remainder) = (modulus, value.rem_euclid(modulus));
    let (mut previous_coefficient, mut coefficient) = (0, 1);
    while remainder != 0 {
        let quotient = previous / remainder;
        (previous, remainder) = (remainder, previous - quotient * remainder);
        (previous_coefficient, coefficient) = (coefficient, previous_coefficient - quotient * coefficient);
    }
    (previous == 1).then(|| previous_coefficient.rem_euclid(modulus))
}

impl PartialOrd for Value {
    /// A big number is past every float, on the side of its sign.
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        let past = |big: &BigInt| if big.is_negative() { Ordering::Less } else { Ordering::Greater };
        match (self, other) {
            (Value::Float(a), Value::Float(b)) => a.partial_cmp(b),
            (Value::Big(a), Value::Big(b)) => Some(a.cmp(b)),
            (Value::Big(a), Value::Float(_)) => Some(past(a)),
            (Value::Float(_), Value::Big(b)) => Some(past(b).reverse()),
        }
    }
}

impl From<bool> for Value {
    /// 1 for a statement that holds and 0 for one that does not.
    fn from(holds: bool) -> Value {
        Value::Float(if holds { 1.0 } else { 0.0 })
    }
}

/// A whole number to a whole power by repeated multiplication: exact whenever the result is
/// below `FLOAT_LIMIT`, since every factor that went into it is then below it too.
fn float_power(base: f64, exponent: u32) -> f64 {
    let mut result = 1.0;
    let mut square = base;
    let mut remaining = exponent;
    while remaining > 0 {
        if remaining & 1 == 1 {
            result *= square;
        }
        square *= square;
        remaining >>= 1;
    }
    result
}

/// The quotient of two big integers as a float. Both are cut down by the same number of bits
/// first, so that numbers past the range of floats still divide.
fn ratio(numerator: &BigInt, denominator: &BigInt) -> f64 {
    let shift = numerator.bits().max(denominator.bits()).saturating_sub(FLOAT_RANGE_BITS);
    let leading = |value: &BigInt| (value >> shift).to_f64().unwrap_or(f64::NAN);
    leading(numerator) / leading(denominator)
}

/// The natural logarithm of a big integer's magnitude, which may be past the range of floats.
fn ln_magnitude(value: &BigInt) -> f64 {
    let shift = value.bits().saturating_sub(FLOAT_RANGE_BITS);
    let leading = (value.magnitude() >> shift).to_f64().unwrap_or(f64::NAN);
    leading.ln() + shift as f64 * std::f64::consts::LN_2
}

impl fmt::Display for Value {
    /// Whole numbers in full, without a decimal point; fractions as Python prints floats.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Float(value) if value.fract() == 0.0 && value.abs() < FLOAT_LIMIT => write!(f, "{}", *value as i64),
            Value::Float(value) => f.write_str(&float_repr(*value)),
            Value::Big(value) => write!(f, "{value}"),
        }
    }
}

#[cfg(test)]
mod tests;
