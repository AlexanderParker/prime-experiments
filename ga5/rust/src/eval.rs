//! Evaluate an expression tree at a value of `n`.
//!
//! Follows the Python original's rules: an operation outside its domain gives no value, and a
//! float result within 1e-9 of a whole number snaps to it. Unlike the original there is no
//! cap of 1e9 on results: whole numbers stay exact at any size up to `WHOLE_BITS_LIMIT`
//! (see `value`).
//!
//! The operators the original does not have keep to the same rules. The greatest common
//! divisor and the inverse modulo are for whole numbers and have no value on a fraction;
//! nothing is rounded for them behind the formula's back.

use crate::ast::{BinaryOp, ConstValue, Node, Operand, UnaryOp};
use crate::primes::primorial;
use crate::value::{Value, clean};
use crate::values::{ValueCache, value_key};

pub fn evaluate(node: &Node, n: f64) -> Option<Value> {
    match node {
        Node::Var => Value::leaf(n),
        Node::Const(ConstValue::Int(value)) => Some(Value::from_i64(*value)),
        Node::Const(ConstValue::Float(value)) => Value::leaf(*value),
        Node::Named(constant) => Some(Value::Float(clean(constant.value()))),
        Node::Int(value) => Some(Value::from_i64(*value)),
        Node::Unary(op, child) => unary(*op, &evaluate(child, n)?),
        Node::Binary(op, left, right) => {
            let left = evaluate(left, n)?;
            let right = evaluate(right, n)?;
            binary(*op, &left, &right)
        }
        // Only the case taken is worked out, so the other may be without a value here.
        Node::If(condition, then, otherwise) => {
            evaluate(if evaluate(condition, n)?.is_zero() { otherwise } else { then }, n)
        }
    }
}

/// What asking the memory counts as, in nodes worked out.
const WORK_OF_ASKING: usize = 8;

/// Evaluate with a memory of values ([`ValueCache`]): the same result as [`evaluate`], with
/// every part of the tree that the memory holds at this n taken from it and not worked out.
///
/// A part is asked for when it has at least as many nodes as the memory is asked from
/// ([`ValueCache::asked_from_nodes`]), and what it comes to is kept when working it out took
/// at least that much work. So a tree that has no value from its first part on, which costs
/// next to nothing to find out again, takes no room.
pub fn evaluate_with(values: &ValueCache, node: &Node, n: f64) -> Option<Value> {
    let asked_from = values.asked_from_nodes();
    Remembering { values, asked_from, n, work: 0 }.value(node, node.count_nodes(), || node.shape())
}

/// One evaluation with the memory.
struct Remembering<'a> {
    values: &'a ValueCache,
    /// The fewest nodes of a part the memory is asked for, as it stood when this began.
    asked_from: usize,
    n: f64,
    /// Nodes worked out so far, with [`WORK_OF_ASKING`] for each time the memory was asked.
    work: usize,
}

impl Remembering<'_> {
    fn operand(&mut self, operand: &Operand) -> Option<Value> {
        self.value(operand, operand.count_nodes(), || operand.shape())
    }

    /// The value of a tree of `nodes` nodes. Its shape is asked for only if the memory is.
    fn value(&mut self, node: &Node, nodes: usize, shape: impl FnOnce() -> u128) -> Option<Value> {
        if nodes < self.asked_from {
            // At most its nodes: fewer when a part of it has no value.
            self.work = self.work.saturating_add(nodes);
            return evaluate(node, self.n);
        }
        let before = self.work;
        self.work = self.work.saturating_add(WORK_OF_ASKING);
        let key = value_key(shape(), self.n);
        if let Some(known) = self.values.get(key) {
            return known;
        }
        let value = match node {
            Node::Unary(op, child) => self.operand(child).and_then(|child| unary(*op, &child)),
            Node::Binary(op, left, right) => self.operand(left).and_then(|left| {
                let right = self.operand(right)?;
                binary(*op, &left, &right)
            }),
            // Only the case taken is worked out, so the other may be without a value here.
            Node::If(condition, then, otherwise) => self
                .operand(condition)
                .and_then(|condition| self.operand(if condition.is_zero() { otherwise } else { then })),
            leaf => evaluate(leaf, self.n),
        };
        self.work = self.work.saturating_add(1);
        if self.work - before >= self.asked_from {
            self.values.put(key, value.as_ref());
        }
        value
    }
}

fn unary(op: UnaryOp, value: &Value) -> Option<Value> {
    match op {
        UnaryOp::Abs => Some(value.abs()),
        UnaryOp::Neg => Some(value.neg()),
        // A big argument is far past the largest primorial kept.
        UnaryOp::Primorial => primorial(value.as_float()?).cloned(),
        // Past the range of floats the arctangent is still a quarter turn.
        UnaryOp::Atan => Value::computed(value.to_f64().atan()),
        UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Tan | UnaryOp::Asin | UnaryOp::Acos => {
            // The float nearest a big number says nothing about its sine or cosine.
            let x = value.as_float()?;
            Value::computed(match op {
                UnaryOp::Sin => x.sin(),
                UnaryOp::Cos => x.cos(),
                UnaryOp::Tan => x.tan(),
                _ if !(-1.0..=1.0).contains(&x) => return None,
                UnaryOp::Asin => x.asin(),
                _ => x.acos(),
            })
        }
        UnaryOp::Floor => Some(value.floor()),
        UnaryOp::Ceil => Some(value.ceil()),
        UnaryOp::Round => Some(value.round()),
        UnaryOp::Isqrt => value.isqrt(),
    }
}

fn binary(op: BinaryOp, left: &Value, right: &Value) -> Option<Value> {
    match op {
        BinaryOp::Add => left.add(right),
        BinaryOp::Sub => left.sub(right),
        BinaryOp::Mul => left.mul(right),
        BinaryOp::Div => left.div(right),
        BinaryOp::Pow => left.pow(right),
        BinaryOp::Nroot => left.nroot(right),
        BinaryOp::Logbase => left.log(right),
        BinaryOp::Mod => left.modulo(right),
        BinaryOp::FloorDiv => left.floor_div(right),
        BinaryOp::Gcd => left.gcd(right),
        BinaryOp::Min => Some(if right < left { right } else { left }.clone()),
        BinaryOp::Max => Some(if right > left { right } else { left }.clone()),
        BinaryOp::Modinv => left.modinv(right),
        BinaryOp::Lt => Some(Value::from(left < right)),
        BinaryOp::Le => Some(Value::from(left <= right)),
        BinaryOp::Eq => Some(Value::from(left == right)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse_expression;

    /// The value where it is a float.
    fn value(text: &str, n: f64) -> Option<f64> {
        evaluate(&parse_expression(text).unwrap(), n).map(|value| value.as_float().expect("a float"))
    }

    /// The value written out in full.
    fn digits(text: &str, n: f64) -> Option<String> {
        evaluate(&parse_expression(text).unwrap(), n).map(|value| value.to_string())
    }

    #[test]
    fn division_by_zero_gives_no_value() {
        assert_eq!(value("(n / (n - 3))", 3.0), None);
        assert_eq!(value("(n / (n - 3))", 4.0), Some(4.0));
    }

    #[test]
    fn whole_results_keep_their_value_past_one_billion() {
        assert_eq!(value("(n * n)", 31_622.0), Some(999_950_884.0));
        assert_eq!(value("(n * n)", 31_623.0), Some(1_000_014_129.0));
        assert_eq!(digits("(n ** n)", 20.0).as_deref(), Some("104857600000000000000000000"));
        assert_eq!(value("((n ** n) / (n ** (n - 1)))", 30.0), Some(30.0));
        assert_eq!(digits("((n ** n) - 1)", 20.0).as_deref(), Some("104857599999999999999999999"));
    }

    #[test]
    fn whole_powers_are_bounded_by_size_alone() {
        assert_eq!(value("(n ** 2)", 1000.0), Some(1_000_000.0));
        assert_eq!(value("(n ** 2)", 1001.0), Some(1_002_001.0));
        assert_eq!(digits("(2 ** n)", 101.0).as_deref(), Some("2535301200456458802993406410752"));
        assert_eq!(value("(2 ** (0 - n))", 1.0), None);
        assert_eq!(value("(n ** (n - n))", 0.0), Some(1.0));
        // 10,000 ** 10,000 is 132,878 bits long.
        assert_eq!(digits("(n ** n)", 10_000.0), None);
    }

    #[test]
    fn fractional_powers_keep_the_original_guards() {
        assert_eq!(value("((n / 2) ** 2)", 5.0), Some(6.25));
        assert_eq!(value("((n / 2) ** 2)", 2001.0), None);
        assert_eq!(value("(2 ** (n / 2))", 201.0), None);
    }

    #[test]
    fn negative_base_to_a_fractional_power_gives_no_value() {
        assert_eq!(value("((0 - n) ** (n / 2))", 3.0), None);
    }

    #[test]
    fn roots_follow_the_sign_and_parity_rules() {
        assert_eq!(value("nroot(n, 3)", 27.0), Some(3.0));
        assert_eq!(value("nroot((0 - n), 3)", 27.0), Some(-3.0));
        assert_eq!(value("nroot((0 - n), 2)", 4.0), None);
        assert_eq!(value("nroot(n, 21)", 4.0), None);
        assert_eq!(value("nroot(n, (n - n))", 4.0), None);
    }

    #[test]
    fn logarithm_needs_positive_arguments_and_a_base_other_than_one() {
        assert_eq!(value("log_{2}(n)", 8.0), Some(3.0));
        assert_eq!(value("log_{1}(n)", 8.0), None);
        assert_eq!(value("log_{2}((n - n))", 8.0), None);
        assert_eq!(value("log_{(0 - n)}(n)", 8.0), None);
        assert_eq!(value("log_{n}((n ** 300))", 7.0), Some(300.0));
    }

    #[test]
    fn inverse_sine_and_cosine_need_arguments_within_one() {
        assert_eq!(value("asin((n / 2))", 2.0), Some(std::f64::consts::FRAC_PI_2));
        assert_eq!(value("asin((n / 2))", 3.0), None);
        assert_eq!(value("acos((n / 2))", -3.0), None);
    }

    #[test]
    fn a_missing_operand_gives_no_value() {
        assert_eq!(value("(n + (n / (n - 3)))", 3.0), None);
        assert_eq!(value("sin((n / (n - 3)))", 3.0), None);
    }

    #[test]
    fn primorial_is_the_product_of_the_primes_up_to_its_argument() {
        let first: Vec<_> = (1..=11).map(|n| value("primorial(n)", f64::from(n)).unwrap()).collect();
        assert_eq!(first, [1.0, 2.0, 6.0, 6.0, 30.0, 30.0, 210.0, 210.0, 210.0, 210.0, 2310.0]);
        assert_eq!(value("primorial(n)", 29.0), Some(6_469_693_230.0));
        assert_eq!(digits("primorial(n)", 100.0).as_deref(), Some("2305567963945518424753102147331756070"));
        // The primes up to 3.5.
        assert_eq!(value("primorial((n / 2))", 7.0), Some(6.0));
    }

    #[test]
    fn primorial_has_no_value_below_zero_or_past_the_size_limit() {
        assert_eq!(value("primorial((0 - n))", 1.0), None);
        assert_eq!(value("primorial((n - n))", 5.0), Some(1.0));
        assert_eq!(digits("primorial((n ** n))", 20.0), None);
        assert_eq!(digits("primorial(n)", 1_000_000.0), None);
        assert!(digits("primorial(n)", 10_000.0).is_some());
    }

    #[test]
    fn primorials_divide_exactly() {
        let formula = "(primorial(n) / primorial((n - 1)))";
        assert_eq!(value(formula, 7.0), Some(7.0));
        assert_eq!(value(formula, 8.0), Some(1.0));
        assert_eq!(value(formula, 101.0), Some(101.0));
        assert_eq!(value(formula, 9973.0), Some(9973.0));
        assert_eq!(value("(primorial(n) / primorial((n - 4)))", 100.0), Some(97.0));
    }

    #[test]
    fn sine_cosine_and_tangent_of_a_big_number_have_no_value() {
        for formula in ["sin((n ** n))", "cos((n ** n))", "tan((n ** n))", "asin((n ** n))", "acos((n ** n))"] {
            assert_eq!(digits(formula, 20.0), None, "{formula}");
        }
        assert_eq!(value("atan((n ** n))", 20.0), Some(std::f64::consts::FRAC_PI_2));
        assert_eq!(value("atan((2 ** n))", 5000.0), Some(std::f64::consts::FRAC_PI_2));
    }

    #[test]
    fn sign_operators_are_exact_on_big_numbers() {
        assert_eq!(digits("neg((n ** n))", 20.0).as_deref(), Some("-104857600000000000000000000"));
        assert_eq!(digits("abs(neg((n ** n)))", 20.0).as_deref(), Some("104857600000000000000000000"));
    }

    #[test]
    fn floor_ceiling_and_rounding_give_whole_numbers() {
        assert_eq!(value("floor((n / 2))", 7.0), Some(3.0));
        assert_eq!(value("ceil((n / 2))", 7.0), Some(4.0));
        assert_eq!(value("floor((n / 2))", -7.0), Some(-4.0));
        assert_eq!(value("ceil((n / 2))", -7.0), Some(-3.0));
        // A half goes to the even neighbour: 3.5 to 4, 2.5 to 2.
        assert_eq!(value("round((n / 2))", 7.0), Some(4.0));
        assert_eq!(value("round((n / 2))", 5.0), Some(2.0));
        assert_eq!(value("floor((n * pi))", 100.0), Some(314.0));
        assert_eq!(digits("floor((n ** n))", 20.0).as_deref(), Some("104857600000000000000000000"));
    }

    #[test]
    fn whole_square_root_is_the_floor_of_the_root() {
        let first: Vec<_> = (1..=10).map(|n| value("isqrt(n)", f64::from(n)).unwrap()).collect();
        assert_eq!(first, [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0]);
        assert_eq!(value("isqrt((0 - n))", 1.0), None);
        // 20^20 is the square of 20^10.
        assert_eq!(value("isqrt((n ** n))", 20.0), Some(10_240_000_000_000.0));
        // The primes up to the root of 30.
        assert_eq!(value("primorial(isqrt(n))", 30.0), Some(30.0));
    }

    #[test]
    fn remainder_and_whole_quotient_round_towards_minus_infinity() {
        assert_eq!(value("(n % 6)", 23.0), Some(5.0));
        assert_eq!(value("(n // 6)", 23.0), Some(3.0));
        assert_eq!(value("((0 - n) % 6)", 23.0), Some(1.0));
        assert_eq!(value("((0 - n) // 6)", 23.0), Some(-4.0));
        assert_eq!(value("(n % (n - 5))", 5.0), None);
        assert_eq!(value("(n // (n - 5))", 5.0), None);
        assert_eq!(value("(primorial(n) % n)", 8.0), Some(2.0));
        assert_eq!(value("(primorial(n) // n)", 7.0), Some(30.0));
    }

    #[test]
    fn remainder_and_whole_quotient_are_exact_on_big_numbers() {
        // 2^64 + 5 = 18446744073709551621.
        assert_eq!(value("(((2 ** n) + 5) % 1000)", 64.0), Some(621.0));
        assert_eq!(digits("((2 ** n) // 1000)", 64.0).as_deref(), Some("18446744073709551"));
        // The primorial of 100 ends in ...756070.
        assert_eq!(value("(primorial(n) % (n * n))", 100.0), Some(6070.0));
    }

    #[test]
    fn greatest_common_divisor_needs_whole_numbers() {
        assert_eq!(value("gcd(n, 30)", 12.0), Some(6.0));
        assert_eq!(value("gcd(n, 30)", 7.0), Some(1.0));
        // 100^2 = 2^4 * 5^4 and 49^2 = 7^4.
        assert_eq!(value("gcd(primorial(n), (n * n))", 100.0), Some(10.0));
        assert_eq!(value("gcd(primorial(n), (n * n))", 49.0), Some(7.0));
        assert_eq!(value("gcd((n / 2), 3)", 5.0), None);
    }

    #[test]
    fn inverse_modulo_exists_for_numbers_sharing_no_factor() {
        assert_eq!(value("modinv(n, 7)", 3.0), Some(5.0));
        assert_eq!(value("modinv(n, 7)", 14.0), None);
        // 7 * 13 = 3 * 30 + 1.
        assert_eq!(value("modinv((n + 1), primorial(n))", 6.0), Some(13.0));
        assert_eq!(value("modinv((n + 1), primorial(n))", 5.0), None);
        assert_eq!(value("modinv(n, (n - n))", 5.0), None);
        assert_eq!(value("modinv((n / 2), 7)", 5.0), None);
    }

    #[test]
    fn smaller_and_larger_of_two_values() {
        assert_eq!(value("min(n, 5)", 3.0), Some(3.0));
        assert_eq!(value("min(n, 5)", 9.0), Some(5.0));
        assert_eq!(value("max(n, 5)", 3.0), Some(5.0));
        assert_eq!(value("max(n, 5)", 9.0), Some(9.0));
        assert_eq!(value("min((n / 2), (n / 3))", -6.0), Some(-3.0));
        assert_eq!(value("min(n, (2 ** n))", 70.0), Some(70.0));
        assert_eq!(digits("max(n, (2 ** n))", 70.0).as_deref(), Some("1180591620717411303424"));
    }

    #[test]
    fn a_comparison_is_one_where_it_holds_and_zero_where_it_does_not() {
        assert_eq!(value("(n < 5)", 4.0), Some(1.0));
        assert_eq!(value("(n < 5)", 5.0), Some(0.0));
        assert_eq!(value("(n <= 5)", 5.0), Some(1.0));
        assert_eq!(value("(n <= 5)", 6.0), Some(0.0));
        assert_eq!(value("(n == 5)", 5.0), Some(1.0));
        assert_eq!(value("(n == 5)", 4.0), Some(0.0));
        assert_eq!(value("(n < (2 ** n))", 70.0), Some(1.0));
        assert_eq!(value("((2 ** n) == (4 ** (n / 2)))", 70.0), Some(1.0));
        assert_eq!(value("((2 ** n) == ((4 ** (n / 2)) + 1))", 70.0), Some(0.0));
        // A third of 7, times 3, is 7 to within the tolerance.
        assert_eq!(value("(((n / 3) * 3) == n)", 7.0), Some(1.0));
    }

    #[test]
    fn a_comparison_of_something_with_no_value_has_no_value() {
        assert_eq!(value("((n / (n - 3)) < n)", 3.0), None);
        assert_eq!(value("(n == (n / (n - 3)))", 3.0), None);
    }

    #[test]
    fn comparisons_select_between_cases() {
        // n + 1 below 3, and 2n - 1 from 3 on: 2, 3, 5, 7, 9.
        let formula = "(((n < 3) * (n + 1)) + ((3 <= n) * ((2 * n) - 1)))";
        let values: Vec<_> = (1..=5).map(|n| value(formula, f64::from(n)).unwrap()).collect();
        assert_eq!(values, [2.0, 3.0, 5.0, 7.0, 9.0]);
    }

    #[test]
    fn a_choice_takes_the_first_case_where_its_condition_is_not_zero() {
        assert_eq!(value("if((n < 5), (n + 1), (n * 2))", 4.0), Some(5.0));
        assert_eq!(value("if((n < 5), (n + 1), (n * 2))", 5.0), Some(10.0));
        // Anything but zero counts: a remainder, a negative number, a fraction, a big number.
        assert_eq!(value("if((n % 3), 1, 2)", 7.0), Some(1.0));
        assert_eq!(value("if((n % 3), 1, 2)", 9.0), Some(2.0));
        assert_eq!(value("if((0 - n), 1, 2)", 9.0), Some(1.0));
        assert_eq!(value("if((n / 2), 1, 2)", 1.0), Some(1.0));
        assert_eq!(value("if((n ** n), 1, 2)", 20.0), Some(1.0));
        assert_eq!(value("if((n - n), 1, 2)", 20.0), Some(2.0));
    }

    #[test]
    fn a_choice_needs_a_value_only_from_the_case_it_takes() {
        // n / (n - 3) has no value at 3.
        assert_eq!(value("if((n == 3), n, (n / (n - 3)))", 3.0), Some(3.0));
        assert_eq!(value("if((n == 3), n, (n / (n - 3)))", 4.0), Some(4.0));
        assert_eq!(value("if((n == 3), (n / (n - 3)), n)", 3.0), None);
        assert_eq!(value("if((n == 3), (n / (n - 3)), n)", 4.0), Some(4.0));
        // 10,000 ** 10,000 is past the size limit.
        assert_eq!(value("if((n < 100), (n ** n), n)", 10_000.0), Some(10_000.0));
    }

    #[test]
    fn a_choice_whose_condition_has_no_value_has_no_value() {
        assert_eq!(value("if((n / (n - 3)), 1, 2)", 3.0), None);
        assert_eq!(value("if((n / (n - 3)), 1, 2)", 4.0), Some(1.0));
    }

    #[test]
    fn choices_nest_into_a_table_of_cases() {
        // 2 at 1, 3 at 2, and 2n - 1 from 3 on.
        let formula = "if((n == 1), 2, if((n == 2), 3, ((2 * n) - 1)))";
        let values: Vec<_> = (1..=5).map(|n| value(formula, f64::from(n)).unwrap()).collect();
        assert_eq!(values, [2.0, 3.0, 5.0, 7.0, 9.0]);
    }

    #[test]
    fn literals_past_the_float_limit_are_whole_numbers() {
        assert_eq!(digits("(n + 1e+20)", 1.0).as_deref(), Some("100000000000000000001"));
        assert_eq!(digits("(n + 9007199254740992)", 1.0).as_deref(), Some("9007199254740993"));
    }
}
