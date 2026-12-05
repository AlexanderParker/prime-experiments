//! Structural filters: shapes the search must not be rewarded for.
//!
//! Ported rule by rule from `is_trivial_solution` and `has_constant_generating_patterns` in
//! `evolve.py`. A tree caught by either filter gets infinite fitness.
//!
//! The operators the original does not have (primorial and the whole-number operators) get
//! rules in the same spirit: an operand without `n`, an operator applied to what it cannot
//! change, a bounded function rounded to one of a few small numbers. These rules take the
//! direct shapes only. A comparison between two functions of `n` can still be 1 at every n.
//!
//! A choice, `if(c, x, y)`, is caught when it takes the same case at every n by its shape: a
//! condition without `n`, a condition that is never zero, or two cases that are the same.

use crate::ast::{BinaryOp, NamedConst, Node, UnaryOp};

fn is_var(node: &Node) -> bool {
    matches!(node, Node::Var)
}

fn named(node: &Node) -> Option<NamedConst> {
    match node {
        Node::Named(constant) => Some(*constant),
        _ => None,
    }
}

fn is_named(node: &Node) -> bool {
    named(node).is_some()
}

fn is_pi(node: &Node) -> bool {
    named(node) == Some(NamedConst::Pi)
}

/// The operand, if `node` is this unary operator.
fn un(node: &Node, op: UnaryOp) -> Option<&Node> {
    match node {
        Node::Unary(found, child) if *found == op => Some(&**child),
        _ => None,
    }
}

/// The operands, if `node` is this binary operator.
fn bin(node: &Node, op: BinaryOp) -> Option<(&Node, &Node)> {
    match node {
        Node::Binary(found, left, right) if *found == op => Some((&**left, &**right)),
        _ => None,
    }
}

/// `node` is `n op n`.
fn var_pair(node: &Node, op: BinaryOp) -> bool {
    bin(node, op).is_some_and(|(a, b)| is_var(a) && is_var(b))
}

/// `node` is `neg(n)`.
fn neg_var(node: &Node) -> bool {
    un(node, UnaryOp::Neg).is_some_and(is_var)
}

/// Constant, `n + 1`, `n + n`, or `n*n + n`.
pub fn is_trivial_solution(node: &Node) -> bool {
    if !node.has_variable() {
        return true;
    }
    let Some((left, right)) = bin(node, BinaryOp::Add) else {
        return false;
    };
    let is_one = |x: &Node| match x {
        Node::Int(value) => *value == 1,
        Node::Const(value) => value.as_f64() == 1.0,
        _ => false,
    };
    (is_var(left) && is_one(right))
        || (is_var(right) && is_one(left))
        || (is_var(left) && is_var(right))
        || (var_pair(left, BinaryOp::Mul) && is_var(right))
        || (var_pair(right, BinaryOp::Mul) && is_var(left))
}

/// True when any node of the tree is a shape that collapses to a constant, to `n`, or to a
/// small multiple of `n` (for example `x / x`, `n - neg(n)`, `cos(pi * (n + n))`), or that
/// applies an operator to constants only.
pub fn has_constant_generating_patterns(node: &Node) -> bool {
    match node {
        Node::Unary(op, child) => unary_pattern(*op, child) || has_constant_generating_patterns(child),
        Node::Binary(op, left, right) => {
            binary_pattern(*op, left, right)
                || has_constant_generating_patterns(left)
                || has_constant_generating_patterns(right)
        }
        Node::If(condition, then, otherwise) => {
            choice_pattern(condition, then, otherwise)
                || [condition, then, otherwise].into_iter().any(|part| has_constant_generating_patterns(part))
        }
        _ => false,
    }
}

/// A choice that takes the same case at every n: its condition has no `n`, or is never zero,
/// or both cases are the same.
fn choice_pattern(condition: &Node, then: &Node, otherwise: &Node) -> bool {
    !condition.has_variable() || is_never_zero(condition) || then == otherwise
}

/// A shape that is a whole number other than zero at every n from 1 on, wherever it has a
/// value. Not every such shape: sums and differences count as possibly zero.
fn is_never_zero(node: &Node) -> bool {
    match node {
        Node::Var | Node::Unary(UnaryOp::Primorial, _) => true,
        // The whole square root of a whole number from 1 up is at least 1.
        Node::Unary(UnaryOp::Neg | UnaryOp::Isqrt, child) => is_never_zero(child),
        Node::Binary(BinaryOp::Mul, left, right) => is_never_zero(left) && is_never_zero(right),
        // The greatest common divisor is zero only when both operands are.
        Node::Binary(BinaryOp::Gcd, left, right) => is_never_zero(left) || is_never_zero(right),
        _ => false,
    }
}

fn unary_pattern(op: UnaryOp, child: &Node) -> bool {
    use BinaryOp::{Add, Mul, Sub};
    match op {
        // abs is rejected outright.
        UnaryOp::Abs => true,
        UnaryOp::Neg => {
            // neg(neg(x))
            un(child, UnaryOp::Neg).is_some()
                // neg(neg(n) - n) = 2n
                || bin(child, Sub).is_some_and(|(a, b)| neg_var(a) && is_var(b))
                // neg(neg(n) + neg(n)) = 2n
                || bin(child, Add).is_some_and(|(a, b)| neg_var(a) && neg_var(b))
                // neg(n * n)
                || var_pair(child, Mul)
                || !child.has_variable()
        }
        UnaryOp::Sin => un(child, UnaryOp::Asin).is_some() || !child.has_variable(),
        UnaryOp::Tan => un(child, UnaryOp::Atan).is_some() || !child.has_variable(),
        UnaryOp::Cos => {
            // cos(sin(n * pi)) and cos(tan(n * pi)) are cos(0) = 1 for whole n.
            let var_times_pi =
                |x: &Node| bin(x, Mul).is_some_and(|(a, b)| (is_var(a) && is_pi(b)) || (is_var(b) && is_pi(a)));
            un(child, UnaryOp::Acos).is_some()
                || un(child, UnaryOp::Sin).is_some_and(var_times_pi)
                || un(child, UnaryOp::Tan).is_some_and(var_times_pi)
                // cos(pi * (n + n)) = 1
                || bin(child, Mul)
                    .is_some_and(|(a, b)| (is_pi(a) && var_pair(b, Add)) || (is_pi(b) && var_pair(a, Add)))
                || !child.has_variable()
        }
        UnaryOp::Asin => {
            // asin(neg(sin(x))) = -x
            un(child, UnaryOp::Neg).is_some_and(|x| un(x, UnaryOp::Sin).is_some())
                || un(child, UnaryOp::Sin).is_some()
                || !child.has_variable()
        }
        UnaryOp::Acos => un(child, UnaryOp::Cos).is_some() || !child.has_variable(),
        UnaryOp::Atan => un(child, UnaryOp::Tan).is_some() || !child.has_variable(),
        // The primorial of a bounded function is one of 1, 2 and 6: its argument stays below 4.
        UnaryOp::Primorial => is_bounded(child) || !child.has_variable(),
        // Rounding what is already whole changes nothing; rounding a bounded function gives
        // one of a few small numbers.
        UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round => {
            is_whole(child) || is_bounded(child) || !child.has_variable()
        }
        UnaryOp::Isqrt => {
            // isqrt(x * x) = x, or its negative
            bin(child, Mul).is_some_and(|(a, b)| a == b) || is_bounded(child) || !child.has_variable()
        }
    }
}

/// `node` is sine, cosine or one of the three inverses, of anything: its value stays within
/// fixed bounds.
fn is_bounded(node: &Node) -> bool {
    matches!(node, Node::Unary(op, _) if op.is_bounded())
}

/// A shape whose value is a whole number at every whole n. Not every such shape: a quotient
/// or a power counts as a possible fraction.
fn is_whole(node: &Node) -> bool {
    use BinaryOp::*;
    match node {
        Node::Var | Node::Int(_) => true,
        Node::Const(value) => value.as_f64().fract() == 0.0,
        Node::Named(_) => false,
        Node::Unary(op, child) => {
            op.is_whole_valued() || (matches!(op, UnaryOp::Abs | UnaryOp::Neg) && is_whole(child))
        }
        Node::Binary(op, left, right) => match op {
            FloorDiv | Gcd | Modinv | Lt | Le | Eq => true,
            Add | Sub | Mul | Mod | Min | Max => is_whole(left) && is_whole(right),
            Div | Pow | Nroot | Logbase => false,
        },
        Node::If(_, then, otherwise) => is_whole(then) && is_whole(otherwise),
    }
}

fn binary_pattern(op: BinaryOp, left: &Node, right: &Node) -> bool {
    match op {
        BinaryOp::Add => add_pattern(left, right),
        BinaryOp::Sub => sub_pattern(left, right),
        BinaryOp::Mul => mul_pattern(left, right),
        BinaryOp::Div => div_pattern(left, right),
        BinaryOp::Pow | BinaryOp::Nroot => !left.has_variable() || !right.has_variable(),
        BinaryOp::Logbase => log_pattern(left, right),
        BinaryOp::Mod
        | BinaryOp::FloorDiv
        | BinaryOp::Gcd
        | BinaryOp::Min
        | BinaryOp::Max
        | BinaryOp::Modinv
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Eq => whole_number_pattern(left, right),
    }
}

/// The rule for the two-operand operators the original does not have: remainder, whole
/// quotient, greatest common divisor, smaller, larger, inverse modulo and the comparisons.
fn whole_number_pattern(left: &Node, right: &Node) -> bool {
    use BinaryOp::{Add, Mul};
    // n against n + n, n * n or neg(n): a constant, n or twice n from n = 2 on, whichever the
    // operator. So is x against x.
    let var_and_its_kin = |a: &Node, b: &Node| is_var(a) && (var_pair(b, Add) || var_pair(b, Mul) || neg_var(b));
    left == right
        || var_and_its_kin(left, right)
        || var_and_its_kin(right, left)
        // As for powers, roots and logarithms: an operand without n is turned away.
        || !left.has_variable()
        || !right.has_variable()
}

fn add_pattern(left: &Node, right: &Node) -> bool {
    use BinaryOp::{Add, Div, Mul, Sub};
    // (n + n) - n
    let two_n_minus_n = |x: &Node| bin(x, Sub).is_some_and(|(a, b)| var_pair(a, Add) && is_var(b));
    // (n * n) / n
    let square_over_n = |x: &Node| bin(x, Div).is_some_and(|(a, b)| var_pair(a, Mul) && is_var(b));

    // n + neg(n) = 0
    (is_var(left) && neg_var(right))
        || (is_var(right) && neg_var(left))
        // n + ((n + n) - n) = 2n
        || (is_var(left) && two_n_minus_n(right))
        || (is_var(right) && two_n_minus_n(left))
        // n + ((n * n) / n) = 2n
        || (is_var(left) && square_over_n(right))
        || (is_var(right) && square_over_n(left))
}

fn sub_pattern(left: &Node, right: &Node) -> bool {
    use BinaryOp::{Add, Div, Mul, Sub};
    if left == right {
        return true;
    }
    if is_var(left) {
        if let Some(x) = un(right, UnaryOp::Neg) {
            // n - neg(n) = 2n;  n - neg(n * n) = n + n^2
            if is_var(x) || var_pair(x, Mul) {
                return true;
            }
        }
        // n - (n + n) = -n
        if var_pair(right, Add) {
            return true;
        }
        // n - sin(pi / n) ~ n + 1
        if let Some((a, b)) = un(right, UnaryOp::Sin).and_then(|x| bin(x, Div))
            && ((is_pi(a) && is_var(b)) || (is_pi(b) && is_var(a)))
        {
            return true;
        }
        // n - cos((pi + n) - n) = n - cos(pi) = n + 1
        if let Some((a, b)) = un(right, UnaryOp::Cos).and_then(|x| bin(x, Sub))
            && let Some((p, q)) = bin(a, Add)
            && is_var(b)
            && ((is_pi(p) && is_var(q)) || (is_pi(q) && is_var(p)))
        {
            return true;
        }
        // n - (neg(f(n)) / f(n)) = n + 1, for any function f but abs and neg
        if let Some((a, b)) = bin(right, Div)
            && let (Some(Node::Unary(top, x)), Node::Unary(bottom, y)) = (un(a, UnaryOp::Neg), b)
            && !matches!(bottom, UnaryOp::Abs | UnaryOp::Neg)
            && top == bottom
            && is_var(x)
            && is_var(y)
        {
            return true;
        }
    }
    if let Some((a, b)) = bin(left, Add) {
        // ((n + n) + n) - n = 2n
        if is_var(right) && var_pair(a, Add) && is_var(b) {
            return true;
        }
        // (n + const * const) - const
        if is_named(right) && is_var(a) && bin(b, Mul).is_some_and(|(p, q)| is_named(p) && is_named(q)) {
            return true;
        }
    }
    // (const * const) - (const - x)
    if let Some((a, b)) = bin(left, Mul)
        && is_named(a)
        && is_named(b)
        && bin(right, Sub).is_some_and(|(c, _)| is_named(c))
    {
        return true;
    }
    false
}

fn mul_pattern(left: &Node, right: &Node) -> bool {
    use BinaryOp::Div;
    let (Some((a, b)), Some((c, d))) = (bin(left, Div), bin(right, Div)) else {
        return false;
    };
    // (k / n) * (n / k) = 1
    (is_named(a) && is_var(b) && is_var(c) && named(a) == named(d))
        // (n / k) * (k / n) = 1
        || (is_var(a) && is_named(b) && is_var(d) && named(b) == named(c))
}

fn div_pattern(left: &Node, right: &Node) -> bool {
    use BinaryOp::{Add, Div, Mul, Sub};
    // x / x = 1
    if left == right {
        return true;
    }

    // n times the constant k, either way round.
    let var_times = |x: &Node, k: NamedConst| {
        bin(x, Mul).is_some_and(|(p, q)| (is_var(p) && named(q) == Some(k)) || (named(p) == Some(k) && is_var(q)))
    };
    // n minus the constant k.
    let var_minus = |x: &Node, k: NamedConst| bin(x, Sub).is_some_and(|(p, q)| is_var(p) && named(q) == Some(k));
    // n over the constant k.
    let var_over = |x: &Node, k: NamedConst| bin(x, Div).is_some_and(|(p, q)| is_var(p) && named(q) == Some(k));
    // (n + n) - n
    let two_n_minus_n = |x: &Node| bin(x, Sub).is_some_and(|(a, b)| var_pair(a, Add) && is_var(b));
    // neg(n) or neg(neg(n))
    let negated_var = |x: &Node| un(x, UnaryOp::Neg).is_some_and(|y| is_var(y) || neg_var(y));

    if is_var(right) {
        // (n + n) / n = 2;  (n - n) / n = 0
        if var_pair(left, Add) || var_pair(left, Sub) {
            return true;
        }
        if let Some((a, b)) = bin(left, Mul) {
            // ((n + n) * n) / n;  (n * n) / n;  (n * (n + n)) / n
            if (var_pair(a, Add) && is_var(b)) || (is_var(a) && is_var(b)) || (is_var(a) && var_pair(b, Add)) {
                return true;
            }
            // (k * (n / k)) / n
            if named(a).is_some_and(|k| var_over(b, k)) {
                return true;
            }
        }
        // ((n + n) - n) / n = 1;  neg(n) / n;  neg(neg(n)) / n
        if two_n_minus_n(left) || negated_var(left) {
            return true;
        }
    }

    if let Some(k) = named(right) {
        if let Some((a, b)) = bin(left, Add) {
            // ((n * k) + k) / k = n + 1, in each arrangement
            if (named(b) == Some(k) && var_times(a, k)) || (named(a) == Some(k) && var_times(b, k)) {
                return true;
            }
        }
        // (n - (n - k)) / k = 1
        if bin(left, Sub).is_some_and(|(a, b)| is_var(a) && var_minus(b, k)) {
            return true;
        }
    }

    if is_var(left) {
        // n / ((n + n) - n) = 1;  n / neg(n);  n / neg(neg(n))
        if two_n_minus_n(right) || negated_var(right) {
            return true;
        }
        // n / (n - (n + n)) = -1
        if bin(right, Sub).is_some_and(|(a, b)| is_var(a) && var_pair(b, Add)) {
            return true;
        }
        if let Some((a, b)) = bin(right, Add) {
            // n / (n + n) = 1/2
            if is_var(a) && is_var(b) {
                return true;
            }
            // n / (k + (n - k)) = 1;  n / ((n - k) + k) = 1
            if named(a).is_some_and(|k| var_minus(b, k)) || named(b).is_some_and(|k| var_minus(a, k)) {
                return true;
            }
        }
        if let Some((a, b)) = bin(right, Mul) {
            // n / ((n / k) * k) = 1;  n / (k * (n / k)) = 1
            if named(b).is_some_and(|k| var_over(a, k)) || named(a).is_some_and(|k| var_over(b, k)) {
                return true;
            }
        }
    }

    // (n + k) / (k + n) = 1, either way round
    if let (Some((a, b)), Some((c, d))) = (bin(left, Add), bin(right, Add))
        && ((is_var(a) && is_named(b) && is_var(d) && named(b) == named(c))
            || (is_named(a) && is_var(b) && is_var(c) && named(a) == named(d)))
    {
        return true;
    }
    // (x * y) / (y * x) = 1
    if let (Some((a, b)), Some((c, d))) = (bin(left, Mul), bin(right, Mul))
        && a == d
        && b == c
    {
        return true;
    }
    false
}

fn log_pattern(value: &Node, base: &Node) -> bool {
    use BinaryOp::Mul;
    // log_x(x) = 1
    if value == base {
        return true;
    }
    if let Some((a, b)) = bin(value, Mul) {
        // log_x(x * x) = 2
        if a == base && b == base {
            return true;
        }
        // log_{k * n}(n * k) = 1, either way round
        if let Some((c, d)) = bin(base, Mul)
            && ((is_var(a) && is_named(b) && is_var(d) && named(b) == named(c))
                || (is_named(a) && is_var(b) && is_var(c) && named(a) == named(d)))
        {
            return true;
        }
    }
    !value.has_variable() || !base.has_variable()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse_expression;

    fn caught(text: &str) -> bool {
        has_constant_generating_patterns(&parse_expression(text).unwrap())
    }

    #[test]
    fn primorial_of_a_bounded_function_is_caught() {
        // The argument stays below 4, so the result is one of 1, 2 and 6.
        for text in [
            "primorial(sin(n))",
            "primorial(cos((n * n)))",
            "primorial(asin((n / pi)))",
            "primorial(acos((n / pi)))",
            "primorial(atan(n))",
            "(n + primorial(cos(n)))",
        ] {
            assert!(caught(text), "{text}");
        }
    }

    #[test]
    fn primorial_of_constants_only_is_caught() {
        assert!(caught("primorial(pi)"));
        assert!(caught("(n + primorial((e * phi)))"));
    }

    #[test]
    fn primorial_of_an_unbounded_argument_passes() {
        for text in ["primorial(n)", "primorial(tan(n))", "primorial((n * n))", "(primorial(n) / primorial((n - pi)))"]
        {
            assert!(!caught(text), "{text}");
        }
    }

    #[test]
    fn a_whole_number_function_of_constants_only_is_caught() {
        for text in ["floor(pi)", "ceil((e * phi))", "round(pi)", "isqrt((pi * pi))", "(n + floor(pi))"] {
            assert!(caught(text), "{text}");
        }
    }

    #[test]
    fn rounding_what_is_already_whole_is_caught() {
        for text in [
            "floor(n)",
            "ceil(n)",
            "round(n)",
            "floor(isqrt(n))",
            "ceil(primorial(n))",
            "round(floor((n / pi)))",
            "floor((n * n))",
            "floor((n + isqrt(n)))",
            "floor((n - primorial(n)))",
            "floor(neg(n))",
            "floor((primorial(n) // n))",
            "ceil((n % isqrt(n)))",
            "round(gcd(n, isqrt(n)))",
            "floor(modinv(n, primorial(n)))",
            "ceil(min(n, isqrt(n)))",
            "ceil(max(n, isqrt(n)))",
            "floor((n < isqrt(n)))",
            "floor((n <= isqrt(n)))",
            "floor((n == isqrt(n)))",
            "(n + floor((n * isqrt(n))))",
        ] {
            assert!(caught(text), "{text}");
        }
    }

    #[test]
    fn rounding_what_may_be_a_fraction_passes() {
        for text in [
            "floor((n / pi))",
            "ceil((n * phi))",
            "round((n / isqrt(n)))",
            "floor(tan(n))",
            "floor(min(n, (n / pi)))",
            "floor((n % (n / pi)))",
            "floor((n ** isqrt(n)))",
            "ceil(nroot(n, isqrt(n)))",
            "round(log_{isqrt(n)}(n))",
        ] {
            assert!(!caught(text), "{text}");
        }
    }

    #[test]
    fn a_whole_number_function_of_a_bounded_function_is_caught() {
        // The argument stays between -2 and 2, so the result is one of a few small numbers.
        for text in ["floor(sin(n))", "ceil(atan(n))", "round(cos((n * n)))", "isqrt(atan(n))", "floor(acos((n / pi)))"]
        {
            assert!(caught(text), "{text}");
        }
    }

    #[test]
    fn the_whole_square_root_of_a_square_is_caught() {
        assert!(caught("isqrt((n * n))"));
        assert!(caught("isqrt((primorial(n) * primorial(n)))"));
        assert!(!caught("isqrt((n * primorial(n)))"));
        assert!(!caught("isqrt(n)"));
        assert!(!caught("isqrt((n / pi))"));
    }

    /// Each two-operand whole-number operator, around a left and a right operand.
    fn two_operand_forms(left: &str, right: &str) -> [String; 9] {
        [
            format!("({left} % {right})"),
            format!("({left} // {right})"),
            format!("gcd({left}, {right})"),
            format!("min({left}, {right})"),
            format!("max({left}, {right})"),
            format!("modinv({left}, {right})"),
            format!("({left} < {right})"),
            format!("({left} <= {right})"),
            format!("({left} == {right})"),
        ]
    }

    #[test]
    fn a_two_operand_whole_number_operator_on_two_functions_of_n_passes() {
        for text in two_operand_forms("n", "isqrt(n)").into_iter().chain(two_operand_forms("primorial(n)", "(n * pi)"))
        {
            assert!(!caught(&text), "{text}");
        }
    }

    #[test]
    fn a_two_operand_whole_number_operator_with_a_constant_operand_is_caught() {
        let forms = [two_operand_forms("n", "pi"), two_operand_forms("(e * phi)", "n"), two_operand_forms("pi", "e")];
        for text in forms.into_iter().flatten() {
            assert!(caught(&text), "{text}");
        }
        assert!(caught("(n + (pi // e))"));
    }

    #[test]
    fn a_two_operand_whole_number_operator_on_equal_operands_is_caught() {
        for text in two_operand_forms("isqrt(n)", "isqrt(n)").into_iter().chain(two_operand_forms("n", "n")) {
            assert!(caught(&text), "{text}");
        }
    }

    #[test]
    fn n_against_its_double_its_square_or_its_negative_is_caught() {
        // Each is a constant, n, or twice n from n = 2 on.
        for other in ["(n + n)", "(n * n)", "neg(n)"] {
            for text in two_operand_forms("n", other).into_iter().chain(two_operand_forms(other, "n")) {
                assert!(caught(&text), "{text}");
            }
        }
        assert!(!caught("(n % (n + isqrt(n)))"));
        assert!(!caught("(isqrt(n) < (n + n))"));
    }

    #[test]
    fn a_choice_that_takes_the_same_case_at_every_n_is_caught() {
        for text in [
            // The condition has no n in it.
            "if(pi, n, isqrt(n))",
            "if((pi * e), n, isqrt(n))",
            // The condition is never zero.
            "if(n, isqrt(n), primorial(n))",
            "if(primorial(n), n, isqrt(n))",
            "if(neg(n), n, isqrt(n))",
            "if(neg(primorial(isqrt(n))), n, isqrt(n))",
            "if(isqrt(n), n, primorial(n))",
            "if((n * isqrt(n)), n, primorial(n))",
            "if(gcd(n, (n / pi)), n, primorial(n))",
            "if(gcd((n / pi), primorial(n)), n, isqrt(n))",
            // Both cases are the same.
            "if((n < isqrt(n)), primorial(n), primorial(n))",
            "(n + if((n % isqrt(n)), n, n))",
        ] {
            assert!(caught(text), "{text}");
        }
    }

    #[test]
    fn a_choice_between_two_functions_of_n_on_a_test_of_n_passes() {
        for text in [
            "if((n < isqrt(n)), n, isqrt(n))",
            "if((n % isqrt(n)), n, isqrt(n))",
            "if((n - isqrt(n)), n, isqrt(n))",
            "if(floor((n / pi)), n, primorial(n))",
            "if(isqrt((n - isqrt(n))), n, primorial(n))",
            "if((n * (n % isqrt(n))), n, primorial(n))",
            "if(gcd((n / pi), (n % isqrt(n))), n, primorial(n))",
            "if((n == isqrt(n)), pi, n)",
            "(n + if((n <= isqrt(n)), n, if((n % isqrt(n)), isqrt(n), primorial(n))))",
        ] {
            assert!(!caught(text), "{text}");
        }
    }

    #[test]
    fn a_choice_is_searched_for_shapes_in_all_three_parts() {
        assert!(caught("if((n - n), n, isqrt(n))"));
        assert!(caught("if((n < isqrt(n)), (n / n), isqrt(n))"));
        assert!(caught("if((n < isqrt(n)), isqrt(n), floor(n))"));
    }

    #[test]
    fn rounding_a_choice_between_whole_numbers_is_caught() {
        assert!(caught("floor(if((n < isqrt(n)), n, isqrt(n)))"));
        assert!(caught("round(if((n / pi), primorial(n), (n * n)))"));
        assert!(!caught("floor(if((n < isqrt(n)), n, (n / pi)))"));
        assert!(!caught("ceil(if((n < isqrt(n)), (n / pi), n))"));
    }

    #[test]
    fn a_function_over_its_own_negative_is_caught_for_primorial_as_for_the_others() {
        // n - (neg(f(n)) / f(n)) = n + 1
        assert!(caught("(n - (neg(primorial(n)) / primorial(n)))"));
        assert!(caught("(n - (neg(sin(n)) / sin(n)))"));
        assert!(!caught("(n - (neg(primorial(n)) / sin(n)))"));
    }
}
