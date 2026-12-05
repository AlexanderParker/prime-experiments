//! Read an expression back from its text form.
//!
//! Accepts everything the tree printer writes. Unlike the Python parser it also reads
//! negative and exponent-form literals, and logarithms whose base is itself a logarithm.

use std::fmt;

use crate::ast::{BinaryOp, ConstValue, NamedConst, Node, UnaryOp};

/// Deepest nesting accepted; far beyond anything the search produces.
const MAX_NESTING: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct ParseError {
    pub message: String,
    /// Byte offset in the input where reading stopped.
    pub position: usize,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at position {}", self.message, self.position)
    }
}

impl std::error::Error for ParseError {}

pub fn parse_expression(text: &str) -> Result<Node, ParseError> {
    let mut parser = Parser { text, position: 0 };
    let node = parser.expression(0)?;
    parser.skip_spaces();
    if parser.position != text.len() {
        return Err(parser.error("unexpected text after the expression"));
    }
    Ok(node)
}

struct Parser<'a> {
    text: &'a str,
    position: usize,
}

impl Parser<'_> {
    fn error(&self, message: &str) -> ParseError {
        ParseError { message: message.to_string(), position: self.position }
    }

    fn rest(&self) -> &str {
        &self.text[self.position..]
    }

    fn skip_spaces(&mut self) {
        let rest = self.rest();
        self.position += rest.len() - rest.trim_start().len();
    }

    fn eat(&mut self, token: &str) -> bool {
        if self.rest().starts_with(token) {
            self.position += token.len();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, token: &str) -> Result<(), ParseError> {
        self.skip_spaces();
        if self.eat(token) { Ok(()) } else { Err(self.error(&format!("expected `{token}`"))) }
    }

    fn expression(&mut self, nesting: usize) -> Result<Node, ParseError> {
        if nesting > MAX_NESTING {
            return Err(self.error("expression nested too deeply"));
        }
        self.skip_spaces();

        if self.eat("(") {
            let left = self.expression(nesting + 1)?;
            let op = self.infix_operator()?;
            let right = self.expression(nesting + 1)?;
            self.expect(")")?;
            return Ok(Node::binary(op, left, right));
        }
        if self.eat("log_{") {
            let base = self.expression(nesting + 1)?;
            self.expect("}")?;
            self.expect("(")?;
            let value = self.expression(nesting + 1)?;
            self.expect(")")?;
            return Ok(Node::binary(BinaryOp::Logbase, value, base));
        }

        let word_length =
            self.rest().find(|c: char| !(c.is_ascii_alphabetic() || c == '_')).unwrap_or(self.rest().len());
        if word_length > 0 {
            let word = &self.rest()[..word_length];
            if self.rest()[word_length..].starts_with('(') {
                if word == "if" {
                    self.position += word_length + 1;
                    let condition = self.expression(nesting + 1)?;
                    self.expect(",")?;
                    let then = self.expression(nesting + 1)?;
                    self.expect(",")?;
                    let otherwise = self.expression(nesting + 1)?;
                    self.expect(")")?;
                    return Ok(Node::if_else(condition, then, otherwise));
                }
                if let Some(op) = UnaryOp::from_name(word) {
                    self.position += word_length + 1;
                    let child = self.expression(nesting + 1)?;
                    self.expect(")")?;
                    return Ok(Node::unary(op, child));
                }
                let op = BinaryOp::from_name(word)
                    .filter(|op| op.is_function_form())
                    .ok_or_else(|| self.error("unknown function"))?;
                self.position += word_length + 1;
                let left = self.expression(nesting + 1)?;
                self.expect(",")?;
                let right = self.expression(nesting + 1)?;
                self.expect(")")?;
                return Ok(Node::binary(op, left, right));
            }
            if word == "n" {
                self.position += word_length;
                return Ok(Node::Var);
            }
            if let Some(constant) = NamedConst::from_name(word) {
                self.position += word_length;
                return Ok(Node::Named(constant));
            }
        }
        self.number()
    }

    fn infix_operator(&mut self) -> Result<BinaryOp, ParseError> {
        self.skip_spaces();
        for op in BinaryOp::INFIX {
            if self.eat(op.name()) {
                return Ok(op);
            }
        }
        Err(self.error("expected an operator"))
    }

    fn number(&mut self) -> Result<Node, ParseError> {
        let rest = self.rest();
        let bytes = rest.as_bytes();
        let mut end = 0;
        if matches!(bytes.first(), Some(b'+' | b'-')) {
            end += 1;
        }
        let digits_start = end;
        let starts_numeric = matches!(bytes.get(digits_start), Some(b'0'..=b'9' | b'.'));
        while end < bytes.len() {
            let byte = bytes[end];
            // The sign inside `1e-05`, as opposed to an operator after a word.
            let exponent_sign = matches!(byte, b'+' | b'-')
                && starts_numeric
                && end > digits_start
                && matches!(bytes[end - 1], b'e' | b'E');
            if byte.is_ascii_alphanumeric() || byte == b'.' || exponent_sign {
                end += 1;
            } else {
                break;
            }
        }
        let literal = &rest[..end];
        let value = if let Ok(value) = literal.parse::<i64>() {
            ConstValue::Int(value)
        } else if let Ok(value) = literal.parse::<f64>() {
            ConstValue::Float(value)
        } else {
            return Err(self.error("expected a number, `n`, a constant or a function"));
        };
        self.position += end;
        Ok(Node::Const(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_recorded_best_seed() {
        let node = parse_expression("(1 - neg(n))").unwrap();
        let expected =
            Node::binary(BinaryOp::Sub, Node::Const(ConstValue::Int(1)), Node::unary(UnaryOp::Neg, Node::Var));
        assert_eq!(node, expected);
    }

    #[test]
    fn reads_a_logarithm_whose_base_is_a_logarithm() {
        let text = "log_{log_{e}(n)}((n * n))";
        let node = parse_expression(text).unwrap();
        assert_eq!(node.to_string(), text);
    }

    #[test]
    fn reads_primorial() {
        let text = "(primorial(n) / primorial((n - 1)))";
        let node = parse_expression(text).unwrap();
        assert_eq!(node.to_string(), text);
        assert_eq!(parse_expression("primorial(n)").unwrap(), Node::unary(UnaryOp::Primorial, Node::Var));
    }

    #[test]
    fn reads_the_whole_number_functions() {
        for text in [
            "floor((n / pi))",
            "ceil((n / pi))",
            "round((n / pi))",
            "isqrt(n)",
            "gcd(n, primorial(isqrt(n)))",
            "min(n, isqrt(n))",
            "max(isqrt(n), n)",
            "modinv(n, primorial(n))",
            "gcd(min(n, pi), max(nroot(n, 2), log_{2}(n)))",
        ] {
            let node = parse_expression(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(node.to_string(), text);
        }
        let operands = (Node::Var, Node::Named(NamedConst::Pi));
        assert_eq!(parse_expression("gcd(n, pi)").unwrap(), Node::binary(BinaryOp::Gcd, operands.0, operands.1));
        assert_eq!(parse_expression("isqrt(n)").unwrap(), Node::unary(UnaryOp::Isqrt, Node::Var));
    }

    #[test]
    fn reads_the_operators_written_between_their_operands() {
        let cases = [
            ("(n % pi)", BinaryOp::Mod),
            ("(n // pi)", BinaryOp::FloorDiv),
            ("(n / pi)", BinaryOp::Div),
            ("(n < pi)", BinaryOp::Lt),
            ("(n <= pi)", BinaryOp::Le),
            ("(n == pi)", BinaryOp::Eq),
            ("(n ** pi)", BinaryOp::Pow),
            ("(n * pi)", BinaryOp::Mul),
        ];
        for (text, op) in cases {
            let node = parse_expression(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(node, Node::binary(op, Node::Var, Node::Named(NamedConst::Pi)), "{text}");
            assert_eq!(node.to_string(), text);
        }
        assert_eq!(parse_expression("(n < -3)").unwrap().to_string(), "(n < -3)");
        assert_eq!(parse_expression("((n % 6) == (n // 6))").unwrap().to_string(), "((n % 6) == (n // 6))");
    }

    #[test]
    fn reads_the_choice_between_two_cases() {
        let node = parse_expression("if((n < pi), n, e)").unwrap();
        let condition = Node::binary(BinaryOp::Lt, Node::Var, Node::Named(NamedConst::Pi));
        assert_eq!(node, Node::if_else(condition, Node::Var, Node::Named(NamedConst::E)));
        for text in [
            "if((n < pi), n, e)",
            "if(n, 1, 2.5)",
            "(n + if((n % isqrt(n)), isqrt(n), if((n == primorial(n)), n, pi)))",
            "floor(if(gcd(n, pi), nroot(n, 2), log_{2}(n)))",
        ] {
            let node = parse_expression(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(node.to_string(), text);
        }
        assert_eq!(parse_expression(" if( n ,n , pi ) ").unwrap().to_string(), "if(n, n, pi)");
    }

    #[test]
    fn rejects_a_choice_without_its_three_parts() {
        for text in ["if(n)", "if(n, n)", "if(n, n, n, n)", "if n, n, n", "if(n, n, n", "(n if n)", "if"] {
            assert!(parse_expression(text).is_err(), "{text:?} should not parse");
        }
    }

    #[test]
    fn rejects_half_written_whole_number_operators() {
        for text in
            ["gcd(n)", "min(n, n, n)", "(n = n)", "(n => n)", "(n > n)", "logbase(n, n)", "floor(n, n)", "(n %% n)"]
        {
            assert!(parse_expression(text).is_err(), "{text:?} should not parse");
        }
    }

    #[test]
    fn reads_negative_and_exponent_literals() {
        for text in ["(-3 - n)", "(n * -3)", "(1e-05 / n)", "(n * 1e+16)", "(n + 2.5)"] {
            let node = parse_expression(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(node.to_string(), text);
        }
    }

    #[test]
    fn rejects_text_that_is_not_an_expression() {
        for text in ["", "(n +", "(n + n) extra", "foo(n)", "(n ? n)", "log_{n}", "nroot(n)", "m"] {
            assert!(parse_expression(text).is_err(), "{text:?} should not parse");
        }
    }

    #[test]
    fn reports_where_reading_stopped() {
        let error = parse_expression("(n + bogus)").unwrap_err();
        assert_eq!(error.position, 5);
    }
}
