//! Shared test helpers: the golden files written by `tests/golden/make_golden.py`.
#![allow(dead_code)]

use ga5::ast::{BinaryOp, ConstValue, NamedConst, Node, UnaryOp};

pub const TREES: &str = include_str!("../golden/trees.tsv");
pub const FLOATS: &str = include_str!("../golden/floats.tsv");

/// One row of `trees.tsv`: a tree and what the Python original says about it.
pub struct GoldenTree {
    pub line: usize,
    pub sexpr: String,
    pub node: Node,
    pub text: String,
    /// What Python's own text parser made of `text`; `None` where it gave up.
    pub reparsed: Option<Node>,
    pub trivial: bool,
    pub patterns: bool,
    pub depth: usize,
    pub nodes: usize,
    pub named: usize,
    pub ints: usize,
    pub valid_ints: bool,
    pub has_var: bool,
    pub fitness: f64,
    pub matches: usize,
    pub complexity: usize,
    pub match_score: f64,
    /// Values at n = 1..=20 and n = 1000.
    pub values: Vec<Option<f64>>,
}

pub fn value_points() -> Vec<f64> {
    let mut points: Vec<f64> = (1..=20).map(f64::from).collect();
    points.push(1000.0);
    points
}

pub fn golden_trees() -> Vec<GoldenTree> {
    TREES
        .lines()
        .enumerate()
        .skip(1)
        .filter(|(_, line)| !line.is_empty())
        .map(|(index, line)| {
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f.len(), 16, "line {} has {} fields", index + 1, f.len());
            GoldenTree {
                line: index + 1,
                sexpr: f[0].to_string(),
                node: parse_sexpr(f[0]),
                text: f[1].to_string(),
                reparsed: (f[2] != "FAIL").then(|| parse_sexpr(f[2])),
                trivial: f[3] == "1",
                patterns: f[4] == "1",
                depth: f[5].parse().unwrap(),
                nodes: f[6].parse().unwrap(),
                named: f[7].parse().unwrap(),
                ints: f[8].parse().unwrap(),
                valid_ints: f[9] == "1",
                has_var: f[10] == "1",
                fitness: f[11].parse().unwrap(),
                matches: f[12].parse().unwrap(),
                complexity: f[13].parse().unwrap(),
                match_score: f[14].parse().unwrap(),
                values: f[15].split(' ').map(|v| (v != "None").then(|| v.parse().unwrap())).collect(),
            }
        })
        .collect()
}

/// Parse the golden file's prefix form: `n`, `(c 1.5)`, `(k pi)`, `(i 3)`, `(sin X)`, `(+ X Y)`.
pub fn parse_sexpr(text: &str) -> Node {
    let padded = text.replace('(', " ( ").replace(')', " ) ");
    let tokens: Vec<&str> = padded.split_whitespace().collect();
    let mut position = 0;
    let node = sexpr_node(&tokens, &mut position);
    assert_eq!(position, tokens.len(), "trailing tokens in {text}");
    node
}

fn sexpr_node(tokens: &[&str], position: &mut usize) -> Node {
    let token = tokens[*position];
    *position += 1;
    if token == "n" {
        return Node::Var;
    }
    assert_eq!(token, "(", "unexpected token {token}");
    let head = tokens[*position];
    *position += 1;
    let node = match head {
        "c" => {
            let raw = tokens[*position];
            *position += 1;
            match raw.parse::<i64>() {
                Ok(value) => Node::Const(ConstValue::Int(value)),
                Err(_) => Node::Const(ConstValue::Float(raw.parse().unwrap())),
            }
        }
        "k" => {
            let raw = tokens[*position];
            *position += 1;
            Node::Named(NamedConst::from_name(raw).unwrap())
        }
        "i" => {
            let raw = tokens[*position];
            *position += 1;
            Node::Int(raw.parse().unwrap())
        }
        name => {
            if let Some(op) = UnaryOp::from_name(name) {
                Node::unary(op, sexpr_node(tokens, position))
            } else {
                let op = BinaryOp::from_name(name).unwrap_or_else(|| panic!("unknown op {name}"));
                let left = sexpr_node(tokens, position);
                let right = sexpr_node(tokens, position);
                Node::binary(op, left, right)
            }
        }
    };
    assert_eq!(tokens[*position], ")");
    *position += 1;
    node
}

/// The tree as it comes back from text: integer constants print as plain numbers, so they
/// return as ordinary constants.
pub fn after_text_round_trip(node: &Node) -> Node {
    match node {
        Node::Int(value) => Node::Const(ConstValue::Int(*value)),
        Node::Unary(op, child) => Node::unary(*op, after_text_round_trip(child)),
        Node::Binary(op, left, right) => Node::binary(*op, after_text_round_trip(left), after_text_round_trip(right)),
        Node::If(condition, then, otherwise) => Node::if_else(
            after_text_round_trip(condition),
            after_text_round_trip(then),
            after_text_round_trip(otherwise),
        ),
        leaf => leaf.clone(),
    }
}

/// Fail with the first few mismatches listed.
pub fn assert_no_mismatches(what: &str, mismatches: Vec<String>) {
    assert!(
        mismatches.is_empty(),
        "{} {what} mismatches, first {}:\n{}",
        mismatches.len(),
        mismatches.len().min(8),
        mismatches.iter().take(8).cloned().collect::<Vec<_>>().join("\n")
    );
}
