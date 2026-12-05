//! The port against the Python original, tree by tree.
//!
//! `tests/golden/trees.tsv` holds 1,196 trees (every expression in the project's logs, plus
//! random, mutated and hand-built ones) with what `evolve.py` says about each.

mod common;

use std::collections::HashSet;

use common::{after_text_round_trip, assert_no_mismatches, golden_trees, value_points};
use ga5::ast::{BinaryOp, Node, UnaryOp};
use ga5::eval::evaluate;
use ga5::fitness::calculate_fitness;
use ga5::genetic::create_random_ast;
use ga5::parse::parse_expression;
use ga5::patterns::{has_constant_generating_patterns, is_trivial_solution};
use ga5::pyfmt::float_repr;
use ga5::value::Value;
use rand::SeedableRng;
use rand::rngs::StdRng;

#[test]
fn golden_file_is_loaded_in_full() {
    assert_eq!(golden_trees().len(), 1196);
}

#[test]
fn float_repr_matches_python_repr() {
    let mut mismatches = Vec::new();
    for line in common::FLOATS.lines().skip(1) {
        let (bits, expected) = line.split_once('\t').unwrap();
        let value = f64::from_bits(u64::from_str_radix(bits, 16).unwrap());
        let got = float_repr(value);
        if got != expected {
            mismatches.push(format!("bits {bits}: got {got}, python {expected}"));
        }
    }
    assert_no_mismatches("float repr", mismatches);
}

#[test]
fn text_form_matches_python() {
    let mut mismatches = Vec::new();
    for tree in golden_trees() {
        let got = tree.node.to_string();
        if got != tree.text {
            mismatches.push(format!("line {}: got {got}, python {}", tree.line, tree.text));
        }
    }
    assert_no_mismatches("text form", mismatches);
}

#[test]
fn parser_agrees_with_python_wherever_python_parses() {
    let mut mismatches = Vec::new();
    for tree in golden_trees() {
        let Some(expected) = &tree.reparsed else { continue };
        match parse_expression(&tree.text) {
            Ok(got) if &got == expected => {}
            other => mismatches.push(format!("line {}: {} gave {other:?}", tree.line, tree.text)),
        }
    }
    assert_no_mismatches("parser", mismatches);
}

#[test]
fn parser_reads_back_every_text_form_including_those_python_rejects() {
    let mut mismatches = Vec::new();
    for tree in golden_trees() {
        let expected = after_text_round_trip(&tree.node);
        match parse_expression(&tree.text) {
            Ok(got) if got == expected => {}
            other => mismatches.push(format!("line {}: {} gave {other:?}", tree.line, tree.text)),
        }
    }
    assert_no_mismatches("round trip", mismatches);
}

#[test]
fn random_trees_with_every_operator_of_the_search_read_back_as_written() {
    // The golden trees hold the original's operators only; these hold the port's too, all
    // that the search draws.
    let mut rng = StdRng::seed_from_u64(7);
    let mut mismatches = Vec::new();
    let (mut unary, mut binary) = (HashSet::new(), HashSet::new());
    let mut choices = 0;
    for index in 0..5000 {
        let node = create_random_ast(0, 6, &mut rng);
        choices += collect_operators(&node, &mut unary, &mut binary);
        let text = node.to_string();
        match parse_expression(&text) {
            Ok(got) if got == after_text_round_trip(&node) && got.to_string() == text => {}
            other => mismatches.push(format!("tree {index}: {text} gave {other:?}")),
        }
    }
    assert_no_mismatches("round trip of random trees", mismatches);
    assert_eq!(unary, UnaryOp::SEARCH.into_iter().collect::<HashSet<_>>());
    assert_eq!(binary, BinaryOp::SEARCH.into_iter().collect::<HashSet<_>>());
    assert!(choices > 1000, "only {choices} choices among the trees");
}

/// Note the operators of a tree, and count its choices.
fn collect_operators(node: &Node, unary: &mut HashSet<UnaryOp>, binary: &mut HashSet<BinaryOp>) -> usize {
    match node {
        Node::Unary(op, child) => {
            unary.insert(*op);
            collect_operators(child, unary, binary)
        }
        Node::Binary(op, left, right) => {
            binary.insert(*op);
            collect_operators(left, unary, binary) + collect_operators(right, unary, binary)
        }
        Node::If(condition, then, otherwise) => {
            1 + [condition, then, otherwise]
                .into_iter()
                .map(|part| collect_operators(part, unary, binary))
                .sum::<usize>()
        }
        _ => 0,
    }
}

#[test]
fn structure_counts_match_python() {
    let mut mismatches = Vec::new();
    for tree in golden_trees() {
        let got = (
            tree.node.depth(),
            tree.node.count_nodes(),
            tree.node.count_named_constants(),
            tree.node.count_int_constants(),
            tree.node.validate_int_constants(),
            tree.node.has_variable(),
        );
        let expected = (tree.depth, tree.nodes, tree.named, tree.ints, tree.valid_ints, tree.has_var);
        if got != expected {
            mismatches.push(format!("line {}: {} got {got:?}, python {expected:?}", tree.line, tree.text));
        }
    }
    assert_no_mismatches("structure", mismatches);
}

#[test]
fn trivial_filter_matches_python() {
    let mut mismatches = Vec::new();
    for tree in golden_trees() {
        let got = is_trivial_solution(&tree.node);
        if got != tree.trivial {
            mismatches.push(format!("line {}: {} got {got}, python {}", tree.line, tree.text, tree.trivial));
        }
    }
    assert_no_mismatches("trivial filter", mismatches);
}

#[test]
fn constant_pattern_filter_matches_python() {
    let mut mismatches = Vec::new();
    for tree in golden_trees() {
        let got = has_constant_generating_patterns(&tree.node);
        if got != tree.patterns {
            mismatches.push(format!("line {}: {} got {got}, python {}", tree.line, tree.text, tree.patterns));
        }
    }
    assert_no_mismatches("constant pattern filter", mismatches);
}

/// Whether `evolve.py` has no value for this tree at n because of a limit the port has
/// lifted: a result past 1e9 anywhere in the tree, or a power whose base is past 1000 or
/// whose exponent is past 100.
fn past_a_lifted_limit(node: &Node, n: f64) -> bool {
    let magnitude = |node: &Node| evaluate(node, n).map(|value| value.to_f64().abs());
    match node {
        Node::Unary(_, child) => past_a_lifted_limit(child, n) || magnitude(node).is_some_and(|size| size > 1e9),
        Node::Binary(op, left, right) => {
            past_a_lifted_limit(left, n)
                || past_a_lifted_limit(right, n)
                || magnitude(node).is_some_and(|size| size > 1e9)
                || (*op == BinaryOp::Pow
                    && (magnitude(left).is_some_and(|base| base > 1000.0)
                        || magnitude(right).is_some_and(|power| power > 100.0)))
        }
        _ => false,
    }
}

#[test]
fn evaluated_values_match_python_wherever_python_has_no_lifted_limit_in_the_way() {
    let points = value_points();
    let mut mismatches = Vec::new();
    let (mut compared, mut lifted) = (0, 0);
    for tree in golden_trees() {
        for (point, expected) in points.iter().zip(&tree.values) {
            let got = evaluate(&tree.node, *point);
            if past_a_lifted_limit(&tree.node, *point) {
                lifted += 1;
                if expected.is_some() {
                    mismatches.push(format!("line {}: {} at n={point}: python has a value", tree.line, tree.text));
                }
                continue;
            }
            compared += 1;
            if got != expected.map(Value::Float) {
                mismatches
                    .push(format!("line {}: {} at n={point} got {got:?}, python {expected:?}", tree.line, tree.text));
            }
        }
    }
    assert_no_mismatches("value", mismatches);
    assert_eq!((compared, lifted), (23_932, 1184), "values compared, and values behind a lifted limit");
}

#[test]
fn fitness_matches_python_with_the_far_check_at_ten_times_the_limit() {
    let mut mismatches = Vec::new();
    let (mut compared, mut lifted, mut without_far_value) = (0, 0, 0);
    for tree in golden_trees() {
        // The score looks at n = 1..=100 and at the far point, n = 1000.
        if (1..=100).chain([1000]).any(|n| past_a_lifted_limit(&tree.node, f64::from(n))) {
            lifted += 1;
            continue;
        }
        compared += 1;
        let got = calculate_fitness(&tree.node, 100, 2.0);
        // A formula with no value at the far point: 0.0 in evolve.py, no score here.
        let no_far_value = !tree.trivial && !tree.patterns && evaluate(&tree.node, 1000.0).is_none();
        if no_far_value {
            without_far_value += 1;
            if tree.fitness != 0.0 || got.fitness != f64::INFINITY {
                mismatches.push(format!("line {}: {} got {got:?}, python {}", tree.line, tree.text, tree.fitness));
            }
            continue;
        }
        let same = got.fitness == tree.fitness
            && got.matches == tree.matches
            && got.complexity == tree.complexity
            && got.match_score == tree.match_score;
        if !same {
            mismatches.push(format!(
                "line {}: {} got {got:?}, python fitness {} matches {} complexity {} score {}",
                tree.line, tree.text, tree.fitness, tree.matches, tree.complexity, tree.match_score
            ));
        }
    }
    assert_no_mismatches("fitness", mismatches);
    assert_eq!((compared, lifted), (1000, 196), "trees compared, and trees with a value behind a lifted limit");
    assert!(without_far_value > 0, "the golden trees hold formulas with no value at the far point");
}
