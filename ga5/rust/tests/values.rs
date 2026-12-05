//! Evaluation with the memory of values: the same results as without, and the parts of a tree
//! that were worked out before are not worked out again.

mod common;

use ga5::ast::{BinaryOp, ConstValue, Node, UnaryOp};
use ga5::eval::{evaluate, evaluate_with};
use ga5::fitness::{HitRule, calculate_fitness_by, calculate_fitness_in};
use ga5::genetic::{MutationRates, create_random_ast, crossover, mutate};
use ga5::parse::parse_expression;
use ga5::value::Value;
use ga5::values::{ValueCache, ValueTally};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn memory() -> ValueCache {
    ValueCache::new(8, 1_000_000, 10_000_000)
}

fn tree(text: &str) -> Node {
    parse_expression(text).unwrap()
}

/// n + isqrt(2n) + isqrt(3n) + ...: a tree of 1 + 5 * `links` nodes with a value at every n,
/// each link the sum of the links before it and one small term.
fn chain(links: usize) -> Node {
    (0..links).fold(Node::Var, |sum, link| {
        let factor = Node::Const(ConstValue::Int(link as i64 + 2));
        let term = Node::unary(UnaryOp::Isqrt, Node::binary(BinaryOp::Mul, Node::Var, factor));
        Node::binary(BinaryOp::Add, sum, term)
    })
}

/// Equal, and for floats the very same float.
fn same(found: &Option<Value>, wanted: &Option<Value>) -> bool {
    match (found, wanted) {
        (Some(Value::Float(found)), Some(Value::Float(wanted))) => found.to_bits() == wanted.to_bits(),
        _ => found == wanted,
    }
}

/// Trees that have been through many crossings and mutations.
fn bred_trees(seed: u64, max_depth: usize) -> Vec<Node> {
    let mut rng = StdRng::seed_from_u64(seed);
    let rates = MutationRates { mutation_rate: 0.3, prune_rate: 0.3, duplicate_mutate_rate: 0.3 };
    let mut pool: Vec<Node> = (0..30).map(|_| create_random_ast(0, max_depth, &mut rng)).collect();
    for round in 0..300 {
        let (first, second) = (&pool[round * 7 % 30], &pool[round * 11 % 30]);
        let child = mutate(&crossover(first, second, max_depth, &mut rng), &rates, max_depth, &mut rng);
        pool[round * 13 % 30] = child;
    }
    pool
}

// --- the same results -------------------------------------------------------------------

#[test]
fn the_golden_trees_come_to_the_same_with_a_memory_as_without() {
    let values = memory();
    let mut mismatches = Vec::new();
    // Twice over: the second time what the memory took in the first is there to be found.
    for round in 0..2 {
        for golden in common::golden_trees() {
            for n in common::value_points() {
                let (found, wanted) = (evaluate_with(&values, &golden.node, n), evaluate(&golden.node, n));
                if !same(&found, &wanted) {
                    mismatches.push(format!("round {round}, n = {n}: {} gave {found:?}, not {wanted:?}", golden.text));
                }
            }
        }
    }
    common::assert_no_mismatches("value", mismatches);
}

#[test]
fn bred_trees_come_to_the_same_with_a_memory_as_without() {
    // One memory for all of them: they share parts, so each finds what the others left.
    let values = memory();
    let mut mismatches = Vec::new();
    let trees: Vec<Node> =
        [(21, 14), (22, 20), (23, 9)].into_iter().flat_map(|(seed, depth)| bred_trees(seed, depth)).collect();
    for round in 0..2 {
        for tree in &trees {
            for n in [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 97.0, 1000.0] {
                let (found, wanted) = (evaluate_with(&values, tree, n), evaluate(tree, n));
                if !same(&found, &wanted) {
                    mismatches.push(format!("round {round}, n = {n}: {tree} gave {found:?}, not {wanted:?}"));
                }
            }
        }
    }
    common::assert_no_mismatches("value", mismatches);
    let tally = values.tally();
    assert!(tally.found > 100, "the trees are large enough to use the memory: {tally:?}");
}

#[test]
fn big_whole_numbers_come_back_from_the_memory_exact() {
    // (n + 30)^(n + 5) at each link: 43 digits at n = 20 and 286 at n = 100.
    let power = tree("((n + 30) ** (n + 5))");
    let large = (0..30).fold(power.clone(), |sum, _| Node::binary(BinaryOp::Add, sum, power.clone()));
    let values = memory();
    for n in [20.0, 50.0, 100.0] {
        let wanted = evaluate(&large, n);
        assert!(matches!(wanted, Some(Value::Big(_))), "{wanted:?}");
        assert_eq!(evaluate_with(&values, &large, n), wanted);
        assert_eq!(evaluate_with(&values, &large, n), wanted);
    }
    assert!(values.tally().found >= 3, "{:?}", values.tally());
}

// --- what is asked, found and kept ------------------------------------------------------

#[test]
fn a_small_tree_asks_the_memory_nothing() {
    let values = memory();
    let small = chain((ValueCache::ASKED_FROM_NODES - 2) / 5);
    assert!(small.count_nodes() < ValueCache::ASKED_FROM_NODES);

    assert_eq!(evaluate_with(&values, &small, 3.0), evaluate(&small, 3.0));

    assert_eq!(values.tally(), ValueTally::default());
}

#[test]
fn a_large_tree_worked_out_once_is_found_whole_the_next_time() {
    let values = memory();
    let large = chain(400);
    let wanted = evaluate(&large, 3.0);
    assert!(wanted.is_some());

    assert_eq!(evaluate_with(&values, &large, 3.0), wanted);
    let first = values.tally();
    // Every link large enough was asked for, none was there, and each was kept.
    assert!(first.asked > 300 && first.found == 0 && first.held as u64 == first.asked, "{first:?}");

    assert_eq!(evaluate_with(&values, &large, 3.0), wanted);
    let second = values.tally();
    assert_eq!((second.asked - first.asked, second.found - first.found), (1, 1));
    assert_eq!(second.held, first.held);
}

#[test]
fn a_value_at_one_n_is_not_taken_for_the_value_at_another() {
    let values = memory();
    let large = chain(100);
    for n in [1.0, 2.0, 3.0, 2.0, 1.0] {
        assert_eq!(evaluate_with(&values, &large, n), evaluate(&large, n), "n = {n}");
    }
    assert_ne!(evaluate(&large, 1.0), evaluate(&large, 2.0));
}

#[test]
fn a_tree_changed_at_its_top_finds_all_the_rest() {
    let values = memory();
    let parent = chain(400);
    evaluate_with(&values, &parent, 3.0);
    let before = values.tally();

    // The last node is the factor in the top link: the sum of the 399 links below is as it was.
    let child = parent.with_replaced(parent.count_nodes() - 1, &Node::Const(ConstValue::Int(7)));
    assert_eq!(evaluate_with(&values, &child, 3.0), evaluate(&child, 3.0));
    assert_ne!(evaluate(&child, 3.0), evaluate(&parent, 3.0));

    // Asked for: the child itself, which is new, and the sum below, which is not.
    let after = values.tally();
    assert_eq!((after.asked - before.asked, after.found - before.found), (2, 1));
}

#[test]
fn a_change_deep_down_gives_every_node_above_it_a_value_of_its_own() {
    let values = memory();
    let parent = chain(400);
    evaluate_with(&values, &parent, 3.0);
    let before = values.tally();

    // The first node in pre-order that is a leaf is the n at the bottom of the chain.
    let child = parent.with_replaced(400, &tree("(n * n)"));
    assert_eq!(evaluate_with(&values, &child, 3.0), evaluate(&child, 3.0));
    assert_ne!(evaluate(&child, 3.0), evaluate(&parent, 3.0));

    // Every link stands on the change, so none of them is the parent's.
    let after = values.tally();
    assert_eq!(after.found, before.found);
}

#[test]
fn a_tree_that_has_no_value_from_its_first_part_is_not_kept() {
    // asin has no value past 1, and nothing after it is worked out: there is no work to save.
    let values = memory();
    let without = Node::binary(BinaryOp::Add, tree("asin((n + 5))"), chain(400));
    assert_eq!(evaluate(&without, 3.0), None);

    assert_eq!(evaluate_with(&values, &without, 3.0), None);
    assert_eq!(evaluate_with(&values, &without, 3.0), None);

    let tally = values.tally();
    assert_eq!((tally.held, tally.asked, tally.found), (0, 2, 0));
}

#[test]
fn a_tree_that_has_no_value_after_much_work_is_kept_as_having_none() {
    let values = memory();
    let without = Node::binary(BinaryOp::Add, chain(400), tree("asin((n + 5))"));
    assert_eq!(evaluate(&without, 3.0), None);

    assert_eq!(evaluate_with(&values, &without, 3.0), None);
    let first = values.tally();
    assert_eq!(evaluate_with(&values, &without, 3.0), None);
    let second = values.tally();

    assert_eq!((second.asked - first.asked, second.found - first.found), (1, 1));
}

#[test]
fn only_the_case_a_choice_takes_is_asked_for() {
    let (taken, other) = (chain(100), Node::unary(UnaryOp::Neg, chain(100)));
    // n < 2n at every n from 1 on, so the first case is taken.
    let choice = Node::if_else(tree("(n < (n + n))"), taken.clone(), other);
    let (with_the_choice, with_the_case) = (memory(), memory());

    assert_eq!(evaluate_with(&with_the_choice, &choice, 3.0), evaluate(&taken, 3.0));
    evaluate_with(&with_the_case, &taken, 3.0);

    // The choice itself, and what the case taken asks for alone. The other case was not asked for.
    let (choice, case) = (with_the_choice.tally(), with_the_case.tally());
    assert_eq!((choice.asked, choice.held), (case.asked + 1, case.held + 1));
}

#[test]
fn a_memory_asked_from_fewer_nodes_is_asked_for_smaller_trees() {
    let (by_default, from_six) = (memory(), memory().asked_from(6));
    let small = tree("(n + isqrt((n + isqrt(n))))");
    assert_eq!(small.count_nodes(), 7);

    for values in [&by_default, &from_six] {
        assert_eq!(evaluate_with(values, &small, 3.0), evaluate(&small, 3.0));
        assert_eq!(evaluate_with(values, &small, 3.0), evaluate(&small, 3.0));
    }

    assert_eq!(by_default.tally(), ValueTally::default());
    // Asked for twice, kept the first time and found the second.
    assert_eq!(from_six.tally(), ValueTally { held: 1, asked: 2, found: 1 });
}

#[test]
fn a_memory_told_a_smaller_size_while_in_use_is_asked_for_smaller_trees_from_then_on() {
    let values = memory();
    let small = tree("(n + isqrt((n + isqrt(n))))");
    assert_eq!(evaluate_with(&values, &small, 3.0), evaluate(&small, 3.0));
    assert_eq!(values.tally(), ValueTally::default());

    values.set_asked_from(6);
    assert_eq!(evaluate_with(&values, &small, 3.0), evaluate(&small, 3.0));
    assert_eq!(evaluate_with(&values, &small, 3.0), evaluate(&small, 3.0));

    // Asked for twice, kept the first time and found the second.
    assert_eq!(values.tally(), ValueTally { held: 1, asked: 2, found: 1 });
}

// --- scores ----------------------------------------------------------------------------

#[test]
fn a_score_worked_out_with_a_memory_is_the_score_worked_out_without() {
    // Asked from four nodes on, so that small trees use it too.
    let values = memory().asked_from(4);
    let golden: Vec<Node> = common::golden_trees().into_iter().map(|golden| golden.node).collect();
    let trees: Vec<Node> = golden.into_iter().chain(bred_trees(31, 14)).chain(bred_trees(32, 8)).collect();
    // Twice over, so that the second time the values are there to be found.
    for round in 0..2 {
        for rule in HitRule::ALL {
            for tree in &trees {
                let (found, wanted) = (
                    calculate_fitness_in(Some(&values), rule, tree, 60, 2.0),
                    calculate_fitness_by(rule, tree, 60, 2.0),
                );
                assert_eq!(found, wanted, "round {round}, {rule:?}: {tree}");
            }
        }
    }
    let tally = values.tally();
    assert!(tally.asked > 1000 && tally.found > 100, "{tally:?}");
}

#[test]
fn a_score_under_other_rules_finds_the_values_of_the_first() {
    // A score is of one hit rule, one stop limit and one weight. A value is of none of them.
    let values = memory();
    let large = chain(100);
    // It misses the first prime, so the first rule looks at n = 1 and no further.
    let in_a_row = calculate_fitness_in(Some(&values), HitRule::InARow, &large, 60, 2.0);
    assert_eq!(in_a_row.fitness, f64::INFINITY);
    let after_first = values.tally();
    assert_eq!(after_first.found, 0);

    calculate_fitness_in(Some(&values), HitRule::Anywhere, &large, 90, 3.0);

    let after_second = values.tally();
    assert_eq!(after_second.found, 1, "the value at n = 1: {after_second:?}");
    assert!(after_second.asked > after_first.asked + 90);
}
