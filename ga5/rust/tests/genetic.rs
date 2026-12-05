//! Tree generation, crossover, mutation and the generation loop.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ga5::ast::{BinaryOp, NamedConst, Node, Operand, UnaryOp};
use ga5::fitness::{HitRule, calculate_fitness, calculate_fitness_by};
use ga5::genetic::{
    self, HyperParams, MutationKind, MutationRates, Rules, Scorings, Step, choose_mutation, create_random_ast,
    crossover, mutate, operator_change, prune, run_with,
};
use ga5::parse::parse_expression;
use ga5::scores::ScoreCache;
use ga5::values::ValueCache;
use rand::SeedableRng;
use rand::rngs::StdRng;

fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

fn tree(text: &str) -> Node {
    parse_expression(text).unwrap()
}

fn params() -> HyperParams {
    HyperParams {
        population_size: 120,
        generations: 25,
        max_depth: 4,
        keep_pct: 0.2,
        crossover_pct: 0.6,
        random_pct: 0.2,
        match_weight_factor: 2.0,
        mutation_rate: 0.3,
        prune_rate: 0.2,
        duplicate_mutate_rate: 0.15,
    }
}

fn collect_ops(
    node: &Node,
    unary: &mut HashSet<UnaryOp>,
    binary: &mut HashSet<BinaryOp>,
    named: &mut HashSet<NamedConst>,
    ints: &mut HashSet<i64>,
) {
    match node {
        Node::Unary(op, child) => {
            unary.insert(*op);
            collect_ops(child, unary, binary, named, ints);
        }
        Node::Binary(op, left, right) => {
            binary.insert(*op);
            collect_ops(left, unary, binary, named, ints);
            collect_ops(right, unary, binary, named, ints);
        }
        Node::If(condition, then, otherwise) => {
            for part in [condition, then, otherwise] {
                collect_ops(part, unary, binary, named, ints);
            }
        }
        Node::Named(constant) => {
            named.insert(*constant);
        }
        Node::Int(value) => {
            ints.insert(*value);
        }
        _ => {}
    }
}

// --- random trees ---------------------------------------------------------------------

#[test]
fn random_tree_is_at_most_one_deeper_than_max_depth() {
    let mut rng = rng(1);
    for max_depth in 1..=6 {
        for _ in 0..400 {
            let node = create_random_ast(0, max_depth, &mut rng);
            assert!(node.depth() <= max_depth + 1, "depth {} for max_depth {max_depth}", node.depth());
        }
    }
}

#[test]
fn random_tree_at_the_depth_limit_is_the_variable() {
    let mut rng = rng(2);
    for _ in 0..200 {
        assert_eq!(create_random_ast(3, 3, &mut rng), Node::Var);
    }
}

#[test]
fn random_tree_root_is_always_an_operator() {
    let mut rng = rng(3);
    for _ in 0..200 {
        assert!(!create_random_ast(0, 3, &mut rng).is_leaf());
    }
}

#[test]
fn random_trees_use_every_operator() {
    let mut rng = rng(5);
    let (mut unary, mut binary, mut named, mut ints) = (HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new());
    for _ in 0..3000 {
        collect_ops(&create_random_ast(0, 5, &mut rng), &mut unary, &mut binary, &mut named, &mut ints);
    }
    assert_eq!(unary, UnaryOp::SEARCH.into_iter().collect::<HashSet<_>>());
    assert!(!unary.contains(&UnaryOp::Primorial));
    assert_eq!(binary, BinaryOp::SEARCH.into_iter().collect::<HashSet<_>>());
    assert!(!binary.contains(&BinaryOp::Gcd) && !binary.contains(&BinaryOp::Modinv));
    assert!(unary.contains(&UnaryOp::Isqrt) && binary.contains(&BinaryOp::Mod) && binary.contains(&BinaryOp::Eq));
}

#[test]
fn random_trees_hold_no_constant_of_either_kind() {
    // Every leaf is n: a formula has to make its numbers from n.
    let mut rng = rng(4);
    let (mut unary, mut binary, mut named, mut ints) = (HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new());
    for _ in 0..3000 {
        collect_ops(&create_random_ast(0, 5, &mut rng), &mut unary, &mut binary, &mut named, &mut ints);
    }
    assert_eq!((named, ints), (HashSet::new(), HashSet::new()));
}

// --- crossover ------------------------------------------------------------------------

#[test]
fn crossover_child_is_no_deeper_than_the_limit_or_the_first_parent() {
    let mut rng = rng(6);
    for _ in 0..2000 {
        let a = create_random_ast(0, 5, &mut rng);
        let b = create_random_ast(0, 5, &mut rng);
        let child = crossover(&a, &b, 5, &mut rng);
        assert!(child.depth() <= a.depth().max(5), "child {child} from {a} and {b}");
        assert!(child.validate_int_constants(), "invalid integer constant in {child}");
    }
}

#[test]
fn crossover_of_two_leaves_gives_a_leaf() {
    let mut rng = rng(7);
    for _ in 0..50 {
        assert_eq!(crossover(&Node::Var, &Node::Var, 4, &mut rng), Node::Var);
    }
}

#[test]
fn crossover_never_moves_a_bare_integer_constant() {
    // The second parent offers only an integer constant, so the first parent comes back whole.
    let mut rng = rng(8);
    let first = tree("(n + sin(n))");
    for _ in 0..50 {
        assert_eq!(crossover(&first, &Node::Int(7), 4, &mut rng), first);
    }
}

#[test]
fn crossover_mixes_material_from_both_parents() {
    let mut rng = rng(9);
    let a = tree("(n + sin(n))");
    let b = tree("(pi * cos(e))");
    let mut saw_mix = false;
    for _ in 0..200 {
        let text = crossover(&a, &b, 6, &mut rng).to_string();
        saw_mix |= text.contains('n') && (text.contains("pi") || text.contains("cos") || text.contains('e'));
    }
    assert!(saw_mix);
}

// --- mutation -------------------------------------------------------------------------

#[test]
fn mutation_kind_follows_the_rate_thresholds() {
    // prune 0.2, duplicate 0.15; the remaining 0.65 splits 33% / 33% / 34%.
    let kind = |r| choose_mutation(r, 0.2, 0.15);
    assert_eq!(kind(0.0), MutationKind::Prune);
    assert_eq!(kind(0.199), MutationKind::Prune);
    assert_eq!(kind(0.2), MutationKind::DuplicateMutate);
    assert_eq!(kind(0.349), MutationKind::DuplicateMutate);
    assert_eq!(kind(0.36), MutationKind::OperatorChange);
    assert_eq!(kind(0.564), MutationKind::OperatorChange);
    assert_eq!(kind(0.565), MutationKind::FullReplacement);
    assert_eq!(kind(0.778), MutationKind::FullReplacement);
    assert_eq!(kind(0.78), MutationKind::SubtreeReplacement);
    assert_eq!(kind(0.999), MutationKind::SubtreeReplacement);
}

#[test]
fn mutation_rate_zero_returns_the_same_tree() {
    let mut rng = rng(10);
    let rates = MutationRates { mutation_rate: 0.0, prune_rate: 0.2, duplicate_mutate_rate: 0.15 };
    for _ in 0..200 {
        let node = create_random_ast(0, 5, &mut rng);
        assert_eq!(mutate(&node, &rates, 5, &mut rng), node);
    }
}

#[test]
fn prune_only_mutation_never_grows_the_tree() {
    let mut rng = rng(11);
    let rates = MutationRates { mutation_rate: 1.0, prune_rate: 1.0, duplicate_mutate_rate: 0.0 };
    let mut shrunk = 0;
    for _ in 0..500 {
        let node = create_random_ast(0, 5, &mut rng);
        let mutated = mutate(&node, &rates, 5, &mut rng);
        assert!(mutated.count_nodes() <= node.count_nodes(), "{node} grew to {mutated}");
        shrunk += usize::from(mutated.count_nodes() < node.count_nodes());
    }
    assert!(shrunk > 400, "only {shrunk} of 500 trees shrank");
}

#[test]
fn prune_at_the_root_returns_a_child_or_removes_an_inner_operator() {
    let mut rng = rng(12);
    let node = tree("(sin(n) + cos(pi))");
    let mut outcomes = HashSet::new();
    for _ in 0..300 {
        let text = match prune(node.clone(), &mut rng) {
            Step::Done(result) => format!("done {result}"),
            Step::Continue(result) => format!("continue {result}"),
        };
        outcomes.insert(text);
    }
    let expected: HashSet<String> =
        ["done sin(n)", "done cos(pi)", "continue (n + cos(pi))", "continue (sin(n) + pi)"].map(String::from).into();
    assert_eq!(outcomes, expected);
}

#[test]
fn prune_does_not_lift_an_integer_constant_into_an_operand_slot() {
    // The only inner operator is (n ** 3); lifting its right side would put 3 under `+`.
    let mut rng = rng(13);
    let node = tree("(n + n)").with_replaced(2, &Node::binary(BinaryOp::Pow, Node::Var, Node::Int(3)));
    assert_eq!(node.to_string(), "(n + (n ** 3))");
    for _ in 0..200 {
        let (Step::Continue(result) | Step::Done(result)) = prune(node.clone(), &mut rng);
        assert!(result.validate_int_constants(), "prune produced {result}");
    }
}

#[test]
fn operator_change_on_a_leaf_gives_the_variable() {
    let mut rng = rng(14);
    for leaf in [Node::Int(4), Node::Named(NamedConst::Pi), Node::Var] {
        for _ in 0..100 {
            assert_eq!(operator_change(leaf.clone(), &mut rng), Step::Done(Node::Var));
        }
    }
}

#[test]
fn operator_change_keeps_the_operands_and_swaps_the_operator() {
    let mut rng = rng(15);
    let mut unary_seen = HashSet::new();
    let mut binary_seen = HashSet::new();
    for _ in 0..400 {
        match operator_change(tree("sin((n + pi))"), &mut rng) {
            Step::Continue(Node::Unary(op, child)) => {
                assert_eq!(*child, tree("(n + pi)"));
                unary_seen.insert(op);
            }
            other => panic!("unexpected {other:?}"),
        }
        match operator_change(tree("(n + pi)"), &mut rng) {
            Step::Continue(Node::Binary(op, left, right)) => {
                assert_eq!((left.into_node(), right.into_node()), (Node::Var, Node::Named(NamedConst::Pi)));
                binary_seen.insert(op);
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(unary_seen, UnaryOp::SEARCH.into_iter().collect::<HashSet<_>>());
    assert!(!unary_seen.contains(&UnaryOp::Primorial));
    assert_eq!(binary_seen, BinaryOp::SEARCH.into_iter().collect::<HashSet<_>>());
    assert!(!binary_seen.contains(&BinaryOp::Gcd) && !binary_seen.contains(&BinaryOp::Modinv));
    assert!(unary_seen.contains(&UnaryOp::Floor) && binary_seen.contains(&BinaryOp::Mod));
}

#[test]
fn operator_change_keeps_an_integer_right_operand_under_an_operator_that_allows_it() {
    let mut rng = rng(16);
    let node = Node::binary(BinaryOp::Pow, Node::Var, Node::Int(2));
    let mut seen = HashSet::new();
    for _ in 0..200 {
        match operator_change(node.clone(), &mut rng) {
            Step::Continue(Node::Binary(op, _, _)) => {
                seen.insert(op);
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(seen, HashSet::from(BinaryOp::INT_RIGHT));
}

#[test]
fn duplicate_only_mutation_grows_the_tree() {
    let mut rng = rng(17);
    let rates = MutationRates { mutation_rate: 1.0, prune_rate: 0.0, duplicate_mutate_rate: 1.0 };
    let node = tree("(n + sin(n))");
    let mut grew = 0;
    for _ in 0..20 {
        let mutated = mutate(&node, &rates, 12, &mut rng);
        assert!(mutated.count_nodes() >= node.count_nodes());
        grew += usize::from(mutated.count_nodes() > node.count_nodes());
    }
    assert!(grew >= 15, "only {grew} of 20 trees grew");
}

#[test]
fn mutation_brings_in_no_operator_from_outside_the_search() {
    // Swapped operators, new subtrees, and the operator that joins a subtree to its copy.
    let mut rng = rng(19);
    let rates = MutationRates { mutation_rate: 1.0, prune_rate: 0.2, duplicate_mutate_rate: 0.5 };
    let (mut unary, mut binary, mut named, mut ints) = (HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new());
    for _ in 0..500 {
        let node = create_random_ast(0, 5, &mut rng);
        collect_ops(&mutate(&node, &rates, 8, &mut rng), &mut unary, &mut binary, &mut named, &mut ints);
    }
    let outside_unary: Vec<_> = unary.iter().filter(|op| !UnaryOp::SEARCH.contains(op)).collect();
    let outside_binary: Vec<_> = binary.iter().filter(|op| !BinaryOp::SEARCH.contains(op)).collect();
    assert_eq!((outside_unary, outside_binary), (vec![], vec![]));
}

#[test]
fn mutation_pass_is_bounded_when_duplication_runs_away() {
    // Every node duplicated and nothing pruned: each level the pass descends, it has added
    // more tree below. Without a bound this overflows the stack and takes the process down.
    let mut rng = rng(18);
    let rates = MutationRates { mutation_rate: 1.0, prune_rate: 0.0, duplicate_mutate_rate: 1.0 };
    for _ in 0..10 {
        let node = create_random_ast(0, 6, &mut rng);
        let mutated = mutate(&node, &rates, 12, &mut rng);
        // Below the last level visited hangs at most one subtree built within max_depth.
        assert!(mutated.depth() <= genetic::MUTATION_LEVEL_LIMIT + 2 * 13, "depth {}", mutated.depth());
    }
}

// --- generation loop ------------------------------------------------------------------

#[test]
fn run_rejects_percentages_that_do_not_sum_to_one() {
    let mut bad = params();
    bad.random_pct = 0.5;
    let result = genetic::run(&bad, 100, &[], &mut rng(20), &AtomicBool::new(false), &mut |_| {});
    assert!(result.unwrap_err().to_string().contains("sum to 1"));
}

#[test]
fn run_rejects_a_keep_share_that_leaves_no_parents() {
    let mut bad = params();
    bad.population_size = 4;
    bad.keep_pct = 0.2;
    let result = genetic::run(&bad, 100, &[], &mut rng(21), &AtomicBool::new(false), &mut |_| {});
    assert!(result.unwrap_err().to_string().contains("parents"));
}

#[test]
fn run_rejects_a_stop_limit_past_the_prime_table() {
    let result = genetic::run(&params(), 100_001, &[], &mut rng(22), &AtomicBool::new(false), &mut |_| {});
    assert!(result.unwrap_err().to_string().contains("stop limit"));
}

#[test]
fn run_finds_a_formula_that_matches_at_least_one_prime() {
    let mut larger = params();
    larger.population_size = 400;
    larger.generations = 80;

    // About half of all runs this size find a match; random seed 1 is one that does.
    let outcome = genetic::run(&larger, 100, &[], &mut rng(1), &AtomicBool::new(false), &mut |_| {}).unwrap();

    let best = outcome.best.expect("a scored formula");
    assert!(best.fitness.matches >= 1, "best was {} with {:?}", best.node, best.fitness);
    assert!(best.fitness.fitness < 0.0);
    assert_eq!(best.fitness, calculate_fitness(&best.node, 100, 2.0));
    assert_eq!(outcome.generations_run, 80);
    assert!(!outcome.cancelled);
}

#[test]
fn run_reports_every_generation_and_the_best_never_gets_worse() {
    let mut history = Vec::new();
    let mut on_generation = |progress: &genetic::Progress| {
        history.push((progress.generation, progress.best.map(|b| b.fitness.fitness)));
    };
    genetic::run(&params(), 100, &[], &mut rng(24), &AtomicBool::new(false), &mut on_generation).unwrap();

    assert_eq!(history.iter().map(|(g, _)| *g).collect::<Vec<_>>(), (1..=25).collect::<Vec<_>>());
    let scores: Vec<f64> = history.iter().map(|(_, f)| f.unwrap_or(f64::INFINITY)).collect();
    assert!(scores.windows(2).all(|w| w[1] <= w[0]), "best got worse: {scores:?}");
}

#[test]
fn run_with_the_same_random_seed_gives_the_same_result() {
    let run = |seed| {
        let outcome = genetic::run(&params(), 100, &[], &mut rng(seed), &AtomicBool::new(false), &mut |_| {}).unwrap();
        outcome.best.map(|b| (b.node.to_string(), b.fitness.fitness))
    };
    assert_eq!(run(25), run(25));
}

#[test]
fn run_starts_from_the_seed_formulas() {
    let seed = tree("(1 - neg(n))");
    let seed_fitness = calculate_fitness(&seed, 100, 2.0).fitness;
    let mut one_generation = params();
    one_generation.generations = 1;

    let outcome =
        genetic::run(&one_generation, 100, &[seed], &mut rng(26), &AtomicBool::new(false), &mut |_| {}).unwrap();

    assert!(outcome.best.unwrap().fitness.fitness <= seed_fitness);
}

#[test]
fn run_scores_every_seed_even_when_there_are_more_seeds_than_the_population() {
    let mut small = params();
    small.population_size = 10;
    small.generations = 1;
    let mut seeds = vec![tree("(n * 3)"); 14];
    seeds.push(tree("(1 - neg(n))"));

    let outcome = genetic::run(&small, 100, &seeds, &mut rng(27), &AtomicBool::new(false), &mut |_| {}).unwrap();

    assert_eq!(outcome.best.unwrap().node, tree("(1 - neg(n))"));
}

#[test]
fn run_stops_when_cancelled_and_keeps_the_best_so_far() {
    let cancel = AtomicBool::new(false);
    let mut on_generation = |progress: &genetic::Progress| {
        if progress.generation == 3 {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let mut long = params();
    long.generations = 10_000;

    let outcome = genetic::run(&long, 100, &[tree("(1 - neg(n))")], &mut rng(28), &cancel, &mut on_generation).unwrap();

    assert!(outcome.cancelled);
    assert_eq!(outcome.generations_run, 3);
    assert!(outcome.best.is_some());
}

/// One generation over seeds alone: the seeds are the whole population and nothing is bred.
fn score_once(seeds: &[Node]) -> genetic::Outcome {
    let seeds_only = HyperParams {
        population_size: seeds.len(),
        generations: 1,
        keep_pct: 1.0,
        crossover_pct: 0.0,
        random_pct: 0.0,
        ..params()
    };
    genetic::run(&seeds_only, 100, seeds, &mut rng(30), &AtomicBool::new(false), &mut |_| {}).unwrap()
}

#[test]
fn run_scores_a_tree_it_has_met_before_only_once() {
    let mut seeds = vec![tree("(1 - neg(n))"); 6];
    seeds.extend(vec![tree("(n + isqrt(n))"); 4]);

    let outcome = score_once(&seeds);

    assert_eq!(outcome.scorings, Scorings { fresh: 2, reused: 8 });
    assert_eq!(outcome.best.unwrap().fitness, calculate_fitness(&tree("(1 - neg(n))"), 100, 2.0));
}

#[test]
fn run_scores_trees_that_differ_anywhere_separately() {
    let seeds = [
        tree("(n + isqrt(n))"),
        tree("(n + isqrt((n + n)))"),
        tree("(isqrt(n) + n)"),
        tree("(n - isqrt(n))"),
        tree("(n + floor((n / pi)))"),
        tree("(n + floor((n / e)))"),
        tree("(n % isqrt(n))"),
        tree("(isqrt(n) % n)"),
        tree("if((n < isqrt(n)), n, pi)"),
        tree("if((n < isqrt(n)), pi, n)"),
        tree("if(pi, (n < isqrt(n)), n)"),
    ];

    let outcome = score_once(&seeds);

    assert_eq!(outcome.scorings, Scorings { fresh: 11, reused: 0 });
}

// --- the choice between two cases -----------------------------------------------------

#[test]
fn a_choice_counts_all_three_of_its_parts() {
    let node = tree("if((n < pi), (n + e), sin(n))");
    assert!(!node.is_leaf());
    assert_eq!(node.depth(), 3);
    // if, <, n, pi, +, n, e, sin, n
    assert_eq!(node.count_nodes(), 9);
    assert_eq!(node.count_named_constants(), 2);
    assert!(node.has_variable());
    assert!(tree("if(pi, e, n)").has_variable());
    assert!(tree("if(pi, n, e)").has_variable());
    assert!(tree("if(n, pi, e)").has_variable());
    assert!(!tree("if(pi, e, phi)").has_variable());
    assert_eq!(tree("if(pi, e, sin(cos(n)))").depth(), 4);
}

#[test]
fn a_choice_is_walked_condition_first_then_each_case() {
    let node = tree("if((n < pi), (n + e), sin(n))");
    let walked: Vec<String> = (0..node.count_nodes()).map(|index| node.node_at(index).to_string()).collect();
    assert_eq!(walked, ["if((n < pi), (n + e), sin(n))", "(n < pi)", "n", "pi", "(n + e)", "n", "e", "sin(n)", "n"]);
    assert_eq!(node.inner_positions(), [1, 4, 7]);
    assert_eq!(node.with_replaced(1, &tree("n")).to_string(), "if(n, (n + e), sin(n))");
    assert_eq!(node.with_replaced(4, &tree("phi")).to_string(), "if((n < pi), phi, sin(n))");
    assert_eq!(node.with_replaced(8, &tree("phi")).to_string(), "if((n < pi), (n + e), sin(phi))");
    assert_eq!(tree("(n + if(n, pi, e))").inner_positions(), [2]);
}

#[test]
fn an_integer_constant_is_not_valid_as_a_part_of_a_choice() {
    let cube = Node::binary(BinaryOp::Pow, Node::Var, Node::Int(3));
    let with_cubes = Node::if_else(Node::Var, cube.clone(), cube);
    assert!(with_cubes.validate_int_constants());
    assert_eq!(with_cubes.count_int_constants(), 2);
    assert!(!Node::if_else(Node::Int(3), Node::Var, Node::Var).validate_int_constants());
    assert!(!Node::if_else(Node::Var, Node::Int(3), Node::Var).validate_int_constants());
    assert!(!Node::if_else(Node::Var, Node::Var, Node::Int(3)).validate_int_constants());
}

#[test]
fn random_trees_hold_a_choice_as_often_as_any_one_two_operand_operator() {
    fn count(node: &Node, choices: &mut usize, two_operand: &mut usize) {
        match node {
            Node::Unary(_, child) => count(child, choices, two_operand),
            Node::Binary(_, left, right) => {
                *two_operand += 1;
                count(left, choices, two_operand);
                count(right, choices, two_operand);
            }
            Node::If(condition, then, otherwise) => {
                *choices += 1;
                for part in [condition, then, otherwise] {
                    count(part, choices, two_operand);
                }
            }
            _ => {}
        }
    }
    let mut rng = rng(40);
    let (mut choices, mut two_operand) = (0, 0);
    for _ in 0..4000 {
        let node = create_random_ast(0, 5, &mut rng);
        assert!(node.validate_int_constants(), "invalid integer constant in {node}");
        count(&node, &mut choices, &mut two_operand);
    }
    // One draw in 15: the 14 two-operand operators of the search and the choice.
    let share = choices as f64 / (choices + two_operand) as f64;
    let expected = 1.0 / (BinaryOp::SEARCH.len() + 1) as f64;
    assert!((share - expected).abs() < 0.01, "{choices} choices against {two_operand} two-operand operators");
}

#[test]
fn operator_change_on_a_choice_swaps_its_two_cases() {
    let mut rng = rng(41);
    for _ in 0..20 {
        let step = operator_change(tree("if((n < pi), n, e)"), &mut rng);
        assert_eq!(step, Step::Continue(tree("if((n < pi), e, n)")));
    }
}

#[test]
fn prune_at_a_choice_returns_one_of_its_three_parts_or_removes_an_inner_operator() {
    let mut rng = rng(42);
    let node = tree("if(sin(n), cos(n), tan(n))");
    let mut outcomes = HashSet::new();
    for _ in 0..600 {
        let text = match prune(node.clone(), &mut rng) {
            Step::Done(result) => format!("done {result}"),
            Step::Continue(result) => format!("continue {result}"),
        };
        outcomes.insert(text);
    }
    let expected: HashSet<String> = [
        "done sin(n)",
        "done cos(n)",
        "done tan(n)",
        "continue if(n, cos(n), tan(n))",
        "continue if(sin(n), n, tan(n))",
        "continue if(sin(n), cos(n), n)",
    ]
    .map(String::from)
    .into();
    assert_eq!(outcomes, expected);
}

#[test]
fn prune_below_the_root_lifts_any_part_of_a_choice() {
    let mut rng = rng(43);
    let node = tree("(e + if(sin(n), cos(n), pi))");
    let mut outcomes = HashSet::new();
    for _ in 0..800 {
        let (Step::Continue(result) | Step::Done(result)) = prune(node.clone(), &mut rng);
        outcomes.insert(result.to_string());
    }
    let expected: HashSet<String> = [
        // The root gives way to one of its operands.
        "e",
        "if(sin(n), cos(n), pi)",
        // The choice gives way to one of its parts.
        "(e + sin(n))",
        "(e + cos(n))",
        "(e + pi)",
        // An operator inside the choice gives way to its operand.
        "(e + if(n, cos(n), pi))",
        "(e + if(sin(n), n, pi))",
    ]
    .map(String::from)
    .into();
    assert_eq!(outcomes, expected);
}

#[test]
fn mutation_reaches_each_part_of_a_choice() {
    // A leaf changes only when mutation walks down to it: nothing at the root makes a tree
    // that differs from this one in a single leaf.
    let mut rng = rng(44);
    let rates = MutationRates { mutation_rate: 0.5, prune_rate: 0.0, duplicate_mutate_rate: 0.0 };
    let parts = [NamedConst::Pi, NamedConst::E, NamedConst::Phi].map(Node::Named);
    let node = Node::if_else(parts[0].clone(), parts[1].clone(), parts[2].clone());
    let mut changed_alone = [false; 3];
    for _ in 0..3000 {
        let Node::If(condition, then, otherwise) = mutate(&node, &rates, 6, &mut rng) else { continue };
        let mutated = [condition, then, otherwise].map(Operand::into_node);
        if !mutated.iter().all(Node::is_leaf) {
            continue;
        }
        let differing: Vec<usize> = (0..3).filter(|&part| mutated[part] != parts[part]).collect();
        if let [part] = differing[..] {
            changed_alone[part] = true;
        }
    }
    assert_eq!(changed_alone, [true; 3]);
}

#[test]
fn crossover_moves_material_into_and_out_of_a_choice() {
    let mut rng = rng(45);
    let choice = tree("if(sin(n), cos(n), tan(n))");
    let other = tree("(pi * e)");
    let (mut into, mut out_of) = (HashSet::new(), false);
    for _ in 0..600 {
        if let Node::If(condition, then, otherwise) = crossover(&choice, &other, 6, &mut rng) {
            for (part, node) in [condition, then, otherwise].into_iter().enumerate() {
                if node.to_string().contains("pi") || node.to_string().contains('e') {
                    into.insert(part);
                }
            }
        }
        let child = crossover(&other, &choice, 6, &mut rng).to_string();
        out_of |= child.contains("pi") && (child.contains("if(") || child.contains("cos"));
    }
    assert_eq!(into, HashSet::from([0, 1, 2]));
    assert!(out_of);
}

#[test]
fn run_does_not_take_a_constant_it_placed_for_one_read_from_text() {
    // Both print as (n ** 3), and the constant the search placed costs 3 more in the score.
    let read = tree("(n + (n ** 3))");
    let placed = Node::binary(BinaryOp::Add, Node::Var, Node::binary(BinaryOp::Pow, Node::Var, Node::Int(3)));
    assert_eq!(read.to_string(), placed.to_string());

    let outcome = score_once(&[read, placed]);

    assert_eq!(outcome.scorings, Scorings { fresh: 2, reused: 0 });
}

#[test]
fn run_tells_a_placed_constant_from_a_read_one_inside_a_choice() {
    let read = tree("if((n < isqrt(n)), (n ** 3), n)");
    let cube = Node::binary(BinaryOp::Pow, Node::Var, Node::Int(3));
    let placed = Node::if_else(tree("(n < isqrt(n))"), cube, Node::Var);
    assert_eq!(read.to_string(), placed.to_string());

    let outcome = score_once(&[read, placed]);

    assert_eq!(outcome.scorings, Scorings { fresh: 2, reused: 0 });
}

#[test]
fn run_counts_every_scoring_over_the_generations() {
    let outcome = genetic::run(&params(), 100, &[], &mut rng(31), &AtomicBool::new(false), &mut |_| {}).unwrap();

    // 120 trees at the start, then 96 new ones (72 bred, 24 random) after each of 24 generations.
    assert_eq!(outcome.scorings.fresh + outcome.scorings.reused, 120 + 24 * 96);
    assert!(outcome.scorings.reused > 0, "{:?}", outcome.scorings);
}

#[test]
fn run_gives_the_score_a_fresh_scoring_would() {
    let mut scored = Vec::new();
    let mut on_generation = |progress: &genetic::Progress| scored.extend(progress.best.cloned());
    let mut larger = params();
    larger.population_size = 400;
    larger.generations = 80;

    genetic::run(&larger, 100, &[], &mut rng(1), &AtomicBool::new(false), &mut on_generation).unwrap();

    assert!(!scored.is_empty());
    for best in scored {
        assert_eq!(best.fitness, calculate_fitness(&best.node, 100, 2.0), "{}", best.node);
    }
}

// --- one slot per function ------------------------------------------------------------

/// Settings under which nothing enters a run but its seeds and crossings of them.
fn crossings_only(population_size: usize, keep_pct: f64, generations: usize) -> HyperParams {
    HyperParams {
        population_size,
        generations,
        max_depth: 8,
        keep_pct,
        crossover_pct: 1.0 - keep_pct,
        random_pct: 0.0,
        mutation_rate: 0.0,
        ..params()
    }
}

#[test]
fn run_keeps_a_second_function_ahead_of_another_spelling_of_the_first() {
    // Two spellings of n + 1, and one formula of another function that scores below both.
    let first = tree("(1 - neg(n))");
    let respelled = tree("((n + 2) - 1)");
    let second = tree("(n + isqrt((n * 1)))");
    let score = |node: &Node| calculate_fitness(node, 100, 2.0);
    assert_eq!([&first, &respelled, &second].map(|node| score(node).fitness), [-45.0, -44.0, -43.0]);
    assert_eq!(score(&first).signature, score(&respelled).signature);
    assert_ne!(score(&first).signature, score(&second).signature);

    // Three are kept of thirty. By score alone they would be the n + 1 formulas, and their
    // crossings are a whole number times n plus a whole number: two primes at most. With the
    // second function kept, a crossing gives n + isqrt(n + isqrt(n)): 2, 3, 5.
    let mut seeds = vec![first];
    seeds.extend(vec![respelled; 28]);
    seeds.push(second);
    let settings = crossings_only(30, 0.1, 40);
    assert_eq!(settings.counts(), (3, 27, 0));

    let outcome = genetic::run(&settings, 100, &seeds, &mut rng(40), &AtomicBool::new(false), &mut |_| {}).unwrap();

    let best = outcome.best.unwrap();
    assert!(best.fitness.matches >= 3, "best was {} with {:?}", best.node, best.fitness);
}

// --- a run that stalls ------------------------------------------------------------------

/// Run with a stall limit; gives the outcome and the generation that last changed the
/// function of the best formula.
fn run_until_stalled(
    settings: &HyperParams,
    seeds: &[Node],
    stall_limit: Option<usize>,
    random_seed: u64,
) -> (genetic::Outcome, usize) {
    let rules = Rules { stall_limit, ..Rules::new(100) };
    let (mut function, mut last_change) = (None, 0);
    let mut on_generation = |progress: &genetic::Progress| {
        let now = progress.best.and_then(|best| best.fitness.signature);
        if now != function {
            (function, last_change) = (now, progress.generation);
        }
    };
    let outcome =
        run_with(settings, &rules, seeds, &mut rng(random_seed), &AtomicBool::new(false), &mut on_generation).unwrap();
    (outcome, last_change)
}

#[test]
fn a_run_ends_once_its_best_function_has_stood_for_the_stall_limit() {
    // Crossings of (1 - neg(n)) with itself give nothing that scores.
    let seeds = vec![tree("(1 - neg(n))"); 4];

    let (outcome, last_change) = run_until_stalled(&crossings_only(4, 0.5, 100), &seeds, Some(5), 41);

    assert_eq!(last_change, 1);
    assert_eq!(outcome.generations_run, 6);
    assert!(outcome.stalled);
    assert!(!outcome.cancelled);
    assert_eq!(outcome.best.unwrap().node, tree("(1 - neg(n))"));
}

#[test]
fn a_run_without_a_stall_limit_does_all_its_generations() {
    let seeds = vec![tree("(1 - neg(n))"); 4];

    let (outcome, _) = run_until_stalled(&crossings_only(4, 0.5, 100), &seeds, None, 41);

    assert_eq!(outcome.generations_run, 100);
    assert!(!outcome.stalled);
}

#[test]
fn a_run_that_does_all_its_generations_has_not_stalled() {
    let seeds = vec![tree("(1 - neg(n))"); 4];

    let (outcome, _) = run_until_stalled(&crossings_only(4, 0.5, 6), &seeds, Some(50), 41);

    assert_eq!(outcome.generations_run, 6);
    assert!(!outcome.stalled);
}

#[test]
fn a_shorter_spelling_of_the_best_function_does_not_put_off_the_end() {
    // n + 1 the long way round. A crossing can give its part (1 - neg(n)) alone, which is
    // n + 1 again, with 4 nodes fewer.
    let long = tree("(((1 - neg(n)) + 2) - 2)");
    let long_score = calculate_fitness(&long, 100, 2.0);
    assert_eq!(long_score.fitness, -41.0);

    let (outcome, last_change) = run_until_stalled(&crossings_only(20, 0.1, 100), &vec![long; 20], Some(10), 42);

    let best = outcome.best.unwrap();
    assert_eq!(best.fitness.fitness, -45.0, "the run should come by the shorter spelling: {}", best.node);
    assert_eq!(best.fitness.signature, long_score.signature);
    assert_eq!(last_change, 1);
    assert_eq!(outcome.generations_run, 11);
    assert!(outcome.stalled);
}

#[test]
fn a_new_best_function_puts_off_the_end() {
    // As above: the seeds lead to n + isqrt(n + isqrt(n)) some generations in.
    let mut seeds = vec![tree("(1 - neg(n))")];
    seeds.extend(vec![tree("((n + 2) - 1)"); 28]);
    seeds.push(tree("(n + isqrt((n * 1)))"));

    let (outcome, last_change) = run_until_stalled(&crossings_only(30, 0.1, 400), &seeds, Some(12), 40);

    assert!(outcome.best.unwrap().fitness.matches >= 3);
    assert!(last_change > 1, "the best function should change after the first generation");
    assert_eq!(outcome.generations_run, last_change + 12);
    assert!(outcome.stalled);
}

// --- the rule for which matched primes count --------------------------------------------

#[test]
fn a_run_scores_by_the_hit_rule_it_is_given() {
    // 1, 3, 5, 7: three primes in their places, and none at n = 1.
    let seeds = [tree("((2 * n) - 1)")];
    let seeds_only = crossings_only(1, 1.0, 1);
    let run = |hit_rule| {
        let rules = Rules { hit_rule, ..Rules::new(100) };
        run_with(&seeds_only, &rules, &seeds, &mut rng(43), &AtomicBool::new(false), &mut |_| {}).unwrap().best
    };

    assert_eq!(run(HitRule::InARow), None);
    let best = run(HitRule::Anywhere).expect("a formula scored on its later primes");
    assert_eq!(best.fitness, calculate_fitness_by(HitRule::Anywhere, &seeds[0], 100, 2.0));
    assert_eq!(best.fitness.fitness, -24.0);
}

#[test]
fn run_is_run_with_the_rules_of_the_original() {
    let expected = Rules { stop_limit: 70, hit_rule: HitRule::InARow, stall_limit: None, scores: None, values: None };
    assert_eq!(Rules::new(70), expected);
    let both = |with_rules: bool| {
        let (mut rng, cancel) = (rng(44), AtomicBool::new(false));
        let outcome = if with_rules {
            run_with(&params(), &Rules::new(100), &[], &mut rng, &cancel, &mut |_| {})
        } else {
            genetic::run(&params(), 100, &[], &mut rng, &cancel, &mut |_| {})
        };
        outcome.unwrap()
    };
    assert_eq!(both(true), both(false));
}

// --- a memory of scores shared between runs -------------------------------------------

/// A run of the usual settings from one random seed, held to `rules`.
fn run_by(rules: &Rules) -> genetic::Outcome {
    run_with(&params(), rules, &[], &mut rng(31), &AtomicBool::new(false), &mut |_| {}).unwrap()
}

fn sharing(scores: &Arc<ScoreCache>) -> Rules {
    Rules { scores: Some(scores.clone()), ..Rules::new(100) }
}

#[test]
fn a_run_with_a_shared_memory_ends_as_a_run_without_one() {
    let own = run_by(&Rules::new(100));
    let scores = Arc::new(ScoreCache::new(8, 100_000));

    let shared = run_by(&sharing(&scores));

    assert_eq!(shared, own);
    // Every tree it worked out is in the memory for the next run.
    assert!(own.scorings.fresh > 1000, "{:?}", own.scorings);
    assert_eq!(scores.tally().held, own.scorings.fresh);
}

#[test]
fn a_second_run_finds_the_scores_of_the_first() {
    let scores = Arc::new(ScoreCache::new(8, 100_000));
    let first = run_by(&sharing(&scores));

    let second = run_by(&sharing(&scores));

    assert_eq!(second.best, first.best);
    let scored = first.scorings.fresh + first.scorings.reused;
    assert_eq!(second.scorings, Scorings { fresh: 0, reused: scored });
}

#[test]
fn runs_held_to_other_rules_do_not_find_each_others_scores() {
    // 2n - 1 misses the first prime, and is the prime at n = 2, 3 and 4.
    let seeds = [tree("((2 * n) - 1)")];
    let seeds_only = HyperParams {
        population_size: 1,
        generations: 1,
        keep_pct: 1.0,
        crossover_pct: 0.0,
        random_pct: 0.0,
        ..params()
    };
    let scores = Arc::new(ScoreCache::new(8, 100_000));
    let run = |rules: &Rules| {
        run_with(&seeds_only, rules, &seeds, &mut rng(30), &AtomicBool::new(false), &mut |_| {}).unwrap()
    };

    let in_a_row = run(&sharing(&scores));
    let anywhere = run(&Rules { hit_rule: HitRule::Anywhere, ..sharing(&scores) });
    let longer = run(&Rules { stop_limit: 200, hit_rule: HitRule::Anywhere, ..sharing(&scores) });

    assert_eq!(in_a_row.best, None);
    assert_eq!(anywhere.best.unwrap().fitness, calculate_fitness_by(HitRule::Anywhere, &seeds[0], 100, 2.0));
    assert_eq!(longer.best.unwrap().fitness, calculate_fitness_by(HitRule::Anywhere, &seeds[0], 200, 2.0));
    assert_eq!(scores.tally().held, 3);
}

// --- the same trees from the same random seed -------------------------------------------

/// One number for a list of trees: FNV-1a over their printed forms, a line each.
fn fingerprint<'a>(trees: impl IntoIterator<Item = &'a Node>) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for tree in trees {
        for byte in tree.to_string().bytes().chain([b'\n']) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Forty trees bred from each other 400 times over: every child goes back among the parents,
/// so later children are made of parts that have been through many trees.
fn bred_pool(seed: u64, max_depth: usize, rates: &MutationRates) -> Vec<Node> {
    let mut rng = rng(seed);
    let mut pool: Vec<Node> = (0..40).map(|_| create_random_ast(0, max_depth, &mut rng)).collect();
    for round in 0..400 {
        let (first, second) = (&pool[round * 7 % 40], &pool[round * 11 % 40]);
        let child = mutate(&crossover(first, second, max_depth, &mut rng), rates, max_depth, &mut rng);
        pool[round * 13 % 40] = child;
    }
    pool
}

#[test]
fn breeding_from_a_fixed_seed_makes_the_same_trees_as_ever() {
    // The numbers were taken when every child was a copy of its parents, node for node.
    let every_kind = MutationRates { mutation_rate: 0.4, prune_rate: 0.2, duplicate_mutate_rate: 0.15 };
    let mostly_pruning = MutationRates { mutation_rate: 0.1, prune_rate: 0.6, duplicate_mutate_rate: 0.3 };
    let found = [
        fingerprint(&bred_pool(2026, 12, &every_kind)),
        fingerprint(&bred_pool(7, 9, &mostly_pruning)),
        fingerprint(&bred_pool(99, 20, &every_kind)),
    ];
    assert_eq!(found, [8526406532806131126, 9359836154976350637, 9540121271221305715]);
}

#[test]
fn a_run_from_a_fixed_seed_ends_as_ever() {
    // As above, for whole runs: the trees, their order, their scores and how many were met twice.
    let deep = HyperParams { population_size: 80, generations: 40, max_depth: 10, ..params() };
    let ending = |rules: &Rules, seed: u64| {
        let outcome = run_with(&deep, rules, &[], &mut rng(seed), &AtomicBool::new(false), &mut |_| {}).unwrap();
        let best = outcome.best.expect("something scored");
        let scorings = outcome.scorings;
        format!("{} = {} after {} fresh, {} reused", best.node, best.fitness.fitness, scorings.fresh, scorings.reused)
    };
    let anywhere = Rules { hit_rule: HitRule::Anywhere, ..Rules::new(100) };
    let shared = Rules { scores: Some(Arc::new(ScoreCache::new(8, 100_000))), ..Rules::new(100) };
    let found = [ending(&Rules::new(100), 5), ending(&anywhere, 6), ending(&shared, 5)];
    let in_a_row = "(isqrt((n + isqrt(n))) + n) = -132 after 1886 fresh, 690 reused";
    let at_any_n = "(n + floor((n ** sin(tan((n ** nroot(sin(n), sin(n)))))))) = -126 after 1902 fresh, 674 reused";
    assert_eq!(found, [in_a_row, at_any_n, in_a_row]);
}

// --- the memory of values ---------------------------------------------------------------

/// A memory of values asked from four nodes on. In a run as short as these the trees that
/// get past the filter are small.
fn values_for_small_trees() -> Arc<ValueCache> {
    Arc::new(ValueCache::new(8, 1_000_000, 10_000_000).asked_from(4))
}

fn run_deep(rules: &Rules) -> genetic::Outcome {
    let deep = HyperParams { population_size: 60, generations: 12, max_depth: 12, ..params() };
    run_with(&deep, rules, &[], &mut rng(33), &AtomicBool::new(false), &mut |_| {}).unwrap()
}

fn remembering(values: &Arc<ValueCache>, hit_rule: HitRule) -> Rules {
    Rules { hit_rule, values: Some(values.clone()), ..Rules::new(60) }
}

#[test]
fn a_run_with_a_memory_of_values_ends_as_a_run_without_one() {
    let values = values_for_small_trees();
    for hit_rule in HitRule::ALL {
        let own = run_deep(&Rules { hit_rule, ..Rules::new(60) });
        assert_eq!(run_deep(&remembering(&values, hit_rule)), own, "{hit_rule:?}");
    }
    let tally = values.tally();
    assert!(tally.asked > 1000 && tally.found > 100 && tally.held > 100, "{tally:?}");
}

#[test]
fn a_second_run_finds_the_values_of_the_first() {
    // Neither run shares its scores, so the second works every score out again, from the
    // values the first left.
    let values = values_for_small_trees();
    let first = run_deep(&remembering(&values, HitRule::Anywhere));
    let after_first = values.tally();
    let second = run_deep(&remembering(&values, HitRule::Anywhere));
    let after_second = values.tally();

    assert_eq!(second, first);
    assert!(after_second.found - after_first.found > after_first.found, "{after_second:?} after {after_first:?}");
    // Nothing new was worked out, so nothing new was kept.
    assert_eq!(after_second.held, after_first.held);
}

#[test]
fn a_run_without_a_memory_of_values_asks_none() {
    assert_eq!(Rules::new(60).values, None);
}
