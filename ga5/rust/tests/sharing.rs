//! Trees share their parts: a child holds the nodes of its parents wherever it does not differ
//! from them, and what a tree knows of itself (depth, size, counts) is what a walk would find.

use std::collections::HashSet;

use ga5::ast::Node;
use ga5::fitness::HitRule;
use ga5::genetic::{MutationRates, Step, create_random_ast, crossover, mutate, prune};
use ga5::parse::parse_expression;
use ga5::scores::score_key;
use rand::SeedableRng;
use rand::rngs::StdRng;

fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// A random tree of some thousands of nodes, as a depth limit of 30 gives.
fn large_tree(rng: &mut StdRng) -> Node {
    loop {
        let node = create_random_ast(0, 30, rng);
        if (2000..6000).contains(&node.count_nodes()) {
            return node;
        }
    }
}

/// Where a node is held. Two trees that hold a node at the same place share it.
fn place(node: &Node) -> usize {
    std::ptr::from_ref(node) as usize
}

/// The places of every node below the root.
fn places(node: &Node, out: &mut HashSet<usize>) {
    for operand in node.operands() {
        if out.insert(place(operand)) {
            places(operand, out);
        }
    }
}

fn places_of(trees: &[&Node]) -> HashSet<usize> {
    let mut out = HashSet::new();
    for tree in trees {
        places(tree, &mut out);
    }
    out
}

/// How many nodes below the root of `tree` are held nowhere in `known`. A node that is held
/// there is shared whole, with everything below it.
fn made_new(tree: &Node, known: &HashSet<usize>) -> usize {
    tree.operands().filter(|operand| !known.contains(&place(operand))).map(|operand| 1 + made_new(operand, known)).sum()
}

// --- what is shared -------------------------------------------------------------------

#[test]
fn a_copy_of_a_tree_makes_no_new_nodes() {
    let tree = large_tree(&mut rng(1));
    let copy = tree.clone();
    assert_eq!(made_new(&copy, &places_of(&[&tree])), 0);
}

#[test]
fn swapping_a_subtree_makes_new_nodes_only_on_the_way_down_to_it() {
    let mut rng = rng(2);
    let tree = large_tree(&mut rng);
    let known = places_of(&[&tree]);
    let replacement = parse_expression("sin((n + n))").unwrap();
    for position in [1, 2, tree.count_nodes() / 3, tree.count_nodes() / 2, tree.count_nodes() - 1] {
        let swapped = tree.with_replaced(position, &replacement);
        // The nodes from the root down to the swap, and the three of the replacement.
        let most = tree.depth() + replacement.count_nodes();
        let new = made_new(&swapped, &known);
        assert!(
            new <= most,
            "position {position}: {new} new nodes of {}, at most {most} wanted",
            swapped.count_nodes()
        );
    }
}

#[test]
fn a_crossing_makes_new_nodes_only_on_the_way_down_to_the_swap() {
    let mut rng = rng(3);
    let (first, second) = (large_tree(&mut rng), large_tree(&mut rng));
    let known = places_of(&[&first, &second]);
    for _ in 0..200 {
        let child = crossover(&first, &second, 31, &mut rng);
        let new = made_new(&child, &known);
        assert!(new <= first.depth(), "{new} new nodes in a child of {}", child.count_nodes());
    }
}

#[test]
fn a_mutation_pass_that_changes_nothing_makes_no_new_nodes() {
    let mut rng = rng(4);
    let tree = large_tree(&mut rng);
    let never = MutationRates { mutation_rate: 0.0, prune_rate: 0.5, duplicate_mutate_rate: 0.2 };
    let same = mutate(&tree, &never, 31, &mut rng);
    assert_eq!(same, tree);
    assert_eq!(made_new(&same, &places_of(&[&tree])), 0);
}

#[test]
fn a_mutation_pass_makes_new_nodes_only_around_what_it_changes() {
    // A pruning at one node in 500: a handful in a pass, each some way down the tree.
    let mut rng = rng(5);
    let tree = large_tree(&mut rng);
    let known = places_of(&[&tree]);
    let rare_pruning = MutationRates { mutation_rate: 0.002, prune_rate: 1.0, duplicate_mutate_rate: 0.0 };
    let passes = 100;
    let mut new = 0;
    let mut changed = 0;
    for _ in 0..passes {
        let mutated = mutate(&tree, &rare_pruning, 31, &mut rng);
        changed += usize::from(mutated != tree);
        new += made_new(&mutated, &known);
    }
    assert!(changed > passes / 2, "only {changed} of {passes} passes changed the tree");
    let nodes = tree.count_nodes();
    assert!(new < passes * nodes / 8, "{new} new nodes over {passes} passes of a tree of {nodes}");
}

#[test]
fn pruning_below_the_root_makes_new_nodes_only_on_the_way_down() {
    let mut rng = rng(6);
    let tree = large_tree(&mut rng);
    let known = places_of(&[&tree]);
    let mut below_the_root = 0;
    for _ in 0..100 {
        if let Step::Continue(pruned) = prune(tree.clone(), &mut rng) {
            below_the_root += 1;
            let new = made_new(&pruned, &known);
            assert!(new <= tree.depth(), "{new} new nodes in a pruned tree of {}", pruned.count_nodes());
        }
    }
    assert!(below_the_root > 20, "only {below_the_root} of 100 prunings went below the root");
}

// --- what a tree knows of itself -------------------------------------------------------

/// Trees that have been through many crossings and mutations, so that they hold shared parts.
fn bred_trees(seed: u64, max_depth: usize) -> Vec<Node> {
    let mut rng = rng(seed);
    let rates = MutationRates { mutation_rate: 0.3, prune_rate: 0.3, duplicate_mutate_rate: 0.3 };
    let mut pool: Vec<Node> = (0..30).map(|_| create_random_ast(0, max_depth, &mut rng)).collect();
    for round in 0..300 {
        let (first, second) = (&pool[round * 7 % 30], &pool[round * 11 % 30]);
        let child = mutate(&crossover(first, second, max_depth, &mut rng), &rates, max_depth, &mut rng);
        pool[round * 13 % 30] = child;
    }
    pool
}

fn walked_depth(node: &Node) -> usize {
    1 + node.operands().map(walked_depth).max().unwrap_or(0)
}

fn walked_count(node: &Node, counts: &dyn Fn(&Node) -> bool) -> usize {
    usize::from(counts(node)) + node.operands().map(|operand| walked_count(operand, counts)).sum::<usize>()
}

fn in_order<'a>(node: &'a Node, out: &mut Vec<&'a Node>) {
    out.push(node);
    for operand in node.operands() {
        in_order(operand, out);
    }
}

#[test]
fn a_bred_tree_knows_its_depth_and_its_counts_as_a_walk_finds_them() {
    for tree in bred_trees(11, 12).iter().chain(&bred_trees(12, 6)) {
        assert_eq!(tree.depth(), walked_depth(tree), "depth of {tree}");
        assert_eq!(tree.count_nodes(), walked_count(tree, &|_| true), "nodes of {tree}");
        assert_eq!(tree.has_variable(), walked_count(tree, &|node| matches!(node, Node::Var)) > 0);
        assert_eq!(tree.count_named_constants(), walked_count(tree, &|node| matches!(node, Node::Named(_))));
        assert_eq!(tree.count_int_constants(), walked_count(tree, &|node| matches!(node, Node::Int(_))));
        assert!(!tree.has_operator_outside_search(), "{tree}");
    }
}

#[test]
fn a_bred_tree_is_walked_root_first_then_each_operand_in_turn() {
    for tree in bred_trees(13, 12) {
        let mut walked = Vec::new();
        in_order(&tree, &mut walked);
        assert_eq!(walked.len(), tree.count_nodes());
        for (position, node) in walked.iter().enumerate() {
            assert_eq!(place(tree.node_at(position)), place(node), "position {position} of {tree}");
        }
        let inner: Vec<usize> = (1..walked.len()).filter(|&position| !walked[position].is_leaf()).collect();
        assert_eq!(tree.inner_positions(), inner, "inner positions of {tree}");
        assert_eq!(tree.count_inner_operators(), inner.len());
        let found: Vec<usize> = (0..inner.len()).map(|which| tree.inner_position(which)).collect();
        assert_eq!(found, inner, "each inner position of {tree}, found alone");
    }
}

#[test]
fn a_bred_tree_and_the_same_tree_read_from_text_have_one_score_key() {
    // Every leaf of a bred tree is n, so its text reads back as the same tree, built afresh.
    let key = |node: &Node| score_key(HitRule::InARow, 100, 2.0, node);
    let trees = bred_trees(14, 10);
    let mut keys = HashSet::new();
    let mut texts = HashSet::new();
    for tree in &trees {
        let read = parse_expression(&tree.to_string()).unwrap();
        assert_eq!(&read, tree);
        assert_eq!(key(&read), key(tree), "{tree}");
        keys.insert(key(tree));
        texts.insert(tree.to_string());
    }
    assert_eq!(keys.len(), texts.len(), "trees that differ have keys that differ");
}

#[test]
fn trees_that_differ_in_one_place_have_score_keys_that_differ() {
    let key = |text: &str| score_key(HitRule::InARow, 100, 2.0, &parse_expression(text).unwrap());
    let texts = [
        "(n + sin(n))",
        "(sin(n) + n)",
        "(n - sin(n))",
        "(n + cos(n))",
        "(n + sin(sin(n)))",
        "((n + n) + sin(n))",
        "(n + (n + sin(n)))",
        "if(n, sin(n), cos(n))",
        "if(n, cos(n), sin(n))",
        "if(sin(n), n, cos(n))",
        "(n + 1)",
        "(n + 1.0)",
        "(n + 2)",
        "(n + pi)",
        "(n + e)",
    ];
    let keys: HashSet<u128> = texts.iter().map(|text| key(text)).collect();
    assert_eq!(keys.len(), texts.len());
    // A constant the search placed is not the constant read from text.
    let placed = Node::binary(ga5::ast::BinaryOp::Pow, Node::Var, Node::Int(3));
    assert_ne!(score_key(HitRule::InARow, 100, 2.0, &placed), key("(n ** 3)"));
}
