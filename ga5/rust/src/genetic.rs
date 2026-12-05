//! The genetic algorithm: random trees, crossover, mutation, and the generation loop.
//!
//! Ported from `evolve.py`. Where the two make the same draw they make it in the same order
//! and with the same probabilities; the random streams themselves differ from Python's. The
//! crate's front page lists the draws and rules that are not the original's.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rand::Rng;

use crate::ast::{BinaryOp, Node, Operand, UnaryOp};
use crate::fitness::{Fitness, HitRule, MAX_STOP_LIMIT, calculate_fitness_in};
use crate::rng::{below, pick, unit};
use crate::scores::{ScoreCache, score_key};
use crate::values::ValueCache;

/// How many times crossover retries before returning the first parent unchanged.
const CROSSOVER_ATTEMPTS: usize = 20;

/// Settings of one genetic-algorithm run; the values hyperparameter tuning searches over.
#[derive(Clone, Debug, PartialEq)]
pub struct HyperParams {
    pub population_size: usize,
    pub generations: usize,
    pub max_depth: usize,
    /// Share of each generation carried over unchanged: the best ones, the best formula of
    /// each function before a second spelling of any.
    pub keep_pct: f64,
    /// Share bred from the kept ones by crossover and mutation.
    pub crossover_pct: f64,
    /// Share made of fresh random trees.
    pub random_pct: f64,
    /// Exponent on n in the match score; higher rewards later matches more.
    pub match_weight_factor: f64,
    pub mutation_rate: f64,
    pub prune_rate: f64,
    pub duplicate_mutate_rate: f64,
}

impl HyperParams {
    pub fn rates(&self) -> MutationRates {
        MutationRates {
            mutation_rate: self.mutation_rate,
            prune_rate: self.prune_rate,
            duplicate_mutate_rate: self.duplicate_mutate_rate,
        }
    }

    /// How many of each generation are kept, bred, and random.
    pub fn counts(&self) -> (usize, usize, usize) {
        let keep = (self.population_size as f64 * self.keep_pct) as usize;
        let bred = (self.population_size as f64 * self.crossover_pct) as usize;
        let random = self.population_size.saturating_sub(keep + bred);
        (keep, bred, random)
    }

    pub fn validate(&self, stop_limit: usize) -> Result<(), ConfigError> {
        let fail = |message: String| Err(ConfigError(message));
        if (self.keep_pct + self.crossover_pct + self.random_pct - 1.0).abs() > 0.001 {
            return fail(format!(
                "keep, crossover and random shares must sum to 1 (got {:.3})",
                self.keep_pct + self.crossover_pct + self.random_pct
            ));
        }
        if self.population_size == 0 {
            return fail("population size must be at least 1".to_string());
        }
        if stop_limit == 0 || stop_limit > MAX_STOP_LIMIT {
            return fail(format!("stop limit must be between 1 and {MAX_STOP_LIMIT} (got {stop_limit})"));
        }
        let (keep, bred, _) = self.counts();
        if keep == 0 && bred > 0 {
            return fail(format!(
                "keep share {:.3} of population {} leaves no parents to breed from",
                self.keep_pct, self.population_size
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MutationRates {
    /// Chance that a node is mutated at all.
    pub mutation_rate: f64,
    /// Of mutations, the share that prune.
    pub prune_rate: f64,
    /// Of mutations, the share that duplicate a subtree and mutate the copy.
    pub duplicate_mutate_rate: f64,
}

// --- random trees ---------------------------------------------------------------------

/// A random tree. Called with `depth` 0 it is an operator at the root and at most
/// `max_depth + 1` nodes deep.
///
/// Every leaf is `n`. `evolve.py` makes half its leaves named constants and puts an integer
/// constant under three in ten powers, roots and logarithms; the filter turns away most
/// trees with an operand that holds no `n`, so those draws were spent on trees with no score.
pub fn create_random_ast<R: Rng + ?Sized>(depth: usize, max_depth: usize, rng: &mut R) -> Node {
    if depth >= max_depth || (depth > 0 && unit(rng) < 0.3) {
        return Node::Var;
    }
    if unit(rng) < 0.7 {
        // One draw among the two-operand operators and the choice.
        let Some(&op) = BinaryOp::SEARCH.get(below(rng, BinaryOp::SEARCH.len() + 1)) else {
            let condition = create_random_ast(depth + 1, max_depth, rng);
            let then = create_random_ast(depth + 1, max_depth, rng);
            let otherwise = create_random_ast(depth + 1, max_depth, rng);
            return Node::if_else(condition, then, otherwise);
        };
        let left = create_random_ast(depth + 1, max_depth, rng);
        let right = create_random_ast(depth + 1, max_depth, rng);
        Node::binary(op, left, right)
    } else {
        let op = *pick(rng, &UnaryOp::SEARCH);
        Node::unary(op, create_random_ast(depth + 1, max_depth, rng))
    }
}

// --- crossover ------------------------------------------------------------------------

/// A copy of `parent1` with one random subtree swapped for a random subtree of `parent2`.
///
/// Retries while the result would be deeper than `max_depth` or would misplace an integer
/// constant; gives `parent1` back unchanged if no attempt works.
pub fn crossover<R: Rng + ?Sized>(parent1: &Node, parent2: &Node, max_depth: usize, rng: &mut R) -> Node {
    let count1 = parent1.count_nodes();
    let count2 = parent2.count_nodes();
    let depth1 = parent1.depth();

    for _ in 0..CROSSOVER_ATTEMPTS {
        let target = below(rng, count1);
        let donor = parent2.node_at(below(rng, count2));
        // An integer constant is only valid in specific slots, so it never moves on its own.
        if matches!(donor, Node::Int(_)) {
            continue;
        }
        let donor_depth = donor.depth();

        if target == 0 {
            if donor_depth <= max_depth && donor.validate_int_constants() {
                return donor.clone();
            }
        } else {
            let replaced_depth = parent1.node_at(target).depth();
            if depth1 - replaced_depth + donor_depth <= max_depth {
                let child = parent1.with_replaced(target, donor);
                if child.validate_int_constants() {
                    return child;
                }
            }
        }
    }
    parent1.clone()
}

// --- mutation -------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MutationKind {
    /// Replace an operator by one of its operands.
    Prune,
    /// Combine a subtree with a mutated copy of itself under a new binary operator.
    DuplicateMutate,
    /// Swap the operator at this node, or swap a leaf for another leaf.
    OperatorChange,
    /// Replace the whole tree with a random one.
    FullReplacement,
    /// Replace a subtree below the root with a random one.
    SubtreeReplacement,
}

/// Which mutation a draw in [0, 1) selects. Prune and duplicate take their rates; the
/// remainder splits 33% operator change, 33% full replacement, 34% subtree replacement.
pub fn choose_mutation(draw: f64, prune_rate: f64, duplicate_mutate_rate: f64) -> MutationKind {
    let rest = 1.0 - prune_rate - duplicate_mutate_rate;
    if draw < prune_rate {
        MutationKind::Prune
    } else if draw < prune_rate + duplicate_mutate_rate {
        MutationKind::DuplicateMutate
    } else if draw < prune_rate + duplicate_mutate_rate + rest * 0.33 {
        MutationKind::OperatorChange
    } else if draw < prune_rate + duplicate_mutate_rate + rest * 0.66 {
        MutationKind::FullReplacement
    } else {
        MutationKind::SubtreeReplacement
    }
}

/// What a mutation operator hands back.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// The finished result; the operands are not visited.
    Done(Node),
    /// Mutation goes on into the operands of this tree.
    Continue(Node),
}

/// Half the time: the root is replaced by one of its operands. Otherwise: one operator
/// below the root is replaced by one of its operands.
pub fn prune<R: Rng + ?Sized>(node: Node, rng: &mut R) -> Step {
    if unit(rng) < 0.5 {
        return match node {
            Node::Unary(_, child) => Step::Done(child.into_node()),
            Node::Binary(_, left, right) => Step::Done(if unit(rng) < 0.5 { left } else { right }.into_node()),
            Node::If(condition, then, otherwise) => Step::Done(
                match below(rng, 3) {
                    0 => condition,
                    1 => then,
                    _ => otherwise,
                }
                .into_node(),
            ),
            leaf => Step::Continue(leaf),
        };
    }

    let inner = node.count_inner_operators();
    if inner == 0 {
        return Step::Continue(node);
    }
    let position = node.inner_position(below(rng, inner));
    let replacement = match node.node_at(position) {
        Node::Unary(_, child) => child,
        Node::Binary(_, left, right) => {
            if unit(rng) < 0.5 {
                left
            } else {
                right
            }
        }
        Node::If(condition, then, otherwise) => [condition, then, otherwise][below(rng, 3)],
        _ => unreachable!("inner positions hold operators"),
    };
    // Lifting an integer constant would put it where none is allowed.
    if matches!(**replacement, Node::Int(_)) {
        return Step::Done(node);
    }
    let pruned = node.with_replaced(position, replacement);
    Step::Continue(pruned)
}

/// Pick a subtree S, mutate a copy S', and put `S op S'` in its place if depth allows.
fn duplicate_mutate<R: Rng + ?Sized>(
    node: Node,
    prune_rate: f64,
    max_depth: usize,
    level: usize,
    walk: &mut Walk,
    rng: &mut R,
) -> Step {
    let current_depth = node.depth();
    let position = below(rng, node.count_nodes());
    let subtree = node.node_at(position).clone();
    let copy_rates = MutationRates { mutation_rate: 1.0, prune_rate, duplicate_mutate_rate: 0.0 };
    let mutated_copy = mutated(&subtree, &copy_rates, max_depth, level, walk, rng).unwrap_or_else(|| subtree.clone());
    let op = *pick(rng, &BinaryOp::SEARCH);
    let subtree_depth = subtree.depth();
    let combined = Node::binary(op, subtree, mutated_copy);
    let combined_depth = combined.depth();

    if position == 0 {
        if combined_depth <= max_depth && combined.validate_int_constants() {
            return Step::Done(combined);
        }
    } else if current_depth - subtree_depth + combined_depth <= max_depth {
        let result = node.with_replaced(position, &combined);
        if result.validate_int_constants() {
            return Step::Continue(result);
        }
    }
    Step::Continue(node)
}

/// A leaf becomes the variable; an operator becomes another operator of the same arity,
/// keeping its operands. A choice, the one operator of its arity, swaps its two cases.
pub fn operator_change<R: Rng + ?Sized>(node: Node, rng: &mut R) -> Step {
    match node {
        Node::If(condition, then, otherwise) => Step::Continue(Node::If(condition, otherwise, then)),
        Node::Unary(_, child) => Step::Continue(Node::Unary(*pick(rng, &UnaryOp::SEARCH), child)),
        Node::Binary(_, left, right) => {
            let allowed: &[BinaryOp] =
                if matches!(*right, Node::Int(_)) { &BinaryOp::INT_RIGHT } else { &BinaryOp::SEARCH };
            Step::Continue(Node::Binary(*pick(rng, allowed), left, right))
        }
        _leaf => Step::Done(Node::Var),
    }
}

/// Replace one subtree below the root with a random tree, if depth allows.
pub fn subtree_replacement<R: Rng + ?Sized>(node: Node, max_depth: usize, rng: &mut R) -> Step {
    let count = node.count_nodes();
    if count <= 1 {
        return Step::Continue(node);
    }
    let current_depth = node.depth();
    let position = 1 + below(rng, count - 1);
    let replaced_depth = node.node_at(position).depth();
    let replacement = create_random_ast(0, max_depth, rng);

    if current_depth - replaced_depth + replacement.depth() <= max_depth {
        let result = node.with_replaced(position, &replacement);
        if result.validate_int_constants() {
            return Step::Continue(result);
        }
    }
    Step::Done(node)
}

/// Deepest level below the root that one mutation pass descends to.
///
/// A pass mutates a node and then moves into its operands, and the mutation may have added
/// tree below. With a duplicate rate near 1 and little pruning, more is added per level than
/// is consumed, and the pass would descend without end (the Python original recurses until
/// its recursion limit). Under the rates tuning draws (duplicate rate at most 0.5) the
/// deepest pass in 6,400 trials reached level 46 and 337 node visits, so these limits leave
/// ordinary runs untouched.
pub const MUTATION_LEVEL_LIMIT: usize = 200;

/// Most node visits in one mutation pass. See `MUTATION_LEVEL_LIMIT`.
pub const MUTATION_VISIT_LIMIT: usize = 20_000;

/// What is left of one mutation pass's budget.
struct Walk {
    visits_left: usize,
}

/// Mutate a tree: each node, top down, is mutated with probability `mutation_rate`.
///
/// The result shares with `node` every part the pass left as it was.
pub fn mutate<R: Rng + ?Sized>(node: &Node, rates: &MutationRates, max_depth: usize, rng: &mut R) -> Node {
    let mut walk = Walk { visits_left: MUTATION_VISIT_LIMIT };
    mutated(node, rates, max_depth, 0, &mut walk, rng).unwrap_or_else(|| node.clone())
}

/// One mutation pass over a tree, from `level` below the root of the whole pass. `None` when
/// it leaves the tree as it was, so that whoever holds the tree keeps holding it.
fn mutated<R: Rng + ?Sized>(
    node: &Node,
    rates: &MutationRates,
    max_depth: usize,
    level: usize,
    walk: &mut Walk,
    rng: &mut R,
) -> Option<Node> {
    if level > MUTATION_LEVEL_LIMIT || walk.visits_left == 0 {
        return None;
    }
    walk.visits_left -= 1;

    let mut changed: Option<Node> = None;
    if unit(rng) < rates.mutation_rate {
        // A copy of a tree is its root and a hold on each operand.
        let step = match choose_mutation(unit(rng), rates.prune_rate, rates.duplicate_mutate_rate) {
            MutationKind::Prune => prune(node.clone(), rng),
            MutationKind::DuplicateMutate => {
                duplicate_mutate(node.clone(), rates.prune_rate, max_depth, level, walk, rng)
            }
            MutationKind::OperatorChange => operator_change(node.clone(), rng),
            MutationKind::FullReplacement => Step::Done(create_random_ast(0, max_depth, rng)),
            MutationKind::SubtreeReplacement => subtree_replacement(node.clone(), max_depth, rng),
        };
        match step {
            Step::Done(result) => return (!result.is_same_tree(node)).then_some(result),
            Step::Continue(result) => changed = (!result.is_same_tree(node)).then_some(result),
        }
    }
    let current = changed.as_ref().unwrap_or(node);

    // Operands at the depth limit are left alone.
    let mut mutated_operands: [Option<Operand>; 3] = [None, None, None];
    for (operand, mutated_operand) in current.held().zip(&mut mutated_operands) {
        if operand.depth() < max_depth {
            *mutated_operand = mutated(operand, rates, max_depth, level + 1, walk, rng).map(Operand::new);
        }
    }
    if mutated_operands.iter().all(Option::is_none) {
        return changed;
    }
    let mut mutated_operands = mutated_operands.into_iter();
    Some(current.with_operands(|operand| mutated_operands.next().flatten().unwrap_or_else(|| operand.clone())))
}

// --- generation loop ------------------------------------------------------------------

/// The best expression of a run, with its score.
#[derive(Clone, Debug, PartialEq)]
pub struct Best {
    pub node: Node,
    pub fitness: Fitness,
}

/// Reported after each generation.
#[derive(Clone, Copy, Debug)]
pub struct Progress<'a> {
    /// Generations completed so far.
    pub generation: usize,
    /// Generations the run is set to do.
    pub generations: usize,
    pub best: Option<&'a Best>,
}

/// How many trees a run scored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scorings {
    /// Trees worked out in full.
    pub fresh: usize,
    /// Trees whose score was at hand: the run had met them before or, with a shared memory
    /// ([`Rules::scores`]), some run had.
    pub reused: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// `None` when no expression ever scored below infinity.
    pub best: Option<Best>,
    pub generations_run: usize,
    /// True when the run stopped on the cancel flag before its last generation.
    pub cancelled: bool,
    /// True when the run stopped on its stall limit before its last generation.
    pub stalled: bool,
    pub scorings: Scorings,
}

/// What a run is held to besides its tuned settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rules {
    /// Formulas are scored on the first this-many primes.
    pub stop_limit: usize,
    /// Which matched primes a score counts.
    pub hit_rule: HitRule,
    /// The run ends after this many generations in a row that left its best formula
    /// computing the same function ([`Fitness::signature`]); a shorter spelling of that
    /// function does not count as a change. `None`: the run does all its generations.
    pub stall_limit: Option<usize>,
    /// A memory of scores the run shares with other runs: it takes from it the score of any
    /// formula a run has met under the same rules, and puts in the ones it works out. `None`:
    /// the run keeps its own, and they end with it.
    pub scores: Option<Arc<ScoreCache>>,
    /// A memory of what formulas' parts come to at each n, shared in the same way: scoring a
    /// formula takes from it every part some run has worked out, under any rules. `None`:
    /// every formula is worked out whole.
    pub values: Option<Arc<ValueCache>>,
}

impl Rules {
    /// The rules of `evolve.py`: primes matched in a row count, a run does all its
    /// generations, and it keeps its scores to itself.
    pub fn new(stop_limit: usize) -> Rules {
        Rules { stop_limit, hit_rule: HitRule::InARow, stall_limit: None, scores: None, values: None }
    }
}

/// Most scores a run remembers at once. Past it the run forgets them all and starts again,
/// which keeps a long run's memory bounded (a score with its key takes about 64 bytes).
const REMEMBERED_SCORES: usize = 100_000;

/// The scores of the trees a run has met. Breeding keeps making trees the run has seen, and a
/// tree's score never changes, so each is worked out once: by this run, or with a shared
/// memory by whichever run met it first.
struct ScoreBook {
    hit_rule: HitRule,
    stop_limit: usize,
    match_weight_factor: f64,
    shared: Option<Arc<ScoreCache>>,
    values: Option<Arc<ValueCache>>,
    /// The run's own memory, used when there is no shared one.
    scores: HashMap<u128, Fitness>,
    scorings: Scorings,
}

impl ScoreBook {
    fn new(rules: &Rules, match_weight_factor: f64) -> ScoreBook {
        ScoreBook {
            hit_rule: rules.hit_rule,
            stop_limit: rules.stop_limit,
            match_weight_factor,
            shared: rules.scores.clone(),
            values: rules.values.clone(),
            scores: HashMap::new(),
            scorings: Scorings::default(),
        }
    }

    /// The score of a tree no memory of scores holds.
    fn work_out(&self, node: &Node) -> Fitness {
        calculate_fitness_in(self.values.as_deref(), self.hit_rule, node, self.stop_limit, self.match_weight_factor)
    }

    fn score(&mut self, node: &Node) -> Fitness {
        let key = score_key(self.hit_rule, self.stop_limit, self.match_weight_factor, node);
        if let Some(shared) = &self.shared {
            if let Some(known) = shared.get(key) {
                self.scorings.reused += 1;
                return known;
            }
            // Worked out with no lock held: two runs may both do it, and put in the same score.
            let fitness = self.work_out(node);
            self.scorings.fresh += 1;
            shared.put(key, fitness);
            return fitness;
        }
        if let Some(known) = self.scores.get(&key) {
            self.scorings.reused += 1;
            return *known;
        }
        let fitness = self.work_out(node);
        self.scorings.fresh += 1;
        if self.scores.len() >= REMEMBERED_SCORES {
            self.scores.clear();
        }
        self.scores.insert(key, fitness);
        fitness
    }
}

struct Individual {
    node: Node,
    /// Kept across generations for survivors; the score of a tree never changes.
    fitness: Option<Fitness>,
}

impl Individual {
    fn new(node: Node) -> Individual {
        Individual { node, fitness: None }
    }
}

/// A ranked population with the best formula of each function moved to the front, in rank
/// order, and the rest behind them, in rank order. Cutting it to length then keeps one
/// formula of every function before it keeps a second spelling of any. A formula with no
/// score computes no function that counts.
fn one_of_each_function_first(ranked: Vec<Individual>) -> Vec<Individual> {
    let mut met = HashSet::new();
    let (mut firsts, rest): (Vec<Individual>, Vec<Individual>) = ranked.into_iter().partition(|individual| {
        individual.fitness.and_then(|fitness| fitness.signature).is_some_and(|signature| met.insert(signature))
    });
    firsts.extend(rest);
    firsts
}

/// Run the genetic algorithm by the rules of `evolve.py`: [`run_with`] and [`Rules::new`].
pub fn run<R: Rng + ?Sized>(
    params: &HyperParams,
    stop_limit: usize,
    seeds: &[Node],
    rng: &mut R,
    cancel: &AtomicBool,
    on_generation: &mut dyn FnMut(&Progress),
) -> Result<Outcome, ConfigError> {
    run_with(params, &Rules::new(stop_limit), seeds, rng, cancel, on_generation)
}

/// Run the genetic algorithm.
///
/// The first generation holds every seed plus random trees up to the population size. Each
/// generation keeps the best share, breeds a share from them, and fills up with random trees.
/// The share kept holds the best formula of each function before a second spelling of any.
/// `cancel` is checked before each generation; `on_generation` is called after each.
pub fn run_with<R: Rng + ?Sized>(
    params: &HyperParams,
    rules: &Rules,
    seeds: &[Node],
    rng: &mut R,
    cancel: &AtomicBool,
    on_generation: &mut dyn FnMut(&Progress),
) -> Result<Outcome, ConfigError> {
    params.validate(rules.stop_limit)?;
    let (keep_count, bred_count, random_count) = params.counts();
    let rates = params.rates();

    let mut population: Vec<Individual> = seeds.iter().cloned().map(Individual::new).collect();
    while population.len() < params.population_size {
        population.push(Individual::new(create_random_ast(0, params.max_depth, rng)));
    }

    let mut book = ScoreBook::new(rules, params.match_weight_factor);
    let mut best: Option<Best> = None;
    let mut generations_run = 0;
    let mut cancelled = false;
    let mut stalled = false;
    // Generations in a row that left the best formula computing the same function.
    let mut unchanged_generations = 0;

    for _ in 0..params.generations {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }

        for individual in &mut population {
            if individual.fitness.is_none() {
                individual.fitness = Some(book.score(&individual.node));
            }
        }
        let score = |individual: &Individual| individual.fitness.expect("scored above").fitness;
        // Stable, so equal scores keep their order, as in the original.
        population.sort_by(|a, b| score(a).total_cmp(&score(b)));

        let leader = &population[0];
        let leader_fitness = leader.fitness.expect("scored above");
        let previous_best = best.as_ref().map_or(f64::INFINITY, |b| b.fitness.fitness);
        let previous_function = best.as_ref().and_then(|b| b.fitness.signature);
        if leader_fitness.fitness < previous_best {
            best = Some(Best { node: leader.node.clone(), fitness: leader_fitness });
        }
        if best.as_ref().and_then(|b| b.fitness.signature) == previous_function {
            unchanged_generations += 1;
        } else {
            unchanged_generations = 0;
        }

        population = one_of_each_function_first(population);
        population.truncate(keep_count);
        for _ in 0..bred_count {
            let parent1 = &pick(rng, &population[..keep_count]).node;
            let parent2 = &pick(rng, &population[..keep_count]).node;
            let child = crossover(parent1, parent2, params.max_depth, rng);
            let child = mutate(&child, &rates, params.max_depth, rng);
            population.push(Individual::new(child));
        }
        for _ in 0..random_count {
            population.push(Individual::new(create_random_ast(0, params.max_depth, rng)));
        }

        generations_run += 1;
        on_generation(&Progress { generation: generations_run, generations: params.generations, best: best.as_ref() });

        if generations_run < params.generations && rules.stall_limit.is_some_and(|limit| unchanged_generations >= limit)
        {
            stalled = true;
            break;
        }
    }

    Ok(Outcome { best, generations_run, cancelled, stalled, scorings: book.scorings })
}
