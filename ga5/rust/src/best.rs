//! The best loop: run the genetic algorithm again and again with the best settings found by
//! tuning, starting each run from a tier of the seeds file, and add what it finds to the seeds.
//!
//! Port of `best.py`. Several runs go side by side in one process and share the seeds file;
//! the Python script ran one, and was started several times over for the same effect.
//!
//! Seeds and the best of a session go by function, not by spelling ([`Fitness::signature`]):
//! a run starts from one seed of each function, the formula a run ends on joins the seeds file
//! only when no seed of its function scores as well, and a run is a new best only when it
//! brings another function than the best so far.
//!
//! A run does not keep what it finds to its end: a formula of its that scores better than
//! every seed in the file goes into the file in the generation it turns up
//! ([`add_seed_if_best`]). The other workers start their next runs from it, and it is there
//! if the run never ends.
//!
//! The runs of a session may count hits by all four rules at once ([`Hits::Auto`]): each run
//! draws its rule at random as it starts, and all of them work on the one seeds file.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use chrono::Local;
use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};

use crate::AnyError;
use crate::fitness::{Fitness, HitRule, calculate_fitness_by};
use crate::genetic::{self, ConfigError, HyperParams, Rules};
use crate::hyper::{WORKER_STACK_BYTES, evaluate_params, master_rng, throttled};
use crate::notify::Notifier;
use crate::parse::parse_expression;
use crate::rng::{below, pick};
use crate::scores::ScoreCache;
use crate::store::{self, RunRow, RunWriter, SEEDS_FILE, Seed};
use crate::values::ValueCache;

/// Most seeds one run starts from.
pub const MAX_SEEDS_PER_RUN: usize = 50;

/// How a run picks its starting seeds. Each is equally likely.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Split {
    /// The seeds, best first, cut in three tiers; the run draws from one.
    Thirds,
    /// Cut in four tiers.
    Quarters,
    /// No seeds: a run from random formulas only.
    Fresh,
}

impl Split {
    pub fn name(self) -> &'static str {
        match self {
            Split::Thirds => "thirds",
            Split::Quarters => "quarters",
            Split::Fresh => "fresh",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SeedChoice {
    pub split: Split,
    /// `top`, `middle`, `bottom`, `upper_mid`, `lower_mid`, `all` (the drawn tier was empty),
    /// or `fresh start`.
    pub tier: &'static str,
    /// Seeds in the drawn tier.
    pub available: usize,
    /// The seeds to start from: up to `MAX_SEEDS_PER_RUN` of the tier, in random order.
    pub seeds: Vec<Seed>,
}

/// A part of the seed list, with out-of-range ends clipped as Python slices are.
fn part(seeds: &[Seed], from: usize, to: usize) -> &[Seed] {
    let from = from.min(seeds.len());
    let to = to.clamp(from, seeds.len());
    &seeds[from..to]
}

/// `count` distinct items in random order.
fn sample<T: Clone, R: Rng + ?Sized>(items: &[T], count: usize, rng: &mut R) -> Vec<T> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    for position in 0..count {
        let other = position + below(rng, order.len() - position);
        order.swap(position, other);
    }
    order[..count].iter().map(|&index| items[index].clone()).collect()
}

/// Pick the starting seeds for one run from `seeds` (best first).
pub fn choose_seeds<R: Rng + ?Sized>(seeds: &[Seed], rng: &mut R) -> SeedChoice {
    let fresh = |tier| SeedChoice { split: Split::Fresh, tier, available: 0, seeds: Vec::new() };
    if seeds.is_empty() {
        return fresh("fresh start (no seeds available)");
    }
    let split = *pick(rng, &[Split::Thirds, Split::Quarters, Split::Fresh]);
    let count = seeds.len();
    let tiers: Vec<(&'static str, &[Seed])> = match split {
        Split::Fresh => return fresh("fresh start"),
        Split::Thirds => {
            let third = (count / 3).max(1);
            vec![
                ("top", part(seeds, 0, third)),
                ("middle", part(seeds, third, third * 2)),
                ("bottom", part(seeds, third * 2, count)),
            ]
        }
        Split::Quarters => {
            let quarter = (count / 4).max(1);
            vec![
                ("top", part(seeds, 0, quarter)),
                ("upper_mid", part(seeds, quarter, quarter * 2)),
                ("lower_mid", part(seeds, quarter * 2, quarter * 3)),
                ("bottom", part(seeds, quarter * 3, count)),
            ]
        }
    };
    let (mut tier, mut selected) = *pick(rng, &tiers);
    if selected.is_empty() {
        (tier, selected) = ("all", seeds);
    }
    let take = selected.len().min(MAX_SEEDS_PER_RUN);
    SeedChoice { split, tier, available: selected.len(), seeds: sample(selected, take, rng) }
}

/// The seeds file, or no seeds when there is no file yet.
fn read_seeds(path: &Path) -> store::Result<Vec<Seed>> {
    if path.exists() { store::load_seeds(path) } else { Ok(Vec::new()) }
}

/// The score a formula gets in a run of this session that counts hits by `rule`, or `None`
/// when its text cannot be read.
fn score_of(expression: &str, config: &BestConfig, rule: HitRule) -> Option<Fitness> {
    let node = parse_expression(expression).ok()?;
    Some(calculate_fitness_by(rule, &node, config.stop_limit, config.params.match_weight_factor))
}

/// Add a formula to the seeds file unless it is already there, or a seed of the same function
/// scores at least as well in a run of this session that counts hits by `rule`. The file is
/// read again first, so seeds written by another program since the last look are kept. No seed
/// is ever taken out of the file.
///
/// Returns whether it was added, and how many seeds the file now holds.
pub fn add_seed_if_new(path: &Path, seed: Seed, config: &BestConfig, rule: HitRule) -> store::Result<(bool, usize)> {
    let mut seeds = read_seeds(path)?;
    if seeds.iter().any(|existing| existing.expression == seed.expression) {
        return Ok((false, seeds.len()));
    }
    if let Some(Fitness { fitness, signature: Some(function), .. }) = score_of(&seed.expression, config, rule) {
        let as_good = |existing: &Seed| {
            score_of(&existing.expression, config, rule)
                .is_some_and(|score| score.signature == Some(function) && score.fitness <= fitness)
        };
        if seeds.iter().any(as_good) {
            return Ok((false, seeds.len()));
        }
    }
    seeds.push(seed);
    seeds.sort_by(|a, b| a.fitness.total_cmp(&b.fitness));
    store::save_seeds(path, &seeds)?;
    Ok((true, seeds.len()))
}

/// Add a formula to the seeds file if it scores better than every seed there, the formula and
/// the seeds each scored afresh as a run of this session that counts hits by `rule` scores
/// them. A run offers its best formula this way while it is still going, so that what it has
/// found does not wait for its end, and is not lost when the run is dropped. The file is read
/// again first, as in [`add_seed_if_new`]. A formula without a score is not added.
///
/// Returns whether it was added, how many seeds the file now holds, and the lowest score
/// among them: infinite when none of them has a score.
pub fn add_seed_if_best(
    path: &Path,
    seed: Seed,
    config: &BestConfig,
    rule: HitRule,
) -> store::Result<(bool, usize, f64)> {
    let mut seeds = read_seeds(path)?;
    let score = |expression: &str| score_of(expression, config, rule).map_or(f64::INFINITY, |score| score.fitness);
    let lowest = seeds.iter().map(|existing| score(&existing.expression)).fold(f64::INFINITY, f64::min);
    let offered = score(&seed.expression);
    // Never true of a formula without a score, whose score is infinite.
    if offered < lowest {
        seeds.push(seed);
        seeds.sort_by(|a, b| a.fitness.total_cmp(&b.fitness));
        store::save_seeds(path, &seeds)?;
        Ok((true, seeds.len(), offered))
    } else {
        Ok((false, seeds.len(), lowest))
    }
}

/// The seeds a run of this session that counts hits by `rule` may start from, best first: one
/// for each function.
///
/// Every seed is scored afresh, as the scores in the file come from other stop limits and
/// rules. A seed with no score is left out. Of several spellings of one function the one that
/// scores best stays. A seed whose text cannot be read stays as the file has it, for the run
/// that draws it to report.
pub fn seeds_to_start_from(seeds: &[Seed], config: &BestConfig, rule: HitRule) -> Vec<Seed> {
    let mut scored: Vec<(Seed, Option<u64>)> = Vec::new();
    for seed in seeds {
        match score_of(&seed.expression, config, rule) {
            None => scored.push((seed.clone(), None)),
            Some(Fitness { fitness, matches, signature: Some(function), .. }) => {
                scored.push((Seed { fitness, matches, expression: seed.expression.clone() }, Some(function)));
            }
            Some(_unscored) => {}
        }
    }
    scored.sort_by(|a, b| a.0.fitness.total_cmp(&b.0.fitness));
    let mut met = HashSet::new();
    scored
        .into_iter()
        .filter(|(_, function)| function.is_none_or(|function| met.insert(function)))
        .map(|(seed, _)| seed)
        .collect()
}

/// What the best loop starts with.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub seeds: Vec<Seed>,
    /// True when there was no seeds file and one was just built from the newest tuning log.
    pub seeds_created: bool,
    /// The tuning log the settings come from.
    pub tuning_file: PathBuf,
    pub params: HyperParams,
    /// The fitness those settings reached in tuning.
    pub params_fitness: f64,
}

/// Find the settings and seeds for the best loop.
///
/// Settings: the best row of `tuning_file`, or of the newest tuning log in `data_dir`.
/// Seeds: `seeds.csv`; when there is none, it is built from every distinct formula in the
/// newest tuning log.
pub fn prepare(data_dir: &Path, tuning_file: Option<&Path>) -> Result<Prepared, AnyError> {
    let newest = store::latest_tuning_file(data_dir)?
        .ok_or_else(|| format!("no hyperparameter_evolution_*.csv in {}; run tuning first", data_dir.display()))?;
    let tuning_file = tuning_file.map_or_else(|| newest.clone(), Path::to_path_buf);
    let rows = store::load_tuning(&tuning_file)?;
    let (params, params_fitness) =
        store::best_params(&rows).ok_or_else(|| format!("{} has no rows", tuning_file.display()))?;

    let seeds_path = data_dir.join(SEEDS_FILE);
    let (seeds, seeds_created) = if seeds_path.exists() {
        (store::load_seeds(&seeds_path)?, false)
    } else {
        let seeds = store::top_expressions(&store::load_tuning(&newest)?);
        store::save_seeds(&seeds_path, &seeds)?;
        (seeds, true)
    };
    Ok(Prepared { seeds, seeds_created, tuning_file, params, params_fitness })
}

/// Which matched primes the runs of a session count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hits {
    /// Every run counts by this rule.
    By(HitRule),
    /// Each run draws its rule as it starts, whatever worker it is on: even odds of counting
    /// closeness or not, and apart from that even odds of counting hits in a row or at any n,
    /// so each of the four rules a quarter of the time. All runs draw on the one seeds file
    /// and add to it, each scoring the seeds by its own rule, so what the runs under one rule
    /// find, the runs under the others start from.
    Auto,
}

impl Hits {
    pub const ALL: [Hits; 5] = [
        Hits::By(HitRule::InARow),
        Hits::By(HitRule::InARowClose),
        Hits::By(HitRule::Anywhere),
        Hits::By(HitRule::AnywhereClose),
        Hits::Auto,
    ];

    /// The setting in a few words, for a settings form.
    pub fn label(self) -> &'static str {
        match self {
            Hits::By(rule) => rule.label(),
            Hits::Auto => "auto: a rule drawn at random for each run",
        }
    }

    /// The rule the next run counts hits by. Only auto draws from `rng`.
    pub fn draw<R: Rng + ?Sized>(self, rng: &mut R) -> HitRule {
        match self {
            Hits::By(rule) => rule,
            Hits::Auto => match (rng.random_bool(0.5), rng.random_bool(0.5)) {
                (false, false) => HitRule::InARow,
                (false, true) => HitRule::InARowClose,
                (true, false) => HitRule::Anywhere,
                (true, true) => HitRule::AnywhereClose,
            },
        }
    }
}

impl Default for Hits {
    fn default() -> Hits {
        Hits::By(HitRule::default())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BestConfig {
    pub params: HyperParams,
    /// Each run scores formulas on the first this-many primes.
    pub stop_limit: usize,
    /// Which matched primes a score counts: by one rule in every run, or by a rule drawn for
    /// each run.
    pub hits: Hits,
    /// A run ends after this many generations in a row that left its best formula computing
    /// the same function, and the next run starts. `None`: every run does all its generations.
    pub stall_limit: Option<usize>,
    /// Runs going side by side.
    pub workers: usize,
    /// Fixes the random stream, for repeatable runs. `None` draws from the system.
    pub seed: Option<u64>,
    /// A memory of scores every run shares, with each other and with whatever else holds it.
    /// `None`: each run keeps its own.
    pub scores: Option<Arc<ScoreCache>>,
    /// A memory of what formulas' parts come to, shared in the same way. `None`: every formula
    /// is worked out whole.
    pub values: Option<Arc<ValueCache>>,
}

impl BestConfig {
    /// The Python script's stop limit.
    pub const DEFAULT_STOP_LIMIT: usize = 1000;

    /// The Python script has no stall limit. In its logs a run reached the function it ended
    /// on within its first few hundred generations, of 4000.
    pub const DEFAULT_STALL_LIMIT: usize = 500;

    /// What a run that counts hits by `hit_rule` is held to.
    pub fn rules(&self, hit_rule: HitRule) -> Rules {
        Rules {
            stop_limit: self.stop_limit,
            hit_rule,
            stall_limit: self.stall_limit,
            scores: self.scores.clone(),
            values: self.values.clone(),
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.workers == 0 {
            return Err(ConfigError("worker count must be at least 1".to_string()));
        }
        self.params.validate(self.stop_limit)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum BestEvent {
    Started {
        csv_path: PathBuf,
        seeds: usize,
    },
    RunStarted {
        worker: usize,
        run: usize,
        split: Split,
        tier: &'static str,
        /// Seeds in the drawn tier.
        available: usize,
        /// Seeds the run starts from.
        seeded: usize,
        /// Drawn seeds whose text could not be read as a formula; they are skipped.
        unparsed: usize,
        total_seeds: usize,
        /// The rule the run counts hits by.
        hit_rule: HitRule,
    },
    RunProgress {
        worker: usize,
        run: usize,
        ga_generation: usize,
        ga_generations: usize,
        best_fitness: Option<f64>,
        best_matches: usize,
    },
    /// A run put a formula into the seeds file: while it was still going, a formula that scores
    /// better than every seed there, or at its end, the formula it ended on.
    SeedAdded {
        worker: usize,
        run: usize,
        /// The rule the run counts hits by.
        hit_rule: HitRule,
        seed: Seed,
        /// Seeds in the file with this one in.
        total_seeds: usize,
    },
    /// A run finished and its row is in the log.
    RunDone {
        worker: usize,
        row: RunRow,
        /// The rule the run counted hits by.
        hit_rule: HitRule,
        /// The run put the formula it ended on into the seeds file, at its end or before it.
        seed_added: bool,
        total_seeds: usize,
    },
    /// A notice for a new best formula was attempted.
    Notified {
        run: usize,
        result: Result<(), String>,
    },
    Finished {
        runs_completed: usize,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct BestSummary {
    pub csv_path: PathBuf,
    pub runs_completed: usize,
    /// The logged run with the lowest fitness.
    pub best: Option<RunRow>,
}

/// The best so far among the finished runs that count hits by one rule.
#[derive(Clone, Copy)]
struct Leader {
    fitness: f64,
    /// The function the run's formula computes.
    function: Option<u64>,
}

impl Leader {
    const NONE: Leader = Leader { fitness: f64::INFINITY, function: None };
}

/// What the workers share: the log and the best runs so far. Whoever holds it may write the
/// seeds file.
struct Shared {
    writer: RunWriter,
    /// The logged run with the lowest fitness.
    best: Option<RunRow>,
    /// The best so far for each rule, in the order of [`HitRule::ALL`]. A formula's scores by
    /// two rules are not the same number, so a run is held against the runs that counted hits
    /// as it did.
    leaders: [Leader; HitRule::ALL.len()],
    runs_completed: usize,
}

impl Shared {
    fn leader(&mut self, rule: HitRule) -> &mut Leader {
        &mut self.leaders[rule.index()]
    }
}

/// Run the best loop until `cancel` is set, logging every finished run to a new
/// `infinite_runs_<time>.csv` in `data_dir`. Runs still going when it stops are dropped; what
/// such a run had found that scores better than every seed is in the seeds file already
/// ([`add_seed_if_best`]).
///
/// A run is a new best when it scores below every run of the session before it that counted
/// hits by the same rule, with another function than the best of those so far; a shorter
/// spelling of that function is not one. A new best whose formula the run put into the seeds
/// file is announced through `notifier`.
pub fn run_best_loop(
    config: &BestConfig,
    data_dir: &Path,
    notifier: Option<&dyn Notifier>,
    cancel: &AtomicBool,
    emit: &(dyn Fn(BestEvent) + Sync),
) -> Result<BestSummary, AnyError> {
    config.validate()?;
    let seeds_path = data_dir.join(SEEDS_FILE);
    let seeds_path = seeds_path.as_path();
    let seed_count = read_seeds(seeds_path)?.len();
    let csv_path = data_dir.join(store::run_file_name(Local::now()));
    let writer = RunWriter::create(&csv_path)?;
    emit(BestEvent::Started { csv_path: csv_path.clone(), seeds: seed_count });

    let mut rng = master_rng(config.seed);
    let worker_seeds: Vec<u64> = (0..config.workers).map(|_| rng.random()).collect();
    let shared =
        Mutex::new(Shared { writer, best: None, leaders: [Leader::NONE; HitRule::ALL.len()], runs_completed: 0 });
    let (shared_ref, run_counter) = (&shared, &AtomicUsize::new(0));
    let failure: Mutex<Option<AnyError>> = Mutex::new(None);
    let failure_ref = &failure;

    thread::scope(|scope| -> Result<(), AnyError> {
        for (index, &worker_seed) in worker_seeds.iter().enumerate() {
            let spawned = thread::Builder::new()
                .name(format!("best-worker-{}", index + 1))
                .stack_size(WORKER_STACK_BYTES)
                .spawn_scoped(scope, move || {
                    let mut rng = StdRng::seed_from_u64(worker_seed);
                    let result = crate::catch_panic(|| {
                        worker_loop(
                            index + 1,
                            &mut rng,
                            config,
                            seeds_path,
                            notifier,
                            cancel,
                            emit,
                            shared_ref,
                            run_counter,
                        )
                    });
                    if let Err(error) = result {
                        // One worker failing stops the rest; the first failure is reported.
                        cancel.store(true, Ordering::Relaxed);
                        failure_ref.lock().unwrap().get_or_insert(error);
                    }
                });
            if let Err(error) = spawned {
                cancel.store(true, Ordering::Relaxed);
                return Err(error.into());
            }
        }
        Ok(())
    })?;

    if let Some(error) = failure.into_inner().unwrap() {
        return Err(error);
    }
    let shared = shared.into_inner().unwrap();
    emit(BestEvent::Finished { runs_completed: shared.runs_completed });
    Ok(BestSummary { csv_path, runs_completed: shared.runs_completed, best: shared.best })
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    worker: usize,
    rng: &mut StdRng,
    config: &BestConfig,
    seeds_path: &Path,
    notifier: Option<&dyn Notifier>,
    cancel: &AtomicBool,
    emit: &(dyn Fn(BestEvent) + Sync),
    shared: &Mutex<Shared>,
    run_counter: &AtomicUsize,
) -> Result<(), AnyError> {
    while !cancel.load(Ordering::Relaxed) {
        let run = run_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let hit_rule = config.hits.draw(rng);

        let seeds = read_seeds(seeds_path)?;
        let choice = choose_seeds(&seeds_to_start_from(&seeds, config, hit_rule), rng);
        let nodes: Vec<_> = choice.seeds.iter().filter_map(|seed| parse_expression(&seed.expression).ok()).collect();
        emit(BestEvent::RunStarted {
            worker,
            run,
            split: choice.split,
            tier: choice.tier,
            available: choice.available,
            seeded: nodes.len(),
            unparsed: choice.seeds.len() - nodes.len(),
            total_seeds: seeds.len(),
            hit_rule,
        });

        let mut report = throttled(|progress: &genetic::Progress| {
            emit(BestEvent::RunProgress {
                worker,
                run,
                ga_generation: progress.generation,
                ga_generations: progress.generations,
                best_fitness: progress.best.map(|best| best.fitness.fitness),
                best_matches: progress.best.map_or(0, |best| best.fitness.matches),
            });
        });
        // The lowest score among the seeds, as far as the run knows: it learns it with its
        // first formula. A formula of the run that scores below it is offered to the seeds
        // file there and then.
        let mut to_beat = f64::INFINITY;
        // The last formula the run put into the seeds file while it was going.
        let mut added_early: Option<String> = None;
        let mut failure: Option<AnyError> = None;
        let mut on_generation = |progress: &genetic::Progress| {
            report(progress);
            let Some(best) = progress.best.filter(|best| best.fitness.fitness < to_beat) else { return };
            if failure.is_some() {
                return;
            }
            let seed = Seed {
                fitness: best.fitness.fitness,
                matches: best.fitness.matches,
                expression: best.node.to_string(),
            };
            let offered = {
                let _seeds_file = shared.lock().unwrap();
                add_seed_if_best(seeds_path, seed.clone(), config, hit_rule)
            };
            match offered {
                Ok((added, total_seeds, lowest)) => {
                    to_beat = lowest;
                    if added {
                        added_early = Some(seed.expression.clone());
                        emit(BestEvent::SeedAdded { worker, run, hit_rule, seed, total_seeds });
                    }
                }
                // The run cannot be ended from here; stopping the loop ends it.
                Err(error) => {
                    failure = Some(error.into());
                    cancel.store(true, Ordering::Relaxed);
                }
            }
        };
        let random_seed = rng.random();
        let evaluation =
            evaluate_params(&config.params, &config.rules(hit_rule), &nodes, random_seed, cancel, &mut on_generation)?;
        if let Some(error) = failure {
            return Err(error);
        }
        let Some(evaluation) = evaluation else { break };

        // Seeds file, best-so-far and log row change together, one run at a time.
        let (row, added_at_the_end, total_seeds) = {
            let mut shared = shared.lock().unwrap();
            let (added_at_the_end, total_seeds) = if evaluation.expression.is_empty() {
                (false, read_seeds(seeds_path)?.len())
            } else {
                let seed = Seed {
                    fitness: evaluation.fitness,
                    matches: evaluation.matches,
                    expression: evaluation.expression.clone(),
                };
                add_seed_if_new(seeds_path, seed, config, hit_rule)?
            };
            let leader = shared.leader(hit_rule);
            let lowest_yet = evaluation.fitness < leader.fitness;
            let row = RunRow {
                run,
                fitness: evaluation.fitness,
                matches: evaluation.matches,
                elapsed_seconds: evaluation.elapsed_seconds,
                expression: evaluation.expression,
                is_new_best: lowest_yet && evaluation.signature != leader.function,
            };
            if lowest_yet {
                *leader = Leader { fitness: row.fitness, function: evaluation.signature };
            }
            shared.writer.write(&row)?;
            shared.runs_completed += 1;
            if row.fitness < shared.best.as_ref().map_or(f64::INFINITY, |best| best.fitness) {
                shared.best = Some(row.clone());
            }
            (row, added_at_the_end, total_seeds)
        };
        if added_at_the_end {
            let seed = Seed { fitness: row.fitness, matches: row.matches, expression: row.expression.clone() };
            emit(BestEvent::SeedAdded { worker, run, hit_rule, seed, total_seeds });
        }
        let seed_added = added_at_the_end || added_early.as_deref() == Some(row.expression.as_str());
        emit(BestEvent::RunDone { worker, row: row.clone(), hit_rule, seed_added, total_seeds });

        if row.is_new_best
            && seed_added
            && let Some(notifier) = notifier
        {
            let result = notifier.new_best(row.matches, row.fitness, &row.expression, row.run);
            emit(BestEvent::Notified { run: row.run, result });
        }
    }
    Ok(())
}
