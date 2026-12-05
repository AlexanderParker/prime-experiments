//! Hyperparameter tuning: an outer genetic search over the settings of the inner one.
//!
//! Port of `hyper.py`. Each generation evaluates a population of settings by running the full
//! genetic algorithm once per setting, keeps the best few, and fills up with mutated copies.
//! The ranges the settings are drawn from are narrower than the Python's
//! ([`SearchSpace::default`], [`CROSSOVER_SHARE`], [`RANDOM_SHARE_BELOW`]).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use chrono::Local;
use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};

use crate::AnyError;
use crate::ast::Node;
use crate::fitness::HitRule;
use crate::genetic::{self, ConfigError, HyperParams, Rules};
use crate::rng::{below, pick, uniform, unit};
use crate::scores::ScoreCache;
use crate::store::{self, TuningRow, TuningWriter};
use crate::values::ValueCache;

/// Chance that a child setting differs from its parent.
pub const SETTING_MUTATION_RATE: f64 = 0.3;

/// Stack for threads that run the genetic algorithm; its tree functions recurse.
pub const WORKER_STACK_BYTES: usize = 64 * 1024 * 1024;

/// Least time between two progress reports from one evaluation.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(200);

/// The share of a generation made by crossover is drawn from this range, its end left out.
pub const CROSSOVER_SHARE: (f64, f64) = (0.3, 0.5);

/// The share of a generation made of new random trees is drawn from nothing up to this.
pub const RANDOM_SHARE_BELOW: f64 = 0.15;

/// The values tuning draws the whole-number settings from.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchSpace {
    pub population_sizes: Vec<usize>,
    pub generations: Vec<usize>,
    pub max_depths: Vec<usize>,
}

impl Default for SearchSpace {
    /// Narrower than the lists of `hyper.py`, which go from a population of 50, 500
    /// generations and a depth of 3 up to a depth of 30. In the tuning logs of 2026-12-05
    /// (279 runs) every run that matched ten primes or more had a
    /// population of 1000 or more, 3000 generations or more and a depth from 8 to 20, and
    /// the runs past ten matches had a depth of 15 or 20. No run with a depth of 6 or less
    /// passed six matches, and none with a depth of 30 passed seven.
    fn default() -> SearchSpace {
        SearchSpace {
            population_sizes: vec![1000, 1500, 2000],
            generations: vec![3000, 4000, 5000, 10000],
            max_depths: vec![12, 15, 20],
        }
    }
}

/// The three shares of a generation: kept, made by crossover, made of new random trees.
///
/// The crossover share is drawn from [`CROSSOVER_SHARE`] and the random share from under
/// [`RANDOM_SHARE_BELOW`]; what is kept is the rest, so between 0.35 and 0.7. `hyper.py`
/// draws the kept share from 0.1 up to all of it and splits the rest anywhere. In the same
/// logs the runs that matched ten primes or more had a random share of 0.12 at most and a
/// crossover share of 0.21 at least, and the two settings that reached fourteen had 0.42
/// and 0.45 made by crossover.
fn random_shares<R: Rng + ?Sized>(rng: &mut R) -> (f64, f64, f64) {
    let crossover = uniform(rng, CROSSOVER_SHARE.0, CROSSOVER_SHARE.1);
    let random = uniform(rng, 0.0, RANDOM_SHARE_BELOW);
    (1.0 - crossover - random, crossover, random)
}

pub fn create_random_hyperparams<R: Rng + ?Sized>(space: &SearchSpace, rng: &mut R) -> HyperParams {
    let (keep_pct, crossover_pct, random_pct) = random_shares(rng);
    HyperParams {
        population_size: *pick(rng, &space.population_sizes),
        generations: *pick(rng, &space.generations),
        max_depth: *pick(rng, &space.max_depths),
        keep_pct,
        crossover_pct,
        random_pct,
        match_weight_factor: 2.0,
        mutation_rate: uniform(rng, 0.05, 1.0),
        prune_rate: uniform(rng, 0.0, 0.5),
        duplicate_mutate_rate: uniform(rng, 0.0, 0.5),
    }
}

/// A copy with, at probability `mutation_rate`, one setting redrawn. The three shares count
/// as one setting and are three times as likely to be picked as any other.
pub fn mutate_hyperparams<R: Rng + ?Sized>(
    params: &HyperParams,
    space: &SearchSpace,
    mutation_rate: f64,
    rng: &mut R,
) -> HyperParams {
    let mut mutated = params.clone();
    if unit(rng) < mutation_rate {
        match below(rng, 9) {
            0 => mutated.population_size = *pick(rng, &space.population_sizes),
            1 => mutated.generations = *pick(rng, &space.generations),
            2 => mutated.max_depth = *pick(rng, &space.max_depths),
            3 => mutated.mutation_rate = uniform(rng, 0.05, 1.0),
            4 => mutated.prune_rate = uniform(rng, 0.0, 0.5),
            5 => mutated.duplicate_mutate_rate = uniform(rng, 0.0, 0.5),
            _ => (mutated.keep_pct, mutated.crossover_pct, mutated.random_pct) = random_shares(rng),
        }
    }
    mutated
}

/// Half the logical cores less two, at least one: the Python script's worker count.
pub fn workers_for(logical_cores: usize) -> usize {
    (logical_cores / 2).saturating_sub(2).max(1)
}

pub fn default_workers() -> usize {
    workers_for(thread::available_parallelism().map_or(1, |n| n.get()))
}

#[derive(Clone, Debug, PartialEq)]
pub struct TuneConfig {
    /// Settings evaluated per generation.
    pub population_size: usize,
    pub generations: usize,
    /// Each evaluation scores formulas on the first this-many primes.
    pub stop_limit: usize,
    /// Which matched primes a score counts.
    pub hit_rule: HitRule,
    /// Settings carried into the next generation unchanged.
    pub keep_best: usize,
    /// Evaluations run side by side.
    pub workers: usize,
    pub space: SearchSpace,
    /// Fixes the random stream, for repeatable runs. `None` draws from the system.
    pub seed: Option<u64>,
    /// A memory of scores every evaluation shares, with each other and with whatever else
    /// holds it. `None`: each evaluation keeps its own.
    pub scores: Option<Arc<ScoreCache>>,
    /// A memory of what formulas' parts come to, shared in the same way. `None`: every formula
    /// is worked out whole.
    pub values: Option<Arc<ValueCache>>,
}

impl Default for TuneConfig {
    fn default() -> TuneConfig {
        TuneConfig {
            population_size: 20,
            generations: 50,
            stop_limit: 100,
            hit_rule: HitRule::InARow,
            keep_best: 5,
            workers: default_workers(),
            space: SearchSpace::default(),
            seed: None,
            scores: None,
            values: None,
        }
    }
}

impl TuneConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        let fail = |message: &str| Err(ConfigError(message.to_string()));
        if self.population_size == 0 {
            return fail("population must be at least 1");
        }
        if self.keep_best == 0 {
            return fail("keep best must be at least 1");
        }
        if self.workers == 0 {
            return fail("worker count must be at least 1");
        }
        if self.stop_limit == 0 || self.stop_limit > crate::fitness::MAX_STOP_LIMIT {
            return Err(ConfigError(format!("stop limit must be between 1 and {}", crate::fitness::MAX_STOP_LIMIT)));
        }
        let space = &self.space;
        if space.population_sizes.is_empty() || space.generations.is_empty() || space.max_depths.is_empty() {
            return fail("search space needs at least one value for each setting");
        }
        Ok(())
    }
}

/// The result of running the genetic algorithm once with one set of settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    pub params: HyperParams,
    /// Infinite when no formula scored.
    pub fitness: f64,
    pub matches: usize,
    /// Empty when no formula scored.
    pub expression: String,
    pub node: Option<Node>,
    /// Stands for the function the formula computes ([`crate::fitness::Fitness::signature`]).
    pub signature: Option<u64>,
    pub elapsed_seconds: f64,
}

/// Run the genetic algorithm once. `Ok(None)` when it was cancelled part-way.
pub fn evaluate_params(
    params: &HyperParams,
    rules: &Rules,
    seeds: &[Node],
    random_seed: u64,
    cancel: &AtomicBool,
    on_generation: &mut dyn FnMut(&genetic::Progress),
) -> Result<Option<Evaluation>, ConfigError> {
    let started = Instant::now();
    let mut rng = StdRng::seed_from_u64(random_seed);
    let outcome = genetic::run_with(params, rules, seeds, &mut rng, cancel, on_generation)?;
    if outcome.cancelled {
        return Ok(None);
    }
    let elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(Some(match outcome.best {
        Some(best) => Evaluation {
            params: params.clone(),
            fitness: best.fitness.fitness,
            matches: best.fitness.matches,
            expression: best.node.to_string(),
            node: Some(best.node),
            signature: best.fitness.signature,
            elapsed_seconds,
        },
        None => Evaluation {
            params: params.clone(),
            fitness: f64::INFINITY,
            matches: 0,
            expression: String::new(),
            node: None,
            signature: None,
            elapsed_seconds,
        },
    }))
}

/// Calls `report` for a generation at most once per `PROGRESS_INTERVAL`, and always for the last.
pub(crate) fn throttled<'a>(mut report: impl FnMut(&genetic::Progress) + 'a) -> impl FnMut(&genetic::Progress) + 'a {
    let mut last = Instant::now();
    move |progress| {
        if progress.generation == progress.generations || last.elapsed() >= PROGRESS_INTERVAL {
            last = Instant::now();
            report(progress);
        }
    }
}

/// A fresh random stream: fixed when a seed is given, from the system otherwise.
pub(crate) fn master_rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => rand::make_rng(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TuneEvent {
    Started {
        csv_path: PathBuf,
    },
    GenerationStarted {
        generation: usize,
        population: Vec<HyperParams>,
    },
    IndividualStarted {
        generation: usize,
        individual: usize,
    },
    /// The inner genetic algorithm of one evaluation has moved on.
    IndividualProgress {
        generation: usize,
        individual: usize,
        ga_generation: usize,
        ga_generations: usize,
        best_fitness: Option<f64>,
        best_matches: usize,
    },
    /// One evaluation finished and its row is in the log. `new_best`: best of the whole run so far.
    IndividualDone {
        generation: usize,
        individual: usize,
        evaluation: Evaluation,
        new_best: bool,
    },
    GenerationDone {
        generation: usize,
        best_fitness: f64,
        best_matches: usize,
    },
    Finished {
        best: Option<Evaluation>,
        cancelled: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct TuneSummary {
    pub csv_path: PathBuf,
    /// The evaluation with the lowest fitness of the whole run.
    pub best: Option<Evaluation>,
    pub generations_completed: usize,
    pub cancelled: bool,
}

/// Run hyperparameter tuning, logging every evaluation to a new
/// `hyperparameter_evolution_<time>.csv` in `data_dir`.
///
/// `cancel` stops it: evaluations still running are dropped without a log row. Events go to
/// `emit`, from this thread and from the workers.
pub fn run_tuning(
    config: &TuneConfig,
    data_dir: &Path,
    cancel: &AtomicBool,
    emit: &(dyn Fn(TuneEvent) + Sync),
) -> Result<TuneSummary, AnyError> {
    config.validate()?;
    let mut rng = master_rng(config.seed);
    let csv_path = data_dir.join(store::tuning_file_name(Local::now()));
    let mut writer = TuningWriter::create(&csv_path)?;
    emit(TuneEvent::Started { csv_path: csv_path.clone() });

    let mut population: Vec<HyperParams> =
        (0..config.population_size).map(|_| create_random_hyperparams(&config.space, &mut rng)).collect();
    let mut best: Option<Evaluation> = None;
    let mut generations_completed = 0;
    let mut cancelled = false;

    for generation in 1..=config.generations {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        emit(TuneEvent::GenerationStarted { generation, population: population.clone() });
        let random_seeds: Vec<u64> = population.iter().map(|_| rng.random()).collect();

        let mut results: Vec<Option<Evaluation>> = vec![None; population.len()];
        let mut on_done = |index: usize, evaluation: Evaluation| -> Result<(), AnyError> {
            writer.write(&TuningRow {
                generation,
                individual: index + 1,
                params: evaluation.params.clone(),
                fitness: evaluation.fitness,
                matches: evaluation.matches,
                elapsed_seconds: evaluation.elapsed_seconds,
                expression: evaluation.expression.clone(),
            })?;
            let new_best = best.as_ref().is_none_or(|b| evaluation.fitness < b.fitness);
            if new_best {
                best = Some(evaluation.clone());
            }
            results[index] = Some(evaluation.clone());
            emit(TuneEvent::IndividualDone { generation, individual: index + 1, evaluation, new_best });
            Ok(())
        };
        evaluate_population(&population, &random_seeds, generation, config, cancel, emit, &mut on_done)?;

        // Any evaluation without a result was cancelled.
        let Some(evaluations) = results.into_iter().collect::<Option<Vec<Evaluation>>>() else {
            cancelled = true;
            break;
        };

        // Best first; equal fitness in population order.
        let mut ranked: Vec<&Evaluation> = evaluations.iter().collect();
        ranked.sort_by(|a, b| a.fitness.total_cmp(&b.fitness));
        emit(TuneEvent::GenerationDone {
            generation,
            best_fitness: ranked[0].fitness,
            best_matches: ranked[0].matches,
        });
        generations_completed = generation;

        let survivors: Vec<HyperParams> =
            ranked.iter().take(config.keep_best).map(|evaluation| evaluation.params.clone()).collect();
        let mut next = survivors.clone();
        while next.len() < config.population_size {
            let parent = pick(&mut rng, &survivors);
            next.push(mutate_hyperparams(parent, &config.space, SETTING_MUTATION_RATE, &mut rng));
        }
        population = next;
    }

    emit(TuneEvent::Finished { best: best.clone(), cancelled });
    Ok(TuneSummary { csv_path, best, generations_completed, cancelled })
}

/// Evaluate every setting of one generation on the worker threads. `on_done` runs on the
/// calling thread as each evaluation finishes. Evaluations cut short by `cancel` report nothing.
fn evaluate_population(
    population: &[HyperParams],
    random_seeds: &[u64],
    generation: usize,
    config: &TuneConfig,
    cancel: &AtomicBool,
    emit: &(dyn Fn(TuneEvent) + Sync),
    on_done: &mut dyn FnMut(usize, Evaluation) -> Result<(), AnyError>,
) -> Result<(), AnyError> {
    let next_index = AtomicUsize::new(0);
    let next_index = &next_index;
    // An evaluation's index and result (`None` when cut short), or what stopped a worker.
    let (sender, receiver) = mpsc::channel::<Result<(usize, Option<Evaluation>), AnyError>>();

    thread::scope(|scope| -> Result<(), AnyError> {
        for _ in 0..config.workers.min(population.len()) {
            let sender = sender.clone();
            thread::Builder::new().name("tune-worker".into()).stack_size(WORKER_STACK_BYTES).spawn_scoped(
                scope,
                move || {
                    let work = || -> Result<(), AnyError> {
                        loop {
                            let index = next_index.fetch_add(1, Ordering::Relaxed);
                            if index >= population.len() || cancel.load(Ordering::Relaxed) {
                                return Ok(());
                            }
                            let individual = index + 1;
                            emit(TuneEvent::IndividualStarted { generation, individual });
                            let mut on_generation = throttled(|progress: &genetic::Progress| {
                                emit(TuneEvent::IndividualProgress {
                                    generation,
                                    individual,
                                    ga_generation: progress.generation,
                                    ga_generations: progress.generations,
                                    best_fitness: progress.best.map(|best| best.fitness.fitness),
                                    best_matches: progress.best.map_or(0, |best| best.fitness.matches),
                                });
                            });
                            let evaluation = evaluate_params(
                                &population[index],
                                &Rules {
                                    hit_rule: config.hit_rule,
                                    scores: config.scores.clone(),
                                    values: config.values.clone(),
                                    ..Rules::new(config.stop_limit)
                                },
                                &[],
                                random_seeds[index],
                                cancel,
                                &mut on_generation,
                            )?;
                            if sender.send(Ok((index, evaluation))).is_err() {
                                return Ok(());
                            }
                        }
                    };
                    if let Err(error) = crate::catch_panic(work) {
                        let _ = sender.send(Err(error));
                    }
                },
            )?;
        }
        drop(sender);

        let mut failure: Option<AnyError> = None;
        for message in receiver {
            let handled = match message {
                Ok((index, Some(evaluation))) if failure.is_none() => on_done(index, evaluation),
                Ok(_) => Ok(()),
                Err(error) => Err(error),
            };
            if let Err(error) = handled {
                // Stop the other workers; the first failure is the one reported.
                cancel.store(true, Ordering::Relaxed);
                failure.get_or_insert(error);
            }
        }
        failure.map_or(Ok(()), Err)
    })
}
