//! Hyperparameter tuning: the search over genetic-algorithm settings.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ga5::fitness::{HitRule, calculate_fitness, calculate_fitness_by};
use ga5::genetic::HyperParams;
use ga5::hyper::{self, SearchSpace, TuneConfig, TuneEvent, create_random_hyperparams, mutate_hyperparams, run_tuning};
use ga5::parse::parse_expression;
use ga5::scores::ScoreCache;
use ga5::store::load_tuning;
use ga5::values::ValueCache;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Small enough that a whole tuning run takes well under a second.
fn tiny_space() -> SearchSpace {
    SearchSpace { population_sizes: vec![20, 30], generations: vec![4, 6], max_depths: vec![3, 4] }
}

fn tiny_config() -> TuneConfig {
    TuneConfig {
        population_size: 4,
        generations: 2,
        stop_limit: 30,
        hit_rule: HitRule::InARow,
        keep_best: 2,
        workers: 2,
        space: tiny_space(),
        seed: Some(7),
        scores: None,
        values: None,
    }
}

fn collect(events: &Mutex<Vec<TuneEvent>>) -> impl Fn(TuneEvent) + Sync + '_ {
    move |event| events.lock().unwrap().push(event)
}

// --- drawing and mutating settings ----------------------------------------------------

/// The ranges settings are drawn from. They are narrower than those of `hyper.py`: the runs
/// that matched ten primes or more all had settings inside them.
fn assert_inside_the_ranges(p: &HyperParams) {
    assert!([1000, 1500, 2000].contains(&p.population_size), "population {}", p.population_size);
    assert!([3000, 4000, 5000, 10000].contains(&p.generations), "generations {}", p.generations);
    assert!([12, 15, 20].contains(&p.max_depth), "depth {}", p.max_depth);
    assert!((0.3..0.5).contains(&p.crossover_pct), "crossover {}", p.crossover_pct);
    assert!((0.0..0.15).contains(&p.random_pct), "random {}", p.random_pct);
    assert!(p.keep_pct > 0.35 && p.keep_pct <= 0.7, "keep {}", p.keep_pct);
    assert!((p.keep_pct + p.crossover_pct + p.random_pct - 1.0).abs() < 1e-12);
    assert_eq!(p.match_weight_factor, 2.0);
    assert!((0.05..1.0).contains(&p.mutation_rate));
    assert!((0.0..0.5).contains(&p.prune_rate));
    assert!((0.0..0.5).contains(&p.duplicate_mutate_rate));
    p.validate(100).unwrap();
}

#[test]
fn random_settings_stay_inside_the_ranges() {
    let space = SearchSpace::default();
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..2000 {
        assert_inside_the_ranges(&create_random_hyperparams(&space, &mut rng));
    }
}

#[test]
fn random_settings_reach_every_part_of_the_ranges() {
    let space = SearchSpace::default();
    let mut rng = StdRng::seed_from_u64(5);
    let drawn: Vec<HyperParams> = (0..2000).map(|_| create_random_hyperparams(&space, &mut rng)).collect();

    let whole = |of: fn(&HyperParams) -> usize| drawn.iter().map(of).collect::<HashSet<usize>>().len();
    assert_eq!(whole(|p| p.population_size), 3);
    assert_eq!(whole(|p| p.generations), 4);
    assert_eq!(whole(|p| p.max_depth), 3);

    let span = |of: fn(&HyperParams) -> f64| {
        let shares: Vec<f64> = drawn.iter().map(of).collect();
        (shares.iter().copied().fold(f64::INFINITY, f64::min), shares.iter().copied().fold(0.0, f64::max))
    };
    let (least, most) = span(|p| p.crossover_pct);
    assert!(least < 0.31 && most > 0.49, "crossover from {least} to {most}");
    let (least, most) = span(|p| p.random_pct);
    assert!(least < 0.01 && most > 0.14, "random from {least} to {most}");
    let (least, most) = span(|p| p.keep_pct);
    assert!(least < 0.40 && most > 0.65, "keep from {least} to {most}");
}

#[test]
fn mutated_settings_stay_inside_the_ranges() {
    let space = SearchSpace::default();
    let mut rng = StdRng::seed_from_u64(6);
    let mut settings = create_random_hyperparams(&space, &mut rng);
    for _ in 0..2000 {
        settings = mutate_hyperparams(&settings, &space, 1.0, &mut rng);
        assert_inside_the_ranges(&settings);
    }
}

/// Which groups of settings differ between two sets.
fn changed_groups(a: &HyperParams, b: &HyperParams) -> Vec<&'static str> {
    let mut groups = Vec::new();
    if a.population_size != b.population_size {
        groups.push("population");
    }
    if a.generations != b.generations {
        groups.push("generations");
    }
    if a.max_depth != b.max_depth {
        groups.push("depth");
    }
    if a.mutation_rate != b.mutation_rate {
        groups.push("mutation");
    }
    if a.prune_rate != b.prune_rate {
        groups.push("prune");
    }
    if a.duplicate_mutate_rate != b.duplicate_mutate_rate {
        groups.push("duplicate");
    }
    if (a.keep_pct, a.crossover_pct, a.random_pct) != (b.keep_pct, b.crossover_pct, b.random_pct) {
        groups.push("shares");
    }
    groups
}

#[test]
fn mutating_settings_changes_one_group_at_most_and_reaches_every_group() {
    let space = SearchSpace::default();
    let mut rng = StdRng::seed_from_u64(2);
    let start = create_random_hyperparams(&space, &mut rng);
    let mut seen = HashSet::new();
    for _ in 0..2000 {
        let mutated = mutate_hyperparams(&start, &space, 1.0, &mut rng);
        let groups = changed_groups(&start, &mutated);
        assert!(groups.len() <= 1, "changed {groups:?}");
        assert_eq!(mutated.match_weight_factor, 2.0);
        mutated.validate(100).unwrap();
        seen.extend(groups);
    }
    assert_eq!(seen.len(), 7, "groups reached: {seen:?}");
}

#[test]
fn the_three_shares_are_redrawn_three_times_as_often_as_any_other_setting() {
    // Nine equally likely choices: six single settings, and three that all redraw the shares.
    let space = SearchSpace::default();
    let mut rng = StdRng::seed_from_u64(3);
    let start = create_random_hyperparams(&space, &mut rng);
    let (mut shares, mut mutation) = (0, 0);
    for _ in 0..9000 {
        let groups = changed_groups(&start, &mutate_hyperparams(&start, &space, 1.0, &mut rng));
        shares += usize::from(groups == ["shares"]);
        mutation += usize::from(groups == ["mutation"]);
    }
    assert!((2700..3300).contains(&shares), "shares redrawn {shares} times");
    assert!((850..1150).contains(&mutation), "mutation rate redrawn {mutation} times");
}

#[test]
fn mutating_settings_at_rate_zero_changes_nothing() {
    let space = SearchSpace::default();
    let mut rng = StdRng::seed_from_u64(4);
    let start = create_random_hyperparams(&space, &mut rng);
    for _ in 0..100 {
        assert_eq!(mutate_hyperparams(&start, &space, 0.0, &mut rng), start);
    }
}

#[test]
fn default_worker_count_is_half_the_logical_cores_less_two() {
    assert_eq!(hyper::workers_for(20), 8);
    assert_eq!(hyper::workers_for(8), 2);
    assert_eq!(hyper::workers_for(4), 1);
    assert_eq!(hyper::workers_for(1), 1);
}

#[test]
fn default_config_matches_the_python_script() {
    let config = TuneConfig::default();
    assert_eq!((config.population_size, config.generations, config.stop_limit, config.keep_best), (20, 50, 100, 5));
    assert_eq!(config.hit_rule, HitRule::InARow);
    assert_eq!(config.space, SearchSpace::default());
}

// --- the tuning loop ------------------------------------------------------------------

#[test]
fn tuning_logs_one_row_for_every_setting_of_every_generation() {
    let dir = tempfile::tempdir().unwrap();
    let events = Mutex::new(Vec::new());

    let summary = run_tuning(&tiny_config(), dir.path(), &AtomicBool::new(false), &collect(&events)).unwrap();

    let rows = load_tuning(&summary.csv_path).unwrap();
    let mut keys: Vec<(usize, usize)> = rows.iter().map(|r| (r.generation, r.individual)).collect();
    keys.sort();
    assert_eq!(keys, [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (2, 3), (2, 4)]);
    assert!(summary.csv_path.file_name().unwrap().to_string_lossy().starts_with("hyperparameter_evolution_"));
    assert_eq!(summary.generations_completed, 2);
    assert!(!summary.cancelled);

    let lowest = rows.iter().map(|r| r.fitness).fold(f64::INFINITY, f64::min);
    assert_eq!(summary.best.as_ref().map(|b| b.fitness), Some(lowest));
}

#[test]
fn tuning_scores_by_the_hit_rule_of_its_settings() {
    let dir = tempfile::tempdir().unwrap();
    // With this random seed a run ends on a formula the two rules score apart.
    let config = TuneConfig { hit_rule: HitRule::Anywhere, seed: Some(17), ..tiny_config() };

    let summary = run_tuning(&config, dir.path(), &AtomicBool::new(false), &|_| {}).unwrap();

    let rows = load_tuning(&summary.csv_path).unwrap();
    let found: Vec<_> = rows.iter().filter(|row| !row.expression.is_empty()).collect();
    assert!(!found.is_empty());
    let mut told_apart = 0;
    for row in found {
        let node = parse_expression(&row.expression).unwrap();
        assert_eq!(row.fitness, calculate_fitness_by(HitRule::Anywhere, &node, 30, 2.0).fitness, "{}", row.expression);
        told_apart += usize::from(row.fitness != calculate_fitness(&node, 30, 2.0).fitness);
    }
    assert!(told_apart > 0, "no formula found scores differently under the two rules");
}

#[test]
fn tuning_reports_progress_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let events = Mutex::new(Vec::new());

    run_tuning(&tiny_config(), dir.path(), &AtomicBool::new(false), &collect(&events)).unwrap();

    let events = events.into_inner().unwrap();
    let outline: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            TuneEvent::Started { .. } => Some("started".to_string()),
            TuneEvent::GenerationStarted { generation, population } => {
                Some(format!("generation {generation} started with {}", population.len()))
            }
            TuneEvent::GenerationDone { generation, .. } => Some(format!("generation {generation} done")),
            TuneEvent::Finished { cancelled, .. } => Some(format!("finished cancelled={cancelled}")),
            _ => None,
        })
        .collect();
    assert_eq!(
        outline,
        [
            "started",
            "generation 1 started with 4",
            "generation 1 done",
            "generation 2 started with 4",
            "generation 2 done",
            "finished cancelled=false",
        ]
    );
    let done = events.iter().filter(|e| matches!(e, TuneEvent::IndividualDone { .. })).count();
    let started = events.iter().filter(|e| matches!(e, TuneEvent::IndividualStarted { .. })).count();
    assert_eq!((started, done), (8, 8));
}

#[test]
fn the_best_settings_of_a_generation_open_the_next_one() {
    let dir = tempfile::tempdir().unwrap();
    let events = Mutex::new(Vec::new());

    let summary = run_tuning(&tiny_config(), dir.path(), &AtomicBool::new(false), &collect(&events)).unwrap();

    let mut first: Vec<_> = load_tuning(&summary.csv_path).unwrap().into_iter().filter(|r| r.generation == 1).collect();
    // Best fitness first; equal fitness in individual order.
    first.sort_by(|a, b| a.fitness.total_cmp(&b.fitness).then(a.individual.cmp(&b.individual)));
    let events = events.into_inner().unwrap();
    let second_population = events
        .iter()
        .find_map(|event| match event {
            TuneEvent::GenerationStarted { generation: 2, population } => Some(population.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(second_population[..2], [first[0].params.clone(), first[1].params.clone()]);
}

#[test]
fn tuning_with_the_same_random_seed_gives_the_same_results() {
    let run = || {
        let dir = tempfile::tempdir().unwrap();
        let summary = run_tuning(&tiny_config(), dir.path(), &AtomicBool::new(false), &|_| {}).unwrap();
        let mut rows: Vec<_> = load_tuning(&summary.csv_path)
            .unwrap()
            .into_iter()
            .map(|r| (r.generation, r.individual, r.params.population_size, r.fitness.to_bits(), r.expression))
            .collect();
        rows.sort();
        rows
    };
    assert_eq!(run(), run());
}

#[test]
fn cancelling_stops_tuning_before_the_next_generation() {
    let dir = tempfile::tempdir().unwrap();
    let cancel = AtomicBool::new(false);
    let mut config = tiny_config();
    config.generations = 50;
    let emit = |event: TuneEvent| {
        if matches!(event, TuneEvent::GenerationDone { generation: 2, .. }) {
            cancel.store(true, Ordering::Relaxed);
        }
    };

    let summary = run_tuning(&config, dir.path(), &cancel, &emit).unwrap();

    assert!(summary.cancelled);
    assert_eq!(summary.generations_completed, 2);
    assert_eq!(load_tuning(&summary.csv_path).unwrap().len(), 8);
}

#[test]
fn cancelling_mid_generation_drops_the_evaluations_still_running() {
    let dir = tempfile::tempdir().unwrap();
    let cancel = AtomicBool::new(false);
    let mut config = tiny_config();
    config.population_size = 12;
    config.workers = 2;
    // Long evaluations, so those still running when the flag goes up see it and are dropped.
    config.space = SearchSpace { population_sizes: vec![30], generations: vec![2000], max_depths: vec![3] };
    let (started, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let emit = |event: TuneEvent| match event {
        TuneEvent::IndividualStarted { .. } => {
            started.fetch_add(1, Ordering::Relaxed);
        }
        TuneEvent::IndividualDone { .. } => {
            done.fetch_add(1, Ordering::Relaxed);
            cancel.store(true, Ordering::Relaxed);
        }
        _ => {}
    };

    let summary = run_tuning(&config, dir.path(), &cancel, &emit).unwrap();

    let (started, done) = (started.into_inner(), done.into_inner());
    assert!(summary.cancelled);
    assert_eq!(summary.generations_completed, 0);
    assert_eq!(load_tuning(&summary.csv_path).unwrap().len(), done, "one log row per finished evaluation");
    assert!(done < started, "{done} finished of {started} started: the rest must be dropped");
    assert!(started < 12, "no new evaluation may start after the flag: {started} started");
}

#[test]
fn tuning_rejects_settings_it_cannot_run() {
    let dir = tempfile::tempdir().unwrap();
    for (change, expected) in [
        (Box::new(|c: &mut TuneConfig| c.keep_best = 0) as Box<dyn Fn(&mut TuneConfig)>, "keep"),
        (Box::new(|c: &mut TuneConfig| c.population_size = 0), "population"),
        (Box::new(|c: &mut TuneConfig| c.workers = 0), "worker"),
        (Box::new(|c: &mut TuneConfig| c.stop_limit = 0), "stop limit"),
        (Box::new(|c: &mut TuneConfig| c.space.generations.clear()), "search space"),
    ] {
        let mut config = tiny_config();
        change(&mut config);
        let error = run_tuning(&config, dir.path(), &AtomicBool::new(false), &|_| {}).unwrap_err().to_string();
        assert!(error.contains(expected), "expected `{expected}` in `{error}`");
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "a rejected run must not create a log file");
}

#[test]
fn a_panic_on_a_worker_thread_ends_tuning_with_an_error_that_carries_its_message() {
    let dir = tempfile::tempdir().unwrap();
    let cancel = AtomicBool::new(false);
    // Events for an evaluation's start come from the worker threads.
    let emit = |event: TuneEvent| {
        if matches!(event, TuneEvent::IndividualStarted { individual: 2, .. }) {
            panic!("boom in a worker");
        }
    };

    let error = run_tuning(&tiny_config(), dir.path(), &cancel, &emit).unwrap_err().to_string();

    assert!(error.contains("boom in a worker"), "{error}");
}

#[test]
fn tuning_shares_the_memory_of_scores_it_is_given() {
    // What a tuning run found, in the order of its evaluations.
    let found = |config: &TuneConfig| {
        let dir = tempfile::tempdir().unwrap();
        let summary = run_tuning(config, dir.path(), &AtomicBool::new(false), &|_| {}).unwrap();
        let mut rows = load_tuning(&summary.csv_path).unwrap();
        rows.sort_by_key(|row| (row.generation, row.individual));
        rows.into_iter().map(|row| (row.fitness, row.matches, row.expression)).collect::<Vec<_>>()
    };
    let scores = Arc::new(ScoreCache::new(8, 100_000));
    let sharing = TuneConfig { scores: Some(scores.clone()), ..tiny_config() };

    let own = found(&tiny_config());
    let first = found(&sharing);
    let after_first = scores.tally();
    let second = found(&sharing);

    // The memory changes how much is worked out, and nothing that is found.
    assert_eq!((&first, &second), (&own, &own));
    assert!(after_first.held > 100, "{after_first:?}");
    // The second tuning run met only formulas the first had scored.
    assert_eq!(scores.tally().fresh, after_first.fresh);
    assert!(scores.tally().reused > after_first.reused);
}

#[test]
fn tuning_shares_the_memory_of_values_it_is_given() {
    let deep = SearchSpace { max_depths: vec![12], ..tiny_space() };
    let found = |config: &TuneConfig| {
        let dir = tempfile::tempdir().unwrap();
        let summary = run_tuning(config, dir.path(), &AtomicBool::new(false), &|_| {}).unwrap();
        let rows = load_tuning(&summary.csv_path).unwrap();
        rows.into_iter().map(|row| (row.fitness, row.matches, row.expression)).collect::<Vec<_>>()
    };
    // Asked from four nodes on: in runs this short the trees that get past the filter are small.
    let values = Arc::new(ValueCache::new(8, 1_000_000, 10_000_000).asked_from(4));
    let own = TuneConfig { space: deep.clone(), ..tiny_config() };
    let sharing = TuneConfig { values: Some(values.clone()), ..own.clone() };

    assert_eq!(found(&sharing), found(&own));

    let tally = values.tally();
    assert!(tally.asked > 50 && tally.found > 0 && tally.held > 0, "{tally:?}");
    assert_eq!(TuneConfig::default().values, None);
}
