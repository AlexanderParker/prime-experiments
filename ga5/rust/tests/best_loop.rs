//! The best loop: endless runs with the best settings, started from tiers of the seeds file.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ga5::best::{
    self, BestConfig, BestEvent, Hits, Split, add_seed_if_best, add_seed_if_new, choose_seeds, prepare, run_best_loop,
    seeds_to_start_from,
};
use ga5::fitness::{HitRule, calculate_fitness, calculate_fitness_by};
use ga5::genetic::{HyperParams, Rules};
use ga5::notify::Notifier;
use ga5::parse::parse_expression;
use ga5::scores::ScoreCache;
use ga5::store::{RunRow, Seed, TuningRow, TuningWriter, load_runs, load_seeds, save_seeds};
use ga5::values::ValueCache;
use rand::SeedableRng;
use rand::rngs::StdRng;

fn seed(fitness: f64, expression: &str) -> Seed {
    Seed { fitness, matches: 1, expression: expression.to_string() }
}

/// `count` seeds named s0, s1, ... in fitness order.
fn numbered_seeds(count: usize) -> Vec<Seed> {
    (0..count).map(|i| seed(i as f64 - 1000.0, &format!("s{i}"))).collect()
}

fn names(seeds: &[Seed]) -> Vec<&str> {
    seeds.iter().map(|s| s.expression.as_str()).collect()
}

/// Settings small enough that one run takes a few milliseconds.
fn tiny_params() -> HyperParams {
    HyperParams {
        population_size: 30,
        generations: 6,
        max_depth: 3,
        keep_pct: 0.2,
        crossover_pct: 0.6,
        random_pct: 0.2,
        match_weight_factor: 2.0,
        mutation_rate: 0.3,
        prune_rate: 0.2,
        duplicate_mutate_rate: 0.15,
    }
}

fn tiny_config() -> BestConfig {
    BestConfig {
        params: tiny_params(),
        stop_limit: 50,
        hits: Hits::By(HitRule::InARow),
        stall_limit: None,
        workers: 2,
        seed: Some(11),
        scores: None,
        values: None,
    }
}

/// What stands for the function a formula computes, as the tiny settings score it.
fn function(expression: &str) -> Option<u64> {
    function_by(HitRule::InARow, expression)
}

/// The same where hits are counted by `rule`.
fn function_by(rule: HitRule, expression: &str) -> Option<u64> {
    calculate_fitness_by(rule, &parse_expression(expression).ok()?, 50, 2.0).signature
}

/// The score the tiny settings give a formula where hits are counted by `rule`.
fn score_by(rule: HitRule, expression: &str) -> f64 {
    calculate_fitness_by(rule, &parse_expression(expression).unwrap(), 50, 2.0).fitness
}

/// Check the new-best mark of every run: set where a run beats every run before it with
/// another function than the best so far. Returns how many runs beat them all with a new
/// spelling of that function, and the lowest fitness.
fn check_new_best_marks(rows: &[RunRow]) -> (usize, f64) {
    check_new_best_marks_by(HitRule::InARow, rows)
}

/// The same for runs that counted hits by `rule`.
fn check_new_best_marks_by(rule: HitRule, rows: &[RunRow]) -> (usize, f64) {
    let (mut best_so_far, mut best_function, mut respellings) = (f64::INFINITY, None, 0);
    for row in rows {
        let better = row.fitness < best_so_far;
        let respelling = better && function_by(rule, &row.expression) == best_function;
        respellings += usize::from(respelling);
        assert_eq!(row.is_new_best, better && !respelling, "run {} with {}", row.run, row.expression);
        if better {
            (best_so_far, best_function) = (row.fitness, function_by(rule, &row.expression));
        }
    }
    (respellings, best_so_far)
}

fn write_tuning_log(dir: &Path, name: &str, rows: &[(f64, usize, &str)]) {
    let mut writer = TuningWriter::create(&dir.join(name)).unwrap();
    for (index, (fitness, population_size, expression)) in rows.iter().enumerate() {
        let mut params = tiny_params();
        params.population_size = *population_size;
        writer
            .write(&TuningRow {
                generation: 1,
                individual: index + 1,
                params,
                fitness: *fitness,
                matches: 1,
                elapsed_seconds: 1.0,
                expression: expression.to_string(),
            })
            .unwrap();
    }
}

/// Records what it is asked to announce instead of sending mail.
#[derive(Default)]
struct RecordingNotifier {
    calls: Mutex<Vec<(usize, f64, String, usize)>>,
}

impl Notifier for RecordingNotifier {
    fn new_best(&self, matches: usize, fitness: f64, expression: &str, run: usize) -> Result<(), String> {
        self.calls.lock().unwrap().push((matches, fitness, expression.to_string(), run));
        Ok(())
    }
}

/// Run the loop until `runs` runs are logged, then cancel. Returns the events.
fn run_until(
    dir: &Path,
    config: &BestConfig,
    notifier: Option<&dyn Notifier>,
    runs: usize,
) -> (best::BestSummary, Vec<BestEvent>) {
    let cancel = AtomicBool::new(false);
    let done = AtomicUsize::new(0);
    let events = Mutex::new(Vec::new());
    let emit = |event: BestEvent| {
        if matches!(event, BestEvent::RunDone { .. }) && done.fetch_add(1, Ordering::Relaxed) + 1 >= runs {
            cancel.store(true, Ordering::Relaxed);
        }
        events.lock().unwrap().push(event);
    };
    let summary = run_best_loop(config, dir, notifier, &cancel, &emit).unwrap();
    (summary, events.into_inner().unwrap())
}

// --- choosing seeds -------------------------------------------------------------------

#[test]
fn with_no_seeds_a_run_starts_fresh() {
    let choice = choose_seeds(&[], &mut StdRng::seed_from_u64(1));
    assert_eq!(choice.split, Split::Fresh);
    assert_eq!(choice.tier, "fresh start (no seeds available)");
    assert!(choice.seeds.is_empty());
}

#[test]
fn seeds_come_from_one_tier_of_a_thirds_or_quarters_split_or_none_at_all() {
    let seeds = numbered_seeds(12);
    let mut rng = StdRng::seed_from_u64(2);
    let mut seen = HashSet::new();
    for _ in 0..600 {
        let choice = choose_seeds(&seeds, &mut rng);
        let tier: &[Seed] = match (choice.split, choice.tier) {
            (Split::Fresh, "fresh start") => &[],
            (Split::Thirds, "top") => &seeds[0..4],
            (Split::Thirds, "middle") => &seeds[4..8],
            (Split::Thirds, "bottom") => &seeds[8..12],
            (Split::Quarters, "top") => &seeds[0..3],
            (Split::Quarters, "upper_mid") => &seeds[3..6],
            (Split::Quarters, "lower_mid") => &seeds[6..9],
            (Split::Quarters, "bottom") => &seeds[9..12],
            other => panic!("unexpected {other:?}"),
        };
        assert_eq!(choice.available, tier.len());
        // The whole tier, in some order.
        let mut picked = names(&choice.seeds);
        picked.sort();
        let mut expected = names(tier);
        expected.sort();
        assert_eq!(picked, expected);
        seen.insert((choice.split, choice.tier));
    }
    assert_eq!(seen.len(), 8, "every split and tier should come up: {seen:?}");
}

#[test]
fn the_three_ways_to_start_are_equally_likely() {
    let seeds = numbered_seeds(12);
    let mut rng = StdRng::seed_from_u64(3);
    let mut fresh = 0;
    for _ in 0..3000 {
        fresh += usize::from(choose_seeds(&seeds, &mut rng).split == Split::Fresh);
    }
    assert!((880..1120).contains(&fresh), "fresh {fresh} of 3000");
}

#[test]
fn at_most_fifty_seeds_start_a_run_and_none_twice() {
    let seeds = numbered_seeds(400);
    let mut rng = StdRng::seed_from_u64(4);
    let mut orders = HashSet::new();
    for _ in 0..200 {
        let choice = choose_seeds(&seeds, &mut rng);
        if choice.split == Split::Fresh {
            continue;
        }
        assert_eq!(choice.seeds.len(), 50);
        assert_eq!(names(&choice.seeds).into_iter().collect::<HashSet<_>>().len(), 50);
        orders.insert(names(&choice.seeds).join(","));
    }
    assert!(orders.len() > 100, "samples should differ from draw to draw");
}

#[test]
fn an_empty_tier_falls_back_to_all_seeds() {
    // One seed: the top tier holds it, the other tiers are empty.
    let seeds = numbered_seeds(1);
    let mut rng = StdRng::seed_from_u64(5);
    let mut tiers = HashSet::new();
    for _ in 0..200 {
        let choice = choose_seeds(&seeds, &mut rng);
        if choice.split != Split::Fresh {
            assert_eq!(names(&choice.seeds), ["s0"]);
            tiers.insert(choice.tier);
        }
    }
    assert_eq!(tiers, HashSet::from(["top", "all"]));
}

// --- the seeds file -------------------------------------------------------------------

#[test]
fn a_new_formula_is_added_to_the_seeds_file_in_fitness_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    save_seeds(&path, &[seed(-42.0, "a"), seed(-3.0, "c")]).unwrap();

    let (added, total) = add_seed_if_new(&path, seed(-40.0, "b"), &tiny_config(), HitRule::InARow).unwrap();

    assert!(added);
    assert_eq!(total, 3);
    assert_eq!(names(&load_seeds(&path).unwrap()), ["a", "b", "c"]);
}

#[test]
fn a_formula_already_in_the_seeds_file_is_not_added_again() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    save_seeds(&path, &[seed(-42.0, "a")]).unwrap();

    let (added, total) = add_seed_if_new(&path, seed(-99.0, "a"), &tiny_config(), HitRule::InARow).unwrap();

    assert!(!added);
    assert_eq!(total, 1);
    assert_eq!(load_seeds(&path).unwrap(), [seed(-42.0, "a")]);
}

#[test]
fn adding_a_seed_keeps_seeds_another_program_wrote_in_the_meantime() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    save_seeds(&path, &[seed(-42.0, "a")]).unwrap();
    add_seed_if_new(&path, seed(-40.0, "b"), &tiny_config(), HitRule::InARow).unwrap();
    // Another program rewrites the file with one more seed.
    save_seeds(&path, &[seed(-42.0, "a"), seed(-41.0, "other"), seed(-40.0, "b")]).unwrap();

    add_seed_if_new(&path, seed(-39.0, "c"), &tiny_config(), HitRule::InARow).unwrap();

    assert_eq!(names(&load_seeds(&path).unwrap()), ["a", "other", "b", "c"]);
}

#[test]
fn adding_a_seed_creates_the_seeds_file_when_there_is_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");

    let (added, total) = add_seed_if_new(&path, seed(-3.0, "a"), &tiny_config(), HitRule::InARow).unwrap();

    assert_eq!((added, total), (true, 1));
    assert_eq!(names(&load_seeds(&path).unwrap()), ["a"]);
}

// --- start-up -------------------------------------------------------------------------

#[test]
fn start_up_takes_settings_from_the_best_row_of_the_newest_tuning_log() {
    let dir = tempfile::tempdir().unwrap();
    write_tuning_log(dir.path(), "hyperparameter_evolution_20250101_000000.csv", &[(-99.0, 70, "old")]);
    write_tuning_log(
        dir.path(),
        "hyperparameter_evolution_20260101_000000.csv",
        &[(-3.0, 40, "x"), (-41.0, 60, "y"), (-41.0, 80, "z")],
    );
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-42.0, "kept")]).unwrap();

    let prepared = prepare(dir.path(), None).unwrap();

    assert_eq!(prepared.params.population_size, 60);
    assert_eq!(prepared.params_fitness, -41.0);
    assert_eq!(prepared.tuning_file.file_name().unwrap(), "hyperparameter_evolution_20260101_000000.csv");
    assert_eq!(names(&prepared.seeds), ["kept"]);
    assert!(!prepared.seeds_created);
}

#[test]
fn start_up_can_take_settings_from_a_chosen_tuning_log() {
    let dir = tempfile::tempdir().unwrap();
    write_tuning_log(dir.path(), "hyperparameter_evolution_20250101_000000.csv", &[(-99.0, 70, "old")]);
    write_tuning_log(dir.path(), "hyperparameter_evolution_20260101_000000.csv", &[(-3.0, 40, "x")]);
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-42.0, "kept")]).unwrap();
    let chosen = dir.path().join("hyperparameter_evolution_20250101_000000.csv");

    let prepared = prepare(dir.path(), Some(&chosen)).unwrap();

    assert_eq!(prepared.params.population_size, 70);
}

#[test]
fn start_up_without_a_seeds_file_builds_one_from_the_newest_tuning_log() {
    let dir = tempfile::tempdir().unwrap();
    write_tuning_log(
        dir.path(),
        "hyperparameter_evolution_20260101_000000.csv",
        &[(-3.0, 40, "x"), (-41.0, 60, "y"), (-5.0, 80, "x")],
    );

    let prepared = prepare(dir.path(), None).unwrap();

    assert!(prepared.seeds_created);
    assert_eq!(names(&prepared.seeds), ["y", "x"]);
    assert_eq!(names(&load_seeds(&dir.path().join("seeds.csv")).unwrap()), ["y", "x"]);
}

#[test]
fn start_up_without_any_tuning_log_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let error = prepare(dir.path(), None).unwrap_err().to_string();
    assert!(error.contains("hyperparameter_evolution"), "{error}");
}

// --- the loop -------------------------------------------------------------------------

#[test]
fn every_finished_run_is_logged_and_its_function_joins_the_seeds() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(
        &dir.path().join("seeds.csv"),
        &[Seed { fitness: -45.0, matches: 2, expression: "(1 - neg(n))".into() }],
    )
    .unwrap();

    let (summary, events) = run_until(dir.path(), &tiny_config(), None, 6);

    let rows = load_runs(&summary.csv_path).unwrap();
    assert!(rows.len() >= 6, "{} rows", rows.len());
    assert_eq!(summary.runs_completed, rows.len());
    assert!(summary.csv_path.file_name().unwrap().to_string_lossy().starts_with("infinite_runs_"));
    // Run numbers are distinct.
    assert_eq!(rows.iter().map(|r| r.run).collect::<HashSet<_>>().len(), rows.len());
    // The function of every formula found is now among the seeds.
    let seeded: HashSet<Option<u64>> =
        load_seeds(&dir.path().join("seeds.csv")).unwrap().iter().map(|s| function(&s.expression)).collect();
    for row in rows.iter().filter(|r| !r.expression.is_empty()) {
        assert!(seeded.contains(&function(&row.expression)), "{} has no seed of its function", row.expression);
    }
    assert!(matches!(events.first(), Some(BestEvent::Started { .. })));
    assert!(matches!(events.last(), Some(BestEvent::Finished { .. })));
}

#[test]
fn a_run_is_marked_new_best_only_when_it_beats_every_run_logged_before_it() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-3.0, "sin(n)")]).unwrap();

    let (summary, _) = run_until(dir.path(), &tiny_config(), None, 12);

    let rows = load_runs(&summary.csv_path).unwrap();
    assert!(rows.iter().any(|row| row.is_new_best));
    check_new_best_marks(&rows);
}

#[test]
fn a_notice_goes_out_only_for_a_new_best_that_is_also_a_new_seed() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-3.0, "sin(n)")]).unwrap();
    let notifier = RecordingNotifier::default();

    let (_, events) = run_until(dir.path(), &tiny_config(), Some(&notifier), 12);

    let mut expected: Vec<(usize, f64, String, usize)> = events
        .iter()
        .filter_map(|event| match event {
            BestEvent::RunDone { row, seed_added: true, .. } if row.is_new_best => {
                Some((row.matches, row.fitness, row.expression.clone(), row.run))
            }
            _ => None,
        })
        .collect();
    let mut calls = notifier.calls.into_inner().unwrap();
    let by_run = |a: &(usize, f64, String, usize), b: &(usize, f64, String, usize)| a.3.cmp(&b.3);
    expected.sort_by(by_run);
    calls.sort_by(by_run);
    assert!(!calls.is_empty(), "the first run's formula is new, so at least one notice is due");
    assert_eq!(calls, expected);
    let reported = events.iter().filter(|e| matches!(e, BestEvent::Notified { result: Ok(()), .. })).count();
    assert_eq!(reported, calls.len());
}

#[test]
fn runs_start_from_the_seeds_file_and_report_how() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(
        &dir.path().join("seeds.csv"),
        &[seed(-45.0, "(1 - neg(n))"), seed(-3.0, "not a formula"), seed(-2.0, "sin(n)")],
    )
    .unwrap();

    let (_, events) = run_until(dir.path(), &tiny_config(), None, 30);

    let mut saw_unparsed = false;
    let mut saw_seeded = false;
    for event in &events {
        if let BestEvent::RunStarted { split, seeded, unparsed, total_seeds, .. } = event {
            assert!(*total_seeds >= 3);
            if *split == Split::Fresh {
                assert_eq!((*seeded, *unparsed), (0, 0));
            }
            saw_unparsed |= *unparsed > 0;
            saw_seeded |= *seeded > 0;
        }
    }
    assert!(saw_seeded, "some run should start from seeds");
    assert!(saw_unparsed, "the unreadable seed should be reported, not fatal");
}

#[test]
fn a_seeded_run_does_at_least_as_well_as_its_best_seed() {
    // Every run that starts from the top seeds must end at or below the best seed's fitness.
    // The seed is recorded with its true fitness, so that no seed a run adds later can push
    // it out of the top tier without being at least as good.
    let dir = tempfile::tempdir().unwrap();
    let top = "(1 - neg(n))";
    let top_fitness = calculate_fitness(&parse_expression(top).unwrap(), 50, 2.0).fitness;
    save_seeds(&dir.path().join("seeds.csv"), &[seed(top_fitness, top)]).unwrap();

    let (summary, events) = run_until(dir.path(), &tiny_config(), None, 20);

    let seeded_runs: HashSet<usize> = events
        .iter()
        .filter_map(|event| match event {
            BestEvent::RunStarted { run, seeded, tier: "top", .. } if *seeded > 0 => Some(*run),
            _ => None,
        })
        .collect();
    let rows = load_runs(&summary.csv_path).unwrap();
    let checked: Vec<_> = rows.iter().filter(|r| seeded_runs.contains(&r.run)).collect();
    assert!(!checked.is_empty());
    for row in checked {
        assert!(row.fitness <= top_fitness, "run {} ended at {} above {top_fitness}", row.run, row.fitness);
    }
}

#[test]
fn the_loop_rejects_settings_it_cannot_run() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = tiny_config();
    config.workers = 0;

    let error = run_best_loop(&config, dir.path(), None, &AtomicBool::new(false), &|_| {}).unwrap_err().to_string();

    assert!(error.contains("worker"), "{error}");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0, "a rejected run must not create a log file");
}

#[test]
fn the_loop_stops_with_an_error_when_the_settings_are_invalid() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = tiny_config();
    config.params.random_pct = 0.9;

    let error = run_best_loop(&config, dir.path(), None, &AtomicBool::new(false), &|_| {}).unwrap_err().to_string();

    assert!(error.contains("sum to 1"), "{error}");
}

#[test]
fn a_panic_on_a_worker_thread_ends_the_loop_with_an_error_that_carries_its_message() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-3.0, "sin(n)")]).unwrap();
    let cancel = AtomicBool::new(false);
    // Events for a run's start come from the worker threads.
    let emit = |event: BestEvent| {
        if matches!(event, BestEvent::RunStarted { run: 3, .. }) {
            panic!("boom in a worker");
        }
    };

    let result = std::thread::scope(|scope| {
        // Without this the loop would run on for ever with its other worker if the panic
        // were not handled; the test must fail then, not hang.
        scope.spawn(|| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
            while !cancel.load(Ordering::Relaxed) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            cancel.store(true, Ordering::Relaxed);
        });
        run_best_loop(&tiny_config(), dir.path(), None, &cancel, &emit)
    });

    let error = result.unwrap_err().to_string();
    assert!(error.contains("boom in a worker"), "{error}");
}

// --- one seed for each function -------------------------------------------------------

/// The seeds a session with the tiny settings may start from, out of `seeds`.
fn usable(seeds: &[Seed]) -> Vec<Seed> {
    seeds_to_start_from(seeds, &tiny_config(), HitRule::InARow)
}

#[test]
fn a_run_may_start_from_one_seed_of_each_function() {
    // Three spellings of n + 1 around one of n + isqrt(n).
    let seeds = [
        seed(-45.0, "(1 - neg(n))"),
        seed(-45.0, "(n + isqrt(n))"),
        seed(-44.0, "((n + 2) - 1)"),
        seed(-44.0, "((n + 3) - 2)"),
    ];

    assert_eq!(names(&usable(&seeds)), ["(1 - neg(n))", "(n + isqrt(n))"]);
}

#[test]
fn of_two_spellings_of_a_function_the_one_that_scores_better_is_started_from() {
    let seeds = [seed(-99.0, "((n + 2) - 1)"), seed(-1.0, "(1 - neg(n))")];

    assert_eq!(names(&usable(&seeds)), ["(1 - neg(n))"]);
}

#[test]
fn seeds_are_scored_afresh_and_put_in_that_order() {
    // The scores on file are from other settings, or none at all.
    let seeds = [seed(-500.0, "(1 - neg(n))"), seed(0.0, "(n + isqrt((n + isqrt(n))))")];

    let usable = usable(&seeds);

    assert_eq!(
        usable,
        [
            Seed { fitness: -132.0, matches: 3, expression: "(n + isqrt((n + isqrt(n))))".into() },
            Seed { fitness: -45.0, matches: 2, expression: "(1 - neg(n))".into() },
        ]
    );
}

#[test]
fn a_seed_that_has_no_score_is_not_started_from() {
    // No prime at n = 1; no value from n = 101 on; turned away by the filter.
    let seeds = [
        seed(-3.0, "sin(n)"),
        seed(0.0, "((n + 1) + (0 * acos((n / 100))))"),
        seed(-45.0, "(n - n)"),
        seed(-45.0, "(1 - neg(n))"),
    ];

    assert_eq!(names(&usable(&seeds)), ["(1 - neg(n))"]);
}

#[test]
fn a_seed_that_holds_an_operator_from_outside_the_search_is_not_started_from() {
    // Each follows the primes for a while (3, 2 and 1 of them), and has no score all the same.
    let seeds = [
        seed(-135.0, "(n + isqrt(primorial(n)))"),
        seed(-46.0, "(n + gcd(isqrt(n), n))"),
        seed(-4.0, "(n + modinv(n, (n + 1)))"),
        seed(-45.0, "(1 - neg(n))"),
    ];

    assert_eq!(names(&usable(&seeds)), ["(1 - neg(n))"]);
}

#[test]
fn a_seed_that_cannot_be_read_stays_for_the_run_to_report() {
    let seeds = [seed(-60.0, "not a formula"), seed(-45.0, "(1 - neg(n))"), seed(-3.0, "nor this")];

    assert_eq!(names(&usable(&seeds)), ["not a formula", "(1 - neg(n))", "nor this"]);
}

#[test]
fn seeds_are_scored_by_the_hit_rule_of_the_run() {
    // 1, 3, 5, 7: no prime at n = 1, three after it.
    let seeds = [seed(-24.0, "((2 * n) - 1)")];

    assert!(usable(&seeds).is_empty());
    assert_eq!(names(&seeds_to_start_from(&seeds, &tiny_config(), HitRule::Anywhere)), ["((2 * n) - 1)"]);
}

#[test]
fn a_formula_whose_function_is_already_a_seed_is_not_added() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    save_seeds(&path, &[seed(-45.0, "(1 - neg(n))")]).unwrap();

    // n + 1 again, with one node more.
    let (added, total) = add_seed_if_new(&path, seed(-44.0, "((n + 2) - 1)"), &tiny_config(), HitRule::InARow).unwrap();

    assert_eq!((added, total), (false, 1));
    assert_eq!(names(&load_seeds(&path).unwrap()), ["(1 - neg(n))"]);
}

#[test]
fn a_spelling_that_scores_better_than_every_seed_of_its_function_is_added() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    // The score on file flatters the longer spelling; it is scored afresh.
    save_seeds(&path, &[seed(-99.0, "((n + 2) - 1)")]).unwrap();

    let (added, total) = add_seed_if_new(&path, seed(-45.0, "(1 - neg(n))"), &tiny_config(), HitRule::InARow).unwrap();

    assert_eq!((added, total), (true, 2));
}

#[test]
fn a_formula_of_a_function_that_is_no_seed_yet_is_added() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    save_seeds(&path, &[seed(-45.0, "(1 - neg(n))")]).unwrap();

    let (added, total) =
        add_seed_if_new(&path, seed(-45.0, "(n + isqrt(n))"), &tiny_config(), HitRule::InARow).unwrap();

    assert_eq!((added, total), (true, 2));
}

// --- a formula better than every seed -------------------------------------------------

/// Three primes in a row from n = 1, where `(1 - neg(n))` has two.
const THREE_IN_A_ROW: &str = "(n + isqrt((n + isqrt(n))))";

#[test]
fn a_formula_that_beats_every_seed_goes_into_the_seeds_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    save_seeds(&path, &[seed(-45.0, "(1 - neg(n))"), seed(-3.0, "sin(n)")]).unwrap();
    let score = score_by(HitRule::InARow, THREE_IN_A_ROW);
    assert!(score < score_by(HitRule::InARow, "(1 - neg(n))"));

    let outcome = add_seed_if_best(&path, seed(score, THREE_IN_A_ROW), &tiny_config(), HitRule::InARow).unwrap();

    // Added, three seeds now, and the lowest score among them is its own.
    assert_eq!(outcome, (true, 3, score));
    assert_eq!(names(&load_seeds(&path).unwrap()), [THREE_IN_A_ROW, "(1 - neg(n))", "sin(n)"]);
}

#[test]
fn a_formula_that_does_not_beat_every_seed_is_not_added_as_the_best() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    save_seeds(&path, &[seed(-132.0, THREE_IN_A_ROW)]).unwrap();
    let top = score_by(HitRule::InARow, THREE_IN_A_ROW);

    // Another function, which would join the seeds at the end of its run, and the top seed itself.
    for formula in ["(1 - neg(n))", THREE_IN_A_ROW] {
        let offered = seed(score_by(HitRule::InARow, formula), formula);
        let outcome = add_seed_if_best(&path, offered, &tiny_config(), HitRule::InARow).unwrap();

        assert_eq!(outcome, (false, 1, top), "{formula}");
    }
    assert_eq!(load_seeds(&path).unwrap(), [seed(-132.0, THREE_IN_A_ROW)]);
}

#[test]
fn the_seeds_to_beat_are_scored_afresh_by_the_rule_of_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    // 1, 3, 5, 7: no prime at n = 1 and three after it, so it has a score only where hits count
    // at any n. The score on file flatters it.
    let odd_numbers = "((2 * n) - 1)";
    // One prime, at n = 1.
    let offered = "(isqrt(n) + (n * n))";
    let (in_a_row, anywhere) = (score_by(HitRule::InARow, offered), score_by(HitRule::Anywhere, offered));
    assert!(in_a_row.is_finite() && score_by(HitRule::InARow, odd_numbers).is_infinite());
    assert!(anywhere > score_by(HitRule::Anywhere, odd_numbers));
    save_seeds(&path, &[seed(-9999.0, odd_numbers)]).unwrap();

    let at_any_n = add_seed_if_best(&path, seed(anywhere, offered), &tiny_config(), HitRule::Anywhere).unwrap();
    assert_eq!(at_any_n, (false, 1, score_by(HitRule::Anywhere, odd_numbers)));

    let in_a_row_outcome = add_seed_if_best(&path, seed(in_a_row, offered), &tiny_config(), HitRule::InARow).unwrap();
    assert_eq!(in_a_row_outcome, (true, 2, in_a_row));
}

#[test]
fn a_formula_without_a_score_is_not_added_as_the_best() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");

    // No prime at n = 1; and no formula at all.
    for formula in ["sin(n)", "not a formula"] {
        let outcome = add_seed_if_best(&path, seed(-99.0, formula), &tiny_config(), HitRule::InARow).unwrap();

        assert_eq!(outcome, (false, 0, f64::INFINITY), "{formula}");
    }
    assert!(!path.exists());
}

#[test]
fn the_first_formula_with_a_score_is_the_best_of_an_empty_seeds_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    let score = score_by(HitRule::InARow, "(1 - neg(n))");

    let outcome = add_seed_if_best(&path, seed(score, "(1 - neg(n))"), &tiny_config(), HitRule::InARow).unwrap();

    assert_eq!(outcome, (true, 1, score));
    assert_eq!(names(&load_seeds(&path).unwrap()), ["(1 - neg(n))"]);
}

// --- the rules of a session -----------------------------------------------------------

#[test]
fn the_loop_runs_by_the_rules_of_its_settings() {
    let config = BestConfig { hits: Hits::By(HitRule::Anywhere), stall_limit: Some(40), ..tiny_config() };

    let expected =
        Rules { stop_limit: 50, hit_rule: HitRule::Anywhere, stall_limit: Some(40), scores: None, values: None };
    assert_eq!(config.rules(HitRule::Anywhere), expected);
    assert_eq!(tiny_config().rules(HitRule::InARow), Rules::new(50));
}

#[test]
fn a_setting_of_one_rule_gives_that_rule_to_every_run() {
    let mut rng = StdRng::seed_from_u64(3);
    for rule in HitRule::ALL {
        let drawn: HashSet<HitRule> = (0..50).map(|_| Hits::By(rule).draw(&mut rng)).collect();
        assert_eq!(drawn, HashSet::from([rule]));
    }
}

#[test]
fn under_auto_each_run_draws_closeness_or_not_and_in_a_row_or_at_any_n_evenly() {
    let mut rng = StdRng::seed_from_u64(3);
    let draws = 40_000;
    let mut counts = std::collections::HashMap::new();
    for _ in 0..draws {
        *counts.entry(Hits::Auto.draw(&mut rng)).or_insert(0_usize) += 1;
    }

    // Each of the four rules a quarter of the time, to within 2%.
    assert_eq!(counts.len(), 4, "{counts:?}");
    for rule in HitRule::ALL {
        let share = counts[&rule] as f64 / draws as f64;
        assert!((share - 0.25).abs() < 0.02, "{rule:?}: {share}");
    }
}

#[test]
fn the_settings_for_hits_are_the_four_rules_and_auto() {
    use HitRule::{Anywhere, AnywhereClose, InARow, InARowClose};
    assert_eq!(HitRule::ALL, [InARow, InARowClose, Anywhere, AnywhereClose]);
    assert_eq!(
        Hits::ALL,
        [Hits::By(InARow), Hits::By(InARowClose), Hits::By(Anywhere), Hits::By(AnywhereClose), Hits::Auto]
    );
    assert_eq!(Hits::default(), Hits::By(HitRule::InARow));
    assert_eq!(Hits::By(HitRule::Anywhere).label(), HitRule::Anywhere.label());
    assert!(Hits::Auto.label().starts_with("auto"), "{}", Hits::Auto.label());
}

/// Settings under which nothing enters a run but its seeds and crossings of them.
fn crossings_only(population_size: usize, generations: usize) -> HyperParams {
    HyperParams {
        population_size,
        generations,
        max_depth: 6,
        keep_pct: 0.1,
        crossover_pct: 0.9,
        random_pct: 0.0,
        mutation_rate: 0.0,
        ..tiny_params()
    }
}

/// Run the loop until `runs` runs are logged or `seconds` have passed.
fn run_for_at_most(dir: &Path, config: &BestConfig, runs: usize, seconds: u64) -> best::BestSummary {
    let cancel = AtomicBool::new(false);
    let done = AtomicUsize::new(0);
    let emit = |event: BestEvent| {
        if matches!(event, BestEvent::RunDone { .. }) && done.fetch_add(1, Ordering::Relaxed) + 1 >= runs {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(seconds);
            while !cancel.load(Ordering::Relaxed) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            cancel.store(true, Ordering::Relaxed);
        });
        run_best_loop(config, dir, None, &cancel, &emit).unwrap()
    })
}

#[test]
fn a_run_of_the_loop_ends_on_the_stall_limit() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-45.0, "(1 - neg(n))")]).unwrap();
    // More generations than any run could do in the time the test allows.
    let mut config = BestConfig { stall_limit: Some(3), ..tiny_config() };
    config.params.generations = 500_000_000;

    let summary = run_for_at_most(dir.path(), &config, 4, 8);

    assert!(summary.runs_completed >= 4, "{} runs finished", summary.runs_completed);
}

#[test]
fn the_loop_scores_by_the_hit_rule_of_its_settings() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-24.0, "((2 * n) - 1)")]).unwrap();
    // Every run starts from the seed or from nothing, and holds one formula.
    let config =
        BestConfig { params: crossings_only(1, 1), hits: Hits::By(HitRule::Anywhere), workers: 1, ..tiny_config() };

    let (summary, _) = run_until(dir.path(), &config, None, 12);

    let rows = load_runs(&summary.csv_path).unwrap();
    let seeded: Vec<_> = rows.iter().filter(|row| row.expression == "((2 * n) - 1)").collect();
    assert!(!seeded.is_empty(), "some run should start from the seed");
    for row in seeded {
        assert_eq!((row.fitness, row.matches), (-24.0, 0));
    }
}

#[test]
fn the_loop_shares_the_memory_of_scores_it_is_given() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-45.0, "(1 - neg(n))")]).unwrap();
    let scores = Arc::new(ScoreCache::new(8, 100_000));
    let config = BestConfig { scores: Some(scores.clone()), ..tiny_config() };

    run_until(dir.path(), &config, None, 6);

    let tally = scores.tally();
    assert!(tally.held > 100 && tally.reused > 0, "{tally:?}");
    assert_eq!(config.rules(HitRule::InARow).scores, Some(scores));
    assert_eq!(tiny_config().rules(HitRule::InARow).scores, None);
}

// --- the best of a session ------------------------------------------------------------

#[test]
fn a_shorter_spelling_of_the_best_function_is_not_a_new_best() {
    let dir = tempfile::tempdir().unwrap();
    // n + 1 the long way round; a crossing can give its part (1 - neg(n)) alone.
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-41.0, "(((1 - neg(n)) + 2) - 2)")]).unwrap();
    let config = BestConfig { params: crossings_only(20, 3), workers: 1, ..tiny_config() };

    let (summary, _) = run_until(dir.path(), &config, None, 60);

    let (respellings, lowest) = check_new_best_marks(&load_runs(&summary.csv_path).unwrap());
    assert!(respellings > 0, "some run should come by a shorter spelling of the best function");
    // The summary still names the run with the lowest fitness.
    assert_eq!(summary.best.unwrap().fitness, lowest);
}

#[test]
fn the_loop_shares_the_memory_of_values_it_is_given() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-45.0, "(1 - neg(n))")]).unwrap();
    // Asked from four nodes on: in runs this short the trees that get past the filter are small.
    let values = Arc::new(ValueCache::new(8, 1_000_000, 10_000_000).asked_from(4));
    let deep = HyperParams { max_depth: 12, ..tiny_params() };
    let config = BestConfig { params: deep, values: Some(values.clone()), ..tiny_config() };

    run_until(dir.path(), &config, None, 6);

    let tally = values.tally();
    assert!(tally.asked > 100 && tally.found > 0 && tally.held > 0, "{tally:?}");
    assert_eq!(config.rules(HitRule::InARow).values, Some(values));
    assert_eq!(tiny_config().rules(HitRule::InARow).values, None);
}

// --- seeds added while a run goes -----------------------------------------------------

/// Run the loop until an event answers to `stop` or `seconds` have passed. Returns the events.
fn run_until_event(
    dir: &Path,
    config: &BestConfig,
    seconds: u64,
    stop: impl Fn(&BestEvent) -> bool + Sync,
) -> (best::BestSummary, Vec<BestEvent>) {
    let cancel = AtomicBool::new(false);
    let events = Mutex::new(Vec::new());
    let emit = |event: BestEvent| {
        if stop(&event) {
            cancel.store(true, Ordering::Relaxed);
        }
        events.lock().unwrap().push(event);
    };
    let summary = std::thread::scope(|scope| {
        scope.spawn(|| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(seconds);
            while !cancel.load(Ordering::Relaxed) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            cancel.store(true, Ordering::Relaxed);
        });
        run_best_loop(config, dir, None, &cancel, &emit).unwrap()
    });
    (summary, events.into_inner().unwrap())
}

/// The seeds the events say went into the seeds file, in the order they went.
fn seeds_added(events: &[BestEvent]) -> Vec<(usize, &Seed)> {
    events
        .iter()
        .filter_map(|event| match event {
            BestEvent::SeedAdded { run, seed, .. } => Some((*run, seed)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_formula_that_beats_every_seed_is_in_the_seeds_file_before_its_run_ends() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    // One prime, at n = 1.
    let weak = "(isqrt(n) + (n * n))";
    save_seeds(&path, &[seed(-2.0, weak)]).unwrap();
    // More generations than any run could do in the time the test allows.
    let mut config = BestConfig { workers: 1, ..tiny_config() };
    config.params.generations = 500_000_000;

    let (summary, events) =
        run_until_event(dir.path(), &config, 30, |event| matches!(event, BestEvent::SeedAdded { .. }));

    assert_eq!(summary.runs_completed, 0, "no run can have ended");
    let added = seeds_added(&events);
    assert!(!added.is_empty(), "no formula beat the seed in the time allowed");
    let on_file = load_seeds(&path).unwrap();
    // Each beats the seed that was there and every one added before it.
    let mut to_beat = score_by(HitRule::InARow, weak);
    for (_, seed) in added {
        assert!(on_file.iter().any(|kept| kept.expression == seed.expression), "{seed:?} is not in the seeds file");
        assert_eq!(seed.fitness, score_by(HitRule::InARow, &seed.expression));
        assert!(seed.fitness < to_beat, "{seed:?} does not beat {to_beat}");
        to_beat = seed.fitness;
    }
}

#[test]
fn every_formula_that_goes_into_the_seeds_file_is_reported_as_it_goes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    save_seeds(&path, &[seed(-3.0, "sin(n)")]).unwrap();

    let (_, events) = run_until(dir.path(), &tiny_config(), None, 12);

    let added = seeds_added(&events);
    assert_eq!(load_seeds(&path).unwrap().len(), 1 + added.len());
    // A run is said to have added its formula when it did, at its end or before it.
    let mut runs_that_added = 0;
    for event in &events {
        if let BestEvent::RunDone { row, seed_added, .. } = event {
            let reported = added.iter().any(|(run, seed)| *run == row.run && seed.expression == row.expression);
            assert_eq!(*seed_added, reported, "run {} with {}", row.run, row.expression);
            runs_that_added += usize::from(*seed_added);
        }
    }
    assert!(runs_that_added > 0);
    // Each says how many seeds the file held once it was in. Two workers may report out of turn.
    let mut counts: Vec<usize> = events
        .iter()
        .filter_map(|event| match event {
            BestEvent::SeedAdded { total_seeds, .. } => Some(*total_seeds),
            _ => None,
        })
        .collect();
    counts.sort_unstable();
    assert_eq!(counts, (2..2 + added.len()).collect::<Vec<_>>());
}

// --- hits counted by every rule -------------------------------------------------------

/// The rule each run of a session counted hits by, as its start was reported.
fn rules_of_runs(events: &[BestEvent]) -> std::collections::HashMap<usize, HitRule> {
    events
        .iter()
        .filter_map(|event| match event {
            BestEvent::RunStarted { run, hit_rule, .. } => Some((*run, *hit_rule)),
            _ => None,
        })
        .collect()
}

#[test]
fn under_auto_each_run_starts_and_scores_by_the_rule_it_drew() {
    let dir = tempfile::tempdir().unwrap();
    // 1, 3, 5, 7: a score only where hits count at any n.
    let odd_numbers = "((2 * n) - 1)";
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-24.0, odd_numbers)]).unwrap();
    // Every run starts from the seed or from nothing, and holds one formula.
    let config = BestConfig { params: crossings_only(1, 1), hits: Hits::Auto, workers: 2, ..tiny_config() };

    let (summary, events) = run_until(dir.path(), &config, None, 60);

    let rule_of = rules_of_runs(&events);
    let rows = load_runs(&summary.csv_path).unwrap();
    let mut runs_from_the_seed = HashSet::new();
    for row in &rows {
        let rule = rule_of[&row.run];
        if rule.counts_anywhere() {
            if row.expression == odd_numbers {
                assert_eq!((row.fitness, row.matches), (score_by(rule, odd_numbers), 0), "{rule:?}");
                runs_from_the_seed.insert(rule);
            }
        } else {
            // In a row from n = 1 the seed has no score, and no formula without the first prime has.
            assert!(row.matches > 0 || row.fitness.is_infinite(), "{rule:?} {row:?}");
        }
    }
    assert_eq!(runs_from_the_seed, HashSet::from([HitRule::Anywhere, HitRule::AnywhereClose]));
    // The same worker draws more than one rule.
    let mut rules_of_worker: std::collections::HashMap<usize, HashSet<HitRule>> = Default::default();
    for event in &events {
        if let BestEvent::RunStarted { worker, hit_rule, .. } = event {
            rules_of_worker.entry(*worker).or_default().insert(*hit_rule);
        }
    }
    for (worker, rules) in rules_of_worker {
        assert!(rules.len() > 1, "worker {worker} ran by {rules:?} only");
    }
    for rule in HitRule::ALL {
        assert!(rows.iter().any(|row| rule_of[&row.run] == rule), "no run counted hits {}", rule.label());
    }
}

#[test]
fn under_auto_a_new_best_beats_every_run_before_it_that_counted_hits_the_same_way() {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(&dir.path().join("seeds.csv"), &[seed(-3.0, "sin(n)")]).unwrap();
    let config = BestConfig { hits: Hits::Auto, ..tiny_config() };

    let (summary, events) = run_until(dir.path(), &config, None, 40);

    let rule_of = rules_of_runs(&events);
    // A seed is reported with the rule of the run that added it.
    let mut seeds_reported = 0;
    for event in &events {
        if let BestEvent::SeedAdded { run, hit_rule, .. } = event {
            assert_eq!(*hit_rule, rule_of[run], "run {run}");
            seeds_reported += 1;
        }
    }
    assert!(seeds_reported > 0);
    let rows = load_runs(&summary.csv_path).unwrap();
    let mut lowest = f64::INFINITY;
    for rule in HitRule::ALL {
        let counted: Vec<RunRow> = rows.iter().filter(|row| rule_of[&row.run] == rule).cloned().collect();
        assert!(counted.iter().any(|row| row.is_new_best), "no new best among the runs that count {}", rule.label());
        lowest = lowest.min(check_new_best_marks_by(rule, &counted).1);
    }
    // The summary names the run with the lowest fitness of them all.
    assert_eq!(summary.best.unwrap().fitness, lowest);
}
