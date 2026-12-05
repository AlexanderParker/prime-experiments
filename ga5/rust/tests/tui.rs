//! The terminal UI, driven by key events and read back from a test screen.
//!
//! Every test works in its own temporary data folder: no real logs are touched and, with no
//! `.env` there, no mail can be sent.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ga5::best::{BestEvent, Hits, Split};
use ga5::fitness::HitRule;
use ga5::genetic::HyperParams;
use ga5::hyper::{Evaluation, SearchSpace, TuneEvent};
use ga5::store::{RunRow, RunWriter, Seed, TuningRow, TuningWriter, load_runs, load_tuning, save_seeds};
use ga5::tui::{App, Focus, RunState, SETTINGS_FILE, SortKey, Tab, draw};
use ga5::values::ValueCache;
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

// --- helpers --------------------------------------------------------------------------

fn press(app: &mut App, code: KeyCode) {
    app.on_key(KeyEvent::new(code, KeyModifiers::NONE));
}

fn type_text(app: &mut App, text: &str) {
    for character in text.chars() {
        press(app, KeyCode::Char(character));
    }
}

fn screen_sized(app: &App, width: u16, height: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| draw(frame, app)).unwrap();
    terminal.backend().to_string()
}

fn screen(app: &App) -> String {
    screen_sized(app, 150, 46)
}

/// The screen line that holds `label`.
fn line_with(screen: &str, label: &str) -> String {
    screen
        .lines()
        .find(|line| line.contains(label))
        .unwrap_or_else(|| panic!("no line with `{label}` on screen:\n{screen}"))
        .to_string()
}

/// The lowest screen line that holds `label`.
fn last_line_with(screen: &str, label: &str) -> String {
    screen
        .lines()
        .rfind(|line| line.contains(label))
        .unwrap_or_else(|| panic!("no line with `{label}` on screen:\n{screen}"))
        .to_string()
}

fn assert_shows(app: &App, text: &str) {
    let screen = screen(app);
    assert!(screen.contains(text), "`{text}` not on screen:\n{screen}");
}

fn assert_hides(app: &App, text: &str) {
    let screen = screen(app);
    assert!(!screen.contains(text), "`{text}` should not be on screen:\n{screen}");
}

/// Let the app process job events until `done` holds.
fn wait_until(app: &mut App, what: &str, done: impl Fn(&App) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        app.tick();
        if done(app) {
            return;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}:\n{}", screen(app));
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Set the number field under the cursor.
fn set_field(app: &mut App, value: &str) {
    press(app, KeyCode::Enter);
    type_text(app, value);
    press(app, KeyCode::Enter);
}

fn tiny_params(population_size: usize) -> HyperParams {
    HyperParams {
        population_size,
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

fn write_tuning_log(dir: &Path, name: &str, rows: &[(f64, usize, &str)]) {
    let mut writer = TuningWriter::create(&dir.join(name)).unwrap();
    for (index, (fitness, population_size, expression)) in rows.iter().enumerate() {
        writer
            .write(&TuningRow {
                generation: 1,
                individual: index + 1,
                params: tiny_params(*population_size),
                fitness: *fitness,
                matches: 1,
                elapsed_seconds: 1.5 + index as f64,
                expression: expression.to_string(),
            })
            .unwrap();
    }
}

/// A data folder with a seeds file, one tuning log and one best-loop log.
fn data_folder() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    save_seeds(
        &dir.path().join("seeds.csv"),
        &[
            Seed { fitness: -45.0, matches: 2, expression: "(1 - neg(n))".into() },
            Seed { fitness: -41.0, matches: 2, expression: "(n - (sin((pi / n)) - n))".into() },
            Seed { fitness: -3.0, matches: 1, expression: "(n + nroot(n, atan(n)))".into() },
        ],
    )
    .unwrap();
    write_tuning_log(
        dir.path(),
        "hyperparameter_evolution_20260101_000000.csv",
        &[(-3.0, 40, "(n + nroot(n, atan(n)))"), (-41.0, 30, "(n - (sin((pi / n)) - n))")],
    );
    let mut runs = RunWriter::create(&dir.path().join("infinite_runs_20260102_000000.csv")).unwrap();
    for (run, fitness, expression, is_new_best) in
        [(1, -41.0, "(n - (sin((pi / n)) - n))", true), (2, -45.0, "(1 - neg(n))", true), (3, -3.0, "sin(n)", false)]
    {
        runs.write(&RunRow {
            run,
            fitness,
            matches: 2,
            elapsed_seconds: 10.0 * run as f64,
            expression: expression.to_string(),
            is_new_best,
        })
        .unwrap();
    }
    dir
}

/// An app whose tuning evaluations take milliseconds.
fn quick_app(dir: &Path) -> App {
    let mut app = App::new(dir.to_path_buf());
    app.tune_space = SearchSpace { population_sizes: vec![20, 30], generations: vec![4, 6], max_depths: vec![3, 4] };
    app.random_seed = Some(5);
    app
}

/// An app whose tuning evaluations take long enough to be stopped part-way.
fn slow_app(dir: &Path) -> App {
    let mut app = App::new(dir.to_path_buf());
    app.tune_space = SearchSpace { population_sizes: vec![200], generations: vec![200_000], max_depths: vec![4] };
    app.random_seed = Some(5);
    app
}

// --- tabs and layout ------------------------------------------------------------------

#[test]
fn opens_on_the_tune_tab_with_the_python_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let app = App::new(dir.path().to_path_buf());

    assert_eq!(app.tab, Tab::Tune);
    let screen = screen(&app);
    for title in ["1 Tune", "2 Best loop", "3 Review"] {
        assert!(screen.contains(title), "`{title}` missing:\n{screen}");
    }
    for (label, value) in [("Population", "20"), ("Generations", "50"), ("Stop limit", "100"), ("Keep best", "5")] {
        assert!(line_with(&screen, label).contains(value), "{label} should show {value}:\n{screen}");
    }
    assert!(screen.contains("Workers"));
    assert!(screen.contains("idle"));
}

#[test]
fn number_keys_and_tab_switch_tabs() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Char('3'));
    assert_eq!(app.tab, Tab::Review);
    press(&mut app, KeyCode::Char('2'));
    assert_eq!(app.tab, Tab::Best);
    press(&mut app, KeyCode::Char('1'));
    assert_eq!(app.tab, Tab::Tune);
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.tab, Tab::Best);
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.tab, Tab::Tune);
    press(&mut app, KeyCode::BackTab);
    assert_eq!(app.tab, Tab::Review);
}

#[test]
fn every_tab_draws_on_a_very_small_screen() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    for tab in ['1', '2', '3'] {
        press(&mut app, KeyCode::Char(tab));
        for (width, height) in [(150, 46), (80, 24), (40, 10), (12, 4), (1, 1)] {
            screen_sized(&app, width, height);
        }
    }
    // The formula view too.
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Enter);
    for (width, height) in [(80, 24), (30, 8), (5, 3)] {
        screen_sized(&app, width, height);
    }
}

// --- editing settings -----------------------------------------------------------------

#[test]
fn a_setting_is_edited_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    set_field(&mut app, "8");
    press(&mut app, KeyCode::Down);
    set_field(&mut app, "3");

    let config = app.tune.config(&app.tune_space, None);
    assert_eq!((config.population_size, config.generations), (8, 3));
    let screen = screen(&app);
    assert!(line_with(&screen, "Population").contains('8'));
    assert!(line_with(&screen, "Generations").contains('3'));
}

#[test]
fn backspace_edits_the_value_being_typed() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Enter);
    type_text(&mut app, "123");
    press(&mut app, KeyCode::Backspace);
    press(&mut app, KeyCode::Enter);

    assert_eq!(app.tune.config(&app.tune_space, None).population_size, 12);
}

#[test]
fn a_setting_outside_its_range_is_refused_and_says_why() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    set_field(&mut app, "0");

    assert_eq!(app.tune.config(&app.tune_space, None).population_size, 20);
    assert_shows(&app, "Population must be between 1 and");
}

#[test]
fn escape_abandons_an_edit() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Enter);
    type_text(&mut app, "77");
    press(&mut app, KeyCode::Esc);

    assert_eq!(app.tune.config(&app.tune_space, None).population_size, 20);
    assert!(!app.should_quit);
}

#[test]
fn keys_typed_into_a_setting_do_not_act_as_commands() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Enter);
    type_text(&mut app, "3q2s");

    assert_eq!(app.tab, Tab::Tune, "`3` and `2` must not switch tabs while editing");
    assert!(!app.should_quit, "`q` must not quit while editing");
    assert_eq!(app.tune.state, RunState::Idle, "`s` must not start a run while editing");
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.tune.config(&app.tune_space, None).population_size, 32);
}

// --- tune tab -------------------------------------------------------------------------

#[test]
fn tuning_progress_is_shown_as_it_arrives() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    let population = vec![tiny_params(111), tiny_params(222)];
    let evaluation = Evaluation {
        params: population[0].clone(),
        fitness: -41.0,
        matches: 2,
        expression: "(n - (sin((pi / n)) - n))".to_string(),
        node: None,
        signature: None,
        elapsed_seconds: 12.5,
    };

    app.tune.apply(TuneEvent::Started { csv_path: dir.path().join("hyperparameter_evolution_x.csv") });
    app.tune.apply(TuneEvent::GenerationStarted { generation: 1, population });
    app.tune.apply(TuneEvent::IndividualStarted { generation: 1, individual: 2 });
    app.tune.apply(TuneEvent::IndividualProgress {
        generation: 1,
        individual: 2,
        ga_generation: 3,
        ga_generations: 6,
        best_fitness: Some(-3.0),
        best_matches: 1,
    });
    app.tune.apply(TuneEvent::IndividualDone { generation: 1, individual: 1, evaluation, new_best: true });

    let screen = screen(&app);
    assert!(screen.contains("Generation 1/50"), "{screen}");
    assert!(screen.contains("hyperparameter_evolution_x.csv"), "{screen}");
    let done = line_with(&screen, "111");
    assert!(done.contains("done") && done.contains("-41.0") && done.contains("12.5s"), "{done}");
    let running = line_with(&screen, "222");
    assert!(running.contains("50%") && running.contains("-3.0"), "{running}");
    assert!(line_with(&screen, "Best fitness").contains("-41.0"), "{screen}");
    assert!(screen.contains("(n - (sin((pi / n)) - n))"), "{screen}");
}

#[test]
fn tuning_runs_from_the_keyboard_and_writes_its_log() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = quick_app(dir.path());
    for value in ["4", "2", "30"] {
        set_field(&mut app, value);
        press(&mut app, KeyCode::Down);
    }
    // Past the rule for hits, a choice.
    press(&mut app, KeyCode::Down);
    for value in ["2", "2"] {
        set_field(&mut app, value);
        press(&mut app, KeyCode::Down);
    }

    press(&mut app, KeyCode::Char('s'));
    assert_eq!(app.tune.state, RunState::Running);
    wait_until(&mut app, "tuning to finish", |app| app.tune.state != RunState::Running);

    assert_eq!(app.tune.state, RunState::Finished);
    let log = app.tune.csv_path.clone().expect("a log file");
    assert_eq!(log.parent(), Some(dir.path()));
    assert_eq!(load_tuning(&log).unwrap().len(), 8);
    let screen = screen(&app);
    assert!(screen.contains("finished"), "{screen}");
    assert!(screen.contains("Generation 2/2"), "{screen}");
    assert!(!app.is_busy());
}

#[test]
fn a_running_tuning_job_is_stopped_with_the_same_key() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = slow_app(dir.path());

    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the first evaluation to start", |app| !app.tune.individuals.is_empty());
    press(&mut app, KeyCode::Char('s'));
    assert_eq!(app.tune.state, RunState::Stopping);
    wait_until(&mut app, "tuning to stop", |app| !app.is_busy());

    assert_eq!(app.tune.state, RunState::Stopped);
    assert_shows(&app, "stopped");
}

#[test]
fn settings_cannot_be_changed_while_tuning_runs() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = slow_app(dir.path());
    press(&mut app, KeyCode::Char('s'));

    set_field(&mut app, "9");

    assert_eq!(app.tune.config(&app.tune_space, None).population_size, 20);
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "tuning to stop", |app| !app.is_busy());
}

#[test]
fn a_tuning_job_that_cannot_start_reports_why() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = quick_app(dir.path());
    app.tune_space.generations.clear();

    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the failure to show", |app| !app.is_busy());

    assert!(matches!(app.tune.state, RunState::Failed(_)), "{:?}", app.tune.state);
    assert_shows(&app, "search space");
}

// --- best-loop tab --------------------------------------------------------------------

#[test]
fn best_tab_without_a_tuning_log_says_to_run_tuning_first() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Char('2'));
    assert_shows(&app, "No tuning log");

    press(&mut app, KeyCode::Char('s'));
    assert_eq!(app.best.state, RunState::Idle);
    assert!(!app.is_busy());
}

#[test]
fn best_tab_shows_the_settings_it_will_run_with() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Char('2'));

    let screen = screen(&app);
    assert!(screen.contains("hyperparameter_evolution_20260101_000000.csv"), "{screen}");
    // The best row of the log is the one with population 30.
    assert!(line_with(&screen, "population").contains("30"), "{screen}");
    assert!(line_with(&screen, "Stop limit").contains("1000"), "{screen}");
    assert!(line_with(&screen, "Seeds").contains('3'), "{screen}");
    assert!(line_with(&screen, "Email").contains("not configured"), "{screen}");
}

#[test]
fn best_tab_can_take_settings_from_an_older_tuning_log() {
    let dir = data_folder();
    write_tuning_log(dir.path(), "hyperparameter_evolution_20250101_000000.csv", &[(-9.0, 77, "sin(n)")]);
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    assert!(line_with(&screen(&app), "population").contains("30"));

    // The tuning-log setting is first; Enter moves to the next log.
    press(&mut app, KeyCode::Enter);

    let screen = screen(&app);
    assert!(screen.contains("hyperparameter_evolution_20250101_000000.csv"), "{screen}");
    assert!(line_with(&screen, "population").contains("77"), "{screen}");
}

#[test]
fn email_can_be_switched_off_when_it_is_configured() {
    let dir = data_folder();
    fs::write(
        dir.path().join(".env"),
        "SMTP_SERVER=smtp.invalid\nSENDER_EMAIL=sender@example.com\nSENDER_PASSWORD=secret-word\nRECIPIENT_EMAIL=recipient@example.com\n",
    )
    .unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    let before = screen(&app);
    assert!(line_with(&before, "Email").contains("on"), "{before}");
    assert!(before.contains("recipient@example.com"), "{before}");
    assert!(!before.contains("secret-word"), "the password must never be drawn");
    assert!(app.best.email_enabled());

    for _ in 0..5 {
        press(&mut app, KeyCode::Down);
    }
    press(&mut app, KeyCode::Enter);

    assert!(line_with(&screen(&app), "Email").contains("off"));
    assert!(!app.best.email_enabled());
}

#[test]
fn the_best_loop_runs_from_the_keyboard_until_stopped() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    app.random_seed = Some(9);
    press(&mut app, KeyCode::Char('2'));
    press(&mut app, KeyCode::Down);
    set_field(&mut app, "50");
    for _ in 0..3 {
        press(&mut app, KeyCode::Down);
    }
    set_field(&mut app, "2");
    assert_eq!((app.best.stop_limit(), app.best.worker_count()), (50, 2));
    assert!(!app.best.email_enabled(), "mail settings in the environment: this test must not send mail");

    press(&mut app, KeyCode::Char('s'));
    assert_eq!(app.best.state, RunState::Running);
    wait_until(&mut app, "five runs", |app| app.best.runs_completed >= 5);
    assert_shows(&app, "running");
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the loop to stop", |app| !app.is_busy());

    assert_eq!(app.best.state, RunState::Stopped);
    let log = app.best.csv_path.clone().expect("a log file");
    let rows = load_runs(&log).unwrap();
    assert!(rows.len() >= 5, "{} rows", rows.len());
    assert_eq!(app.best.runs_completed, rows.len());
    let lowest = rows.iter().map(|r| r.fitness).fold(f64::INFINITY, f64::min);
    assert_eq!(app.best.best.as_ref().map(|b| b.fitness), Some(lowest));
    let screen = screen(&app);
    assert!(screen.contains("stopped"), "{screen}");
    assert!(line_with(&screen, "Runs done").contains(&rows.len().to_string()), "{screen}");
}

#[test]
fn starting_the_best_loop_without_a_seeds_file_builds_one_from_the_tuning_log() {
    let dir = data_folder();
    fs::remove_file(dir.path().join("seeds.csv")).unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    app.random_seed = Some(9);
    press(&mut app, KeyCode::Char('2'));
    assert!(!dir.path().join("seeds.csv").exists(), "looking at the tab must not write files");
    press(&mut app, KeyCode::Down);
    set_field(&mut app, "50");
    assert!(!app.best.email_enabled(), "mail settings in the environment: this test must not send mail");

    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "one run", |app| app.best.runs_completed >= 1);
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the loop to stop", |app| !app.is_busy());

    assert!(dir.path().join("seeds.csv").exists());
}

// --- the rule for hits and the stall limit ---------------------------------------------

/// Move the cursor of the form on screen down to the field with this label.
fn go_to_field(app: &mut App, label: &str) {
    for _ in 0..12 {
        // A line of the test screen opens with a quote mark, then the border of the panel.
        if line_with(&screen(app), label).trim_start_matches(['"', '│', ' ']).starts_with('>') {
            return;
        }
        press(app, KeyCode::Down);
    }
    panic!("no field `{label}` to move to:\n{}", screen(app));
}

#[test]
fn best_tab_opens_on_hits_in_a_row_and_a_stall_limit() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Char('2'));

    let screen = screen(&app);
    assert!(line_with(&screen, "Count hits").contains("in a row from n = 1"), "{screen}");
    assert!(line_with(&screen, "Stall limit").contains("500"), "{screen}");
    assert!(line_with(&screen, "Email").contains("not configured"), "{screen}");
    // The settings read from the tuning log are still in view below the form.
    assert!(line_with(&screen, "population").contains("30"), "{screen}");
    assert_eq!((app.best.hits(), app.best.stall_limit()), (Hits::By(HitRule::InARow), Some(500)));
}

#[test]
fn the_rule_for_hits_is_switched_on_the_best_tab_between_the_four_rules_and_auto() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Count hits");

    let shown = [
        (Hits::By(HitRule::InARowClose), "in a row + closeness"),
        (Hits::By(HitRule::Anywhere), "at any n"),
        (Hits::By(HitRule::AnywhereClose), "at any n + closeness"),
        (Hits::Auto, "auto"),
        (Hits::By(HitRule::InARow), "in a row from n = 1"),
    ];
    for (hits, text) in shown {
        press(&mut app, KeyCode::Enter);
        assert!(line_with(&screen(&app), "Count hits").contains(text), "{}", screen(&app));
        assert_eq!(app.best.hits(), hits);
    }
}

#[test]
fn hits_set_to_auto_on_the_best_tab_are_there_in_the_next_session() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Count hits");
    for _ in 0..4 {
        press(&mut app, KeyCode::Enter);
    }
    assert_eq!(app.best.hits(), Hits::Auto);
    drop(app);

    let app = App::new(dir.path().to_path_buf());

    assert_eq!(app.message, None);
    assert_eq!(app.best.hits(), Hits::Auto);
}

#[test]
fn the_best_loop_under_auto_runs_by_every_rule() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    app.random_seed = Some(9);
    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Stop limit");
    set_field(&mut app, "50");
    go_to_field(&mut app, "Count hits");
    for _ in 0..4 {
        press(&mut app, KeyCode::Enter);
    }
    assert_eq!(app.best.hits(), Hits::Auto);
    go_to_field(&mut app, "Workers");
    set_field(&mut app, "2");
    assert!(!app.best.email_enabled(), "mail settings in the environment: this test must not send mail");

    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "runs by every rule", |app| {
        HitRule::ALL.iter().all(|rule| app.best.recent.iter().any(|recent| recent.hit_rule == *rule))
    });
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the loop to stop", |app| !app.is_busy());
}

/// A run that finished, and counted hits by `hit_rule`.
fn run_done(run: usize, hit_rule: HitRule) -> BestEvent {
    BestEvent::RunDone {
        worker: 1,
        row: RunRow {
            run,
            fitness: -45.0,
            matches: 2,
            elapsed_seconds: 1.0,
            expression: "(1 - neg(n))".to_string(),
            is_new_best: false,
        },
        hit_rule,
        seed_added: false,
        total_seeds: 3,
    }
}

/// A seed that a run counting hits by `hit_rule` added.
fn seed_added(run: usize, hit_rule: HitRule) -> BestEvent {
    BestEvent::SeedAdded {
        worker: 1,
        run,
        hit_rule,
        seed: Seed { fitness: -45.0, matches: 2, expression: "(1 - neg(n))".to_string() },
        total_seeds: 4,
    }
}

#[test]
fn the_best_tab_totals_the_runs_done_and_the_seeds_added_by_each_rule() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    let totals = |app: &App| line_with(&screen(app), "By rule");
    for rule in ["row 0/0", "row+c 0/0", "any 0/0", "any+c 0/0"] {
        assert!(totals(&app).contains(rule), "{}", totals(&app));
    }

    app.best.apply(run_done(1, HitRule::InARow));
    app.best.apply(run_done(2, HitRule::AnywhereClose));
    app.best.apply(run_done(3, HitRule::AnywhereClose));
    app.best.apply(run_done(4, HitRule::Anywhere));
    // Counted as the seed goes in, whether or not its run has ended.
    app.best.apply(seed_added(5, HitRule::InARowClose));
    app.best.apply(seed_added(5, HitRule::InARowClose));
    app.best.apply(seed_added(2, HitRule::AnywhereClose));

    let line = totals(&app);
    for rule in ["row 1/0", "row+c 0/2", "any 1/0", "any+c 2/1"] {
        assert!(line.contains(rule), "{rule}: {line}");
    }
    assert!(line.contains("runs done / seeds added"), "{line}");
}

#[test]
fn the_totals_by_rule_start_again_with_a_new_session_of_the_loop() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Stop limit");
    set_field(&mut app, "50");
    app.best.apply(run_done(1, HitRule::InARow));
    app.best.apply(seed_added(1, HitRule::InARow));
    assert!(line_with(&screen(&app), "By rule").contains("row 1/1"));
    assert!(!app.best.email_enabled(), "mail settings in the environment: this test must not send mail");

    // Nothing the new session reports is taken in until the app ticks.
    press(&mut app, KeyCode::Char('s'));
    let line = line_with(&screen(&app), "By rule");
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the loop to stop", |app| !app.is_busy());

    assert!(line.contains("row 0/0"), "{line}");
}

/// A run's start, as the best loop reports it.
fn run_started(worker: usize, run: usize, split: Split, tier: &'static str, hit_rule: HitRule) -> BestEvent {
    BestEvent::RunStarted { worker, run, split, tier, available: 3, seeded: 1, unparsed: 0, total_seeds: 3, hit_rule }
}

#[test]
fn the_best_tab_shows_the_rule_each_worker_and_each_finished_run_counts_hits_by() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));

    app.best.apply(run_started(1, 1, Split::Thirds, "top", HitRule::InARow));
    app.best.apply(run_started(2, 2, Split::Quarters, "bottom", HitRule::Anywhere));
    app.best.apply(run_started(3, 3, Split::Thirds, "middle", HitRule::AnywhereClose));
    app.best.apply(run_started(4, 4, Split::Quarters, "upper_mid", HitRule::InARowClose));

    let workers = screen(&app);
    assert!(line_with(&workers, "thirds middle").contains(" any+c "), "{workers}");
    assert!(line_with(&workers, "quarters upper_mid").contains(" row+c "), "{workers}");
    assert!(line_with(&workers, "started from").contains(" hits "), "{workers}");
    assert!(line_with(&workers, "thirds top").contains(" row "), "{workers}");
    assert!(line_with(&workers, "quarters bottom").contains(" any "), "{workers}");

    app.best.apply(BestEvent::RunDone {
        worker: 2,
        row: RunRow {
            run: 2,
            fitness: -24.0,
            matches: 0,
            elapsed_seconds: 1.0,
            expression: "((2 * n) - 1)".to_string(),
            is_new_best: true,
        },
        hit_rule: HitRule::Anywhere,
        seed_added: false,
        total_seeds: 3,
    });

    let finished = screen(&app);
    assert!(!finished.contains("quarters bottom"), "{finished}");
    // The formula is also in the panel above, as the best of the session; its row is the lower one.
    let run = last_line_with(&finished, "((2 * n) - 1)");
    assert!(run.contains(" any "), "{finished}");
}

#[test]
fn a_seed_added_while_a_run_goes_is_counted_at_once_and_only_once() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    let formula = "(n + isqrt((n + isqrt(n))))";

    app.best.apply(BestEvent::SeedAdded {
        worker: 1,
        run: 1,
        hit_rule: HitRule::InARow,
        seed: Seed { fitness: -132.0, matches: 3, expression: formula.to_string() },
        total_seeds: 4,
    });

    let counts = line_with(&screen(&app), "Runs done");
    assert!(counts.contains("Runs done: 0") && counts.contains("Added to seeds: 1"), "{counts}");
    assert!(counts.contains("Seeds: 4"), "{counts}");

    // The end of the run that added it does not count it again.
    app.best.apply(BestEvent::RunDone {
        worker: 1,
        row: RunRow {
            run: 1,
            fitness: -132.0,
            matches: 3,
            elapsed_seconds: 1.0,
            expression: formula.to_string(),
            is_new_best: true,
        },
        hit_rule: HitRule::InARow,
        seed_added: true,
        total_seeds: 4,
    });

    let counts = line_with(&screen(&app), "Runs done");
    assert!(counts.contains("Runs done: 1") && counts.contains("Added to seeds: 1"), "{counts}");
    // The run is still shown as the one that brought a new seed.
    assert!(last_line_with(&screen(&app), formula).contains(" new "), "{}", screen(&app));
}

#[test]
fn a_stall_limit_of_zero_lets_every_run_do_all_its_generations() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));

    go_to_field(&mut app, "Stall limit");
    set_field(&mut app, "40");
    assert_eq!(app.best.stall_limit(), Some(40));
    set_field(&mut app, "0");
    assert_eq!(app.best.stall_limit(), None);
}

#[test]
fn the_best_loop_scores_by_the_rule_for_hits_set_on_its_tab() {
    let dir = data_folder();
    // 1, 3, 5, 7: no prime at n = 1, three after it. Only hits at any n give it a score.
    save_seeds(
        &dir.path().join("seeds.csv"),
        &[Seed { fitness: -24.0, matches: 0, expression: "((2 * n) - 1)".into() }],
    )
    .unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    app.random_seed = Some(9);
    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Stop limit");
    set_field(&mut app, "50");
    go_to_field(&mut app, "Count hits");
    press(&mut app, KeyCode::Enter);
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.best.hits(), Hits::By(HitRule::Anywhere));
    assert!(!app.best.email_enabled(), "mail settings in the environment: this test must not send mail");

    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "twelve runs", |app| app.best.runs_completed >= 12);
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the loop to stop", |app| !app.is_busy());

    let rows = load_runs(&app.best.csv_path.clone().expect("a log file")).unwrap();
    let scored_without_the_first_prime = rows.iter().filter(|row| row.matches == 0 && row.fitness.is_finite()).count();
    assert!(scored_without_the_first_prime > 0, "{rows:?}");
}

#[test]
fn the_best_loop_ends_its_runs_on_the_stall_limit_set_on_its_tab() {
    let dir = data_folder();
    // Settings with more generations than a run could do while the test waits.
    let mut writer = TuningWriter::create(&dir.path().join("hyperparameter_evolution_20270101_000000.csv")).unwrap();
    writer
        .write(&TuningRow {
            generation: 1,
            individual: 1,
            params: HyperParams { generations: 500_000_000, ..tiny_params(30) },
            fitness: -99.0,
            matches: 2,
            elapsed_seconds: 1.0,
            expression: "(1 - neg(n))".to_string(),
        })
        .unwrap();
    drop(writer);
    let mut app = App::new(dir.path().to_path_buf());
    app.random_seed = Some(9);
    press(&mut app, KeyCode::Char('2'));
    assert!(line_with(&screen(&app), "generations").contains("500000000"), "{}", screen(&app));
    go_to_field(&mut app, "Stop limit");
    set_field(&mut app, "50");
    go_to_field(&mut app, "Stall limit");
    set_field(&mut app, "3");
    assert!(!app.best.email_enabled(), "mail settings in the environment: this test must not send mail");

    press(&mut app, KeyCode::Char('s'));
    let deadline = Instant::now() + Duration::from_secs(10);
    while app.best.runs_completed < 3 && Instant::now() < deadline {
        app.tick();
        std::thread::sleep(Duration::from_millis(5));
    }
    let runs_completed = app.best.runs_completed;
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the loop to stop", |app| !app.is_busy());

    assert!(runs_completed >= 3, "{runs_completed} runs finished");
}

#[test]
fn the_best_tab_shows_the_run_with_the_lowest_fitness_even_when_it_is_no_new_best() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    let run = |run, fitness, expression: &str, is_new_best| BestEvent::RunDone {
        worker: 1,
        row: RunRow { run, fitness, matches: 2, elapsed_seconds: 1.0, expression: expression.to_string(), is_new_best },
        hit_rule: HitRule::InARow,
        seed_added: false,
        total_seeds: 3,
    };

    // The second run finds a shorter spelling of the first run's function: no new best.
    app.best.apply(run(1, -41.0, "(((1 - neg(n)) + 2) - 2)", true));
    app.best.apply(run(2, -45.0, "(1 - neg(n))", false));
    app.best.apply(run(3, -44.0, "((n + 2) - 1)", false));

    assert_eq!(app.best.best.as_ref().map(|best| (best.run, best.fitness)), Some((2, -45.0)));
    assert!(line_with(&screen(&app), "Best fitness").contains("run 2"), "{}", screen(&app));
}

#[test]
fn a_run_that_found_nothing_is_not_the_best_of_the_session() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));

    app.best.apply(BestEvent::RunDone {
        worker: 1,
        row: RunRow {
            run: 1,
            fitness: f64::INFINITY,
            matches: 0,
            elapsed_seconds: 1.0,
            expression: String::new(),
            is_new_best: false,
        },
        hit_rule: HitRule::InARow,
        seed_added: false,
        total_seeds: 3,
    });

    assert_eq!(app.best.best, None);
    assert_eq!(app.best.runs_completed, 1);
}

#[test]
fn tune_tab_opens_on_hits_in_a_row_and_can_switch_to_hits_at_any_n() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    assert!(line_with(&screen(&app), "Count hits").contains("in a row from n = 1"));
    assert_eq!(app.tune.config(&app.tune_space, None).hit_rule, HitRule::InARow);
    assert_shows(&app, "Enter edit or next choice");

    go_to_field(&mut app, "Count hits");
    // Tuning compares its runs by their scores, so all of them count hits one way: no auto here.
    let shown = [
        (HitRule::InARowClose, "in a row + closeness"),
        (HitRule::Anywhere, "at any n"),
        (HitRule::AnywhereClose, "at any n + closeness"),
        (HitRule::InARow, "in a row from n = 1"),
    ];
    for (rule, text) in shown {
        press(&mut app, KeyCode::Enter);
        assert!(line_with(&screen(&app), "Count hits").contains(text), "{}", screen(&app));
        assert_eq!(app.tune.config(&app.tune_space, None).hit_rule, rule);
    }
}

// --- review tab -----------------------------------------------------------------------

#[test]
fn review_lists_the_data_files_and_shows_the_rows_of_the_selected_one() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Char('3'));

    let first = screen(&app);
    for name in ["seeds.csv", "hyperparameter_evolution_20260101_000000.csv", "infinite_runs_20260102_000000.csv"] {
        assert!(first.contains(name), "{name} missing:\n{first}");
    }
    // seeds.csv is selected first.
    assert!(first.contains("(1 - neg(n))") && first.contains("-45.0"), "{first}");

    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Down);
    let runs = screen(&app);
    assert!(runs.contains("sin(n)"), "{runs}");
    assert!(line_with(&runs, "sin(n)").contains("30.0s"), "{runs}");
}

#[test]
fn review_rows_can_be_sorted() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('3'));
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Down);
    let first_expression = |app: &App| app.review.rows[0].expression.clone();
    assert_eq!(app.review.sort, SortKey::FileOrder);
    assert_eq!(first_expression(&app), "(n - (sin((pi / n)) - n))");

    press(&mut app, KeyCode::Char('o'));
    assert_eq!(app.review.sort, SortKey::Fitness);
    assert_eq!(first_expression(&app), "(1 - neg(n))");
    assert_shows(&app, "sorted by fitness");

    press(&mut app, KeyCode::Char('o'));
    press(&mut app, KeyCode::Char('o'));
    assert_eq!(app.review.sort, SortKey::Time);
    assert_eq!(first_expression(&app), "sin(n)");

    press(&mut app, KeyCode::Char('o'));
    assert_eq!(app.review.sort, SortKey::FileOrder);
    assert_eq!(first_expression(&app), "(n - (sin((pi / n)) - n))");
}

#[test]
fn review_opens_a_formula_against_the_primes() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('3'));
    press(&mut app, KeyCode::Right);
    assert_eq!(app.review.focus, Focus::Rows);

    press(&mut app, KeyCode::Enter);

    let detail = app.review.detail.as_ref().expect("the formula view");
    assert_eq!(detail.count, 30);
    let screen = screen(&app);
    assert!(screen.contains("(1 - neg(n))"), "{screen}");
    assert!(screen.contains("expected"), "{screen}");
    assert!(screen.contains("2 primes in a row"), "{screen}");

    press(&mut app, KeyCode::Char('+'));
    assert_eq!(app.review.detail.as_ref().unwrap().count, 60);
    press(&mut app, KeyCode::Char('-'));
    press(&mut app, KeyCode::Char('-'));
    assert_eq!(app.review.detail.as_ref().unwrap().count, 15);

    press(&mut app, KeyCode::Esc);
    assert!(app.review.detail.is_none());
    assert_eq!(app.tab, Tab::Review);
    assert!(!app.should_quit);
}

#[test]
fn review_shows_the_settings_behind_a_tuning_row() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('3'));
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Right);

    press(&mut app, KeyCode::Enter);

    let screen = screen(&app);
    assert!(line_with(&screen, "population").contains("40"), "{screen}");
    assert!(screen.contains("(n + nroot(n, atan(n)))"), "{screen}");
}

#[test]
fn review_says_so_when_a_row_is_not_a_readable_formula() {
    let dir = data_folder();
    save_seeds(
        &dir.path().join("seeds.csv"),
        &[Seed { fitness: -1.0, matches: 0, expression: "not a formula".into() }],
    )
    .unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('3'));
    press(&mut app, KeyCode::Right);

    press(&mut app, KeyCode::Enter);

    assert_shows(&app, "cannot be read as a formula");
}

#[test]
fn review_reports_a_file_it_cannot_read_and_carries_on() {
    let dir = data_folder();
    fs::write(dir.path().join("seeds.csv"), "fitness,matches,expression\r\nabc,1,sin(n)\r\n").unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Char('3'));
    assert_shows(&app, "bad `fitness` value");

    press(&mut app, KeyCode::Down);
    assert_shows(&app, "(n + nroot(n, atan(n)))");
}

#[test]
fn review_picks_up_new_files_on_reload() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('3'));
    assert_hides(&app, "hyperparameter_evolution_20270101_000000.csv");
    write_tuning_log(dir.path(), "hyperparameter_evolution_20270101_000000.csv", &[(-1.0, 50, "cos(n)")]);

    press(&mut app, KeyCode::F(5));

    assert_shows(&app, "hyperparameter_evolution_20270101_000000.csv");
}

#[test]
fn review_in_an_empty_folder_says_there_is_nothing_yet() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Char('3'));
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Enter);
    press(&mut app, KeyCode::Down);

    assert_shows(&app, "No data files");
}

// --- quitting -------------------------------------------------------------------------

#[test]
fn q_quits_at_once_when_nothing_is_running() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    press(&mut app, KeyCode::Char('q'));

    assert!(app.should_quit);
}

#[test]
fn control_c_quits_like_q() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    app.on_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));

    assert!(app.should_quit);
}

#[test]
fn q_asks_before_stopping_a_running_job() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = slow_app(dir.path());
    press(&mut app, KeyCode::Char('s'));

    press(&mut app, KeyCode::Char('q'));
    assert!(!app.should_quit);
    assert_shows(&app, "Stop running jobs and quit?");

    press(&mut app, KeyCode::Char('n'));
    assert_hides(&app, "Stop running jobs and quit?");
    assert_eq!(app.tune.state, RunState::Running);

    press(&mut app, KeyCode::Char('q'));
    press(&mut app, KeyCode::Char('y'));
    assert!(app.should_quit);
    wait_until(&mut app, "the job to stop", |app| !app.is_busy());
}

// --- the memory of scores -------------------------------------------------------------

/// The top line of the screen.
fn header(app: &App) -> String {
    line_with(&screen(app), "1 Tune")
}

/// The top line on a screen wide enough for all it can say.
fn wide_header(app: &App) -> String {
    line_with(&screen_sized(app, 220, 46), "1 Tune")
}

/// Set the Tune tab to a run of two generations of four evaluations on two workers.
fn make_tuning_small(app: &mut App) {
    for value in ["4", "2", "30"] {
        set_field(app, value);
        press(app, KeyCode::Down);
    }
    // Past the rule for hits, a choice.
    press(app, KeyCode::Down);
    for value in ["2", "2"] {
        set_field(app, value);
        press(app, KeyCode::Down);
    }
}

#[test]
fn the_app_opens_with_a_score_memory_of_8_gb() {
    let dir = tempfile::tempdir().unwrap();
    let app = App::new(dir.path().to_path_buf());

    assert_eq!(app.score_memory_gb, 8);
    let room = app.scores.as_ref().expect("a memory of scores").room();
    assert!(room > 100_000_000, "room for {room} scores");
    assert!(header(&app).contains("m Score memory 8 GB: empty"), "{}", header(&app));
}

#[test]
fn m_steps_the_score_memory_through_its_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    let mut sizes = Vec::new();
    for _ in 0..7 {
        press(&mut app, KeyCode::Char('m'));
        let size = app.score_memory_gb;
        let shown =
            if size == 0 { "m Score memory off".to_string() } else { format!("m Score memory {size} GB: empty") };
        assert!(header(&app).contains(&shown), "`{shown}` not in {}", header(&app));
        assert_eq!(app.scores.is_some(), size > 0);
        assert_eq!(app.values.is_some(), size > 0);
        sizes.push(size);
    }

    assert_eq!(sizes, [16, 32, 0, 1, 2, 4, 8]);
}

#[test]
fn m_works_from_every_tab() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());

    for (tab, size) in [('2', 16), ('3', 32), ('1', 0)] {
        press(&mut app, KeyCode::Char(tab));
        press(&mut app, KeyCode::Char('m'));
        assert_eq!(app.score_memory_gb, size);
    }
}

#[test]
fn the_score_memory_keeps_its_size_while_a_job_runs() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = slow_app(dir.path());
    press(&mut app, KeyCode::Char('s'));

    press(&mut app, KeyCode::Char('m'));

    assert_eq!(app.score_memory_gb, 8);
    assert_shows(&app, "Stop the running jobs to change the score memory");
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "tuning to stop", |app| !app.is_busy());
    press(&mut app, KeyCode::Char('m'));
    assert_eq!(app.score_memory_gb, 16);
}

#[test]
fn tuning_and_the_best_loop_put_their_scores_in_the_one_memory() {
    let dir = data_folder();
    let mut app = quick_app(dir.path());
    let scores = app.scores.clone().expect("a memory of scores");
    make_tuning_small(&mut app);

    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "tuning to finish", |app| app.tune.state != RunState::Running);
    assert_eq!(app.tune.state, RunState::Finished);
    let after_tuning = scores.tally();
    assert!(after_tuning.fresh > 100 && after_tuning.held > 100, "{after_tuning:?}");

    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Stop limit");
    set_field(&mut app, "30");
    go_to_field(&mut app, "Workers");
    set_field(&mut app, "2");
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "five runs", |app| app.best.runs_completed >= 5);
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the loop to stop", |app| !app.is_busy());

    let after_both = scores.tally();
    assert!(after_both.fresh > after_tuning.fresh, "{after_both:?} after {after_tuning:?}");
    assert!(after_both.reused > after_tuning.reused, "{after_both:?} after {after_tuning:?}");
    let header = wide_header(&app);
    assert!(header.contains("m Score memory 8 GB: ") && header.contains(" held, "), "{header}");
    assert!(header.contains("% reused"), "{header}");
}

#[test]
fn with_the_score_memory_off_a_job_still_runs() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = quick_app(dir.path());
    for _ in 0..3 {
        press(&mut app, KeyCode::Char('m'));
    }
    assert_eq!((app.score_memory_gb, app.scores.is_none()), (0, true));
    make_tuning_small(&mut app);

    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "tuning to finish", |app| app.tune.state != RunState::Running);

    assert_eq!(app.tune.state, RunState::Finished);
    assert!(header(&app).contains("m Score memory off"), "{}", header(&app));
}

#[test]
fn a_narrow_screen_drops_the_score_memory_before_the_states_of_the_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let app = App::new(dir.path().to_path_buf());
    let top = |width: u16| screen_sized(&app, width, 24).lines().next().unwrap_or_default().to_string();

    let (wide, less_wide, medium, narrow) = (top(150), top(120), top(90), top(80));

    assert!(wide.contains("m Score memory 8 GB: empty") && wide.contains("best loop idle"), "{wide}");
    assert!(wide.contains("v/V Values from 48 nodes: empty"), "{wide}");
    assert!(less_wide.contains("m Score memory 8 GB   v/V Values from 48 nodes"), "{less_wide}");
    assert!(!less_wide.contains("empty") && less_wide.contains("best loop idle"), "{less_wide}");
    assert!(medium.contains("m Score memory 8 GB") && !medium.contains("empty"), "{medium}");
    assert!(!medium.contains("Values"), "{medium}");
    assert!(medium.contains("best loop idle"), "{medium}");
    assert!(!narrow.contains("Score memory") && narrow.contains("best loop idle"), "{narrow}");
}

// --- the memory of values --------------------------------------------------------------

#[test]
fn the_app_opens_with_a_memory_of_values_an_eighth_the_size_of_the_scores() {
    let dir = tempfile::tempdir().unwrap();
    let app = App::new(dir.path().to_path_buf());

    // 1 GB beside the 8 of the scores.
    let room = app.values.as_ref().expect("a memory of values").room();
    assert!((22_000_000..23_500_000).contains(&room), "room for {room} values");
    let header = header(&app);
    assert!(header.contains("m Score memory 8 GB: empty   v/V Values from 48 nodes: empty"), "{header}");
}

#[test]
fn the_memory_of_values_grows_with_the_score_memory() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    let at_8_gb = app.values.as_ref().expect("a memory of values").room();

    press(&mut app, KeyCode::Char('m'));

    assert_eq!(app.score_memory_gb, 16);
    let at_16_gb = app.values.as_ref().expect("a memory of values").room();
    assert!(at_16_gb >= 2 * at_8_gb, "{at_16_gb} after {at_8_gb}");
}

#[test]
fn tuning_and_the_best_loop_put_their_values_in_the_one_memory() {
    let dir = data_folder();
    let mut app = quick_app(dir.path());
    // Asked from four nodes on: in runs this short the trees that get past the filter are small.
    let values = Arc::new(ValueCache::new(8, 1_000_000, 10_000_000).asked_from(4));
    app.values = Some(values.clone());
    make_tuning_small(&mut app);

    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "tuning to finish", |app| app.tune.state != RunState::Running);
    assert_eq!(app.tune.state, RunState::Finished);
    let after_tuning = values.tally();
    assert!(after_tuning.asked > 0 && after_tuning.held > 0, "{after_tuning:?}");

    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Stop limit");
    set_field(&mut app, "30");
    go_to_field(&mut app, "Workers");
    set_field(&mut app, "2");
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "five runs", |app| app.best.runs_completed >= 5);
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "the loop to stop", |app| !app.is_busy());

    let after_both = values.tally();
    assert!(after_both.asked > after_tuning.asked, "{after_both:?} after {after_tuning:?}");
    assert!(after_both.found > 0, "{after_both:?}");
    let header = wide_header(&app);
    assert!(header.contains("   v/V Values from 4 nodes: ") && header.contains("% found"), "{header}");
}

// --- the size of tree whose values are asked for ---------------------------------------

#[test]
fn the_app_opens_asking_for_the_values_of_trees_of_48_nodes_or_more() {
    let dir = tempfile::tempdir().unwrap();
    let app = App::new(dir.path().to_path_buf());

    assert_eq!(app.values_from_nodes, 48);
    assert_eq!(app.values.as_ref().expect("a memory of values").asked_from_nodes(), 48);
}

#[test]
fn v_steps_the_size_values_are_asked_from_down_and_shift_v_steps_it_up() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    let values = app.values.clone().expect("a memory of values");

    let mut sizes = Vec::new();
    for key in ['v', 'v', 'V', 'V', 'V'] {
        press(&mut app, KeyCode::Char(key));
        sizes.push(app.values_from_nodes);
        // The memory is the same one, told the new size.
        assert!(Arc::ptr_eq(app.values.as_ref().unwrap(), &values));
        assert_eq!(values.asked_from_nodes(), app.values_from_nodes);
        let shown = format!("v/V Values from {} nodes", app.values_from_nodes);
        assert!(header(&app).contains(&shown), "`{shown}` not in {}", header(&app));
    }

    assert_eq!(sizes, [32, 24, 32, 48, 64]);
}

#[test]
fn the_size_values_are_asked_from_stops_at_4_and_at_128() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());

    let mut down = Vec::new();
    for _ in 0..9 {
        press(&mut app, KeyCode::Char('v'));
        down.push(app.values_from_nodes);
    }
    let mut up = Vec::new();
    for _ in 0..12 {
        press(&mut app, KeyCode::Char('V'));
        up.push(app.values_from_nodes);
    }

    assert_eq!(down, [32, 24, 16, 12, 8, 6, 4, 4, 4]);
    assert_eq!(up, [6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 128, 128]);
}

#[test]
fn the_size_values_are_asked_from_is_stepped_while_a_job_runs() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = slow_app(dir.path());
    let values = app.values.clone().expect("a memory of values");
    press(&mut app, KeyCode::Char('s'));
    assert!(app.is_busy());

    press(&mut app, KeyCode::Char('v'));

    // The memory the job holds is told.
    assert_eq!((app.values_from_nodes, values.asked_from_nodes()), (32, 32));
    assert!(Arc::ptr_eq(app.values.as_ref().unwrap(), &values));
    assert_eq!(app.message, None);
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "tuning to stop", |app| !app.is_busy());
}

#[test]
fn a_memory_of_another_size_is_asked_from_the_size_that_was_set() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('v'));

    press(&mut app, KeyCode::Char('m'));

    assert_eq!(app.score_memory_gb, 16);
    assert_eq!(app.values.as_ref().expect("a memory of values").asked_from_nodes(), 32);
}

#[test]
fn with_the_memories_off_the_size_values_are_asked_from_stays() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    for _ in 0..3 {
        press(&mut app, KeyCode::Char('m'));
    }
    assert!(app.values.is_none());

    press(&mut app, KeyCode::Char('v'));

    assert_eq!(app.values_from_nodes, 48);
    assert_shows(&app, "The memories are off");
}

// --- settings kept from one session to the next ----------------------------------------

const EMAIL_SETTINGS: &str = "SMTP_SERVER=smtp.invalid\nSENDER_EMAIL=sender@example.com\nSENDER_PASSWORD=secret-word\nRECIPIENT_EMAIL=recipient@example.com\n";

fn tune_settings(app: &App) -> (usize, usize, usize, HitRule, usize, usize) {
    let config = app.tune.config(&app.tune_space, None);
    (config.population_size, config.generations, config.stop_limit, config.hit_rule, config.keep_best, config.workers)
}

#[test]
fn opening_the_app_writes_no_settings_file() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Char('3'));

    assert!(!dir.path().join(SETTINGS_FILE).exists());
    assert_eq!(app.message, None);
}

#[test]
fn the_settings_of_the_tune_tab_are_there_in_the_next_session() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    let defaults = tune_settings(&app);
    go_to_field(&mut app, "Count hits");
    press(&mut app, KeyCode::Enter);
    for _ in 0..3 {
        press(&mut app, KeyCode::Up);
    }
    make_tuning_small(&mut app);
    let set = tune_settings(&app);
    assert_eq!(set, (4, 2, 30, HitRule::InARowClose, 2, 2));
    assert_ne!(set, defaults);
    drop(app);

    let app = App::new(dir.path().to_path_buf());

    assert_eq!(tune_settings(&app), set);
    assert_eq!(app.message, None);
}

#[test]
fn the_settings_of_the_best_tab_are_there_in_the_next_session() {
    let dir = data_folder();
    write_tuning_log(dir.path(), "hyperparameter_evolution_20250101_000000.csv", &[(-9.0, 77, "sin(n)")]);
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    // The tuning-log setting is first; Enter moves to the next log, the older one.
    press(&mut app, KeyCode::Enter);
    go_to_field(&mut app, "Stop limit");
    set_field(&mut app, "250");
    go_to_field(&mut app, "Count hits");
    press(&mut app, KeyCode::Enter);
    go_to_field(&mut app, "Stall limit");
    set_field(&mut app, "0");
    go_to_field(&mut app, "Workers");
    set_field(&mut app, "2");
    drop(app);

    let mut app = App::new(dir.path().to_path_buf());

    assert_eq!(app.message, None);
    let log = app.best.tuning_file().and_then(Path::file_name).map(|name| name.to_string_lossy().into_owned());
    assert_eq!(log.as_deref(), Some("hyperparameter_evolution_20250101_000000.csv"));
    assert_eq!(app.best.stop_limit(), 250);
    assert_eq!(app.best.hits(), Hits::By(HitRule::InARowClose));
    assert_eq!(app.best.stall_limit(), None);
    assert_eq!(app.best.worker_count(), 2);
    // The tab shows the settings of that log, and still does after another look at the folder.
    for _ in 0..2 {
        press(&mut app, KeyCode::Char('2'));
        assert!(line_with(&screen(&app), "population").contains("77"), "{}", screen(&app));
    }
}

#[test]
fn a_tuning_log_that_was_not_picked_gives_way_to_a_newer_one() {
    let dir = data_folder();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Stop limit");
    set_field(&mut app, "250");
    drop(app);
    write_tuning_log(dir.path(), "hyperparameter_evolution_20270101_000000.csv", &[(-9.0, 77, "sin(n)")]);

    let app = App::new(dir.path().to_path_buf());

    assert_eq!(app.best.stop_limit(), 250);
    let log = app.best.tuning_file().and_then(Path::file_name).map(|name| name.to_string_lossy().into_owned());
    assert_eq!(log.as_deref(), Some("hyperparameter_evolution_20270101_000000.csv"));
    assert_eq!(app.message, None);
}

#[test]
fn email_switched_off_is_off_in_the_next_session() {
    let dir = data_folder();
    fs::write(dir.path().join(".env"), EMAIL_SETTINGS).unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    assert!(app.best.email_enabled());
    go_to_field(&mut app, "Email");
    press(&mut app, KeyCode::Enter);
    assert!(!app.best.email_enabled());
    drop(app);

    let mut app = App::new(dir.path().to_path_buf());

    assert!(!app.best.email_enabled());
    press(&mut app, KeyCode::Char('2'));
    assert!(!app.best.email_enabled());
    assert!(line_with(&screen(&app), "Email").contains("off"), "{}", screen(&app));
    // Nothing of the mail settings goes into the settings file.
    let saved = fs::read_to_string(dir.path().join(SETTINGS_FILE)).unwrap();
    assert!(!saved.contains("example.com") && !saved.contains("secret-word"), "{saved}");
}

#[test]
fn email_switched_on_again_is_on_in_the_next_session() {
    let dir = data_folder();
    fs::write(dir.path().join(".env"), EMAIL_SETTINGS).unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Email");
    press(&mut app, KeyCode::Enter);
    press(&mut app, KeyCode::Enter);
    assert!(app.best.email_enabled());
    drop(app);

    let app = App::new(dir.path().to_path_buf());

    assert!(app.best.email_enabled());
}

#[test]
fn email_switched_off_stays_off_through_a_session_without_mail_settings() {
    let dir = data_folder();
    let (env, away) = (dir.path().join(".env"), dir.path().join("env.away"));
    fs::write(&env, EMAIL_SETTINGS).unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Email");
    press(&mut app, KeyCode::Enter);
    assert!(!app.best.email_enabled());
    drop(app);

    // A session with no mail settings in the folder saves its settings.
    fs::rename(&env, &away).unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('2'));
    go_to_field(&mut app, "Stop limit");
    set_field(&mut app, "250");
    drop(app);

    fs::rename(&away, &env).unwrap();
    let app = App::new(dir.path().to_path_buf());

    assert_eq!(app.best.stop_limit(), 250);
    assert!(!app.best.email_enabled(), "email came back on by itself");
}

#[test]
fn the_sizes_of_the_memories_are_there_in_the_next_session() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    press(&mut app, KeyCode::Char('m'));
    press(&mut app, KeyCode::Char('v'));
    assert_eq!((app.score_memory_gb, app.values_from_nodes), (16, 32));
    let room = app.scores.as_ref().expect("a memory of scores").room();
    drop(app);

    let app = App::new(dir.path().to_path_buf());

    assert_eq!((app.score_memory_gb, app.values_from_nodes), (16, 32));
    assert_eq!(app.scores.as_ref().expect("a memory of scores").room(), room);
    assert_eq!(app.values.as_ref().expect("a memory of values").asked_from_nodes(), 32);
    assert_eq!(app.message, None);
}

#[test]
fn the_memories_switched_off_are_off_in_the_next_session() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = App::new(dir.path().to_path_buf());
    for _ in 0..3 {
        press(&mut app, KeyCode::Char('m'));
    }
    assert_eq!(app.score_memory_gb, 0);
    drop(app);

    let app = App::new(dir.path().to_path_buf());

    assert_eq!(app.score_memory_gb, 0);
    assert!(app.scores.is_none() && app.values.is_none());
}

#[test]
fn a_size_set_while_a_job_runs_is_there_in_the_next_session() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = slow_app(dir.path());
    press(&mut app, KeyCode::Char('s'));
    press(&mut app, KeyCode::Char('V'));
    press(&mut app, KeyCode::Char('s'));
    wait_until(&mut app, "tuning to stop", |app| !app.is_busy());
    drop(app);

    let app = App::new(dir.path().to_path_buf());

    assert_eq!(app.values_from_nodes, 64);
}

#[test]
fn a_saved_setting_that_cannot_be_taken_is_named_and_left_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let defaults = tune_settings(&App::new(dir.path().to_path_buf()));
    fs::write(
        dir.path().join(SETTINGS_FILE),
        "# written by hand\ntune.population = 77\ntune.workers = 99999\ntune.count_hits = sideways\n\
         best.tuning_log = gone.csv\nmemory.score_gb = 3\nmemory.values_from_nodes = 20\nnot.a.setting = 1\n",
    )
    .unwrap();

    let mut app = App::new(dir.path().to_path_buf());

    let (population, _, _, hit_rule, _, workers) = tune_settings(&app);
    assert_eq!((population, hit_rule, workers), (77, defaults.3, defaults.5));
    assert_eq!((app.score_memory_gb, app.values_from_nodes), (8, 20));
    let message = app.message.clone().expect("a note on what was not taken");
    for name in ["tune.workers", "tune.count_hits", "best.tuning_log", "memory.score_gb", "not.a.setting"] {
        assert!(message.contains(name), "`{name}` not in `{message}`");
    }
    for name in ["tune.population", "memory.values_from_nodes"] {
        assert!(!message.contains(name), "`{name}` in `{message}`");
    }
    assert!(message.contains(SETTINGS_FILE), "{message}");
    // A size between two steps moves to the nearest step on either side.
    press(&mut app, KeyCode::Char('v'));
    assert_eq!(app.values_from_nodes, 16);
    press(&mut app, KeyCode::Char('V'));
    press(&mut app, KeyCode::Char('V'));
    assert_eq!(app.values_from_nodes, 32);
}

#[test]
fn a_settings_file_that_cannot_be_read_or_written_is_said() {
    let dir = tempfile::tempdir().unwrap();
    let defaults = tune_settings(&App::new(dir.path().to_path_buf()));
    // A folder where the file belongs.
    fs::create_dir(dir.path().join(SETTINGS_FILE)).unwrap();

    let mut app = App::new(dir.path().to_path_buf());

    assert_eq!(tune_settings(&app), defaults);
    let message = app.message.clone().expect("a note that the file could not be read");
    assert!(message.contains("Cannot read") && message.contains(SETTINGS_FILE), "{message}");

    press(&mut app, KeyCode::Char('m'));

    // The setting is changed for this session all the same.
    assert_eq!(app.score_memory_gb, 16);
    let message = app.message.clone().expect("a note that the settings could not be saved");
    assert!(message.contains("Cannot save") && message.contains(SETTINGS_FILE), "{message}");
}
