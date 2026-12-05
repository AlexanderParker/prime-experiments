//! The window, driven without a screen: what it shows, and what the controls and the mouse do
//! to the view.

use std::path::Path;

use eframe::egui::accesskit::Role;
use eframe::egui::{Event, Key, Modifiers, MouseWheelUnit, PointerButton, Pos2, Vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use ga5::parse::parse_expression;

use super::*;

const SIZE: Vec2 = Vec2::new(1000.0, 700.0);

/// A place inside the plot.
const IN_PLOT: Pos2 = Pos2::new(600.0, 420.0);

fn window(loaded: Result<Loaded, String>, max_n: usize) -> Harness<'static, Plotter> {
    let plotter = Plotter::new(PathBuf::from("."), loaded, max_n);
    let mut harness = Harness::builder()
        .with_size(SIZE)
        .with_max_steps(2000)
        .build_state(|ctx, plotter: &mut Plotter| plotter.frame(ctx), plotter);
    harness.run();
    harness
}

fn window_on(expression: &str, max_n: usize) -> Harness<'static, Plotter> {
    let seed = Seed { fitness: -45.0, matches: 2, expression: expression.to_string() };
    window(Ok(Loaded::new(seed, parse_expression(expression).unwrap())), max_n)
}

fn shown(harness: &Harness<'_, Plotter>) -> View {
    harness.state().shown.expect("a plot on show")
}

fn drawing<'a>(harness: &'a Harness<'_, Plotter>) -> &'a Drawing {
    &harness.state().loaded.as_ref().unwrap().drawing
}

fn height(view: View) -> f64 {
    view.y[1] - view.y[0]
}

fn width(view: View) -> f64 {
    view.x[1] - view.x[0]
}

fn turn_wheel(harness: &mut Harness<'_, Plotter>, by: f32) {
    harness.event(Event::MouseWheel {
        unit: MouseWheelUnit::Point,
        delta: Vec2::new(0.0, by),
        modifiers: Modifiers::NONE,
    });
    harness.run();
}

fn press(harness: &Harness<'_, Plotter>, pos: Pos2, pressed: bool) {
    harness.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
}

// --- what the window shows --------------------------------------------------------------

#[test]
fn the_window_shows_the_formula_and_how_it_does_against_the_primes() {
    let harness = window_on("(1 - neg(n))", 100);

    harness.get_by_label("(1 - neg(n))");
    harness.get_by_label_contains("Seed: fitness -45.0, 2 matches.");
    harness.get_by_label_contains("Up to n = 100: 2 matches in a row from n = 1, 2 in all.");
    assert_eq!(harness.state().loaded.as_ref().unwrap().series.rows().len(), 100);
}

#[test]
fn the_window_says_how_many_n_have_no_value_or_a_value_too_large_to_draw() {
    let none = window_on("(n / (n - 3))", 10);
    none.get_by_label_contains("No value at 1 n.");

    // 4^256 and 5^3125 are past the drawing limit.
    let large = window_on("(n ** (n ** n))", 5);
    large.get_by_label_contains("1e100 or more at 2 n (drawn at 1e100).");
}

#[test]
fn a_folder_without_seeds_shows_why_there_is_no_plot() {
    let harness = window(Err("D:\\data\\seeds.csv: no seeds in it".to_string()), 100);

    harness.get_by_label("D:\\data\\seeds.csv: no seeds in it");
    assert!(harness.state().shown.is_none());
}

// --- where the view opens ---------------------------------------------------------------

#[test]
fn the_window_opens_on_the_formula_and_the_primes() {
    // n * isqrt(n) reaches 1000 at n = 100, where the primes reach 541.
    let harness = window_on("(n * isqrt(n))", 100);

    assert_eq!(shown(&harness), drawing(&harness).view_of_everything(100));
    assert!(shown(&harness).y[1] > 1000.0);
}

#[test]
fn the_window_opens_on_the_primes_when_the_formula_runs_far_from_them() {
    let harness = window_on("(n ** n)", 100);

    assert_eq!(shown(&harness), plot::view_of_primes(100));
}

// --- the controls -----------------------------------------------------------------------

#[test]
fn the_buttons_move_the_view_to_the_primes_and_to_everything() {
    let mut harness = window_on("(n * isqrt(n))", 100);

    harness.get_by_label("View the primes").click();
    harness.run();
    assert_eq!(shown(&harness), plot::view_of_primes(100));

    harness.get_by_label("View everything").click();
    harness.run();
    assert_eq!(shown(&harness), drawing(&harness).view_of_everything(100));
}

#[test]
fn the_slider_sets_max_n_and_the_rows_and_the_view_follow() {
    let mut harness = window_on("(1 - neg(n))", 100);

    // The slider runs from 1 to 100,000 by powers: three fifths along is 1000.
    let slider = harness.get_by_role(Role::Slider).rect();
    let at = slider.left_center() + Vec2::new(slider.width() * 0.6, 0.0);
    harness.hover_at(at);
    harness.run();
    press(&harness, at, true);
    harness.run();
    press(&harness, at, false);
    harness.run();

    let max_n = harness.state().max_n;
    assert!((500..2000).contains(&max_n), "max n {max_n}");
    assert_eq!(harness.state().loaded.as_ref().unwrap().series.rows().len(), max_n);
    assert_eq!(drawing(&harness).primes.len(), max_n);
    assert_eq!(shown(&harness), drawing(&harness).opening_view(max_n));
    harness.get_by_label_contains(&format!("Up to n = {max_n}: 2 matches in a row"));
}

// --- the mouse over the plot ------------------------------------------------------------

#[test]
fn the_wheel_zooms_in_and_out_and_the_view_stays_there() {
    let mut harness = window_on("(1 - neg(n))", 100);
    let open = shown(&harness);
    harness.hover_at(IN_PLOT);
    harness.run();

    turn_wheel(&mut harness, 120.0);
    let zoomed = shown(&harness);
    assert!(height(zoomed) < 0.9 * height(open), "{zoomed:?} from {open:?}");
    assert!(width(zoomed) < 0.9 * width(open), "{zoomed:?} from {open:?}");

    harness.run_steps(5);
    assert_eq!(shown(&harness), zoomed);

    turn_wheel(&mut harness, -240.0);
    assert!(height(shown(&harness)) > 1.1 * height(open));
}

#[test]
fn dragging_moves_the_view_and_it_stays_there() {
    let mut harness = window_on("(1 - neg(n))", 100);
    let open = shown(&harness);
    let to = IN_PLOT + Vec2::new(-200.0, 0.0);

    harness.hover_at(IN_PLOT);
    harness.run();
    press(&harness, IN_PLOT, true);
    harness.run();
    harness.hover_at(to);
    harness.run();
    press(&harness, to, false);
    harness.run();

    // The plot went left under the pointer, so the view looks further right.
    let moved = shown(&harness);
    assert!(moved.x[0] > open.x[0] + 10.0, "{moved:?} from {open:?}");
    assert!((width(moved) - width(open)).abs() < 1e-6);
    assert_eq!(moved.y, open.y);

    harness.run_steps(5);
    assert_eq!(shown(&harness), moved);
}

#[test]
fn a_double_click_on_the_plot_brings_back_the_view_it_opened_on() {
    let mut harness = window_on("(1 - neg(n))", 100);
    let open = shown(&harness);
    harness.hover_at(IN_PLOT);
    harness.run();
    turn_wheel(&mut harness, 120.0);
    assert_ne!(shown(&harness), open);

    // Both clicks in one frame: the harness gives each event of its own queue a frame, a
    // quarter of a second apart, and that is too slow for a double click.
    for pressed in [true, false, true, false] {
        let click =
            Event::PointerButton { pos: IN_PLOT, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
        harness.input_mut().events.push(click);
    }
    harness.run();

    assert_eq!(shown(&harness), open);
}

#[test]
fn the_note_beside_the_pointer_is_the_row_under_it() {
    let mut harness = window_on("(1 - neg(n))", 100);

    harness.hover_at(IN_PLOT);
    harness.run();

    let node = harness.get_by_label_contains("\nprime: ").accesskit_node();
    let note = node.label().or_else(|| node.value()).expect("the note's text");
    let rows = harness.state().loaded.as_ref().unwrap().series.rows();
    assert!(rows.iter().any(|row| plot::note(row) == note), "{note}");
    // The pointer is past the middle of a plot that runs to n = 100.
    assert!(rows[40..].iter().any(|row| plot::note(row) == note), "{note}");
}

// --- choosing the seed ------------------------------------------------------------------

/// Three seeds, best first: n + isqrt(n + isqrt(n)), n + 1 and 2n.
const THREE_SEEDS: [&str; 3] = ["(n + isqrt((n + isqrt(n))))", "(1 - neg(n))", "(n + n)"];

fn folder(rows: &[(f64, usize, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_seeds(dir.path(), rows);
    dir
}

fn write_seeds(dir: &Path, rows: &[(f64, usize, &str)]) {
    let seeds: Vec<Seed> = rows
        .iter()
        .map(|&(fitness, matches, expression)| Seed { fitness, matches, expression: expression.to_string() })
        .collect();
    ga5::store::save_seeds(&dir.join("seeds.csv"), &seeds).unwrap();
}

fn three_seeds() -> tempfile::TempDir {
    folder(&[(-132.0, 3, THREE_SEEDS[0]), (-45.0, 2, THREE_SEEDS[1]), (-9.0, 1, THREE_SEEDS[2])])
}

fn window_of(dir: &Path, number: usize) -> Harness<'static, Plotter> {
    let mut harness = Harness::builder()
        .with_size(SIZE)
        .with_max_steps(2000)
        .build_state(|ctx, plotter: &mut Plotter| plotter.frame(ctx), Plotter::open(dir.to_path_buf(), number, 100));
    harness.run();
    harness
}

/// The formula whose rows are on show.
fn on_show(harness: &Harness<'_, Plotter>) -> String {
    harness.state().loaded.as_ref().unwrap().seed.expression.clone()
}

/// Type a number into the seed's number box.
fn type_seed_number(harness: &mut Harness<'_, Plotter>, number: &str) {
    harness.get_by_role_and_label(Role::SpinButton, "seed").click();
    harness.run();
    harness.event(Event::Text(number.to_string()));
    harness.run();
    harness.key_press(Key::Enter);
    harness.run();
}

#[test]
fn the_window_opens_on_the_best_seed_and_says_how_many_there_are() {
    let dir = three_seeds();

    let harness = window_of(dir.path(), 1);

    assert_eq!(on_show(&harness), THREE_SEEDS[0]);
    harness.get_by_label("of 3");
    harness.get_by_label_contains("Seed: fitness -132.0, 3 matches.");
}

#[test]
fn a_seed_is_picked_from_the_list() {
    let dir = three_seeds();
    let mut harness = window_of(dir.path(), 1);

    harness.get_by_role(Role::ComboBox).click();
    harness.run();
    harness.get_by_label("3.  1 match  fitness -9.0  (n + n)").click();
    harness.run();

    assert_eq!(on_show(&harness), "(n + n)");
    harness.get_by_label_contains("Seed: fitness -9.0, 1 matches.");
    assert_eq!(drawing(&harness).formula[0][4], [5.0, 10.0]);
    assert_eq!(shown(&harness), drawing(&harness).opening_view(100));
}

#[test]
fn a_seed_is_picked_by_typing_its_number() {
    let dir = three_seeds();
    let mut harness = window_of(dir.path(), 1);

    type_seed_number(&mut harness, "2");

    assert_eq!(on_show(&harness), "(1 - neg(n))");
}

#[test]
fn the_window_can_open_on_a_seed_that_is_not_the_best() {
    let dir = three_seeds();

    let harness = window_of(dir.path(), 3);

    assert_eq!(on_show(&harness), "(n + n)");
}

#[test]
fn a_seed_number_past_the_last_is_said_and_another_can_be_picked() {
    let dir = three_seeds();
    let mut harness = window_of(dir.path(), 9);

    harness.get_by_label_contains("There is no seed 9");
    assert!(harness.state().shown.is_none());

    type_seed_number(&mut harness, "2");
    assert_eq!(on_show(&harness), "(1 - neg(n))");
}

#[test]
fn a_seed_that_is_no_formula_is_said_and_another_can_be_picked() {
    let dir = folder(&[(-132.0, 3, "(n + isqrt("), (-45.0, 2, "(1 - neg(n))")]);
    let mut harness = window_of(dir.path(), 1);

    harness.get_by_label_contains("seed 1 is not a formula");

    type_seed_number(&mut harness, "2");
    assert_eq!(on_show(&harness), "(1 - neg(n))");
}

#[test]
fn reading_the_seeds_again_keeps_a_picked_seed_wherever_it_has_moved_to() {
    let dir = three_seeds();
    let mut harness = window_of(dir.path(), 2);
    // A better seed turns up, and pushes the picked one from second to third.
    write_seeds(
        dir.path(),
        &[(-500.0, 5, "(n * n)"), (-132.0, 3, THREE_SEEDS[0]), (-45.0, 2, THREE_SEEDS[1]), (-9.0, 1, "(n + n)")],
    );

    harness.get_by_label("Read the seeds again").click();
    harness.run();

    assert_eq!(on_show(&harness), "(1 - neg(n))");
    assert_eq!(harness.state().chosen, 3);
    harness.get_by_label("of 4");
}

#[test]
fn reading_the_seeds_again_follows_the_best_when_the_best_is_on_show() {
    let dir = three_seeds();
    let mut harness = window_of(dir.path(), 1);
    write_seeds(dir.path(), &[(-500.0, 5, "(n * n)"), (-132.0, 3, THREE_SEEDS[0])]);

    harness.get_by_label("Read the seeds again").click();
    harness.run();

    assert_eq!(on_show(&harness), "(n * n)");
    assert_eq!(harness.state().chosen, 1);
}

#[test]
fn reading_the_seeds_again_goes_to_the_best_when_the_picked_seed_is_gone() {
    let dir = three_seeds();
    let mut harness = window_of(dir.path(), 3);
    write_seeds(dir.path(), &[(-132.0, 3, THREE_SEEDS[0]), (-45.0, 2, THREE_SEEDS[1])]);

    harness.get_by_label("Read the seeds again").click();
    harness.run();

    assert_eq!(on_show(&harness), THREE_SEEDS[0]);
    assert_eq!(harness.state().chosen, 1);
}

// --- the command line -------------------------------------------------------------------

fn given(words: &[&str]) -> Result<Arguments, String> {
    arguments(words.iter().map(|word| word.to_string()))
}

#[test]
fn the_command_line_names_the_data_folder_and_the_max_n_to_open_with() {
    assert_eq!(given(&[]), Ok(Arguments { data_dir: None, max_n: FIRST_MAX_N, seed: 1 }));
    assert_eq!(
        given(&["--data-dir", "D:\\data", "--max-n", "5000", "--seed", "4"]),
        Ok(Arguments { data_dir: Some(PathBuf::from("D:\\data")), max_n: 5000, seed: 4 })
    );
    assert_eq!(given(&["--max-n", "100000"]).map(|arguments| arguments.max_n), Ok(MAX_INDEX));
}

#[test]
fn a_command_line_that_cannot_be_read_is_an_error_that_shows_the_usage() {
    for words in [
        &["--data-dir"][..],
        &["--max-n"],
        &["--max-n", "0"],
        &["--max-n", "100001"],
        &["--max-n", "many"],
        &["--seed"],
        &["--seed", "0"],
        &["--seed", "best"],
        &["--speed", "9"],
    ] {
        let error = given(words).unwrap_err();
        assert!(
            error.contains("Usage: ga5-plot [--data-dir <folder>] [--max-n <n>] [--seed <number>]"),
            "{words:?}: {error}"
        );
    }
    assert!(given(&["--speed"]).unwrap_err().contains("`--speed`"));
    assert!(given(&["--max-n", "0"]).unwrap_err().contains("from 1 to 100000"));
}
