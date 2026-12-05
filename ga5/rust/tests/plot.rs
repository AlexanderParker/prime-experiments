//! What the plotter draws: the best seed's value at each n, beside the n-th prime.

use std::fs;

use ga5::parse::parse_expression;
use ga5::plot::{self, DRAW_LIMIT, Series, View};
use ga5::primes::MAX_INDEX;
use ga5::review::test_expression;
use ga5::store::Seed;

fn series(expression: &str, max_n: usize) -> Series {
    let mut series = Series::new(parse_expression(expression).unwrap());
    assert!(series.extend_to(max_n, || true));
    series
}

// --- the seeds --------------------------------------------------------------------------

fn seeds_file(rows: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("seeds.csv"), format!("fitness,matches,expression\r\n{rows}")).unwrap();
    dir
}

#[test]
fn the_seeds_come_best_first_by_fitness() {
    let dir = seeds_file("-3.0,1,(n + n)\r\n-45.0,2,(1 - neg(n))\r\n-41.0,2,(n + 1)\r\n");

    let seeds = plot::seeds(dir.path()).unwrap();

    let order: Vec<&str> = seeds.iter().map(|seed| seed.expression.as_str()).collect();
    assert_eq!(order, ["(1 - neg(n))", "(n + 1)", "(n + n)"]);
    assert_eq!((seeds[0].fitness, seeds[0].matches), (-45.0, 2));
}

#[test]
fn a_folder_without_a_seeds_file_has_no_seeds_to_plot() {
    let dir = tempfile::tempdir().unwrap();

    let error = plot::seeds(dir.path()).unwrap_err().to_string();

    assert!(error.contains("seeds.csv"), "{error}");
}

#[test]
fn a_seeds_file_without_rows_has_no_seeds_to_plot() {
    let dir = seeds_file("");

    let error = plot::seeds(dir.path()).unwrap_err().to_string();

    assert!(error.contains("seeds.csv") && error.contains("no seeds"), "{error}");
}

#[test]
fn the_formula_of_a_seed_is_read_from_its_text() {
    let seed = Seed { fitness: -45.0, matches: 2, expression: "(1 - neg(n))".to_string() };

    assert_eq!(plot::formula(1, &seed).unwrap().to_string(), "(1 - neg(n))");
}

#[test]
fn a_seed_that_is_no_formula_is_an_error_that_says_which_and_shows_it() {
    let seed = Seed { fitness: -45.0, matches: 2, expression: "(1 - neg(".to_string() };

    let error = plot::formula(7, &seed).unwrap_err().to_string();

    assert!(error.contains("seed 7") && error.contains("(1 - neg("), "{error}");
}

#[test]
fn a_seed_in_the_list_is_told_by_its_number_matches_fitness_and_formula() {
    let seed = Seed { fitness: -45.0, matches: 2, expression: "(1 - neg(n))".to_string() };

    assert_eq!(plot::seed_row(3, &seed), "3.  2 matches  fitness -45.0  (1 - neg(n))");
}

#[test]
fn a_long_formula_in_the_list_is_cut() {
    let expression = format!("({}n)", "n + ".repeat(40));
    let seed = Seed { fitness: -45.0, matches: 1, expression };

    let row = plot::seed_row(1, &seed);

    let start = "1.  1 match  fitness -45.0  ";
    assert!(row.starts_with(&format!("{start}(n + n + ")), "{row}");
    assert!(row.ends_with("..."), "{row}");
    assert_eq!(row.chars().count(), start.len() + plot::ROW_FORMULA_CHARS);
}

// --- working out the rows ---------------------------------------------------------------

#[test]
fn rows_are_worked_out_up_to_max_n() {
    let node = parse_expression("(1 - neg(n))").unwrap();
    let mut series = Series::new(node.clone());
    assert_eq!(series.rows().len(), 0);

    assert!(series.extend_to(5, || true));

    assert_eq!(series.rows(), test_expression(&node, 5).rows);
}

#[test]
fn a_larger_max_n_adds_rows_and_a_smaller_one_keeps_them() {
    let node = parse_expression("(1 - neg(n))").unwrap();
    let mut series = Series::new(node.clone());

    assert!(series.extend_to(3, || true));
    assert!(series.extend_to(8, || true));
    assert!(series.extend_to(2, || true));

    assert_eq!(series.rows(), test_expression(&node, 8).rows);
}

#[test]
fn work_stops_when_told_to_and_is_taken_up_again() {
    let mut series = Series::new(parse_expression("(n * n)").unwrap());

    // Asked before every row but the first: yes three times, then no.
    let mut asked = 0;
    let done = series.extend_to(100, || {
        asked += 1;
        asked <= 3
    });
    assert!(!done);
    assert_eq!(series.rows().len(), 4);

    // One row at least is worked out however soon it is told to stop.
    assert!(!series.extend_to(100, || false));
    assert_eq!(series.rows().len(), 5);

    assert!(series.extend_to(100, || true));
    assert_eq!(series.rows().len(), 100);
    assert_eq!(series.rows()[99].n, 100);
}

#[test]
fn rows_stop_at_the_end_of_the_prime_table() {
    let mut series = Series::new(parse_expression("n").unwrap());

    assert!(series.extend_to(MAX_INDEX + 5, || true));

    assert_eq!(series.rows().len(), MAX_INDEX);
}

// --- what is drawn ----------------------------------------------------------------------

#[test]
fn the_drawing_marks_where_the_formula_gives_the_nth_prime() {
    // 2, 3, 4, 5, 6 against 2, 3, 5, 7, 11.
    let drawing = series("(1 - neg(n))", 5).drawing(5);

    assert_eq!(drawing.primes, [[1.0, 2.0], [2.0, 3.0], [3.0, 5.0], [4.0, 7.0], [5.0, 11.0]]);
    assert_eq!(drawing.formula, [vec![[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0], [5.0, 6.0]]]);
    assert_eq!(drawing.hits, [[1.0, 2.0], [2.0, 3.0]]);
    assert_eq!(drawing.leading_hits, 2);
    assert_eq!((drawing.no_value, drawing.past_limit), (0, 0));
}

#[test]
fn a_value_that_is_a_prime_but_not_the_nth_is_marked_apart() {
    // n = 4 gives 5, the third prime.
    let drawing = series("(1 - neg(n))", 5).drawing(5);

    assert_eq!(drawing.other_primes, [[4.0, 5.0]]);
}

#[test]
fn a_hit_after_a_miss_is_marked_but_not_counted_in_the_leading_ones() {
    // 2, 3, 4, 7: misses at n = 3, hits again at n = 4.
    let drawing = series("((n + 1) + ((((n - 1) * (n - 2)) * (n - 3)) / 3))", 4).drawing(4);

    assert_eq!(drawing.hits, [[1.0, 2.0], [2.0, 3.0], [4.0, 7.0]]);
    assert_eq!(drawing.leading_hits, 2);
}

#[test]
fn the_drawing_stops_at_max_n() {
    let drawing = series("(1 - neg(n))", 5).drawing(2);

    assert_eq!(drawing.primes, [[1.0, 2.0], [2.0, 3.0]]);
    assert_eq!(drawing.formula, [vec![[1.0, 2.0], [2.0, 3.0]]]);
}

#[test]
fn the_drawing_holds_only_the_rows_worked_out_so_far() {
    let mut series = Series::new(parse_expression("(1 - neg(n))").unwrap());
    series.extend_to(100, || false);

    let drawing = series.drawing(100);

    assert_eq!(drawing.primes, [[1.0, 2.0]]);
    assert_eq!(drawing.formula, [vec![[1.0, 2.0]]]);
}

#[test]
fn the_line_breaks_where_the_formula_has_no_value() {
    // -0.5, -2, nothing, 4, 2.5.
    let drawing = series("(n / (n - 3))", 5).drawing(5);

    assert_eq!(drawing.formula, [vec![[1.0, -0.5], [2.0, -2.0]], vec![[4.0, 4.0], [5.0, 2.5]]]);
    assert_eq!(drawing.no_value, 1);
    assert_eq!(drawing.primes.len(), 5);
}

#[test]
fn a_value_past_the_drawing_limit_is_drawn_at_the_limit_and_counted() {
    // 1, 2^4, 3^27, 4^256 (155 digits).
    let drawing = series("(n ** (n ** n))", 4).drawing(4);

    assert_eq!(drawing.formula, [vec![[1.0, 1.0], [2.0, 16.0], [3.0, 7_625_597_484_987.0], [4.0, DRAW_LIMIT]]]);
    assert_eq!(drawing.past_limit, 1);

    let below = series("(0 - (n ** (n ** n)))", 4).drawing(4);
    assert_eq!(below.formula[0][3], [4.0, -DRAW_LIMIT]);
    assert_eq!(below.past_limit, 1);
}

// --- what is in view --------------------------------------------------------------------

#[test]
fn the_view_of_the_primes_runs_from_nothing_to_the_last_prime_with_a_margin() {
    // The tenth prime is 29.
    let View { x, y } = plot::view_of_primes(10);

    assert_eq!(x, [0.5, 10.5]);
    assert!(y[0] < 0.0 && y[0] > -2.9, "{y:?}");
    assert!(y[1] > 29.0 && y[1] < 31.9, "{y:?}");
}

#[test]
fn a_view_leaves_room_beside_the_first_and_the_last_n() {
    // Half a step at least, so that a view of one n has a width.
    assert_eq!(plot::view_of_primes(1).x, [0.5, 1.5]);
    assert_eq!(plot::view_of_primes(10).x, [0.5, 10.5]);

    // And a share of the width, as above and below: the ends are not at the very edge.
    let x = plot::view_of_primes(5000).x;
    assert!(x[0] < -100.0 && x[0] > -500.0, "{x:?}");
    assert!(x[1] > 5100.0 && x[1] < 5500.0, "{x:?}");
    assert!(((1.0 - x[0]) - (x[1] - 5000.0)).abs() < 1e-9, "{x:?}");
}

#[test]
fn the_view_of_everything_holds_the_formula_and_the_primes() {
    // -1, -4, ... -100 under primes up to 29: 129 from bottom to top.
    let View { x, y } = series("(0 - (n * n))", 10).drawing(10).view_of_everything(10);

    assert_eq!(x, [0.5, 10.5]);
    assert!(y[0] < -100.0 && y[0] > -112.9, "{y:?}");
    assert!(y[1] > 29.0 && y[1] < 41.9, "{y:?}");
}

#[test]
fn the_view_of_everything_is_the_view_of_the_primes_when_the_formula_stays_inside_it() {
    // n + 1 stays under the primes and above nothing.
    assert_eq!(series("(1 - neg(n))", 10).drawing(10).view_of_everything(10), plot::view_of_primes(10));
}

#[test]
fn the_plot_opens_on_everything_when_the_formula_stays_near_the_primes() {
    // n * n reaches 100 where the primes reach 29: under four times as high.
    let drawing = series("(n * n)", 10).drawing(10);

    assert_eq!(drawing.opening_view(10), drawing.view_of_everything(10));
    assert!(drawing.opening_view(10).y[1] > 100.0);
}

#[test]
fn the_plot_opens_on_the_primes_when_the_formula_runs_far_away_from_them() {
    // n ** n reaches ten thousand million.
    let above = series("(n ** n)", 10).drawing(10);
    assert_eq!(above.opening_view(10), plot::view_of_primes(10));

    let below = series("(0 - (n ** n))", 10).drawing(10);
    assert_eq!(below.opening_view(10), plot::view_of_primes(10));
}

#[test]
fn a_height_far_outside_the_view_is_brought_to_a_band_around_it() {
    let view = [0.0, 100.0];

    assert_eq!(plot::into_band(50.0, view), 50.0);
    assert_eq!(plot::into_band(-250.0, view), -250.0);
    // A thousand heights of the view above it and below it.
    assert_eq!(plot::into_band(DRAW_LIMIT, view), 100_100.0);
    assert_eq!(plot::into_band(-DRAW_LIMIT, view), -100_000.0);
}

#[test]
fn only_the_points_in_view_and_one_beyond_each_edge_are_handed_on() {
    let points: Vec<plot::Point> = (1..=10).map(|n| [f64::from(n), f64::from(n * n)]).collect();
    let across = |from: f64, to: f64| -> Vec<f64> { plot::in_view(&points, [from, to]).iter().map(|p| p[0]).collect() };

    // One more on each side, for a line to run on to the edge.
    assert_eq!(across(3.5, 6.2), [3.0, 4.0, 5.0, 6.0, 7.0]);
    assert_eq!(across(4.0, 6.0), [3.0, 4.0, 5.0, 6.0, 7.0]);
    assert_eq!(across(0.0, 20.0).len(), 10);
    assert_eq!(across(-5.0, 1.5), [1.0, 2.0]);
    assert_eq!(across(20.0, 30.0), [10.0]);
    assert!(plot::in_view(&[], [0.0, 1.0]).is_empty());
}

// --- the note beside the pointer --------------------------------------------------------

#[test]
fn the_note_for_a_row_gives_n_the_value_and_the_prime() {
    let series = series("(1 - neg(n))", 5);
    let note = |n: usize| plot::note(&series.rows()[n - 1]);

    assert_eq!(note(2), "n = 2\nformula: 3\nprime: 3\nmatch");
    assert_eq!(note(3), "n = 3\nformula: 4\nprime: 5");
    assert_eq!(note(4), "n = 4\nformula: 5 (a prime, not the 4th)\nprime: 7");
}

#[test]
fn the_note_names_the_place_of_n_as_it_is_said() {
    // 3 at every n: the second prime, and a prime out of place everywhere else.
    let series = series("3", 111);
    let formula_line = |n: usize| plot::note(&series.rows()[n - 1]).lines().nth(1).unwrap().to_string();

    let places = [(1, "1st"), (3, "3rd"), (11, "11th"), (12, "12th"), (13, "13th"), (21, "21st"), (22, "22nd")];
    for (n, place) in places.into_iter().chain([(23, "23rd"), (101, "101st"), (111, "111th")]) {
        assert_eq!(formula_line(n), format!("formula: 3 (a prime, not the {place})"));
    }
    assert_eq!(formula_line(2), "formula: 3");
}

#[test]
fn the_note_says_where_the_formula_has_no_value() {
    let series = series("(n / (n - 3))", 3);

    assert_eq!(plot::note(&series.rows()[2]), "n = 3\nformula: no value\nprime: 5");
    assert_eq!(plot::note(&series.rows()[0]), "n = 1\nformula: -0.5\nprime: 2");
}

#[test]
fn the_note_cuts_a_long_whole_number_short() {
    let series = series("(n ** (n ** n))", 4);

    assert_eq!(plot::note(&series.rows()[3]), "n = 4\nformula: 1.34078e+154\nprime: 7");
}
