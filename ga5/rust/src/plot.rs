//! What the plotter draws: a formula's value at each n beside the n-th prime.
//!
//! The plotter is the program `ga5-plot`, in the `plot` folder beside `src`. It opens a
//! window on a seed of a data folder, the best one unless another is picked. Everything it
//! shows is worked out here; the window only draws it.

use std::path::Path;

use crate::AnyError;
use crate::ast::Node;
use crate::parse::parse_expression;
use crate::primes::{MAX_INDEX, nth_prime};
use crate::pyfmt::float_repr;
use crate::review::{TestRow, test_row};
use crate::store::{SEEDS_FILE, Seed, load_seeds};
use crate::tui::text;
use crate::value::Value;

/// A value of this size or more is drawn at this height, above nothing or below it.
pub const DRAW_LIMIT: f64 = 1e100;

/// How many heights of the view a point handed on to be drawn may lie above or below it.
const BAND_HEIGHTS: f64 = 1000.0;

/// The room left around what a view holds, as a share of its height.
const MARGIN: f64 = 0.05;

/// The plot opens on everything while that is at most this many times as high as the primes.
pub const OPENING_HEIGHTS: f64 = 4.0;

/// A place in the plot: n across, a value up.
pub type Point = [f64; 2];

/// How many characters of a formula a row of the list of seeds shows, dots included.
pub const ROW_FORMULA_CHARS: usize = 60;

/// The seeds of a data folder's seeds file, best (lowest fitness) first. A file with none is
/// an error.
pub fn seeds(data_dir: &Path) -> Result<Vec<Seed>, AnyError> {
    let path = data_dir.join(SEEDS_FILE);
    let seeds = load_seeds(&path)?;
    if seeds.is_empty() {
        return Err(format!("{}: no seeds in it", path.display()).into());
    }
    Ok(seeds)
}

/// The formula of the seed that is `number` in the list, the best being 1.
pub fn formula(number: usize, seed: &Seed) -> Result<Node, AnyError> {
    parse_expression(&seed.expression)
        .map_err(|error| format!("seed {number} is not a formula ({error}):\n{}", seed.expression).into())
}

/// A seed as the list of seeds tells it: its number, matches, fitness and formula.
pub fn seed_row(number: usize, seed: &Seed) -> String {
    let matches = if seed.matches == 1 { "match" } else { "matches" };
    let mut formula = seed.expression.clone();
    if formula.chars().count() > ROW_FORMULA_CHARS {
        formula = formula.chars().take(ROW_FORMULA_CHARS - 3).chain("...".chars()).collect();
    }
    format!("{number}.  {} {matches}  fitness {}  {formula}", seed.matches, float_repr(seed.fitness))
}

/// One formula and its rows from n = 1 on, worked out a part at a time.
pub struct Series {
    node: Node,
    rows: Vec<TestRow>,
}

impl Series {
    pub fn new(node: Node) -> Series {
        Series { node, rows: Vec::new() }
    }

    /// The rows worked out so far: n = 1 first, none left out.
    pub fn rows(&self) -> &[TestRow] {
        &self.rows
    }

    /// Work out the rows up to `max_n` (at most the prime table's length) that are not there
    /// yet. `keep_going` is asked after every row but the last, and the work stops where it
    /// says no, so a window can draw between two parts of a long series. True once every row
    /// up to `max_n` is there. Rows past `max_n` from an earlier call are kept.
    pub fn extend_to(&mut self, max_n: usize, mut keep_going: impl FnMut() -> bool) -> bool {
        let end = max_n.min(MAX_INDEX);
        while self.rows.len() < end {
            self.rows.push(test_row(&self.node, self.rows.len() + 1));
            if self.rows.len() < end && !keep_going() {
                return false;
            }
        }
        true
    }

    /// What to draw of the rows up to `max_n` that are worked out.
    pub fn drawing(&self, max_n: usize) -> Drawing {
        let mut drawing = Drawing::default();
        let mut leading = true;
        // Whether the row before has a value, for the line to go on from.
        let mut joined = false;
        for row in &self.rows[..max_n.min(self.rows.len())] {
            let across = row.n as f64;
            drawing.primes.push([across, row.expected as f64]);
            leading &= row.matched();
            drawing.leading_hits += usize::from(leading);

            let Some(value) = &row.result else {
                drawing.no_value += 1;
                joined = false;
                continue;
            };
            let point = [across, height(value)];
            drawing.past_limit += usize::from(point[1].abs() >= DRAW_LIMIT);
            match drawing.formula.last_mut() {
                Some(stretch) if joined => stretch.push(point),
                _ => drawing.formula.push(vec![point]),
            }
            joined = true;
            if row.matched() {
                drawing.hits.push(point);
            } else if row.is_prime == Some(true) {
                drawing.other_primes.push(point);
            }
        }
        drawing
    }
}

/// How high a value is drawn: where it is, or at the drawing limit when it is past it.
fn height(value: &Value) -> f64 {
    let height = value.to_f64();
    if value.is_negative() { height.max(-DRAW_LIMIT) } else { height.min(DRAW_LIMIT) }
}

/// What the plot shows of a formula up to some n.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drawing {
    /// The n-th prime at each n.
    pub primes: Vec<Point>,
    /// The formula's value at each n, as one line for each stretch of n where it has one.
    pub formula: Vec<Vec<Point>>,
    /// Where the value is the n-th prime.
    pub hits: Vec<Point>,
    /// Where the value is a prime, but not the n-th.
    pub other_primes: Vec<Point>,
    /// The hits in a row from n = 1.
    pub leading_hits: usize,
    /// How many n the formula has no value at.
    pub no_value: usize,
    /// How many values are of the size of [`DRAW_LIMIT`] or more, and drawn at it.
    pub past_limit: usize,
}

impl Drawing {
    /// The view that holds the primes up to `max_n` and every value drawn.
    pub fn view_of_everything(&self, max_n: usize) -> View {
        let max_n = max_n.clamp(1, MAX_INDEX);
        let heights = self.formula.iter().flatten().map(|point| point[1]);
        let (lowest, highest) = heights
            .fold((0.0, nth_prime(max_n) as f64), |(lowest, highest): (f64, f64), height| {
                (lowest.min(height), highest.max(height))
            });
        view(max_n, lowest, highest)
    }

    /// The view the plot opens on: everything, unless that is more than
    /// [`OPENING_HEIGHTS`] times as high as the view of the primes. A formula that runs far
    /// from the primes would press them flat, so then it is the view of the primes, and the
    /// formula's line leaves it.
    pub fn opening_view(&self, max_n: usize) -> View {
        let (everything, primes) = (self.view_of_everything(max_n), view_of_primes(max_n));
        let height = |view: View| view.y[1] - view.y[0];
        if height(everything) <= OPENING_HEIGHTS * height(primes) { everything } else { primes }
    }
}

/// The part of the plot on show: from where to where across (`x`) and up (`y`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub x: [f64; 2],
    pub y: [f64; 2],
}

/// The view of n = 1 to `max_n` across and `lowest` to `highest` up, with room around them:
/// [`MARGIN`] of the width and of the height, and half a step across at least.
fn view(max_n: usize, lowest: f64, highest: f64) -> View {
    let last = max_n as f64;
    let beside = (MARGIN * (last - 1.0)).max(0.5);
    let margin = MARGIN * (highest - lowest);
    View { x: [1.0 - beside, last + beside], y: [lowest - margin, highest + margin] }
}

/// The view that holds the primes up to `max_n`: from nothing up to the last of them.
pub fn view_of_primes(max_n: usize) -> View {
    let max_n = max_n.clamp(1, MAX_INDEX);
    view(max_n, 0.0, nth_prime(max_n) as f64)
}

/// A height for the window to draw at while `view_y` is on show: the height itself, or the
/// edge of a band around the view when it lies outside that band. A line to a point far off
/// leaves the view the same way from either, and the window is never handed a place it
/// cannot count to.
pub fn into_band(height: f64, view_y: [f64; 2]) -> f64 {
    let reach = BAND_HEIGHTS * (view_y[1] - view_y[0]);
    height.max(view_y[0] - reach).min(view_y[1] + reach)
}

/// The points to hand on to be drawn while the view runs from `x[0]` to `x[1]` across: those
/// inside it, and one beyond each edge for a line to run on to. `points` are in order of n.
pub fn in_view(points: &[Point], x: [f64; 2]) -> &[Point] {
    let from = points.partition_point(|point| point[0] < x[0]).saturating_sub(1);
    let to = (points.partition_point(|point| point[0] <= x[1]) + 1).min(points.len());
    &points[from.min(to)..to]
}

/// The note shown beside the pointer for one row: n, the formula's value and the n-th prime.
pub fn note(row: &TestRow) -> String {
    let formula = match &row.result {
        None => "no value".to_string(),
        Some(value) if !row.matched() && row.is_prime == Some(true) => {
            format!("{} (a prime, not the {})", text::value(value), place(row.n))
        }
        Some(value) => text::value(value),
    };
    let matched = if row.matched() { "\nmatch" } else { "" };
    format!("n = {}\nformula: {formula}\nprime: {}{matched}", row.n, row.expected)
}

/// A place in a row as it is said: 1st, 2nd, 3rd, 4th, 11th, 21st.
fn place(n: usize) -> String {
    let ending = match (n % 10, n % 100) {
        (_, 11..=13) => "th",
        (1, _) => "st",
        (2, _) => "nd",
        (3, _) => "rd",
        _ => "th",
    };
    format!("{n}{ending}")
}
