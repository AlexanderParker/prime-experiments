//! `ga5-plot`: a window that plots a seed of a data folder against the primes.
//!
//! Across is n and up is the formula's value at n. The n-th prime is drawn beside it, and
//! the places where the formula gives the n-th prime are marked. What is drawn is worked out
//! in [`ga5::plot`]; this file is the window.
//!
//! Usage: `ga5-plot [--data-dir <folder>] [--max-n <n>] [--seed <number>]`. The folder is the
//! one `ga5` keeps `seeds.csv` in; without it the same folder is taken as `ga5` takes. The
//! plot runs to max n, which the window opens with and its slider changes. The seeds are
//! numbered best (lowest fitness) first; the window opens on number 1 unless another is asked
//! for, and another can be picked in it by number or from the list.

// No console window comes up behind the plot. (The tests keep theirs, to report in.)
#![cfg_attr(not(test), windows_subsystem = "windows")]

#[cfg(test)]
mod tests;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, RichText, Vec2};
use egui_plot::{Corner, Legend, Line, MarkerShape, Plot, PlotBounds, PlotPoints, PlotUi, Points};
use ga5::ast::Node;
use ga5::plot::{self, Drawing, Point, Series, View};
use ga5::primes::MAX_INDEX;
use ga5::pyfmt::float_repr;
use ga5::store::Seed;

const USAGE: &str = "Usage: ga5-plot [--data-dir <folder>] [--max-n <n>] [--seed <number>]";

/// The max n the window opens with when none is given.
const FIRST_MAX_N: usize = 100;

/// How long one frame works out rows for before it draws.
const WORK_PER_FRAME: Duration = Duration::from_millis(12);

/// Every value in view gets a dot while at most this many n are in view.
const DOTS_UP_TO: usize = 300;

/// This much turning of the wheel makes the view e times smaller or larger.
const WHEEL_PER_E: f32 = 240.0;

const KEYS: &str =
    "wheel: zoom   drag: move   drag an axis: stretch it   right-drag: zoom to a box   double-click: back";

const PRIME_NAME: &str = "n-th prime";
const FORMULA_NAME: &str = "formula";
const HIT_NAME: &str = "match: formula = n-th prime";
const OTHER_PRIME_NAME: &str = "formula = a prime, not the n-th";

const PRIME_COLOR: Color32 = Color32::from_rgb(150, 150, 150);
const FORMULA_COLOR: Color32 = Color32::from_rgb(70, 140, 255);
const HIT_COLOR: Color32 = Color32::from_rgb(40, 200, 90);
const OTHER_PRIME_COLOR: Color32 = Color32::from_rgb(240, 160, 40);

fn main() -> eframe::Result {
    let plotter = plotter_from_command_line();
    let viewport =
        egui::ViewportBuilder::default().with_inner_size([1100.0, 720.0]).with_min_inner_size([480.0, 320.0]);
    let options = eframe::NativeOptions { viewport, ..Default::default() };
    eframe::run_native("ga5 plot: a seed against the primes", options, Box::new(|_| Ok(Box::new(plotter))))
}

/// What the command line asks for.
#[derive(Debug, PartialEq)]
struct Arguments {
    /// The data folder, when one is named.
    data_dir: Option<PathBuf>,
    /// The max n to open with.
    max_n: usize,
    /// The number of the seed to open on, the best being 1.
    seed: usize,
}

/// Read the command line, without the program's name.
fn arguments(mut given: impl Iterator<Item = String>) -> Result<Arguments, String> {
    let mut arguments = Arguments { data_dir: None, max_n: FIRST_MAX_N, seed: 1 };
    while let Some(argument) = given.next() {
        match argument.as_str() {
            "--data-dir" => match given.next() {
                Some(folder) => arguments.data_dir = Some(PathBuf::from(folder)),
                None => return Err(format!("--data-dir needs a folder.\n\n{USAGE}")),
            },
            "--max-n" => match given.next().and_then(|n| n.parse().ok()).filter(|n| (1..=MAX_INDEX).contains(n)) {
                Some(max_n) => arguments.max_n = max_n,
                None => return Err(format!("--max-n needs a whole number from 1 to {MAX_INDEX}.\n\n{USAGE}")),
            },
            "--seed" => match given.next().and_then(|n| n.parse().ok()).filter(|&n| n >= 1) {
                Some(seed) => arguments.seed = seed,
                None => return Err(format!("--seed needs a whole number from 1.\n\n{USAGE}")),
            },
            other => return Err(format!("Unknown argument `{other}`.\n\n{USAGE}")),
        }
    }
    Ok(arguments)
}

/// The window's state as the command line asks for it. What cannot be done is shown in the
/// window: there is no console to say it in.
fn plotter_from_command_line() -> Plotter {
    let here = || PathBuf::from(".");
    let arguments = match arguments(std::env::args().skip(1)) {
        Ok(arguments) => arguments,
        Err(message) => return Plotter::new(here(), Err(message), FIRST_MAX_N),
    };
    let folder = match arguments.data_dir {
        Some(folder) => folder,
        None => match std::env::current_dir() {
            Ok(current) => ga5::store::default_data_dir(&current),
            Err(error) => {
                let message = format!("Cannot find the current folder: {error}");
                return Plotter::new(here(), Err(message), arguments.max_n);
            }
        },
    };
    Plotter::open(folder, arguments.seed, arguments.max_n)
}

/// The seed that is `number` of `seeds` (the best being 1), with no row worked out yet.
fn load(seeds: &[Seed], number: usize) -> Result<Loaded, String> {
    let Some(seed) = number.checked_sub(1).and_then(|index| seeds.get(index)) else {
        return Err(format!("There is no seed {number}: the seeds file has {}.", seeds.len()));
    };
    let node = plot::formula(number, seed).map_err(|error| error.to_string())?;
    Ok(Loaded::new(seed.clone(), node))
}

/// The seed on show.
struct Loaded {
    seed: Seed,
    series: Series,
    drawing: Drawing,
    /// How many rows there were, and the max n, when `drawing` was made.
    drawn: (usize, usize),
}

impl Loaded {
    /// A seed and the formula it holds, with no row worked out yet.
    fn new(seed: Seed, node: Node) -> Loaded {
        Loaded { seed, series: Series::new(node), drawing: Drawing::default(), drawn: (0, 0) }
    }
}

/// Where the view is to go in the next frame.
#[derive(Clone, Copy)]
enum Go {
    /// Nowhere: it stays where the user put it.
    Stay,
    /// To the view the plot opens on, and again in each frame until every row is worked out.
    Open,
    To(View),
}

struct Plotter {
    data_dir: PathBuf,
    max_n: usize,
    /// The seeds of the file, best first.
    seeds: Vec<Seed>,
    /// The number of the seed picked, the best being 1.
    chosen: usize,
    /// The seed on show, or why there is none to show.
    loaded: Result<Loaded, String>,
    go: Go,
    /// The part of the plot the last frame showed; `None` while there is no plot.
    shown: Option<View>,
}

impl Plotter {
    fn new(data_dir: PathBuf, loaded: Result<Loaded, String>, max_n: usize) -> Plotter {
        Plotter { data_dir, max_n, seeds: Vec::new(), chosen: 1, loaded, go: Go::Open, shown: None }
    }

    /// A window on seed `number` of a data folder.
    fn open(data_dir: PathBuf, number: usize, max_n: usize) -> Plotter {
        let mut plotter = Plotter::new(data_dir, Err(String::new()), max_n);
        match plot::seeds(&plotter.data_dir) {
            Ok(seeds) => {
                plotter.seeds = seeds;
                plotter.pick(number);
            }
            Err(error) => plotter.loaded = Err(error.to_string()),
        }
        plotter
    }

    /// Put seed `number` on show.
    fn pick(&mut self, number: usize) {
        self.chosen = number;
        self.loaded = load(&self.seeds, number);
        self.go = Go::Open;
    }

    /// Read the seeds file again. The best stays the best, whichever formula that now is; any
    /// other seed picked stays the same formula, wherever it has moved to, and gives way to the
    /// best when it is gone. The rows are kept when the formula on show is still the same.
    fn reload(&mut self) {
        let seeds = match plot::seeds(&self.data_dir) {
            Ok(seeds) => seeds,
            Err(error) => {
                self.seeds = Vec::new();
                self.chosen = 1;
                self.loaded = Err(error.to_string());
                return;
            }
        };
        let picked = self.chosen.checked_sub(1).filter(|&index| index > 0).and_then(|index| self.seeds.get(index));
        let number = picked
            .and_then(|picked| seeds.iter().position(|seed| seed.expression == picked.expression))
            .map_or(1, |index| index + 1);
        self.seeds = seeds;
        if let Ok(loaded) = &mut self.loaded
            && let Some(seed) = self.seeds.get(number - 1)
            && seed.expression == loaded.seed.expression
        {
            loaded.seed = seed.clone();
            self.chosen = number;
            return;
        }
        self.pick(number);
    }

    /// The seed's number box and the list of seeds. Nothing while there are no seeds.
    fn picker(&mut self, ui: &mut egui::Ui) {
        let count = self.seeds.len();
        if count == 0 {
            return;
        }
        let mut number = self.chosen;
        ui.horizontal_wrapped(|ui| {
            let name = ui.label("seed").id;
            // A number asked for that the file does not have stays as it is, beside why not.
            let number_box = egui::DragValue::new(&mut number)
                .range(1..=count)
                .clamp_existing_to_range(false)
                .speed(0.1)
                .update_while_editing(false);
            ui.add(number_box).labelled_by(name);
            ui.label(format!("of {count}"));
            let row = |number: usize| self.seeds.get(number - 1).map(|seed| plot::seed_row(number, seed));
            egui::ComboBox::from_id_salt("seeds")
                .selected_text(row(self.chosen).unwrap_or_else(|| "pick a seed".to_string()))
                .width(560.0)
                .height(400.0)
                .show_ui(ui, |ui| {
                    for (index, seed) in self.seeds.iter().enumerate() {
                        ui.selectable_value(&mut number, index + 1, plot::seed_row(index + 1, seed));
                    }
                });
        });
        if number != self.chosen {
            self.pick(number);
        }
    }

    /// Work out rows for a short while, and make the drawing again when there is more to it.
    fn work(&mut self, ctx: &egui::Context) {
        let Ok(loaded) = &mut self.loaded else { return };
        let started = Instant::now();
        let done = loaded.series.extend_to(self.max_n, || started.elapsed() < WORK_PER_FRAME);
        let now = (loaded.series.rows().len(), self.max_n);
        if loaded.drawn != now {
            loaded.drawing = loaded.series.drawing(self.max_n);
            loaded.drawn = now;
        }
        if !done {
            ctx.request_repaint();
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        // Wrapped, so that a narrow window does not cut the row off, nor the formula under it.
        ui.horizontal_wrapped(|ui| {
            ui.label("max n");
            let slider = egui::Slider::new(&mut self.max_n, 1..=MAX_INDEX).logarithmic(true);
            if ui.add(slider).changed() {
                self.go = Go::Open;
            }
            ui.separator();
            if ui.button("View the primes").clicked() {
                self.go = Go::To(plot::view_of_primes(self.max_n));
            }
            if ui.button("View everything").clicked()
                && let Ok(loaded) = &self.loaded
            {
                self.go = Go::To(loaded.drawing.view_of_everything(self.max_n));
            }
            ui.separator();
            if ui.button("Read the seeds again").clicked() {
                self.reload();
            }
        });
        self.picker(ui);
        if let Ok(loaded) = &self.loaded {
            egui::ScrollArea::vertical().max_height(80.0).show(ui, |ui| {
                ui.add(egui::Label::new(RichText::new(&loaded.seed.expression).monospace()).wrap());
            });
            ui.label(status(loaded, self.max_n));
        }
        ui.add_space(4.0);
    }

    /// One frame of the window: work a little, then the controls, the keys and the plot.
    fn frame(&mut self, ctx: &egui::Context) {
        self.work(ctx);
        egui::TopBottomPanel::top("controls").show(ctx, |ui| self.controls(ui));
        egui::TopBottomPanel::bottom("keys").show(ctx, |ui| ui.weak(KEYS));
        egui::CentralPanel::default().show(ctx, |ui| match &self.loaded {
            Ok(loaded) => self.shown = draw(ui, loaded, self.max_n, &mut self.go, self.shown),
            Err(message) => {
                self.shown = None;
                ui.colored_label(ui.visuals().error_fg_color, message);
            }
        });
    }
}

impl eframe::App for Plotter {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.frame(ctx);
    }
}

/// The line under the formula: what the seeds file says of it, and what the rows show.
fn status(loaded: &Loaded, max_n: usize) -> String {
    let drawing = &loaded.drawing;
    let rows = drawing.primes.len();
    let mut parts = vec![
        format!("Seed: fitness {}, {} matches.", float_repr(loaded.seed.fitness), loaded.seed.matches),
        format!(
            "Up to n = {rows}: {} matches in a row from n = 1, {} in all.",
            drawing.leading_hits,
            drawing.hits.len()
        ),
    ];
    if !drawing.other_primes.is_empty() {
        parts.push(format!("A prime that is not the n-th at {} n.", drawing.other_primes.len()));
    }
    if drawing.no_value > 0 {
        parts.push(format!("No value at {} n.", drawing.no_value));
    }
    if drawing.past_limit > 0 {
        parts.push(format!("1e100 or more at {} n (drawn at 1e100).", drawing.past_limit));
    }
    let end = max_n.min(MAX_INDEX);
    if rows < end {
        parts.push(format!("Working out n = {} of {end}...", rows + 1));
    }
    parts.join("   ")
}

/// The plot itself. `last` is the part of it the frame before showed; the part this frame
/// shows comes back.
fn draw(ui: &mut egui::Ui, loaded: &Loaded, max_n: usize, go: &mut Go, last: Option<View>) -> Option<View> {
    let rows = &loaded.series.rows()[..loaded.drawing.primes.len()];
    let complete = rows.len() >= max_n.min(MAX_INDEX);
    let plot = Plot::new("plot")
        .legend(Legend::default().position(Corner::LeftTop))
        .x_axis_label("n")
        .y_axis_label("value")
        // The plot's own reset fits what it was handed, and that depends on the view.
        .allow_double_click_reset(false)
        // The wheel zooms here; the plot itself would move the view with it.
        .allow_scroll(false)
        .label_formatter(|_, pointer| {
            let n = pointer.x.round();
            if n >= 1.0 && n <= rows.len() as f64 { plot::note(&rows[n as usize - 1]) } else { String::new() }
        });
    let response = plot.show(ui, |plot_ui| {
        if plot_ui.response().double_clicked() {
            *go = Go::Open;
        }
        let target = match *go {
            Go::Stay => None,
            Go::Open => Some(loaded.drawing.opening_view(max_n)),
            Go::To(view) => Some(view),
        };
        if complete || !matches!(go, Go::Open) {
            *go = Go::Stay;
        }
        let view = match target {
            Some(view) => {
                plot_ui.set_plot_bounds(PlotBounds::from_min_max([view.x[0], view.y[0]], [view.x[1], view.y[1]]));
                view
            }
            None => {
                zoom_with_the_wheel(plot_ui);
                last.unwrap_or_else(|| plot::view_of_primes(max_n))
            }
        };
        add_items(plot_ui, &loaded.drawing, view);
    });
    view_of(response.transform.bounds())
}

/// Zoom in or out around the pointer as the wheel turns over the plot.
fn zoom_with_the_wheel(plot_ui: &mut PlotUi<'_>) {
    let turned = plot_ui.ctx().input(|input| input.smooth_scroll_delta.y);
    if turned != 0.0 && plot_ui.response().contains_pointer() {
        plot_ui.zoom_bounds_around_hovered(Vec2::splat((turned / WHEEL_PER_E).exp()));
    }
}

/// The part of the plot inside `bounds`, when that is somewhere a point can be placed in.
fn view_of(bounds: &PlotBounds) -> Option<View> {
    let view = View { x: [bounds.min()[0], bounds.max()[0]], y: [bounds.min()[1], bounds.max()[1]] };
    let usable = bounds.is_valid() && view.x.iter().chain(&view.y).all(|edge| edge.abs() <= plot::DRAW_LIMIT * 1e3);
    usable.then_some(view)
}

/// Hand the plot what lies in view: the primes, the formula, and the marks on it.
fn add_items(plot_ui: &mut PlotUi<'_>, drawing: &Drawing, view: View) {
    let placed = |points: &[Point]| -> Vec<Point> {
        plot::in_view(points, view.x).iter().map(|point| [point[0], plot::into_band(point[1], view.y)]).collect()
    };
    let marks = |name: &str, points: Vec<Point>| Points::new(name, PlotPoints::from(points));

    plot_ui.line(Line::new(PRIME_NAME, placed(&drawing.primes)).color(PRIME_COLOR).width(1.5));
    // Under the formula's line: where there are many of them they would bury it.
    plot_ui.points(
        marks(OTHER_PRIME_NAME, placed(&drawing.other_primes))
            .color(OTHER_PRIME_COLOR)
            .shape(MarkerShape::Diamond)
            .radius(4.0),
    );

    let few_in_view = plot::in_view(&drawing.primes, view.x).len() <= DOTS_UP_TO;
    let mut dots = Vec::new();
    for stretch in &drawing.formula {
        let (Some(first), Some(last)) = (stretch.first(), stretch.last()) else { continue };
        if last[0] < view.x[0] || first[0] > view.x[1] {
            continue;
        }
        let points = placed(stretch);
        // A value with none on either side of it is no line, so it is always a dot.
        if few_in_view || stretch.len() == 1 {
            dots.extend_from_slice(&points);
        }
        if stretch.len() > 1 {
            plot_ui.line(Line::new(FORMULA_NAME, points).color(FORMULA_COLOR).width(1.5));
        }
    }
    plot_ui.points(marks(FORMULA_NAME, dots).color(FORMULA_COLOR).radius(2.5));
    plot_ui.points(marks(HIT_NAME, placed(&drawing.hits)).color(HIT_COLOR).radius(5.5));
}
