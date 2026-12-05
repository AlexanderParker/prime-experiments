//! The Tune tab: settings for hyperparameter tuning, and the run as it goes.

use std::path::PathBuf;
use std::thread;

use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Row, Table, Wrap};

use super::form::{Field, Form};
use super::{RunState, Stopwatch, chosen_hit_rule, hit_rule_field, text};
use crate::fitness::MAX_STOP_LIMIT;
use crate::genetic::HyperParams;
use crate::hyper::{Evaluation, SearchSpace, TuneConfig, TuneEvent, TuneSummary};

const POPULATION: usize = 0;
const GENERATIONS: usize = 1;
const STOP_LIMIT: usize = 2;
const HIT_RULE: usize = 3;
const KEEP_BEST: usize = 4;
const WORKERS: usize = 5;

/// The names the settings of the form are kept under from one session to the next, in the
/// order of the form.
const SAVED_AS: [&str; 6] =
    ["tune.population", "tune.generations", "tune.stop_limit", "tune.count_hits", "tune.keep_best", "tune.workers"];

/// Rows the table of settings moves per Page Up or Page Down.
const SCROLL_STEP: usize = 5;

/// One set of settings in the generation being evaluated.
#[derive(Clone, Debug, PartialEq)]
pub struct Individual {
    pub params: HyperParams,
    pub status: IndividualStatus,
}

#[derive(Clone, Debug, PartialEq)]
pub enum IndividualStatus {
    Waiting,
    /// Its genetic algorithm is at generation `ga_generation` of `ga_generations`.
    Running {
        ga_generation: usize,
        ga_generations: usize,
        best_fitness: Option<f64>,
        best_matches: usize,
    },
    Done {
        fitness: f64,
        matches: usize,
        elapsed_seconds: f64,
        expression: String,
    },
    /// Cut short when tuning was stopped; nothing was logged for it.
    Dropped,
}

pub struct TuneTab {
    pub form: Form,
    pub state: RunState,
    /// The log of the current or last run.
    pub csv_path: Option<PathBuf>,
    /// The generation being evaluated; 0 before the first.
    pub generation: usize,
    /// Generations the current or last run was started with.
    pub total_generations: Option<usize>,
    pub individuals: Vec<Individual>,
    /// The best evaluation of the whole run.
    pub best: Option<Evaluation>,
    /// The last finished generation: its number, best fitness and matches.
    pub last_generation: Option<(usize, f64, usize)>,
    /// First row shown of the table of settings.
    pub scroll: usize,
    watch: Stopwatch,
}

impl Default for TuneTab {
    fn default() -> TuneTab {
        TuneTab::new()
    }
}

impl TuneTab {
    pub fn new() -> TuneTab {
        let defaults = TuneConfig::default();
        let cores = thread::available_parallelism().map_or(1, |count| count.get());
        TuneTab {
            form: Form::new(vec![
                Field::number("Population", defaults.population_size, 1, 10_000),
                Field::number("Generations", defaults.generations, 1, 100_000),
                Field::number("Stop limit", defaults.stop_limit, 1, MAX_STOP_LIMIT),
                hit_rule_field(),
                Field::number("Keep best", defaults.keep_best, 1, 10_000),
                Field::number("Workers", defaults.workers, 1, cores.max(defaults.workers)),
            ]),
            state: RunState::Idle,
            csv_path: None,
            generation: 0,
            total_generations: None,
            individuals: Vec::new(),
            best: None,
            last_generation: None,
            scroll: 0,
            watch: Stopwatch::default(),
        }
    }

    /// The tuning run the form describes. It keeps its scores to itself until given a memory.
    pub fn config(&self, space: &SearchSpace, seed: Option<u64>) -> TuneConfig {
        TuneConfig {
            population_size: self.form.number(POPULATION),
            generations: self.form.number(GENERATIONS),
            stop_limit: self.form.number(STOP_LIMIT),
            hit_rule: chosen_hit_rule(&self.form, HIT_RULE),
            keep_best: self.form.number(KEEP_BEST),
            workers: self.form.number(WORKERS),
            space: space.clone(),
            seed,
            scores: None,
            values: None,
        }
    }

    /// The settings of the form, each under the name it is kept by.
    pub(super) fn saved(&self) -> Vec<(String, String)> {
        let saved = |(index, name): (usize, &&str)| Some((name.to_string(), self.form.saved(index)?));
        SAVED_AS.iter().enumerate().filter_map(saved).collect()
    }

    /// Take a setting kept from an earlier session. `None` when the name is not one of this
    /// tab's; otherwise whether the form took the value.
    pub(super) fn restore(&mut self, name: &str, value: &str) -> Option<bool> {
        let index = SAVED_AS.iter().position(|saved_as| *saved_as == name)?;
        Some(self.form.restore(index, value))
    }

    /// A run with `config` is starting.
    pub(super) fn begin(&mut self, config: &TuneConfig) {
        self.state = RunState::Running;
        self.csv_path = None;
        self.generation = 0;
        self.total_generations = Some(config.generations);
        self.individuals.clear();
        self.best = None;
        self.last_generation = None;
        self.scroll = 0;
        self.watch.start();
    }

    /// The run is over.
    pub(super) fn end(&mut self, result: Result<TuneSummary, String>) {
        self.watch.stop();
        for individual in &mut self.individuals {
            if matches!(individual.status, IndividualStatus::Running { .. }) {
                individual.status = IndividualStatus::Dropped;
            }
        }
        self.state = match result {
            Ok(summary) => {
                self.csv_path = Some(summary.csv_path);
                if summary.cancelled { RunState::Stopped } else { RunState::Finished }
            }
            Err(message) => RunState::Failed(message),
        };
    }

    pub fn apply(&mut self, event: TuneEvent) {
        match event {
            TuneEvent::Started { csv_path } => self.csv_path = Some(csv_path),
            TuneEvent::GenerationStarted { generation, population } => {
                self.generation = generation;
                self.individuals = population
                    .into_iter()
                    .map(|params| Individual { params, status: IndividualStatus::Waiting })
                    .collect();
            }
            TuneEvent::IndividualStarted { generation, individual } => {
                if let Some(entry) = self.individual(generation, individual) {
                    let ga_generations = entry.params.generations;
                    entry.status = IndividualStatus::Running {
                        ga_generation: 0,
                        ga_generations,
                        best_fitness: None,
                        best_matches: 0,
                    };
                }
            }
            TuneEvent::IndividualProgress {
                generation,
                individual,
                ga_generation,
                ga_generations,
                best_fitness,
                best_matches,
            } => {
                if let Some(entry) = self.individual(generation, individual) {
                    entry.status =
                        IndividualStatus::Running { ga_generation, ga_generations, best_fitness, best_matches };
                }
            }
            TuneEvent::IndividualDone { generation, individual, evaluation, new_best } => {
                if let Some(entry) = self.individual(generation, individual) {
                    entry.status = IndividualStatus::Done {
                        fitness: evaluation.fitness,
                        matches: evaluation.matches,
                        elapsed_seconds: evaluation.elapsed_seconds,
                        expression: evaluation.expression.clone(),
                    };
                }
                if new_best {
                    self.best = Some(evaluation);
                }
            }
            TuneEvent::GenerationDone { generation, best_fitness, best_matches } => {
                self.last_generation = Some((generation, best_fitness, best_matches));
            }
            // The job's result, which follows, carries the same news.
            TuneEvent::Finished { .. } => {}
        }
    }

    /// The entry for an individual (numbered from 1) of the generation on show.
    fn individual(&mut self, generation: usize, individual: usize) -> Option<&mut Individual> {
        if generation != self.generation {
            return None;
        }
        self.individuals.get_mut(individual.checked_sub(1)?)
    }

    pub(super) fn scroll_down(&mut self) {
        self.scroll = (self.scroll + SCROLL_STEP).min(self.individuals.len().saturating_sub(1));
    }

    pub(super) fn scroll_up(&mut self) {
        self.scroll = self.scroll.saturating_sub(SCROLL_STEP);
    }

    fn evaluated(&self) -> usize {
        self.individuals.iter().filter(|entry| matches!(entry.status, IndividualStatus::Done { .. })).count()
    }
}

pub(super) fn draw(frame: &mut Frame, area: Rect, tab: &TuneTab) {
    let [top, middle, bottom] =
        Layout::vertical([Constraint::Length(8), Constraint::Min(4), Constraint::Length(7)]).areas(area);
    let [settings, run] = Layout::horizontal([Constraint::Length(38), Constraint::Min(0)]).areas(top);

    let form = Paragraph::new(tab.form.lines(!tab.state.is_active())).block(Block::bordered().title(" Settings "));
    frame.render_widget(form, settings);
    frame.render_widget(Paragraph::new(run_lines(tab)).block(Block::bordered().title(" Tuning run ")), run);
    draw_individuals(frame, middle, tab);
    let best =
        Paragraph::new(best_lines(tab)).wrap(Wrap { trim: false }).block(Block::bordered().title(" Best so far "));
    frame.render_widget(best, bottom);
}

fn run_lines(tab: &TuneTab) -> Vec<Line<'static>> {
    let mut status = vec![Span::raw("Status: "), Span::styled(tab.state.label(), tab.state.style())];
    if let Some(elapsed) = tab.watch.elapsed() {
        status.push(Span::raw(format!("   Elapsed: {}", text::clock(elapsed))));
    }
    let total = tab.total_generations.unwrap_or_else(|| tab.form.number(GENERATIONS));
    let generation = if tab.generation == 0 {
        format!("Generation -/{total}")
    } else {
        format!("Generation {}/{total}   evaluated {}/{}", tab.generation, tab.evaluated(), tab.individuals.len())
    };
    let log = tab.csv_path.as_deref().map_or_else(|| "-".to_string(), text::file_name);
    let last = match tab.last_generation {
        Some((generation, fitness, matches)) => {
            format!(
                "Last finished generation: {generation}, best fitness {}, matches {matches}",
                text::fitness(fitness)
            )
        }
        None => "Last finished generation: -".to_string(),
    };
    vec![Line::from(status), Line::raw(generation), Line::raw(format!("Log: {log}")), Line::raw(last)]
}

fn best_lines(tab: &TuneTab) -> Vec<Line<'static>> {
    let Some(best) = &tab.best else {
        return vec![Line::styled("Best fitness: -", text::dim())];
    };
    let [first, second] = text::params_lines(&best.params);
    let formula = if best.expression.is_empty() { "(no formula scored)" } else { best.expression.as_str() };
    vec![
        Line::from(vec![
            Span::raw("Best fitness: "),
            Span::styled(text::fitness(best.fitness), text::good()),
            Span::raw(format!("   matches {}   found in {}", best.matches, text::seconds(best.elapsed_seconds))),
        ]),
        Line::raw(first),
        Line::raw(second),
        Line::raw(format!("Formula: {formula}")),
    ]
}

fn draw_individuals(frame: &mut Frame, area: Rect, tab: &TuneTab) {
    let title = if tab.generation == 0 {
        " Settings under evaluation ".to_string()
    } else {
        format!(" Generation {}: settings under evaluation ", tab.generation)
    };
    let block = Block::bordered().title(title);
    if tab.individuals.is_empty() {
        let hint =
            Paragraph::new(Line::styled("Nothing evaluated yet. Press s to start tuning.", text::dim())).block(block);
        frame.render_widget(hint, area);
        return;
    }

    // The six rates are left out where there is no room for them.
    let wide = area.width >= text::WIDE;
    // Two border lines and the header.
    let height = usize::from(area.height.saturating_sub(3));
    let first = tab.scroll.min(tab.individuals.len().saturating_sub(height));
    let rows = tab.individuals.iter().enumerate().skip(first).take(height).map(|(index, entry)| {
        let params = &entry.params;
        let (status, fitness, matches, time, formula, style) = match &entry.status {
            IndividualStatus::Waiting => {
                ("waiting".to_string(), String::new(), String::new(), String::new(), String::new(), text::dim())
            }
            IndividualStatus::Dropped => {
                ("dropped".to_string(), String::new(), String::new(), String::new(), String::new(), text::dim())
            }
            IndividualStatus::Running { ga_generation, ga_generations, best_fitness, best_matches } => (
                text::percent(*ga_generation, *ga_generations),
                best_fitness.map(text::fitness).unwrap_or_default(),
                best_matches.to_string(),
                String::new(),
                String::new(),
                text::warning(),
            ),
            IndividualStatus::Done { fitness, matches, elapsed_seconds, expression } => (
                "done".to_string(),
                text::fitness(*fitness),
                matches.to_string(),
                text::seconds(*elapsed_seconds),
                expression.clone(),
                Default::default(),
            ),
        };
        let mut cells = vec![
            (index + 1).to_string(),
            status,
            fitness,
            matches,
            time,
            params.population_size.to_string(),
            params.generations.to_string(),
            params.max_depth.to_string(),
        ];
        if wide {
            let rates = [
                params.keep_pct,
                params.crossover_pct,
                params.random_pct,
                params.mutation_rate,
                params.prune_rate,
                params.duplicate_mutate_rate,
            ];
            cells.extend(rates.map(|rate| format!("{rate:.2}")));
        }
        cells.push(formula);
        Row::new(cells).style(style)
    });
    let mut header = vec!["#", "status", "fitness", "match", "time", "pop", "gens", "depth"];
    let mut widths = vec![3, 7, 10, 5, 9, 5, 6, 5];
    if wide {
        header.extend(["keep", "cross", "rand", "mutate", "prune", "dup"]);
        widths.extend([5, 5, 5, 6, 5, 5]);
    }
    header.push("formula");
    let widths = widths.into_iter().map(Constraint::Length).chain([Constraint::Min(10)]);
    let table = Table::new(rows, widths).header(Row::new(header).style(text::bold())).column_spacing(1).block(block);
    frame.render_widget(table, area);
}
