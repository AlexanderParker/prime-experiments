//! The Best loop tab: settings from a tuning log, and the endless runs as they go.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::thread;

use ratatui::Frame;
use ratatui::crossterm::event::KeyCode;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Row, Table, Wrap};

use super::form::{Field, Form, FormOutcome};
use super::{RunState, Stopwatch, text};
use crate::best::{BestConfig, BestEvent, BestSummary, Hits, Split};
use crate::fitness::{HitRule, MAX_STOP_LIMIT};
use crate::genetic::HyperParams;
use crate::hyper::default_workers;
use crate::notify::EmailConfig;
use crate::store::{self, RunRow, SEEDS_FILE};

const TUNING_LOG: usize = 0;
const STOP_LIMIT: usize = 1;
const HIT_RULE: usize = 2;
const STALL_LIMIT: usize = 3;
const WORKERS: usize = 4;
const EMAIL: usize = 5;

/// The names the settings of the form are kept under from one session to the next, in the
/// order of the form.
const SAVED_AS: [&str; 6] =
    ["best.tuning_log", "best.stop_limit", "best.count_hits", "best.stall_limit", "best.workers", "best.email"];

/// Most generations a run may be given to change its best function.
const MAX_STALL_LIMIT: usize = 1_000_000;

/// Finished runs kept for the table of recent runs.
const RECENT_RUNS: usize = 200;

/// What one worker is doing.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkerRun {
    pub run: usize,
    /// The rule the run counts hits by.
    pub hit_rule: HitRule,
    pub split: Split,
    pub tier: &'static str,
    /// Seeds the run started from.
    pub seeded: usize,
    pub ga_generation: usize,
    pub ga_generations: usize,
    pub best_fitness: Option<f64>,
    pub best_matches: usize,
}

/// A finished run, and whether it put the formula it ended on into the seeds file.
#[derive(Clone, Debug, PartialEq)]
pub struct RecentRun {
    pub row: RunRow,
    /// The rule the run counted hits by.
    pub hit_rule: HitRule,
    pub seed_added: bool,
}

/// What a session has had of the runs that count hits by one rule.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RuleTotal {
    /// Runs that finished.
    pub runs: usize,
    /// Formulas they put into the seeds file, also those of runs still going.
    pub seeds: usize,
}

pub struct BestTab {
    pub form: Form,
    pub state: RunState,
    /// The log of the current or last session.
    pub csv_path: Option<PathBuf>,
    pub runs_completed: usize,
    /// The best run of the current or last session.
    pub best: Option<RunRow>,
    /// What each worker is on; `None` between runs.
    pub workers: Vec<Option<WorkerRun>>,
    /// Finished runs, newest first.
    pub recent: VecDeque<RecentRun>,
    /// Seeds in the seeds file; `None` when there is no file yet.
    pub seeds: Option<usize>,
    /// Formulas this session added to the seeds file.
    pub new_seeds: usize,
    /// The session's totals for each rule, in the order of [`HitRule::ALL`].
    pub by_rule: [RuleTotal; HitRule::ALL.len()],
    /// How the last email notice went.
    pub notice: Option<Result<String, String>>,
    tuning_files: Vec<PathBuf>,
    /// The best row of the chosen tuning log: its settings and its fitness there.
    tuned: Result<Option<(HyperParams, f64)>, String>,
    email: Result<Option<EmailConfig>, String>,
    /// True once the user has moved the tuning-log setting off the newest log. Until then the
    /// setting follows the newest, from one session to the next.
    log_picked: bool,
    /// True once the user has switched email off. It is kept apart from the form, whose field
    /// has nothing to choose from while the folder has no mail settings.
    email_off: bool,
    watch: Stopwatch,
}

impl Default for BestTab {
    fn default() -> BestTab {
        BestTab::new()
    }
}

impl BestTab {
    pub fn new() -> BestTab {
        let workers = default_workers();
        let cores = thread::available_parallelism().map_or(1, |count| count.get());
        BestTab {
            form: Form::new(vec![
                Field::choice("Tuning log", Vec::new(), 0),
                Field::number("Stop limit", BestConfig::DEFAULT_STOP_LIMIT, 1, MAX_STOP_LIMIT),
                Field::choice("Count hits", Hits::ALL.iter().map(|hits| hits.label().to_string()).collect(), 0),
                Field::number("Stall limit (0 = off)", BestConfig::DEFAULT_STALL_LIMIT, 0, MAX_STALL_LIMIT),
                Field::number("Workers", workers, 1, cores.max(workers)),
                Field::choice("Email", vec!["not configured".to_string()], 0),
            ]),
            state: RunState::Idle,
            csv_path: None,
            runs_completed: 0,
            best: None,
            workers: Vec::new(),
            recent: VecDeque::new(),
            seeds: None,
            new_seeds: 0,
            by_rule: Default::default(),
            notice: None,
            tuning_files: Vec::new(),
            tuned: Ok(None),
            email: Ok(None),
            log_picked: false,
            email_off: false,
            watch: Stopwatch::default(),
        }
    }

    /// Look at the data folder again: tuning logs, seeds, email settings. Writes nothing.
    pub(super) fn refresh(&mut self, data_dir: &Path) {
        let chosen = self.tuning_file().map(Path::to_path_buf);
        let listing = store::find_tuning_files(data_dir);
        let unreadable = listing.as_ref().err().map(|error| error.to_string());
        self.tuning_files = listing.unwrap_or_default();
        let index = chosen.and_then(|path| self.tuning_files.iter().position(|file| *file == path)).unwrap_or(0);
        let names = self.tuning_files.iter().map(|path| text::file_name(path)).collect();
        self.form.fields[TUNING_LOG] = Field::choice("Tuning log", names, index);
        self.load_tuned();
        if let Some(message) = unreadable {
            self.tuned = Err(message);
        }

        let seeds_path = data_dir.join(SEEDS_FILE);
        self.seeds =
            if seeds_path.exists() { store::load_seeds(&seeds_path).ok().map(|seeds| seeds.len()) } else { None };

        self.email = EmailConfig::load(data_dir);
        self.form.fields[EMAIL] = self.email_field();
    }

    /// The email setting, as the mail settings of the folder and the user's switch have it.
    fn email_field(&self) -> Field {
        let options = match &self.email {
            Ok(Some(config)) => vec![format!("on, to {}", config.recipient_email), "off".to_string()],
            Ok(None) => vec!["not configured".to_string()],
            Err(error) => vec![format!("not configured ({error})")],
        };
        Field::choice("Email", options, usize::from(self.email_off))
    }

    /// Give a key to the form, and bring what follows from a changed setting into line.
    pub(super) fn on_form_key(&mut self, code: KeyCode) -> FormOutcome {
        let outcome = self.form.on_key(code);
        match outcome {
            FormOutcome::Changed(TUNING_LOG) => {
                self.log_picked = self.form.choice(TUNING_LOG) != 0;
                self.load_tuned();
            }
            FormOutcome::Changed(EMAIL) => self.email_off = self.form.choice(EMAIL) == 1,
            _ => {}
        }
        outcome
    }

    /// The settings of the form, each under the name it is kept by. The tuning log is among
    /// them only when the user picked one; of email, only whether it is switched off.
    pub(super) fn saved(&self) -> Vec<(String, String)> {
        let saved = |(index, name): (usize, &&str)| {
            let value = match index {
                TUNING_LOG if !self.log_picked => None,
                EMAIL => Some(if self.email_off { "off" } else { "on" }.to_string()),
                _ => self.form.saved(index),
            };
            Some((name.to_string(), value?))
        };
        SAVED_AS.iter().enumerate().filter_map(saved).collect()
    }

    /// Take a setting kept from an earlier session. `None` when the name is not one of this
    /// tab's; otherwise whether the value was taken. The form has to have seen the data
    /// folder first ([`BestTab::refresh`]): a tuning log is taken only when it is still there.
    pub(super) fn restore(&mut self, name: &str, value: &str) -> Option<bool> {
        let index = SAVED_AS.iter().position(|saved_as| *saved_as == name)?;
        Some(match index {
            TUNING_LOG => {
                let taken = self.form.restore(TUNING_LOG, value);
                if taken {
                    self.log_picked = true;
                    self.load_tuned();
                }
                taken
            }
            EMAIL if value == "on" || value == "off" => {
                self.email_off = value == "off";
                self.form.fields[EMAIL] = self.email_field();
                true
            }
            EMAIL => false,
            _ => self.form.restore(index, value),
        })
    }

    /// Read the settings of the chosen tuning log.
    pub(super) fn load_tuned(&mut self) {
        self.tuned = match self.tuning_file() {
            Some(path) => store::load_tuning(path).map(|rows| store::best_params(&rows)).map_err(|error| error.message),
            None => Ok(None),
        };
    }

    /// The tuning log the settings come from.
    pub fn tuning_file(&self) -> Option<&Path> {
        self.tuning_files.get(self.form.choice(TUNING_LOG)).map(PathBuf::as_path)
    }

    /// True when a new best formula will be announced by email.
    pub fn email_enabled(&self) -> bool {
        matches!(self.email, Ok(Some(_))) && self.form.choice(EMAIL) == 0
    }

    /// The email settings to announce with, when email is on.
    pub(super) fn email_config(&self) -> Option<EmailConfig> {
        if self.email_enabled() { self.email.clone().ok().flatten() } else { None }
    }

    pub fn stop_limit(&self) -> usize {
        self.form.number(STOP_LIMIT)
    }

    pub fn worker_count(&self) -> usize {
        self.form.number(WORKERS)
    }

    /// Which matched primes the runs count: by one rule, or half the workers by each.
    pub fn hits(&self) -> Hits {
        Hits::ALL.get(self.form.choice(HIT_RULE)).copied().unwrap_or_default()
    }

    /// Generations a run may go without a new best function before it ends; `None` when the
    /// field is 0 and every run does all its generations.
    pub fn stall_limit(&self) -> Option<usize> {
        Some(self.form.number(STALL_LIMIT)).filter(|limit| *limit > 0)
    }

    /// A session with this many workers is starting.
    pub(super) fn begin(&mut self, workers: usize) {
        self.state = RunState::Running;
        self.csv_path = None;
        self.runs_completed = 0;
        self.best = None;
        self.workers = vec![None; workers];
        self.recent.clear();
        self.new_seeds = 0;
        self.by_rule = Default::default();
        self.notice = None;
        self.watch.start();
    }

    /// The session is over. Runs still going were dropped.
    pub(super) fn end(&mut self, result: Result<BestSummary, String>) {
        self.watch.stop();
        self.workers.iter_mut().for_each(|worker| *worker = None);
        self.state = match result {
            Ok(summary) => {
                self.csv_path = Some(summary.csv_path);
                RunState::Stopped
            }
            Err(message) => RunState::Failed(message),
        };
    }

    pub fn apply(&mut self, event: BestEvent) {
        match event {
            BestEvent::Started { csv_path, seeds } => {
                self.csv_path = Some(csv_path);
                self.seeds = Some(seeds);
            }
            BestEvent::RunStarted { worker, run, split, tier, seeded, total_seeds, hit_rule, .. } => {
                self.seeds = Some(total_seeds);
                let ga_generations =
                    self.tuned.as_ref().ok().and_then(|tuned| tuned.as_ref()).map_or(0, |tuned| tuned.0.generations);
                *self.worker(worker) = Some(WorkerRun {
                    run,
                    hit_rule,
                    split,
                    tier,
                    seeded,
                    ga_generation: 0,
                    ga_generations,
                    best_fitness: None,
                    best_matches: 0,
                });
            }
            BestEvent::RunProgress { worker, run, ga_generation, ga_generations, best_fitness, best_matches } => {
                if let Some(current) = self.worker(worker).as_mut().filter(|current| current.run == run) {
                    current.ga_generation = ga_generation;
                    current.ga_generations = ga_generations;
                    current.best_fitness = best_fitness;
                    current.best_matches = best_matches;
                }
            }
            // Every formula that goes into the seeds file is reported this way, also the one a
            // run adds at its end, so they are counted here and nowhere else.
            BestEvent::SeedAdded { hit_rule, total_seeds, .. } => {
                self.seeds = Some(total_seeds);
                self.new_seeds += 1;
                self.by_rule[hit_rule.index()].seeds += 1;
            }
            BestEvent::RunDone { worker, row, hit_rule, seed_added, total_seeds } => {
                *self.worker(worker) = None;
                self.runs_completed += 1;
                self.by_rule[hit_rule.index()].runs += 1;
                self.seeds = Some(total_seeds);
                // The lowest fitness, whether or not the run brought a new function.
                if row.fitness < self.best.as_ref().map_or(f64::INFINITY, |best| best.fitness) {
                    self.best = Some(row.clone());
                }
                self.recent.push_front(RecentRun { row, hit_rule, seed_added });
                self.recent.truncate(RECENT_RUNS);
            }
            BestEvent::Notified { run, result } => {
                self.notice = Some(match result {
                    Ok(()) => Ok(format!("email sent for run {run}")),
                    Err(error) => Err(format!("email for run {run} failed: {error}")),
                });
            }
            // The job's result, which follows, carries the same news.
            BestEvent::Finished { .. } => {}
        }
    }

    /// The slot of a worker (numbered from 1).
    fn worker(&mut self, worker: usize) -> &mut Option<WorkerRun> {
        let index = worker.saturating_sub(1);
        if self.workers.len() <= index {
            self.workers.resize(index + 1, None);
        }
        &mut self.workers[index]
    }
}

pub(super) fn draw(frame: &mut Frame, area: Rect, tab: &BestTab) {
    let [settings, run, tables] =
        Layout::vertical([Constraint::Length(11), Constraint::Length(8), Constraint::Min(4)]).areas(area);
    let [workers, recent] = if area.width >= text::WIDE {
        Layout::horizontal([Constraint::Length(68), Constraint::Min(0)]).areas(tables)
    } else {
        let height = u16::try_from(tab.workers.len() + 3).unwrap_or(u16::MAX).min(tables.height / 2);
        Layout::vertical([Constraint::Length(height), Constraint::Min(0)]).areas(tables)
    };

    let mut lines = tab.form.lines(!tab.state.is_active());
    lines.extend(tuned_lines(tab));
    frame.render_widget(Paragraph::new(lines).block(Block::bordered().title(" Settings ")), settings);
    let run_panel =
        Paragraph::new(run_lines(tab)).wrap(Wrap { trim: false }).block(Block::bordered().title(" Best loop "));
    frame.render_widget(run_panel, run);
    draw_workers(frame, workers, tab);
    draw_recent(frame, recent, tab);
}

fn tuned_lines(tab: &BestTab) -> Vec<Line<'static>> {
    match &tab.tuned {
        Err(error) => vec![Line::styled(format!("Cannot read the tuning log: {error}"), text::bad())],
        Ok(None) if tab.tuning_files.is_empty() => {
            vec![Line::styled("No tuning log in this folder yet. Run tuning first (tab 1).", text::warning())]
        }
        Ok(None) => vec![Line::styled("That tuning log has no rows.", text::warning())],
        Ok(Some((params, fitness))) => {
            let [first, second] = text::params_lines(params);
            let title = format!(
                "The loop runs with the best row of that log (log {} of {}, fitness {} in tuning):",
                tab.form.choice(TUNING_LOG) + 1,
                tab.tuning_files.len(),
                text::fitness(*fitness),
            );
            vec![Line::styled(title, text::dim()), Line::raw(first), Line::raw(second)]
        }
    }
}

fn run_lines(tab: &BestTab) -> Vec<Line<'static>> {
    let mut status = vec![Span::raw("Status: "), Span::styled(tab.state.label(), tab.state.style())];
    if let Some(elapsed) = tab.watch.elapsed() {
        status.push(Span::raw(format!("   Elapsed: {}", text::clock(elapsed))));
    }
    let seeds = match tab.seeds {
        Some(count) => count.to_string(),
        None => "none yet (built from the newest tuning log at the start)".to_string(),
    };
    let log = tab.csv_path.as_deref().map_or_else(|| "-".to_string(), text::file_name);
    let counts =
        format!("Runs done: {}   Added to seeds: {}   Seeds: {seeds}   Log: {log}", tab.runs_completed, tab.new_seeds);
    // Above the best formula, which can wrap over any number of lines.
    let by_rule: String = HitRule::ALL
        .iter()
        .map(|&rule| {
            let total = tab.by_rule[rule.index()];
            format!("   {} {}/{}", hits_in_a_word(rule), total.runs, total.seeds)
        })
        .collect();
    let by_rule = format!("By rule (runs done / seeds added):{by_rule}");
    let mut lines = vec![Line::from(status), Line::raw(counts), Line::raw(by_rule)];
    match &tab.best {
        Some(best) => {
            lines.push(Line::from(vec![
                Span::raw("Best fitness: "),
                Span::styled(text::fitness(best.fitness), text::good()),
                Span::raw(format!("   matches {}   run {}", best.matches, best.run)),
            ]));
            lines.push(Line::raw(format!("Formula: {}", best.expression)));
        }
        None => lines.push(Line::styled("Best fitness: -", text::dim())),
    }
    match &tab.notice {
        Some(Ok(message)) => lines.push(Line::styled(format!("Notice: {message}"), text::good())),
        Some(Err(message)) => lines.push(Line::styled(format!("Notice: {message}"), text::bad())),
        None => {}
    }
    lines
}

fn draw_workers(frame: &mut Frame, area: Rect, tab: &BestTab) {
    let rows = tab.workers.iter().enumerate().map(|(index, worker)| {
        let number = (index + 1).to_string();
        match worker {
            None => Row::new(vec![number, "-".to_string()]).style(text::dim()),
            Some(current) => {
                let start = match current.split {
                    Split::Fresh => "fresh".to_string(),
                    split => format!("{} {}", split.name(), current.tier),
                };
                Row::new(vec![
                    number,
                    current.run.to_string(),
                    hits_in_a_word(current.hit_rule).to_string(),
                    start,
                    current.seeded.to_string(),
                    text::percent(current.ga_generation, current.ga_generations),
                    current.best_fitness.map(text::fitness).unwrap_or_default(),
                    current.best_matches.to_string(),
                ])
            }
        }
    });
    let header =
        Row::new(["#", "run", "hits", "started from", "seeds", "done", "fitness", "match"]).style(text::bold());
    let widths = [3, 6, 5, 18, 5, 5, 10, 5].map(Constraint::Length);
    let table = Table::new(rows, widths).header(header).column_spacing(1).block(Block::bordered().title(" Workers "));
    frame.render_widget(table, area);
}

fn draw_recent(frame: &mut Frame, area: Rect, tab: &BestTab) {
    let block = Block::bordered().title(" Finished runs, newest first ");
    if tab.recent.is_empty() {
        let hint = if tab.state.is_active() { "No run has finished yet." } else { "Press s to start the loop." };
        frame.render_widget(Paragraph::new(Line::styled(hint, text::dim())).block(block), area);
        return;
    }
    let rows = tab.recent.iter().take(usize::from(area.height)).map(|recent| {
        let row = &recent.row;
        Row::new(vec![
            row.run.to_string(),
            hits_in_a_word(recent.hit_rule).to_string(),
            text::fitness(row.fitness),
            row.matches.to_string(),
            text::seconds(row.elapsed_seconds),
            if row.is_new_best { "best" } else { "" }.to_string(),
            if recent.seed_added { "new" } else { "" }.to_string(),
            row.expression.clone(),
        ])
        .style(if row.is_new_best { text::good() } else { Default::default() })
    });
    let header = Row::new(["run", "hits", "fitness", "match", "time", "best", "seed", "formula"]).style(text::bold());
    let widths = [6, 5, 10, 5, 9, 4, 4].map(Constraint::Length).into_iter().chain([Constraint::Min(10)]);
    frame.render_widget(Table::new(rows, widths).header(header).column_spacing(1).block(block), area);
}

/// The rule a run counts hits by, in the width of a table column. The fitness beside it is
/// to be read by that rule: a formula's scores by two rules are not the same number. `+c`:
/// closeness counts too.
fn hits_in_a_word(rule: HitRule) -> &'static str {
    match rule {
        HitRule::InARow => "row",
        HitRule::InARowClose => "row+c",
        HitRule::Anywhere => "any",
        HitRule::AnywhereClose => "any+c",
    }
}
