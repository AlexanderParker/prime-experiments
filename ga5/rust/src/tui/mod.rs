//! The terminal UI: three tabs over the tuning loop, the best loop and the data files.
//!
//! `App` holds all state and reacts to keys; `draw` paints it. The two loops run on their own
//! threads and report over channels, which `App::tick` empties.
//!
//! The settings of the two forms and of the memories are kept in the data folder
//! ([`SETTINGS_FILE`]): written whenever one changes, and taken up again when the app opens.

mod best_tab;
mod form;
mod job;
mod review_tab;
mod settings;
pub(crate) mod text;
mod tune_tab;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Tabs};
use ratatui::{DefaultTerminal, Frame};

pub use self::best_tab::{BestTab, RecentRun, WorkerRun};
pub use self::form::{Field, Form, FormOutcome};
use self::job::{Job, Update};
pub use self::review_tab::{DataFile, Detail, FileKind, Focus, ReviewRow, ReviewTab, SortKey};
pub use self::settings::SETTINGS_FILE;
pub use self::tune_tab::{Individual, IndividualStatus, TuneTab};
use crate::best::{self, BestConfig, BestEvent, BestSummary};
use crate::fitness::HitRule;
use crate::hyper::{self, SearchSpace, TuneEvent, TuneSummary};
use crate::notify::{Notifier, SmtpNotifier};
use crate::scores::ScoreCache;
use crate::values::ValueCache;

/// How long the screen waits for a key before it looks at the jobs again.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

const QUIT_QUESTION: &str = "Stop running jobs and quit? (y/n)";

/// The sizes the score memory steps through, in gigabytes of RAM. 0 is off.
pub const SCORE_MEMORY_SIZES_GB: [usize; 7] = [0, 1, 2, 4, 8, 16, 32];

/// The size the score memory starts at.
pub const DEFAULT_SCORE_MEMORY_GB: usize = 8;

/// The sizes of tree the memory of values is asked from step through, in nodes.
pub const VALUES_FROM_SIZES: [usize; 11] = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128];

/// The names the settings of the memories are kept under from one session to the next.
const SCORE_MEMORY_SETTING: &str = "memory.score_gb";
const VALUES_FROM_SETTING: &str = "memory.values_from_nodes";

/// The width the tab titles are given in the top line.
const TABS_WIDTH: u16 = 34;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Tune,
    Best,
    Review,
}

impl Tab {
    const ALL: [Tab; 3] = [Tab::Tune, Tab::Best, Tab::Review];

    fn index(self) -> usize {
        Tab::ALL.iter().position(|tab| *tab == self).unwrap_or(0)
    }

    /// The tab `steps` to the right, wrapping round.
    fn shifted(self, steps: usize) -> Tab {
        Tab::ALL[(self.index() + steps) % Tab::ALL.len()]
    }
}

/// The setting for which matched primes a score counts.
fn hit_rule_field() -> Field {
    Field::choice("Count hits", HitRule::ALL.iter().map(|rule| rule.label().to_string()).collect(), 0)
}

/// The rule chosen in the field `hit_rule_field` made, at this index of a form.
fn chosen_hit_rule(form: &Form, index: usize) -> HitRule {
    HitRule::ALL.get(form.choice(index)).copied().unwrap_or_default()
}

/// Where a job stands.
#[derive(Clone, Debug, PartialEq)]
pub enum RunState {
    Idle,
    Running,
    /// Asked to stop; its threads have yet to notice.
    Stopping,
    /// Ran to its end.
    Finished,
    /// Stopped on request.
    Stopped,
    Failed(String),
}

impl RunState {
    /// True while the job's threads are alive.
    pub fn is_active(&self) -> bool {
        matches!(self, RunState::Running | RunState::Stopping)
    }

    pub fn label(&self) -> String {
        match self {
            RunState::Idle => "idle".to_string(),
            RunState::Running => "running".to_string(),
            RunState::Stopping => "stopping".to_string(),
            RunState::Finished => "finished".to_string(),
            RunState::Stopped => "stopped".to_string(),
            RunState::Failed(message) => format!("failed: {message}"),
        }
    }

    fn style(&self) -> Style {
        match self {
            RunState::Idle | RunState::Stopped => Style::default(),
            RunState::Running | RunState::Finished => text::good(),
            RunState::Stopping => text::warning(),
            RunState::Failed(_) => text::bad(),
        }
    }
}

/// Times a job: counting from `start`, frozen by `stop`.
#[derive(Default)]
struct Stopwatch {
    started: Option<Instant>,
    total: Option<Duration>,
}

impl Stopwatch {
    fn start(&mut self) {
        self.started = Some(Instant::now());
        self.total = None;
    }

    fn stop(&mut self) {
        self.total = self.elapsed();
    }

    /// `None` before the first start.
    fn elapsed(&self) -> Option<Duration> {
        self.total.or_else(|| self.started.map(|started| started.elapsed()))
    }
}

pub struct App {
    /// The folder the data files are read from and written to.
    pub data_dir: PathBuf,
    pub tab: Tab,
    /// Set when the user has asked to leave; the caller ends its loop.
    pub should_quit: bool,
    pub tune: TuneTab,
    pub best: BestTab,
    pub review: ReviewTab,
    /// The values tuning draws settings from.
    pub tune_space: SearchSpace,
    /// Fixes the random streams of jobs started from here, for repeatable runs.
    pub random_seed: Option<u64>,
    /// A note for the bottom line; the next key clears it.
    pub message: Option<String>,
    /// The memory of scores that every job started from here shares: tuning and the best
    /// loop, and every run of both. `None` when it is switched off; each run then keeps its own.
    pub scores: Option<Arc<ScoreCache>>,
    /// The RAM that memory may grow to, in gigabytes; 0 when it is switched off.
    pub score_memory_gb: usize,
    /// The memory of what formulas' parts come to, shared in the same way. It is there
    /// whenever the memory of scores is, an eighth of its size beside it.
    pub values: Option<Arc<ValueCache>>,
    /// The fewest nodes of a tree that memory is asked for. It stays through a change of the
    /// memories' size and while they are off.
    pub values_from_nodes: usize,
    confirm_quit: bool,
    tune_job: Option<Job<TuneEvent, TuneSummary>>,
    best_job: Option<Job<BestEvent, BestSummary>>,
}

impl App {
    /// The app on a data folder, with the settings its last session there left.
    pub fn new(data_dir: PathBuf) -> App {
        let mut app = App {
            data_dir,
            tab: Tab::Tune,
            should_quit: false,
            tune: TuneTab::new(),
            best: BestTab::new(),
            review: ReviewTab::default(),
            tune_space: SearchSpace::default(),
            random_seed: None,
            message: None,
            scores: None,
            score_memory_gb: DEFAULT_SCORE_MEMORY_GB,
            values: None,
            values_from_nodes: ValueCache::ASKED_FROM_NODES,
            confirm_quit: false,
            tune_job: None,
            best_job: None,
        };
        // The Best tab's settings are choices among what the folder holds.
        app.best.refresh(&app.data_dir);
        app.restore_settings();
        app.set_score_memory(app.score_memory_gb);
        app
    }

    /// The settings that are kept from one session to the next, each under its name.
    fn settings(&self) -> Vec<(String, String)> {
        let mut settings = self.tune.saved();
        settings.extend(self.best.saved());
        settings.push((SCORE_MEMORY_SETTING.to_string(), self.score_memory_gb.to_string()));
        settings.push((VALUES_FROM_SETTING.to_string(), self.values_from_nodes.to_string()));
        settings
    }

    /// Keep the settings in the data folder for the next session.
    fn save_settings(&mut self) {
        if let Err(error) = settings::save(&self.data_dir, &self.settings()) {
            self.message = Some(format!("Cannot save the settings to {SETTINGS_FILE}: {error}"));
        }
    }

    /// Take up the settings the last session left in the data folder. One that cannot be
    /// taken (a number out of range, a tuning log that is gone, a name that is no setting)
    /// leaves its setting as it is and is named on the bottom line.
    fn restore_settings(&mut self) {
        let saved = match settings::load(&self.data_dir) {
            Ok(saved) => saved,
            Err(error) => {
                self.message = Some(format!("Cannot read {SETTINGS_FILE}: {error}. The settings are the defaults."));
                return;
            }
        };
        let mut left = Vec::new();
        for (name, value) in &saved {
            let taken = self
                .tune
                .restore(name, value)
                .or_else(|| self.best.restore(name, value))
                .or_else(|| self.restore_memory_setting(name, value));
            if taken != Some(true) {
                left.push(name.as_str());
            }
        }
        if !left.is_empty() {
            self.message = Some(format!("Saved settings not taken ({SETTINGS_FILE}): {}", left.join(", ")));
        }
    }

    /// Take a setting of the memories kept from an earlier session. `None` when the name is
    /// not one of them; otherwise whether the value is one the setting takes.
    fn restore_memory_setting(&mut self, name: &str, value: &str) -> Option<bool> {
        let number = value.parse::<usize>().ok();
        match name {
            SCORE_MEMORY_SETTING => Some(match number {
                Some(gigabytes) if SCORE_MEMORY_SIZES_GB.contains(&gigabytes) => {
                    self.score_memory_gb = gigabytes;
                    true
                }
                _ => false,
            }),
            VALUES_FROM_SETTING => Some(match number {
                Some(nodes) if nodes >= 2 => {
                    self.values_from_nodes = nodes;
                    true
                }
                _ => false,
            }),
            _ => None,
        }
    }

    /// Start a new, empty memory of scores of this many gigabytes, and a new, empty memory of
    /// values an eighth that size beside it; neither for 0. What was held so far goes with
    /// the old ones.
    pub fn set_score_memory(&mut self, gigabytes: usize) {
        let from = self.values_from_nodes;
        self.score_memory_gb = gigabytes;
        self.scores = (gigabytes > 0).then(|| Arc::new(ScoreCache::of_gigabytes(gigabytes)));
        self.values = (gigabytes > 0).then(|| Arc::new(ValueCache::of_bytes((gigabytes << 30) / 8).asked_from(from)));
    }

    /// Step the score memory to its next size. A running job holds the memory it started
    /// with, so the size stays while one runs.
    fn next_score_memory_size(&mut self) {
        if self.is_busy() {
            self.message = Some("Stop the running jobs to change the score memory.".to_string());
            return;
        }
        let sizes = SCORE_MEMORY_SIZES_GB;
        let at = sizes.iter().position(|size| *size == self.score_memory_gb).unwrap_or(0);
        self.set_score_memory(sizes[(at + 1) % sizes.len()]);
        self.save_settings();
    }

    /// Step the size of tree the memory of values is asked from to the next of
    /// [`VALUES_FROM_SIZES`], up or down; at either end it stays. The memory in use is told,
    /// so jobs that are running go on with the new size and with all the memory holds.
    fn step_values_from(&mut self, up: bool) {
        let Some(values) = &self.values else {
            self.message = Some("The memories are off. m switches them on.".to_string());
            return;
        };
        let now = self.values_from_nodes;
        let mut sizes = VALUES_FROM_SIZES.iter().copied();
        let next = if up { sizes.find(|size| *size > now) } else { sizes.rev().find(|size| *size < now) };
        let Some(next) = next else {
            return;
        };
        values.set_asked_from(next);
        self.values_from_nodes = next;
        self.save_settings();
    }

    /// True while a job's threads are alive.
    pub fn is_busy(&self) -> bool {
        self.tune_job.is_some() || self.best_job.is_some()
    }

    pub fn on_key(&mut self, key: KeyEvent) {
        if key.kind == KeyEventKind::Release {
            return;
        }
        self.message = None;
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.request_quit();
            return;
        }
        if self.confirm_quit {
            match key.code {
                KeyCode::Char('y' | 'Y') | KeyCode::Enter => {
                    self.stop_jobs();
                    self.should_quit = true;
                }
                KeyCode::Char('n' | 'N') | KeyCode::Esc => self.confirm_quit = false,
                _ => {}
            }
            return;
        }
        // While a number is being typed every key belongs to the form.
        let editing = match self.tab {
            Tab::Tune => self.tune.form.is_editing(),
            Tab::Best => self.best.form.is_editing(),
            Tab::Review => false,
        };
        if !editing {
            if self.tab == Tab::Review && self.review.on_detail_key(key.code) {
                return;
            }
            match key.code {
                KeyCode::Char('q') => return self.request_quit(),
                KeyCode::Char('m') => return self.next_score_memory_size(),
                KeyCode::Char('v') => return self.step_values_from(false),
                KeyCode::Char('V') => return self.step_values_from(true),
                KeyCode::Char('1') => return self.show(Tab::Tune),
                KeyCode::Char('2') => return self.show(Tab::Best),
                KeyCode::Char('3') => return self.show(Tab::Review),
                KeyCode::Tab => return self.show(self.tab.shifted(1)),
                KeyCode::BackTab => return self.show(self.tab.shifted(Tab::ALL.len() - 1)),
                _ => {}
            }
        }
        match self.tab {
            Tab::Tune => self.on_tune_key(key.code),
            Tab::Best => self.on_best_key(key.code),
            Tab::Review => self.review.on_key(key.code, &self.data_dir),
        }
    }

    fn request_quit(&mut self) {
        if self.is_busy() {
            self.confirm_quit = true;
        } else {
            self.should_quit = true;
        }
    }

    /// Switch to a tab, reading what it shows from the data folder afresh.
    fn show(&mut self, tab: Tab) {
        self.tab = tab;
        match tab {
            Tab::Tune => {}
            Tab::Best if self.best.state.is_active() => {}
            Tab::Best => self.best.refresh(&self.data_dir),
            Tab::Review => self.review.reload(&self.data_dir),
        }
    }

    fn on_tune_key(&mut self, code: KeyCode) {
        if self.tune.form.is_editing() {
            let outcome = self.tune.form.on_key(code);
            return self.after_form_key(outcome);
        }
        match code {
            KeyCode::Char('s') => match self.tune.state {
                RunState::Running => self.stop_tuning(),
                RunState::Stopping => {}
                _ => self.start_tuning(),
            },
            KeyCode::PageDown => self.tune.scroll_down(),
            KeyCode::PageUp => self.tune.scroll_up(),
            // Settings in use by a running job stay as they are.
            code if !self.tune.state.is_active() => {
                let outcome = self.tune.form.on_key(code);
                self.after_form_key(outcome);
            }
            _ => {}
        }
    }

    fn on_best_key(&mut self, code: KeyCode) {
        if self.best.form.is_editing() {
            let outcome = self.best.on_form_key(code);
            return self.after_form_key(outcome);
        }
        match code {
            KeyCode::Char('s') => match self.best.state {
                RunState::Running => self.stop_best_loop(),
                RunState::Stopping => {}
                _ => self.start_best_loop(),
            },
            code if !self.best.state.is_active() => {
                let outcome = self.best.on_form_key(code);
                self.after_form_key(outcome);
            }
            _ => {}
        }
    }

    /// A form has taken a key: keep a changed setting for the next session, or show why a
    /// typed value was turned down.
    fn after_form_key(&mut self, outcome: FormOutcome) {
        match outcome {
            FormOutcome::Changed(_) => self.save_settings(),
            FormOutcome::Refused(reason) => self.message = Some(reason),
            FormOutcome::Handled | FormOutcome::Ignored => {}
        }
    }

    fn start_tuning(&mut self) {
        let mut config = self.tune.config(&self.tune_space, self.random_seed);
        config.scores = self.scores.clone();
        config.values = self.values.clone();
        let data_dir = self.data_dir.clone();
        self.tune.begin(&config);
        let job = Job::spawn("tuning", move |cancel, emit| hyper::run_tuning(&config, &data_dir, cancel, emit));
        match job {
            Ok(job) => self.tune_job = Some(job),
            Err(error) => self.tune.end(Err(format!("cannot start a thread: {error}"))),
        }
    }

    fn stop_tuning(&mut self) {
        if let Some(job) = &self.tune_job {
            job.stop();
            self.tune.state = RunState::Stopping;
        }
    }

    fn start_best_loop(&mut self) {
        let Some(tuning_file) = self.best.tuning_file().map(Path::to_path_buf) else {
            self.message = Some("No tuning log to take settings from. Run tuning first (tab 1).".to_string());
            return;
        };
        let (stop_limit, workers, seed) = (self.best.stop_limit(), self.best.worker_count(), self.random_seed);
        let (hits, stall_limit) = (self.best.hits(), self.best.stall_limit());
        let email = self.best.email_config();
        let (scores, values) = (self.scores.clone(), self.values.clone());
        let data_dir = self.data_dir.clone();
        self.best.begin(workers);
        let job = Job::spawn("best-loop", move |cancel, emit| {
            let prepared = best::prepare(&data_dir, Some(&tuning_file))?;
            let params = prepared.params;
            let config = BestConfig { params, stop_limit, hits, stall_limit, workers, seed, scores, values };
            let notifier = email.map(SmtpNotifier::new);
            let notifier = notifier.as_ref().map(|notifier| notifier as &dyn Notifier);
            best::run_best_loop(&config, &data_dir, notifier, cancel, emit)
        });
        match job {
            Ok(job) => self.best_job = Some(job),
            Err(error) => self.best.end(Err(format!("cannot start a thread: {error}"))),
        }
    }

    fn stop_best_loop(&mut self) {
        if let Some(job) = &self.best_job {
            job.stop();
            self.best.state = RunState::Stopping;
        }
    }

    /// Ask every running job to stop.
    pub fn stop_jobs(&mut self) {
        self.stop_tuning();
        self.stop_best_loop();
    }

    /// Take in what the jobs have reported since the last call.
    pub fn tick(&mut self) {
        let mut tuning_ended = false;
        if let Some(job) = &mut self.tune_job {
            while let Some(update) = job.poll() {
                match update {
                    Update::Event(event) => self.tune.apply(event),
                    Update::Ended(result) => {
                        self.tune.end(result);
                        tuning_ended = true;
                        break;
                    }
                }
            }
        }
        if tuning_ended {
            if let Some(job) = self.tune_job.take() {
                job.join();
            }
            // There is a new tuning log for the best loop to take settings from.
            if self.tab == Tab::Best && !self.best.state.is_active() {
                self.best.refresh(&self.data_dir);
            }
        }

        let mut best_ended = false;
        if let Some(job) = &mut self.best_job {
            while let Some(update) = job.poll() {
                match update {
                    Update::Event(event) => self.best.apply(event),
                    Update::Ended(result) => {
                        self.best.end(result);
                        best_ended = true;
                        break;
                    }
                }
            }
        }
        if best_ended && let Some(job) = self.best_job.take() {
            job.join();
        }
    }

    /// Stop every job and wait until its threads are gone.
    pub fn shutdown(&mut self) {
        self.stop_jobs();
        while self.is_busy() {
            self.tick();
            thread::sleep(Duration::from_millis(10));
        }
    }
}

pub fn draw(frame: &mut Frame, app: &App) {
    let [header, body, footer] =
        Layout::vertical([Constraint::Length(1), Constraint::Min(0), Constraint::Length(1)]).areas(frame.area());
    draw_header(frame, header, app);
    match app.tab {
        Tab::Tune => tune_tab::draw(frame, body, &app.tune),
        Tab::Best => best_tab::draw(frame, body, &app.best),
        Tab::Review => review_tab::draw(frame, body, &app.review, &app.data_dir),
    }
    draw_footer(frame, footer, app);
    if app.confirm_quit {
        draw_quit_question(frame, frame.area());
    }
}

fn draw_header(frame: &mut Frame, area: Rect, app: &App) {
    let mut jobs = vec![
        Span::raw("tuning "),
        Span::styled(short_state(&app.tune.state), app.tune.state.style()),
        Span::raw("   best loop "),
        Span::styled(short_state(&app.best.state), app.best.state.style()),
        Span::raw(" "),
    ];
    // The tabs and the states of the jobs come first; the memories get the room that is
    // left, with what they hold when that fits too.
    let gap = "   ";
    let taken = usize::from(TABS_WIDTH) + jobs.iter().map(Span::width).sum::<usize>() + gap.len();
    let room = usize::from(area.width).saturating_sub(taken);
    if let Some(memory) = memory_texts(app).into_iter().find(|text| text.chars().count() <= room) {
        jobs.splice(0..0, [Span::raw(memory), Span::raw(gap)]);
    }
    let right = Line::from(jobs);
    let right_width = u16::try_from(right.width()).unwrap_or(u16::MAX);
    let [tabs, states] = Layout::horizontal([Constraint::Min(TABS_WIDTH), Constraint::Length(right_width)]).areas(area);
    let titles = ["1 Tune", "2 Best loop", "3 Review"];
    frame.render_widget(Tabs::new(titles).select(app.tab.index()).highlight_style(text::highlight()), tabs);
    frame.render_widget(Paragraph::new(right), states);
}

/// The memories in words, each with the keys that set it: first with what both hold, then
/// with how much of what they were asked for they had, then their settings alone, then the
/// size alone, for narrower and narrower screens.
fn memory_texts(app: &App) -> Vec<String> {
    let Some(scores) = &app.scores else {
        return vec!["m Score memory off".to_string()];
    };
    let size = format!("m Score memory {} GB", app.score_memory_gb);
    let tally = scores.tally();
    let reused = usize::try_from(tally.reused).unwrap_or(usize::MAX);
    let scored = reused.saturating_add(usize::try_from(tally.fresh).unwrap_or(usize::MAX));
    let (scores, scores_short) = if scored == 0 {
        (format!("{size}: empty"), format!("{size}: empty"))
    } else {
        let reused = text::percent(reused, scored);
        (format!("{size}: {} held, {reused} reused", text::count(tally.held)), format!("{size}: {reused} reused"))
    };
    let Some(values) = &app.values else {
        return vec![scores, size];
    };
    let from = format!("v/V Values from {} nodes", values.asked_from_nodes());
    let tally = values.tally();
    let (values, values_short) = if tally.asked == 0 && tally.held == 0 {
        (format!("{from}: empty"), format!("{from}: empty"))
    } else {
        // The two counts are read one after the other while jobs add to them.
        let asked = usize::try_from(tally.asked).unwrap_or(usize::MAX);
        let found = text::percent(usize::try_from(tally.found).unwrap_or(usize::MAX).min(asked), asked);
        (format!("{from}: {} held, {found} found", text::count(tally.held)), format!("{from}: {found} found"))
    };
    vec![format!("{scores}   {values}"), format!("{scores_short}   {values_short}"), format!("{size}   {from}"), size]
}

/// A job's state in one word.
fn short_state(state: &RunState) -> String {
    match state {
        RunState::Failed(_) => "failed".to_string(),
        other => other.label(),
    }
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &App) {
    let line = match &app.message {
        Some(message) => Line::styled(format!(" {message}"), text::bad()),
        None => Line::styled(format!(" {}", key_help(app)), text::dim()),
    };
    // The keys come first; the data folder gets the room that is left.
    let room = usize::from(area.width).saturating_sub(line.width() + 3);
    let folder = text::tail(&app.data_dir.display().to_string(), room);
    let folder_width = u16::try_from(folder.chars().count() + 1).unwrap_or(u16::MAX);
    let [left, right] = Layout::horizontal([Constraint::Min(0), Constraint::Length(folder_width)]).areas(area);
    frame.render_widget(Paragraph::new(line), left);
    frame.render_widget(Paragraph::new(Line::styled(folder, text::dim())), right);
}

fn key_help(app: &App) -> &'static str {
    match app.tab {
        Tab::Tune if app.tune.form.is_editing() => "type a number   Enter keep   Esc abandon",
        Tab::Best if app.best.form.is_editing() => "type a number   Enter keep   Esc abandon",
        Tab::Tune if app.tune.state.is_active() => "s stop   PgUp/PgDn scroll   1-3/Tab tabs   q quit",
        Tab::Tune => "Up/Down select   Enter edit or next choice   s start   PgUp/PgDn scroll   1-3/Tab tabs   q quit",
        Tab::Best if app.best.state.is_active() => "s stop   1-3/Tab tabs   q quit",
        Tab::Best => "Up/Down select   Enter edit or next choice   s start   1-3/Tab tabs   q quit",
        Tab::Review if app.review.detail.is_some() => "Up/Down scroll   + - more or fewer primes   Esc back   q quit",
        Tab::Review => {
            "Up/Down move   Left/Right files or rows   Enter open   o sort   F5 reload   1-3/Tab tabs   q quit"
        }
    }
}

fn draw_quit_question(frame: &mut Frame, area: Rect) {
    let width = u16::try_from(QUIT_QUESTION.len() + 4).unwrap_or(u16::MAX).min(area.width);
    let height = 3.min(area.height);
    let popup = Rect { x: area.x + (area.width - width) / 2, y: area.y + (area.height - height) / 2, width, height };
    frame.render_widget(Clear, popup);
    let question =
        Paragraph::new(Line::raw(QUIT_QUESTION).centered()).block(Block::bordered().border_style(text::warning()));
    frame.render_widget(question, popup);
}

/// Run the UI on the terminal until the user quits.
pub fn run(data_dir: PathBuf) -> io::Result<()> {
    let mut terminal = ratatui::try_init()?;
    keep_job_panics_off_the_screen();
    let mut app = App::new(data_dir);
    let result = event_loop(&mut terminal, &mut app);
    // Show the jobs winding down rather than a frozen screen.
    app.stop_jobs();
    let _ = terminal.draw(|frame| draw(frame, &app));
    app.shutdown();
    ratatui::restore();
    result
}

/// A panic on a job's thread ends that job with an error, which its tab shows. The usual
/// panic report would leave the UI's screen and print over it, so it is kept for panics on
/// this thread, the one that draws.
fn keep_job_panics_off_the_screen() {
    let ui_thread = thread::current().id();
    // The hook the terminal set-up installed: it restores the terminal, then reports.
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if thread::current().id() == ui_thread {
            report(info);
        }
    }));
}

fn event_loop(terminal: &mut DefaultTerminal, app: &mut App) -> io::Result<()> {
    while !app.should_quit {
        terminal.draw(|frame| draw(frame, app))?;
        if event::poll(POLL_INTERVAL)? {
            // Take every waiting key before drawing again.
            loop {
                if let Event::Key(key) = event::read()? {
                    app.on_key(key);
                }
                if !event::poll(Duration::ZERO)? {
                    break;
                }
            }
        }
        app.tick();
    }
    Ok(())
}
