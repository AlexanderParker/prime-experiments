//! The Review tab: browse the data files, sort their rows, check a formula against the primes.

use std::path::{Path, PathBuf};

use ratatui::Frame;
use ratatui::crossterm::event::KeyCode;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::Line;
use ratatui::widgets::{Block, Paragraph, Row, Table, Wrap};

use super::text;
use crate::genetic::HyperParams;
use crate::parse::parse_expression;
use crate::primes::MAX_INDEX;
use crate::review::{TestTable, test_expression};
use crate::store::{self, SEEDS_FILE};
use crate::value::Value;

/// Primes a formula is first checked against.
const FIRST_CHECK: usize = 30;

/// Rows Page Up and Page Down move.
const PAGE: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    Seeds,
    Tuning,
    Runs,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DataFile {
    pub path: PathBuf,
    pub name: String,
    pub kind: FileKind,
}

/// One row of a data file, whatever its kind.
#[derive(Clone, Debug, PartialEq)]
pub struct ReviewRow {
    /// Place in the file, from 1.
    pub position: usize,
    /// Where the row comes from: its place, its generation and individual, or its run.
    pub origin: String,
    pub fitness: f64,
    pub matches: usize,
    /// Not recorded for seeds.
    pub elapsed_seconds: Option<f64>,
    pub expression: String,
    /// The settings behind a tuning row.
    pub params: Option<HyperParams>,
    /// Marked in a best-loop log as the best run up to then.
    pub is_new_best: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortKey {
    FileOrder,
    /// Best (lowest) first.
    Fitness,
    /// Most first.
    Matches,
    /// Longest first.
    Time,
}

impl SortKey {
    fn next(self) -> SortKey {
        match self {
            SortKey::FileOrder => SortKey::Fitness,
            SortKey::Fitness => SortKey::Matches,
            SortKey::Matches => SortKey::Time,
            SortKey::Time => SortKey::FileOrder,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SortKey::FileOrder => "file order",
            SortKey::Fitness => "fitness",
            SortKey::Matches => "matches",
            SortKey::Time => "time",
        }
    }
}

/// Which list the arrow keys move in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
    Files,
    Rows,
}

/// One formula, checked against the primes.
#[derive(Clone, Debug, PartialEq)]
pub struct Detail {
    pub row: ReviewRow,
    /// The file the row is from.
    pub source: String,
    /// Primes checked.
    pub count: usize,
    /// The check, or why the row's text is not a formula.
    pub table: Result<TestTable, String>,
    /// The table row under the cursor.
    pub cursor: usize,
}

impl Detail {
    fn open(row: ReviewRow, source: String) -> Detail {
        let mut detail = Detail { row, source, count: FIRST_CHECK, table: Err(String::new()), cursor: 0 };
        detail.check();
        detail
    }

    fn check(&mut self) {
        self.table = if self.row.expression.is_empty() {
            Err("This row has no formula.".to_string())
        } else {
            parse_expression(&self.row.expression)
                .map(|node| test_expression(&node, self.count))
                .map_err(|error| format!("This row cannot be read as a formula: {error}"))
        };
        self.cursor = self.cursor.min(self.last_row());
    }

    fn last_row(&self) -> usize {
        self.table.as_ref().map_or(0, |table| table.rows.len().saturating_sub(1))
    }

    fn set_count(&mut self, count: usize) {
        self.count = count.clamp(1, MAX_INDEX);
        self.check();
    }
}

pub struct ReviewTab {
    pub files: Vec<DataFile>,
    /// Index of the file on show.
    pub file_index: usize,
    /// The rows of that file, in the chosen order.
    pub rows: Vec<ReviewRow>,
    /// Index of the row under the cursor.
    pub row_index: usize,
    pub sort: SortKey,
    pub focus: Focus,
    /// The formula view, when open.
    pub detail: Option<Detail>,
    /// Why the file on show could not be read.
    pub error: Option<String>,
}

impl Default for ReviewTab {
    fn default() -> ReviewTab {
        ReviewTab {
            files: Vec::new(),
            file_index: 0,
            rows: Vec::new(),
            row_index: 0,
            sort: SortKey::FileOrder,
            focus: Focus::Files,
            detail: None,
            error: None,
        }
    }
}

/// The data files of a folder: seeds, then tuning logs, then best-loop logs, newest first.
fn list_files(data_dir: &Path) -> Vec<DataFile> {
    let mut files = Vec::new();
    let mut add = |paths: Vec<PathBuf>, kind| {
        files.extend(paths.into_iter().map(|path| DataFile { name: text::file_name(&path), path, kind }));
    };
    let seeds = data_dir.join(SEEDS_FILE);
    if seeds.is_file() {
        add(vec![seeds], FileKind::Seeds);
    }
    add(store::find_tuning_files(data_dir).unwrap_or_default(), FileKind::Tuning);
    add(store::find_run_files(data_dir).unwrap_or_default(), FileKind::Runs);
    files
}

fn read_rows(file: &DataFile) -> store::Result<Vec<ReviewRow>> {
    let rows = match file.kind {
        FileKind::Seeds => store::load_seeds(&file.path)?
            .into_iter()
            .enumerate()
            .map(|(index, seed)| ReviewRow {
                position: index + 1,
                origin: format!("{}", index + 1),
                fitness: seed.fitness,
                matches: seed.matches,
                elapsed_seconds: None,
                expression: seed.expression,
                params: None,
                is_new_best: false,
            })
            .collect(),
        FileKind::Tuning => store::load_tuning(&file.path)?
            .into_iter()
            .enumerate()
            .map(|(index, row)| ReviewRow {
                position: index + 1,
                origin: format!("gen {} #{}", row.generation, row.individual),
                fitness: row.fitness,
                matches: row.matches,
                elapsed_seconds: Some(row.elapsed_seconds),
                expression: row.expression,
                params: Some(row.params),
                is_new_best: false,
            })
            .collect(),
        FileKind::Runs => store::load_runs(&file.path)?
            .into_iter()
            .enumerate()
            .map(|(index, row)| ReviewRow {
                position: index + 1,
                origin: format!("run {}", row.run),
                fitness: row.fitness,
                matches: row.matches,
                elapsed_seconds: Some(row.elapsed_seconds),
                expression: row.expression,
                params: None,
                is_new_best: row.is_new_best,
            })
            .collect(),
    };
    Ok(rows)
}

impl ReviewTab {
    /// Look at the data folder again, staying on the same file and row where they still exist.
    pub(super) fn reload(&mut self, data_dir: &Path) {
        let shown = self.files.get(self.file_index).map(|file| file.path.clone());
        self.files = list_files(data_dir);
        let found = shown.and_then(|path| self.files.iter().position(|file| file.path == path));
        self.file_index = found.unwrap_or(0);
        let row = if found.is_some() { self.row_index } else { 0 };
        self.load_rows();
        self.row_index = row.min(self.rows.len().saturating_sub(1));
    }

    /// Read the file on show.
    fn load_rows(&mut self) {
        self.rows.clear();
        self.error = None;
        self.row_index = 0;
        if let Some(file) = self.files.get(self.file_index) {
            match read_rows(file) {
                Ok(rows) => self.rows = rows,
                Err(error) => self.error = Some(error.message),
            }
        }
        self.sort_rows();
    }

    fn sort_rows(&mut self) {
        // Sorts are stable, so equal rows stay in file order.
        self.rows.sort_by_key(|row| row.position);
        match self.sort {
            SortKey::FileOrder => {}
            SortKey::Fitness => self.rows.sort_by(|a, b| a.fitness.total_cmp(&b.fitness)),
            SortKey::Matches => self.rows.sort_by(|a, b| b.matches.cmp(&a.matches)),
            SortKey::Time => {
                self.rows.sort_by(|a, b| b.elapsed_seconds.unwrap_or(0.0).total_cmp(&a.elapsed_seconds.unwrap_or(0.0)));
            }
        }
    }

    fn select_file(&mut self, index: usize) {
        if index != self.file_index && index < self.files.len() {
            self.file_index = index;
            self.load_rows();
        }
    }

    /// Keys while the formula view is open. False when the key is not for it.
    pub(super) fn on_detail_key(&mut self, code: KeyCode) -> bool {
        let Some(detail) = &mut self.detail else { return false };
        let last = detail.last_row();
        match code {
            KeyCode::Esc | KeyCode::Left | KeyCode::Backspace => self.detail = None,
            KeyCode::Char('+') | KeyCode::Char('=') => detail.set_count(detail.count.saturating_mul(2)),
            KeyCode::Char('-') => detail.set_count(detail.count / 2),
            KeyCode::Up => detail.cursor = detail.cursor.saturating_sub(1),
            KeyCode::Down => detail.cursor = (detail.cursor + 1).min(last),
            KeyCode::PageUp => detail.cursor = detail.cursor.saturating_sub(PAGE),
            KeyCode::PageDown => detail.cursor = (detail.cursor + PAGE).min(last),
            KeyCode::Home => detail.cursor = 0,
            KeyCode::End => detail.cursor = last,
            KeyCode::Enter => {}
            _ => return false,
        }
        true
    }

    /// Keys while the lists are on show.
    pub(super) fn on_key(&mut self, code: KeyCode, data_dir: &Path) {
        match code {
            KeyCode::F(5) | KeyCode::Char('r') => self.reload(data_dir),
            KeyCode::Char('o') => {
                self.sort = self.sort.next();
                self.sort_rows();
                self.row_index = 0;
            }
            KeyCode::Right => self.focus = Focus::Rows,
            KeyCode::Left | KeyCode::Esc => self.focus = Focus::Files,
            KeyCode::Enter if self.focus == Focus::Files => self.focus = Focus::Rows,
            KeyCode::Enter => {
                if let (Some(row), Some(file)) = (self.rows.get(self.row_index), self.files.get(self.file_index)) {
                    self.detail = Some(Detail::open(row.clone(), file.name.clone()));
                }
            }
            code => {
                let (index, len) = match self.focus {
                    Focus::Files => (self.file_index, self.files.len()),
                    Focus::Rows => (self.row_index, self.rows.len()),
                };
                let last = len.saturating_sub(1);
                let moved = match code {
                    KeyCode::Up => index.saturating_sub(1),
                    KeyCode::Down => (index + 1).min(last),
                    KeyCode::PageUp => index.saturating_sub(PAGE),
                    KeyCode::PageDown => (index + PAGE).min(last),
                    KeyCode::Home => 0,
                    KeyCode::End => last,
                    _ => return,
                };
                match self.focus {
                    Focus::Files => self.select_file(moved),
                    Focus::Rows => self.row_index = moved,
                }
            }
        }
    }
}

pub(super) fn draw(frame: &mut Frame, area: Rect, tab: &ReviewTab, data_dir: &Path) {
    if let Some(detail) = &tab.detail {
        draw_detail(frame, area, detail);
        return;
    }
    if tab.files.is_empty() {
        let message =
            format!("No data files in {} yet. Run tuning (tab 1) to make some, then press F5.", data_dir.display());
        let panel = Paragraph::new(Line::styled(message, text::warning()))
            .wrap(Wrap { trim: false })
            .block(Block::bordered().title(" Review "));
        frame.render_widget(panel, area);
        return;
    }
    let [files, rows] = if area.width >= text::WIDE {
        let longest = tab.files.iter().map(|file| file.name.len()).max().unwrap_or(0);
        let width = u16::try_from(longest + 4).unwrap_or(u16::MAX).min(area.width / 2);
        Layout::horizontal([Constraint::Length(width), Constraint::Min(0)]).areas(area)
    } else {
        let height = u16::try_from(tab.files.len() + 2).unwrap_or(u16::MAX).min(7).min(area.height / 2);
        Layout::vertical([Constraint::Length(height), Constraint::Min(0)]).areas(area)
    };
    draw_files(frame, files, tab);
    draw_rows(frame, rows, tab);
}

fn focus_border(focused: bool) -> Style {
    if focused { text::accent() } else { Style::default() }
}

fn draw_files(frame: &mut Frame, area: Rect, tab: &ReviewTab) {
    let focused = tab.focus == Focus::Files;
    let height = usize::from(area.height.saturating_sub(2));
    let lines: Vec<Line> = text::window(tab.file_index, tab.files.len(), height)
        .map(|index| {
            let style = match (index == tab.file_index, focused) {
                (true, true) => text::highlight(),
                (true, false) => text::bold(),
                _ => Style::default(),
            };
            Line::styled(tab.files[index].name.clone(), style)
        })
        .collect();
    let block = Block::bordered().title(" Files ").border_style(focus_border(focused));
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn draw_rows(frame: &mut Frame, area: Rect, tab: &ReviewTab) {
    let focused = tab.focus == Focus::Rows;
    let Some(file) = tab.files.get(tab.file_index) else { return };
    let title = format!(" {}: {} rows, sorted by {} ", file.name, tab.rows.len(), tab.sort.name());
    let block = Block::bordered().title(title).border_style(focus_border(focused));
    if let Some(error) = &tab.error {
        let lines = vec![Line::styled("This file cannot be read:", text::bad()), Line::raw(error.clone())];
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }).block(block), area);
        return;
    }

    // Two border lines and the header.
    let height = usize::from(area.height.saturating_sub(3));
    let kind = file.kind;
    let rows = text::window(tab.row_index, tab.rows.len(), height).map(|index| {
        let row = &tab.rows[index];
        let mut cells = vec![row.origin.clone(), text::fitness(row.fitness), row.matches.to_string()];
        if kind != FileKind::Seeds {
            cells.push(row.elapsed_seconds.map(text::seconds).unwrap_or_default());
        }
        match (kind, &row.params) {
            (FileKind::Tuning, Some(params)) => {
                cells.push(params.population_size.to_string());
                cells.push(params.generations.to_string());
                cells.push(params.max_depth.to_string());
            }
            (FileKind::Runs, _) => cells.push(if row.is_new_best { "best" } else { "" }.to_string()),
            _ => {}
        }
        cells.push(row.expression.clone());
        let style = match (index == tab.row_index, focused) {
            (true, true) => text::highlight(),
            (true, false) => text::bold(),
            _ if row.is_new_best => text::good(),
            _ => Style::default(),
        };
        Row::new(cells).style(style)
    });
    let (header, widths): (Vec<&str>, Vec<u16>) = match kind {
        FileKind::Seeds => (vec!["row", "fitness", "match", "formula"], vec![7, 10, 5]),
        FileKind::Tuning => {
            (vec!["row", "fitness", "match", "time", "pop", "gens", "depth", "formula"], vec![12, 10, 5, 9, 5, 6, 5])
        }
        FileKind::Runs => (vec!["row", "fitness", "match", "time", "best", "formula"], vec![10, 10, 5, 9, 4]),
    };
    let widths = widths.into_iter().map(Constraint::Length).chain([Constraint::Min(10)]);
    let table = Table::new(rows, widths).header(Row::new(header).style(text::bold())).column_spacing(1).block(block);
    frame.render_widget(table, area);
}

fn draw_detail(frame: &mut Frame, area: Rect, detail: &Detail) {
    let row = &detail.row;
    let mut recorded = format!(
        "Recorded in {} ({}): fitness {}, matches {}",
        detail.source,
        row.origin,
        text::fitness(row.fitness),
        row.matches
    );
    if let Some(elapsed) = row.elapsed_seconds {
        recorded.push_str(&format!(", time {}", text::seconds(elapsed)));
    }
    if row.is_new_best {
        recorded.push_str(", best run up to then");
    }
    let mut lines = vec![Line::styled(row.expression.clone(), text::accent()), Line::raw(recorded)];
    if let Some(params) = &row.params {
        lines.extend(text::params_lines(params).map(Line::raw));
    }
    match &detail.table {
        Ok(table) => {
            let primes = if table.leading_matches == 1 { "prime" } else { "primes" };
            lines.push(Line::styled(
                format!(
                    "{} {primes} in a row from n = 1; {} of the first {} primes matched in all",
                    table.leading_matches,
                    table.total_matches,
                    table.rows.len()
                ),
                text::bold(),
            ));
        }
        Err(message) => lines.push(Line::styled(message.clone(), text::bad())),
    }

    // The formula may need several lines; the rest take one each.
    let inner_width = usize::from(area.width.saturating_sub(2)).max(1);
    let formula_lines = row.expression.len().div_ceil(inner_width).clamp(1, 6);
    let info_height = u16::try_from(formula_lines + lines.len() + 1).unwrap_or(u16::MAX);
    let [info, table_area] = Layout::vertical([Constraint::Length(info_height), Constraint::Min(0)]).areas(area);
    let panel = Paragraph::new(lines).wrap(Wrap { trim: false }).block(Block::bordered().title(" Formula "));
    frame.render_widget(panel, info);

    let Ok(table) = &detail.table else { return };
    let height = usize::from(table_area.height.saturating_sub(3));
    let rows = text::window(detail.cursor, table.rows.len(), height).map(|index| {
        let row = &table.rows[index];
        let matched = row.diff.as_ref().is_some_and(Value::is_zero);
        let style = match (index == detail.cursor, matched) {
            (true, _) => text::highlight(),
            (false, true) => text::good(),
            _ => Style::default(),
        };
        Row::new(vec![
            row.n.to_string(),
            row.result.as_ref().map_or_else(|| "no value".to_string(), text::value),
            row.expected.to_string(),
            row.diff.as_ref().map(text::value).unwrap_or_default(),
            row.is_prime.map_or("", |prime| if prime { "yes" } else { "no" }).to_string(),
            if matched { "match" } else { "" }.to_string(),
        ])
        .style(style)
    });
    let header = Row::new(["n", "result", "expected", "diff", "prime?", ""]).style(text::bold());
    let widths = [7, 24, 10, 24, 6, 5].map(Constraint::Length);
    let title = format!(" Against the first {} primes ", detail.count);
    frame.render_widget(
        Table::new(rows, widths).header(header).column_spacing(2).block(Block::bordered().title(title)),
        table_area,
    );
}
