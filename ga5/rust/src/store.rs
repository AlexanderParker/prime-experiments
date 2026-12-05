//! The CSV files: `seeds.csv`, `hyperparameter_evolution_<time>.csv`, `infinite_runs_<time>.csv`.
//!
//! Names, columns, line endings and number formats match what the Python scripts write, so
//! either program reads the other's files.

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use chrono::{DateTime, Local};
use csv::StringRecord;

use crate::genetic::HyperParams;
use crate::pyfmt::{bool_repr, float_repr};

pub const SEEDS_FILE: &str = "seeds.csv";
pub const SEED_HEADER: &str = "fitness,matches,expression";
pub const TUNING_PREFIX: &str = "hyperparameter_evolution_";
pub const TUNING_HEADER: &str = "generation,individual,population_size,generations,max_depth,keep_pct,crossover_pct,random_pct,match_weight_factor,mutation_rate,prune_rate,duplicate_mutate_rate,fitness,matches,elapsed_time_seconds,expression";
pub const RUN_PREFIX: &str = "infinite_runs_";
pub const RUN_HEADER: &str = "run,fitness,matches,elapsed_time_seconds,expression,is_new_best";

/// What `best.py` runs with when a tuning log has no duplicate-rate column.
const DEFAULT_DUPLICATE_MUTATE_RATE: f64 = 0.15;

#[derive(Debug)]
pub struct StoreError {
    pub path: PathBuf,
    pub message: String,
}

impl StoreError {
    fn new(path: &Path, message: impl fmt::Display) -> StoreError {
        StoreError { path: path.to_path_buf(), message: message.to_string() }
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path.display(), self.message)
    }
}

impl std::error::Error for StoreError {}

pub type Result<T> = std::result::Result<T, StoreError>;

/// A formula worth starting a run from.
#[derive(Clone, Debug, PartialEq)]
pub struct Seed {
    pub fitness: f64,
    pub matches: usize,
    pub expression: String,
}

/// One evaluated hyperparameter set from a tuning log.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningRow {
    pub generation: usize,
    pub individual: usize,
    pub params: HyperParams,
    pub fitness: f64,
    pub matches: usize,
    pub elapsed_seconds: f64,
    pub expression: String,
}

/// One run of the best loop.
#[derive(Clone, Debug, PartialEq)]
pub struct RunRow {
    pub run: usize,
    pub fitness: f64,
    pub matches: usize,
    pub elapsed_seconds: f64,
    pub expression: String,
    pub is_new_best: bool,
}

// --- reading --------------------------------------------------------------------------

/// A CSV file read by column name.
struct Table {
    path: PathBuf,
    headers: StringRecord,
    /// Each record with its line in the file.
    records: Vec<(u64, StringRecord)>,
}

impl Table {
    fn read(path: &Path) -> Result<Table> {
        let mut reader = csv::Reader::from_path(path).map_err(|e| StoreError::new(path, e))?;
        let headers = reader.headers().map_err(|e| StoreError::new(path, e))?.clone();
        let mut records = Vec::new();
        for (index, record) in reader.records().enumerate() {
            let record = record.map_err(|e| StoreError::new(path, e))?;
            // Header on line 1, one record per line. (The reader's own line count runs one
            // behind on files with CRLF endings.)
            records.push((index as u64 + 2, record));
        }
        Ok(Table { path: path.to_path_buf(), headers, records })
    }

    fn optional_column(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|header| header == name)
    }

    fn column(&self, name: &str) -> Result<usize> {
        self.optional_column(name).ok_or_else(|| StoreError::new(&self.path, format!("no `{name}` column")))
    }

    fn parse<T: std::str::FromStr>(&self, line: u64, record: &StringRecord, column: usize) -> Result<T> {
        let text = record.get(column).unwrap_or("");
        text.trim().parse().map_err(|_| {
            StoreError::new(&self.path, format!("line {line}: bad `{}` value `{text}`", &self.headers[column]))
        })
    }

    fn parse_bool(&self, line: u64, record: &StringRecord, column: usize) -> Result<bool> {
        match record.get(column).unwrap_or("").trim() {
            "True" | "true" => Ok(true),
            "False" | "false" => Ok(false),
            text => {
                Err(StoreError::new(&self.path, format!("line {line}: bad `{}` value `{text}`", &self.headers[column])))
            }
        }
    }
}

/// Keep the first of each expression, then sort by fitness. Equal fitness keeps file order.
fn unique_sorted(seeds: impl IntoIterator<Item = Seed>) -> Vec<Seed> {
    let mut seen = HashSet::new();
    let mut unique: Vec<Seed> = seeds.into_iter().filter(|seed| seen.insert(seed.expression.clone())).collect();
    unique.sort_by(|a, b| a.fitness.total_cmp(&b.fitness));
    unique
}

/// The seeds file: unique expressions, best first.
pub fn load_seeds(path: &Path) -> Result<Vec<Seed>> {
    let table = Table::read(path)?;
    let (fitness, matches, expression) =
        (table.column("fitness")?, table.column("matches")?, table.column("expression")?);
    let mut seeds = Vec::with_capacity(table.records.len());
    for (line, record) in &table.records {
        seeds.push(Seed {
            fitness: table.parse(*line, record, fitness)?,
            matches: table.parse(*line, record, matches)?,
            expression: record.get(expression).unwrap_or("").to_string(),
        });
    }
    Ok(unique_sorted(seeds))
}

pub fn load_tuning(path: &Path) -> Result<Vec<TuningRow>> {
    let table = Table::read(path)?;
    let column = |name| table.column(name);
    let (generation, individual) = (column("generation")?, column("individual")?);
    let (population_size, generations, max_depth) =
        (column("population_size")?, column("generations")?, column("max_depth")?);
    let (keep_pct, crossover_pct, random_pct) = (column("keep_pct")?, column("crossover_pct")?, column("random_pct")?);
    let (match_weight_factor, mutation_rate, prune_rate) =
        (column("match_weight_factor")?, column("mutation_rate")?, column("prune_rate")?);
    let duplicate_mutate_rate = table.optional_column("duplicate_mutate_rate");
    let (fitness, matches, elapsed, expression) =
        (column("fitness")?, column("matches")?, column("elapsed_time_seconds")?, column("expression")?);

    let mut rows = Vec::with_capacity(table.records.len());
    for (line, record) in &table.records {
        let line = *line;
        rows.push(TuningRow {
            generation: table.parse(line, record, generation)?,
            individual: table.parse(line, record, individual)?,
            params: HyperParams {
                population_size: table.parse(line, record, population_size)?,
                generations: table.parse(line, record, generations)?,
                max_depth: table.parse(line, record, max_depth)?,
                keep_pct: table.parse(line, record, keep_pct)?,
                crossover_pct: table.parse(line, record, crossover_pct)?,
                random_pct: table.parse(line, record, random_pct)?,
                match_weight_factor: table.parse(line, record, match_weight_factor)?,
                mutation_rate: table.parse(line, record, mutation_rate)?,
                prune_rate: table.parse(line, record, prune_rate)?,
                duplicate_mutate_rate: match duplicate_mutate_rate {
                    Some(column) => table.parse(line, record, column)?,
                    None => DEFAULT_DUPLICATE_MUTATE_RATE,
                },
            },
            fitness: table.parse(line, record, fitness)?,
            matches: table.parse(line, record, matches)?,
            elapsed_seconds: table.parse(line, record, elapsed)?,
            expression: record.get(expression).unwrap_or("").to_string(),
        });
    }
    Ok(rows)
}

pub fn load_runs(path: &Path) -> Result<Vec<RunRow>> {
    let table = Table::read(path)?;
    let column = |name| table.column(name);
    let (run, fitness, matches) = (column("run")?, column("fitness")?, column("matches")?);
    let (elapsed, expression, is_new_best) =
        (column("elapsed_time_seconds")?, column("expression")?, column("is_new_best")?);

    let mut rows = Vec::with_capacity(table.records.len());
    for (line, record) in &table.records {
        let line = *line;
        rows.push(RunRow {
            run: table.parse(line, record, run)?,
            fitness: table.parse(line, record, fitness)?,
            matches: table.parse(line, record, matches)?,
            elapsed_seconds: table.parse(line, record, elapsed)?,
            expression: record.get(expression).unwrap_or("").to_string(),
            is_new_best: table.parse_bool(line, record, is_new_best)?,
        });
    }
    Ok(rows)
}

/// The hyperparameters of the first row with the lowest fitness, and that fitness.
pub fn best_params(rows: &[TuningRow]) -> Option<(HyperParams, f64)> {
    let mut best: Option<&TuningRow> = None;
    for row in rows {
        if best.is_none_or(|b| row.fitness < b.fitness) {
            best = Some(row);
        }
    }
    best.map(|row| (row.params.clone(), row.fitness))
}

/// Every distinct expression of a tuning log, best first: the starting seeds when there is
/// no seeds file yet.
pub fn top_expressions(rows: &[TuningRow]) -> Vec<Seed> {
    unique_sorted(rows.iter().map(|row| Seed {
        fitness: row.fitness,
        matches: row.matches,
        expression: row.expression.clone(),
    }))
}

// --- writing --------------------------------------------------------------------------

fn csv_writer(path: &Path) -> Result<csv::Writer<File>> {
    csv::WriterBuilder::new().terminator(csv::Terminator::CRLF).from_path(path).map_err(|e| StoreError::new(path, e))
}

/// A log file that has each row on disk as soon as it is written.
struct Log {
    path: PathBuf,
    writer: csv::Writer<File>,
}

impl Log {
    fn create(path: &Path, header: &str) -> Result<Log> {
        let mut log = Log { path: path.to_path_buf(), writer: csv_writer(path)? };
        log.write(header.split(','))?;
        Ok(log)
    }

    fn write<I, T>(&mut self, fields: I) -> Result<()>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[u8]>,
    {
        self.writer.write_record(fields).map_err(|e| StoreError::new(&self.path, e))?;
        self.writer.flush().map_err(|e| StoreError::new(&self.path, e))
    }
}

/// Write the seeds file, keeping the first of each expression. The file is replaced in one
/// step, so a reader never sees it half written.
pub fn save_seeds(path: &Path, seeds: &[Seed]) -> Result<()> {
    let temporary = path.with_extension("csv.tmp");
    {
        let mut log = Log::create(&temporary, SEED_HEADER)?;
        let mut seen = HashSet::new();
        for seed in seeds {
            if seen.insert(seed.expression.as_str()) {
                log.write([float_repr(seed.fitness), seed.matches.to_string(), seed.expression.clone()])?;
            }
        }
    }
    fs::rename(&temporary, path).map_err(|e| StoreError::new(path, e))
}

pub struct TuningWriter(Log);

impl TuningWriter {
    pub fn create(path: &Path) -> Result<TuningWriter> {
        Log::create(path, TUNING_HEADER).map(TuningWriter)
    }

    pub fn write(&mut self, row: &TuningRow) -> Result<()> {
        let p = &row.params;
        self.0.write([
            row.generation.to_string(),
            row.individual.to_string(),
            p.population_size.to_string(),
            p.generations.to_string(),
            p.max_depth.to_string(),
            float_repr(p.keep_pct),
            float_repr(p.crossover_pct),
            float_repr(p.random_pct),
            float_repr(p.match_weight_factor),
            float_repr(p.mutation_rate),
            float_repr(p.prune_rate),
            float_repr(p.duplicate_mutate_rate),
            float_repr(row.fitness),
            row.matches.to_string(),
            float_repr(row.elapsed_seconds),
            row.expression.clone(),
        ])
    }
}

pub struct RunWriter(Log);

impl RunWriter {
    pub fn create(path: &Path) -> Result<RunWriter> {
        Log::create(path, RUN_HEADER).map(RunWriter)
    }

    pub fn write(&mut self, row: &RunRow) -> Result<()> {
        self.0.write([
            row.run.to_string(),
            float_repr(row.fitness),
            row.matches.to_string(),
            float_repr(row.elapsed_seconds),
            row.expression.clone(),
            bool_repr(row.is_new_best).to_string(),
        ])
    }
}

// --- finding and naming files ---------------------------------------------------------

fn find_files(dir: &Path, prefix: &str) -> Result<Vec<PathBuf>> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| StoreError::new(dir, e))? {
        let entry = entry.map_err(|e| StoreError::new(dir, e))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(prefix) && name.ends_with(".csv") {
            names.push(name);
        }
    }
    // The time in the name sorts as text; newest first.
    names.sort_by(|a, b| b.cmp(a));
    Ok(names.into_iter().map(|name| dir.join(name)).collect())
}

/// Tuning logs in a folder, newest first.
pub fn find_tuning_files(dir: &Path) -> Result<Vec<PathBuf>> {
    find_files(dir, TUNING_PREFIX)
}

/// Best-loop logs in a folder, newest first.
pub fn find_run_files(dir: &Path) -> Result<Vec<PathBuf>> {
    find_files(dir, RUN_PREFIX)
}

pub fn latest_tuning_file(dir: &Path) -> Result<Option<PathBuf>> {
    Ok(find_tuning_files(dir)?.into_iter().next())
}

pub fn tuning_file_name(moment: DateTime<Local>) -> String {
    format!("{TUNING_PREFIX}{}.csv", moment.format("%Y%m%d_%H%M%S"))
}

pub fn run_file_name(moment: DateTime<Local>) -> String {
    format!("{RUN_PREFIX}{}.csv", moment.format("%Y%m%d_%H%M%S"))
}

/// True when a folder holds a seeds file, a tuning log or a best-loop log.
fn has_data(dir: &Path) -> bool {
    dir.join(SEEDS_FILE).is_file()
        || find_tuning_files(dir).is_ok_and(|files| !files.is_empty())
        || find_run_files(dir).is_ok_and(|files| !files.is_empty())
}

/// The folder to keep data in when none is named: the current folder if it holds data,
/// else its parent if that does (the program is often started from its source folder, one
/// below the Python scripts), else the current folder.
pub fn default_data_dir(current: &Path) -> PathBuf {
    match current.parent() {
        Some(parent) if !has_data(current) && has_data(parent) => parent.to_path_buf(),
        _ => current.to_path_buf(),
    }
}
