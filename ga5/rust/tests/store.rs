//! CSV files: same names, columns and number formats as the Python scripts write.

use std::fs;

use chrono::{Local, TimeZone};
use ga5::genetic::HyperParams;
use ga5::store::{
    self, RunRow, RunWriter, Seed, TuningRow, TuningWriter, best_params, find_run_files, find_tuning_files,
    latest_tuning_file, load_runs, load_seeds, load_tuning, save_seeds, top_expressions,
};

const TUNING_HEADER: &str = "generation,individual,population_size,generations,max_depth,keep_pct,crossover_pct,random_pct,match_weight_factor,mutation_rate,prune_rate,duplicate_mutate_rate,fitness,matches,elapsed_time_seconds,expression";

/// Rows copied from files hyper.py wrote.
const PYTHON_TUNING_ROWS: [&str; 3] = [
    "1,3,50,3000,9,0.5624953012027749,0.39352612594799213,0.043978572849232955,2.0,0.08241131786384406,0.4499826819488355,0.04660898542533348,-1.0,1,5.07249641418457,((n + n) / (n * n))",
    "1,7,200,1500,15,0.267491942662105,0.29432389209690824,0.4381841652409868,2.0,0.9274441472048702,0.4508306626782073,0.3142388876815519,-3.0,1,22.00633668899536,\"(n + nroot(n, atan(n)))\"",
    "1,3,200,500,5,0.7062257534872874,0.1969802849048866,0.09679396160782597,2.0,0.6943208120712399,0.20997923286324693,0.03416968431574069,0.0,0,2.1246771812438965,log_{acos(n)}(n)",
];

/// Rows copied from a file best.py wrote.
const PYTHON_RUN_ROWS: [&str; 2] = [
    "1,-45.0,2,1040.2181091308594,(1 - neg(n)),True",
    "4,-41.0,2,1892.0604031085968,(n - (cos(n) / neg(cos(n)))),False",
];

fn python_file(header: &str, rows: &[&str]) -> String {
    let mut text = format!("{header}\r\n");
    for row in rows {
        text.push_str(row);
        text.push_str("\r\n");
    }
    text
}

fn seed(fitness: f64, matches: usize, expression: &str) -> Seed {
    Seed { fitness, matches, expression: expression.to_string() }
}

// --- seeds ----------------------------------------------------------------------------

#[test]
fn seeds_are_saved_in_python_format() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");

    save_seeds(&path, &[seed(-42.0, 2, "(1 - neg(n))"), seed(-3.0, 1, "(n + nroot(n, atan(n)))")]).unwrap();

    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        "fitness,matches,expression\r\n-42.0,2,(1 - neg(n))\r\n-3.0,1,\"(n + nroot(n, atan(n)))\"\r\n"
    );
}

#[test]
fn saving_seeds_keeps_only_the_first_of_each_expression() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");

    save_seeds(&path, &[seed(-42.0, 2, "(1 - neg(n))"), seed(-41.0, 2, "(1 - neg(n))")]).unwrap();

    assert_eq!(load_seeds(&path).unwrap(), [seed(-42.0, 2, "(1 - neg(n))")]);
}

#[test]
fn loading_seeds_drops_repeats_and_sorts_by_fitness() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    let rows =
        ["-3.0,1,sin(n)", "-41.0,2,(n - (sin((pi / n)) - n))", "-1.0,1,sin(n)", "inf,0,cos(n)", "-42.0,2,(1 - neg(n))"];
    fs::write(&path, python_file("fitness,matches,expression", &rows)).unwrap();

    let seeds = load_seeds(&path).unwrap();

    assert_eq!(
        seeds,
        [
            seed(-42.0, 2, "(1 - neg(n))"),
            seed(-41.0, 2, "(n - (sin((pi / n)) - n))"),
            seed(-3.0, 1, "sin(n)"),
            seed(f64::INFINITY, 0, "cos(n)"),
        ]
    );
}

#[test]
fn saving_seeds_replaces_the_file_and_leaves_no_temporary_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    save_seeds(&path, &[seed(-3.0, 1, "sin(n)")]).unwrap();

    save_seeds(&path, &[seed(-42.0, 2, "(1 - neg(n))")]).unwrap();

    assert_eq!(load_seeds(&path).unwrap(), [seed(-42.0, 2, "(1 - neg(n))")]);
    let names: Vec<_> = fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(names, ["seeds.csv"]);
}

// --- tuning log -----------------------------------------------------------------------

#[test]
fn tuning_rows_written_by_python_are_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hyperparameter_evolution_20261205_114917.csv");
    fs::write(&path, python_file(TUNING_HEADER, &PYTHON_TUNING_ROWS)).unwrap();

    let rows = load_tuning(&path).unwrap();

    assert_eq!(rows.len(), 3);
    assert_eq!(
        rows[1],
        TuningRow {
            generation: 1,
            individual: 7,
            params: HyperParams {
                population_size: 200,
                generations: 1500,
                max_depth: 15,
                keep_pct: 0.267491942662105,
                crossover_pct: 0.29432389209690824,
                random_pct: 0.4381841652409868,
                match_weight_factor: 2.0,
                mutation_rate: 0.9274441472048702,
                prune_rate: 0.4508306626782073,
                duplicate_mutate_rate: 0.3142388876815519,
            },
            fitness: -3.0,
            matches: 1,
            elapsed_seconds: 22.00633668899536,
            expression: "(n + nroot(n, atan(n)))".to_string(),
        }
    );
}

#[test]
fn tuning_rows_are_written_exactly_as_python_writes_them() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("python.csv");
    let copy = dir.path().join("rust.csv");
    let python_text = python_file(TUNING_HEADER, &PYTHON_TUNING_ROWS);
    fs::write(&source, &python_text).unwrap();

    let mut writer = TuningWriter::create(&copy).unwrap();
    for row in load_tuning(&source).unwrap() {
        writer.write(&row).unwrap();
    }
    drop(writer);

    assert_eq!(fs::read_to_string(&copy).unwrap(), python_text);
}

#[test]
fn tuning_writer_has_each_row_on_disk_as_soon_as_it_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("python.csv");
    let copy = dir.path().join("rust.csv");
    fs::write(&source, python_file(TUNING_HEADER, &PYTHON_TUNING_ROWS)).unwrap();
    let rows = load_tuning(&source).unwrap();

    let mut writer = TuningWriter::create(&copy).unwrap();
    assert_eq!(load_tuning(&copy).unwrap().len(), 0);
    writer.write(&rows[0]).unwrap();

    assert_eq!(load_tuning(&copy).unwrap(), [rows[0].clone()]);
}

#[test]
fn tuning_file_without_the_duplicate_rate_column_reads_the_default() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("old.csv");
    let header = TUNING_HEADER.replace(",duplicate_mutate_rate", "");
    let row = "1,1,50,500,5,0.5,0.3,0.2,2.0,0.1,0.2,-3.0,1,5.0,sin(n)";
    fs::write(&path, python_file(&header, &[row])).unwrap();

    let rows = load_tuning(&path).unwrap();

    assert_eq!(rows[0].params.duplicate_mutate_rate, 0.15);
    assert_eq!(rows[0].fitness, -3.0);
}

#[test]
fn a_malformed_row_is_reported_with_file_and_line() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("broken.csv");
    let bad = PYTHON_TUNING_ROWS[0].replacen("3000", "many", 1);
    fs::write(&path, python_file(TUNING_HEADER, &[PYTHON_TUNING_ROWS[1], &bad])).unwrap();

    let message = load_tuning(&path).unwrap_err().to_string();

    assert!(message.contains("broken.csv"), "{message}");
    assert!(message.contains("line 3"), "{message}");
    assert!(message.contains("generations"), "{message}");
}

#[test]
fn a_missing_column_is_reported_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeds.csv");
    fs::write(&path, "fitness,expression\r\n-3.0,sin(n)\r\n").unwrap();

    let message = load_seeds(&path).unwrap_err().to_string();

    assert!(message.contains("matches"), "{message}");
}

#[test]
fn best_params_come_from_the_first_row_with_the_lowest_fitness() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.csv");
    let tie = PYTHON_TUNING_ROWS[0].replacen("1,3,50,", "2,1,100,", 1).replace("-1.0,1,5.07", "-3.0,1,5.07");
    fs::write(&path, python_file(TUNING_HEADER, &[PYTHON_TUNING_ROWS[0], PYTHON_TUNING_ROWS[1], &tie])).unwrap();
    let rows = load_tuning(&path).unwrap();

    let (params, fitness) = best_params(&rows).unwrap();

    assert_eq!(fitness, -3.0);
    assert_eq!(params.population_size, 200);
    assert_eq!(best_params(&[]), None);
}

#[test]
fn top_expressions_are_unique_and_sorted_by_fitness() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.csv");
    let repeat = PYTHON_TUNING_ROWS[1].replacen("-3.0,1,", "-9.0,1,", 1);
    fs::write(&path, python_file(TUNING_HEADER, &[PYTHON_TUNING_ROWS[0], PYTHON_TUNING_ROWS[1], &repeat])).unwrap();
    let rows = load_tuning(&path).unwrap();

    let seeds = top_expressions(&rows);

    assert_eq!(seeds, [seed(-3.0, 1, "(n + nroot(n, atan(n)))"), seed(-1.0, 1, "((n + n) / (n * n))")]);
}

// --- best-loop log --------------------------------------------------------------------

#[test]
fn run_rows_written_by_python_are_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("infinite_runs_20251211_212429.csv");
    fs::write(&path, python_file(store::RUN_HEADER, &PYTHON_RUN_ROWS)).unwrap();

    let rows = load_runs(&path).unwrap();

    assert_eq!(
        rows,
        [
            RunRow {
                run: 1,
                fitness: -45.0,
                matches: 2,
                elapsed_seconds: 1040.2181091308594,
                expression: "(1 - neg(n))".to_string(),
                is_new_best: true,
            },
            RunRow {
                run: 4,
                fitness: -41.0,
                matches: 2,
                elapsed_seconds: 1892.0604031085968,
                expression: "(n - (cos(n) / neg(cos(n))))".to_string(),
                is_new_best: false,
            },
        ]
    );
}

#[test]
fn run_rows_are_written_exactly_as_python_writes_them() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("python.csv");
    let copy = dir.path().join("rust.csv");
    let python_text = python_file("run,fitness,matches,elapsed_time_seconds,expression,is_new_best", &PYTHON_RUN_ROWS);
    fs::write(&source, &python_text).unwrap();

    let mut writer = RunWriter::create(&copy).unwrap();
    for row in load_runs(&source).unwrap() {
        writer.write(&row).unwrap();
    }
    drop(writer);

    assert_eq!(fs::read_to_string(&copy).unwrap(), python_text);
}

#[test]
fn a_run_with_no_formula_is_written_with_infinite_fitness_and_an_empty_expression() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("runs.csv");
    let row = RunRow {
        run: 2,
        fitness: f64::INFINITY,
        matches: 0,
        elapsed_seconds: 1.5,
        expression: String::new(),
        is_new_best: false,
    };

    let mut writer = RunWriter::create(&path).unwrap();
    writer.write(&row).unwrap();
    drop(writer);

    assert!(fs::read_to_string(&path).unwrap().ends_with("2,inf,0,1.5,,False\r\n"));
    assert_eq!(load_runs(&path).unwrap(), [row]);
}

// --- finding files --------------------------------------------------------------------

#[test]
fn log_files_are_found_newest_first() {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        "hyperparameter_evolution_20251202_231445.csv",
        "hyperparameter_evolution_20261205_114917.csv",
        "infinite_runs_20251203_090513.csv",
        "infinite_runs_20251211_212429.csv",
        "seeds.csv",
        "hyperparameter_evolution_notes.txt",
    ] {
        fs::write(dir.path().join(name), "").unwrap();
    }
    let names = |paths: Vec<std::path::PathBuf>| -> Vec<String> {
        paths.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect()
    };

    assert_eq!(
        names(find_tuning_files(dir.path()).unwrap()),
        ["hyperparameter_evolution_20261205_114917.csv", "hyperparameter_evolution_20251202_231445.csv"]
    );
    assert_eq!(
        names(find_run_files(dir.path()).unwrap()),
        ["infinite_runs_20251211_212429.csv", "infinite_runs_20251203_090513.csv"]
    );
    assert_eq!(
        latest_tuning_file(dir.path()).unwrap().unwrap().file_name().unwrap(),
        "hyperparameter_evolution_20261205_114917.csv"
    );
}

#[test]
fn a_folder_with_no_tuning_log_has_no_latest_file() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(latest_tuning_file(dir.path()).unwrap(), None);
}

#[test]
fn new_log_files_are_named_by_local_time() {
    let moment = Local.with_ymd_and_hms(2026, 12, 5, 11, 49, 17).unwrap();
    assert_eq!(store::tuning_file_name(moment), "hyperparameter_evolution_20261205_114917.csv");
    assert_eq!(store::run_file_name(moment), "infinite_runs_20261205_114917.csv");
}

// --- choosing the data folder ---------------------------------------------------------

#[test]
fn the_data_folder_is_the_current_folder_when_it_holds_data() {
    let dir = tempfile::tempdir().unwrap();
    let inner = dir.path().join("rust");
    fs::create_dir(&inner).unwrap();
    fs::write(dir.path().join("seeds.csv"), "").unwrap();
    fs::write(inner.join("infinite_runs_20260101_000000.csv"), "").unwrap();

    assert_eq!(ga5::store::default_data_dir(&inner), inner);
}

#[test]
fn the_data_folder_is_the_parent_when_only_the_parent_holds_data() {
    let dir = tempfile::tempdir().unwrap();
    let inner = dir.path().join("rust");
    fs::create_dir(&inner).unwrap();
    fs::write(dir.path().join("hyperparameter_evolution_20260101_000000.csv"), "").unwrap();

    assert_eq!(ga5::store::default_data_dir(&inner), dir.path());
}

#[test]
fn the_data_folder_is_the_current_folder_when_there_is_no_data_anywhere() {
    let dir = tempfile::tempdir().unwrap();
    let inner = dir.path().join("rust");
    fs::create_dir(&inner).unwrap();
    // Other files do not count as data.
    fs::write(dir.path().join("notes.csv"), "").unwrap();

    assert_eq!(ga5::store::default_data_dir(&inner), inner);
}
