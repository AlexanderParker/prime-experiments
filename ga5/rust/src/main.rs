use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
ga5: genetic search for formulas that reproduce the primes, in a terminal UI.

Usage: ga5 [--data-dir <folder>]

  --data-dir <folder>  Where seeds.csv, the tuning logs (hyperparameter_evolution_*.csv),
                       the best-loop logs (infinite_runs_*.csv) and .env (email settings)
                       are read and written. Default: the current folder if it holds any
                       of those CSV files, else its parent if that does, else the current
                       folder.
  -h, --help           Show this text.

Tabs: 1 Tune (hyperparameter tuning), 2 Best loop (endless runs with the best settings),
3 Review (browse the logs and check a formula against the primes). Keys are listed on the
bottom line of each tab.

The top line shows the score memory: every run of a session, tuning or best loop, takes
from it the score of any formula a run has already worked out under the same stop limit
and rule for hits. It is kept in RAM only. m steps its size: 1 to 32 GB, or off.

Beside it is the memory of values, an eighth that size: what the parts of formulas come to
at each n, for any run to take whatever its rules. It is asked for parts of 48 nodes or
more. v steps that size down and V steps it up, from 4 to 128 nodes, also while jobs run;
what it found is counted afresh from each step.

The settings of the Tune and Best loop tabs and of the two memories are kept in
ga5_settings.txt in the data folder, and taken up again the next time the UI opens there.";

fn main() -> ExitCode {
    let mut data_dir: Option<PathBuf> = None;
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            "--data-dir" => match arguments.next() {
                Some(folder) => data_dir = Some(PathBuf::from(folder)),
                None => return usage_error("--data-dir needs a folder"),
            },
            other => return usage_error(&format!("unknown argument `{other}`")),
        }
    }

    let data_dir = match data_dir {
        Some(folder) => folder,
        None => match std::env::current_dir() {
            Ok(current) => ga5::store::default_data_dir(&current),
            Err(error) => return failure(&format!("cannot find the current folder: {error}")),
        },
    };
    if !data_dir.is_dir() {
        return failure(&format!("{} is not a folder", data_dir.display()));
    }
    // Drawn into a pipe or a file the UI is noise, and no key could reach it.
    if !std::io::stdout().is_terminal() {
        return failure("this program needs a terminal: its output must not be piped or redirected");
    }
    match ga5::tui::run(data_dir) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => failure(&format!("the terminal cannot be used: {error}")),
    }
}

fn usage_error(message: &str) -> ExitCode {
    eprintln!("ga5: {message}\n\n{USAGE}");
    ExitCode::from(2)
}

fn failure(message: &str) -> ExitCode {
    eprintln!("ga5: {message}");
    ExitCode::FAILURE
}
