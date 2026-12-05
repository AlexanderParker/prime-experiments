//! The program's command line, run as a real process. Its output goes to a pipe here, never
//! to a terminal, so the UI itself must not start.

use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// Run the program and wait for it, killing it if it does not end by itself.
fn run(arguments: &[&str]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_ga5"))
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            child.kill().unwrap();
            panic!("the program was still running after 10 seconds with arguments {arguments:?}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    child.wait_with_output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn help_prints_the_usage_and_succeeds() {
    let output = run(&["--help"]);

    assert!(output.status.success());
    let usage = text(&output.stdout);
    assert!(usage.contains("Usage: ga5"), "{usage}");
    assert!(usage.contains("--data-dir"), "{usage}");
}

#[test]
fn an_unknown_argument_is_refused_with_the_usage() {
    let output = run(&["--bogus"]);

    assert_eq!(output.status.code(), Some(2));
    let errors = text(&output.stderr);
    assert!(errors.contains("unknown argument `--bogus`"), "{errors}");
    assert!(errors.contains("Usage: ga5"), "{errors}");
}

#[test]
fn data_dir_without_a_folder_is_refused() {
    let output = run(&["--data-dir"]);

    assert_eq!(output.status.code(), Some(2));
    assert!(text(&output.stderr).contains("--data-dir needs a folder"));
}

#[test]
fn a_data_folder_that_does_not_exist_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");

    let output = run(&["--data-dir", missing.to_str().unwrap()]);

    assert_eq!(output.status.code(), Some(1));
    assert!(text(&output.stderr).contains("is not a folder"));
}

#[test]
fn without_a_terminal_the_program_says_so_and_stops() {
    let dir = tempfile::tempdir().unwrap();

    let output = run(&["--data-dir", dir.path().to_str().unwrap()]);

    assert_eq!(output.status.code(), Some(1));
    assert!(text(&output.stderr).contains("needs a terminal"), "{}", text(&output.stderr));
    assert!(output.stdout.is_empty(), "nothing may be drawn into a pipe");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "nothing may be written");
}
