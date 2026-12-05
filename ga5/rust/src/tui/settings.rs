//! The settings of the UI, kept in the data folder from one session to the next.
//!
//! The file holds one setting to a line, as `name = value`, under a first line that says what
//! the file is. A line that opens with `#` is a note. It is written anew whenever a setting
//! changes and read once, when the UI opens.

use std::fs;
use std::io;
use std::path::Path;

/// The file, in the data folder.
pub const SETTINGS_FILE: &str = "ga5_settings.txt";

const NOTE: &str =
    "# Settings of the ga5 UI, written whenever one changes. Delete the file to go back to the defaults.";

/// The settings in the text of a file, in its order: each a name and a value. A line without
/// an equals sign is a name without a value.
pub fn parse(text: &str) -> Vec<(String, String)> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let (name, value) = line.split_once('=').unwrap_or((line, ""));
            (name.trim().to_string(), value.trim().to_string())
        })
        .collect()
}

/// The text of a file that holds these settings.
pub fn text_of(settings: &[(String, String)]) -> String {
    let mut text = format!("{NOTE}\n");
    for (name, value) in settings {
        text.push_str(&format!("{name} = {value}\n"));
    }
    text
}

/// The settings kept in a data folder; none when it has no file of them yet.
pub fn load(data_dir: &Path) -> io::Result<Vec<(String, String)>> {
    match fs::read_to_string(data_dir.join(SETTINGS_FILE)) {
        Ok(text) => Ok(parse(&text)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error),
    }
}

/// Keep these settings in a data folder, in the place of what was kept there. The file is
/// written beside itself and moved into place, so a session that ends part-way through
/// leaves the old one whole.
pub fn save(data_dir: &Path, settings: &[(String, String)]) -> io::Result<()> {
    let beside = data_dir.join(format!("{SETTINGS_FILE}.tmp"));
    fs::write(&beside, text_of(settings))?;
    fs::rename(&beside, data_dir.join(SETTINGS_FILE)).inspect_err(|_| {
        let _ = fs::remove_file(&beside);
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    fn settings(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(name, value)| (name.to_string(), value.to_string())).collect()
    }

    #[test]
    fn settings_are_read_back_as_they_were_written() {
        let written = settings(&[
            ("tune.population", "50"),
            ("best.tuning_log", "hyperparameter_evolution_20260101_000000.csv"),
            ("best.count_hits", "at any n"),
        ]);
        assert_eq!(parse(&text_of(&written)), written);
    }

    #[test]
    fn the_file_opens_with_a_note_on_what_it_is() {
        let text = text_of(&settings(&[("tune.population", "50")]));
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("# "), "{text}");
        assert_eq!(lines[1..], ["tune.population = 50"]);
        assert!(text.ends_with('\n'));
    }

    #[test]
    fn notes_and_empty_lines_are_passed_over() {
        assert_eq!(parse("# a note\n\n   \n  a = 1  \r\n#b = 2\n"), settings(&[("a", "1")]));
    }

    #[test]
    fn a_value_may_hold_an_equals_sign() {
        assert_eq!(parse("a = b = c"), settings(&[("a", "b = c")]));
    }

    #[test]
    fn a_line_without_an_equals_sign_is_a_name_without_a_value() {
        assert_eq!(parse("stray words"), settings(&[("stray words", "")]));
    }

    #[test]
    fn a_folder_without_the_file_has_no_saved_settings() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(load(dir.path()).unwrap(), Vec::new());
    }

    #[test]
    fn saving_replaces_the_file_whole_and_leaves_nothing_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), &settings(&[("a", "1"), ("b", "2")])).unwrap();
        save(dir.path(), &settings(&[("a", "3")])).unwrap();

        assert_eq!(load(dir.path()).unwrap(), settings(&[("a", "3")]));
        let names: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, [SETTINGS_FILE]);
    }

    #[test]
    fn a_folder_in_the_place_of_the_file_cannot_be_read_or_saved_over() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join(SETTINGS_FILE)).unwrap();

        assert!(load(dir.path()).is_err());
        assert!(save(dir.path(), &settings(&[("a", "1")])).is_err());
        // Nothing is left beside it.
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
