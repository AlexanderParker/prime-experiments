//! Formatting helpers shared by the tabs.

use std::ops::Range;
use std::path::Path;
use std::time::Duration;

use ratatui::style::{Color, Modifier, Style};

use crate::genetic::HyperParams;
use crate::pyfmt::float_repr;
use crate::value::Value;

/// Screens narrower than this stack their panels and drop the less important columns.
pub const WIDE: u16 = 110;

pub fn bold() -> Style {
    Style::new().add_modifier(Modifier::BOLD)
}

pub fn dim() -> Style {
    Style::new().fg(Color::DarkGray)
}

pub fn accent() -> Style {
    Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)
}

pub fn good() -> Style {
    Style::new().fg(Color::Green)
}

pub fn warning() -> Style {
    Style::new().fg(Color::Yellow)
}

pub fn bad() -> Style {
    Style::new().fg(Color::Red)
}

/// The row under the cursor.
pub fn highlight() -> Style {
    Style::new().add_modifier(Modifier::REVERSED)
}

/// A fitness: as logged when that is short, else to three decimals.
pub fn fitness(value: f64) -> String {
    if !value.is_finite() || (value * 1000.0).fract() == 0.0 { float_repr(value) } else { format!("{value:.3}") }
}

/// A formula's value: whole numbers without a decimal point, and a whole number of more than
/// 21 digits cut to its leading six, as in `2.30556e+36`.
pub fn value(value: &Value) -> String {
    const FULL_DIGITS: usize = 21;
    let text = value.to_string();
    let digits = text.trim_start_matches('-');
    if !value.is_whole() || digits.len() <= FULL_DIGITS {
        return text;
    }
    let sign = &text[..text.len() - digits.len()];
    format!("{sign}{}.{}e+{}", &digits[..1], &digits[1..6], digits.len() - 1)
}

pub fn seconds(value: f64) -> String {
    format!("{value:.1}s")
}

/// A duration as h:mm:ss.
pub fn clock(duration: Duration) -> String {
    let seconds = duration.as_secs();
    format!("{}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60)
}

/// A count in at most five characters: 950, 45.2k, 12.3M.
pub fn count(value: usize) -> String {
    match value {
        0..1000 => value.to_string(),
        1000..1_000_000 => format!("{:.1}k", value as f64 / 1e3),
        _ => format!("{:.1}M", value as f64 / 1e6),
    }
}

pub fn percent(done: usize, total: usize) -> String {
    format!("{}%", if total == 0 { 0 } else { done * 100 / total })
}

fn rate(value: f64) -> String {
    format!("{value:.3}")
}

/// One set of genetic-algorithm settings, on two lines.
pub fn params_lines(params: &HyperParams) -> [String; 2] {
    [
        format!(
            "population {}   generations {}   max depth {}   match weight {}",
            params.population_size,
            params.generations,
            params.max_depth,
            float_repr(params.match_weight_factor),
        ),
        format!(
            "keep {}   crossover {}   random {}   mutation {}   prune {}   duplicate {}",
            rate(params.keep_pct),
            rate(params.crossover_pct),
            rate(params.random_pct),
            rate(params.mutation_rate),
            rate(params.prune_rate),
            rate(params.duplicate_mutate_rate),
        ),
    ]
}

pub fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |name| name.to_string_lossy().into_owned())
}

/// `text` cut to `width` characters by dropping its start; nothing when there is hardly room.
pub fn tail(text: &str, width: usize) -> String {
    const MARK: &str = "...";
    let length = text.chars().count();
    if length <= width {
        text.to_string()
    } else if width < MARK.len() + 8 {
        String::new()
    } else {
        let kept: String = text.chars().skip(length - (width - MARK.len())).collect();
        format!("{MARK}{kept}")
    }
}

/// The part of a list of `len` rows to show in `height` lines so that row `selected` is in view.
pub fn window(selected: usize, len: usize, height: usize) -> Range<usize> {
    let start = selected.saturating_sub(height / 2).min(len.saturating_sub(height));
    start..(start + height).min(len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitness_is_shown_as_logged_when_short() {
        assert_eq!(fitness(-41.0), "-41.0");
        assert_eq!(fitness(-45.5), "-45.5");
        assert_eq!(fitness(f64::INFINITY), "inf");
        assert_eq!(fitness(-45.333333333333336), "-45.333");
    }

    #[test]
    fn whole_values_have_no_decimal_point() {
        assert_eq!(value(&Value::Float(7.0)), "7");
        assert_eq!(value(&Value::Float(-3.0)), "-3");
        assert_eq!(value(&Value::Float(0.5)), "0.5");
    }

    #[test]
    fn a_long_whole_number_is_cut_to_its_leading_digits() {
        let big = |digits: &str| Value::Big(digits.parse().unwrap());
        assert_eq!(value(&big("2305567963945518424753102147331756070")), "2.30556e+36");
        assert_eq!(value(&big("-2305567963945518424753102147331756070")), "-2.30556e+36");
        assert_eq!(value(&big("100000000000000000000")), "100000000000000000000");
        assert_eq!(value(&big("1000000000000000000000")), "1.00000e+21");
    }

    #[test]
    fn durations_read_as_a_clock() {
        assert_eq!(clock(Duration::from_secs(0)), "0:00:00");
        assert_eq!(clock(Duration::from_secs(3723)), "1:02:03");
    }

    #[test]
    fn a_large_count_is_cut_to_thousands_or_millions() {
        let shown: Vec<String> = [0, 950, 1000, 45_230, 999_949, 1_000_000, 12_345_678, 462_000_000].map(count).into();
        assert_eq!(shown, ["0", "950", "1.0k", "45.2k", "999.9k", "1.0M", "12.3M", "462.0M"]);
    }

    #[test]
    fn progress_is_a_whole_percentage() {
        assert_eq!(percent(3, 6), "50%");
        assert_eq!(percent(0, 0), "0%");
        assert_eq!(percent(6, 6), "100%");
    }

    #[test]
    fn a_long_path_keeps_its_end() {
        assert_eq!(tail("C:/dev/primes/ga5", 40), "C:/dev/primes/ga5");
        assert_eq!(tail("C:/dev/primes/ga5", 14), ".../primes/ga5");
        assert_eq!(tail("C:/dev/primes/ga5", 6), "");
    }

    #[test]
    fn the_window_keeps_the_selected_row_in_view() {
        assert_eq!(window(0, 100, 10), 0..10);
        assert_eq!(window(50, 100, 10), 45..55);
        assert_eq!(window(99, 100, 10), 90..100);
        assert_eq!(window(2, 3, 10), 0..3);
        assert_eq!(window(0, 0, 10), 0..0);
        assert_eq!(window(5, 10, 0), 5..5);
    }
}
