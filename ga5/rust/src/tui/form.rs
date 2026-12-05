//! A settings form: a column of fields, one under the cursor, numbers typed in place.

use ratatui::crossterm::event::KeyCode;
use ratatui::text::Line;

use super::text;

/// Longest number that can be typed.
const MAX_DIGITS: usize = 9;

#[derive(Clone, Debug, PartialEq)]
pub enum Field {
    /// A whole number within a range, typed in.
    Number { label: &'static str, value: usize, min: usize, max: usize },
    /// One of a list; Enter moves to the next.
    Choice { label: &'static str, options: Vec<String>, selected: usize },
}

impl Field {
    pub fn number(label: &'static str, value: usize, min: usize, max: usize) -> Field {
        Field::Number { label, value, min, max }
    }

    pub fn choice(label: &'static str, options: Vec<String>, selected: usize) -> Field {
        let selected = selected.min(options.len().saturating_sub(1));
        Field::Choice { label, options, selected }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Field::Number { label, .. } | Field::Choice { label, .. } => label,
        }
    }

    /// The value as shown.
    fn text(&self) -> String {
        match self {
            Field::Number { value, .. } => value.to_string(),
            Field::Choice { options, selected, .. } => {
                options.get(*selected).cloned().unwrap_or_else(|| "none".to_string())
            }
        }
    }
}

/// What a key press did to a form.
#[derive(Clone, Debug, PartialEq)]
pub enum FormOutcome {
    /// The key means nothing to a form.
    Ignored,
    /// The cursor moved or typing went on; no value changed.
    Handled,
    /// The field with this index has a new value.
    Changed(usize),
    /// A typed value was turned down, and why.
    Refused(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Form {
    pub fields: Vec<Field>,
    /// Index of the field under the cursor.
    pub selected: usize,
    /// What has been typed so far into the field under the cursor.
    editing: Option<String>,
}

impl Form {
    pub fn new(fields: Vec<Field>) -> Form {
        Form { fields, selected: 0, editing: None }
    }

    /// True while a number is being typed: every key then belongs to the form.
    pub fn is_editing(&self) -> bool {
        self.editing.is_some()
    }

    /// The value of a number field; 0 for any other field.
    pub fn number(&self, index: usize) -> usize {
        match self.fields.get(index) {
            Some(Field::Number { value, .. }) => *value,
            _ => 0,
        }
    }

    /// The position chosen in a choice field; 0 for any other field.
    pub fn choice(&self, index: usize) -> usize {
        match self.fields.get(index) {
            Some(Field::Choice { selected, .. }) => *selected,
            _ => 0,
        }
    }

    /// The value of a field as it is kept for the next session: a number, or the option
    /// chosen. `None` for a choice with nothing to choose from.
    pub fn saved(&self, index: usize) -> Option<String> {
        match self.fields.get(index)? {
            Field::Number { value, .. } => Some(value.to_string()),
            Field::Choice { options, selected, .. } => options.get(*selected).cloned(),
        }
    }

    /// Take a value kept from an earlier session: a number within the field's range, or one
    /// of its options. False when it is neither; the field then stays as it is.
    pub fn restore(&mut self, index: usize, saved: &str) -> bool {
        match self.fields.get_mut(index) {
            Some(Field::Number { value, min, max, .. }) => match saved.parse::<usize>() {
                Ok(number) if (*min..=*max).contains(&number) => {
                    *value = number;
                    true
                }
                _ => false,
            },
            Some(Field::Choice { options, selected, .. }) => match options.iter().position(|option| option == saved) {
                Some(position) => {
                    *selected = position;
                    true
                }
                None => false,
            },
            None => false,
        }
    }

    pub fn on_key(&mut self, code: KeyCode) -> FormOutcome {
        if let Some(buffer) = &mut self.editing {
            match code {
                KeyCode::Char(digit) if digit.is_ascii_digit() && buffer.len() < MAX_DIGITS => buffer.push(digit),
                KeyCode::Backspace => {
                    buffer.pop();
                }
                KeyCode::Esc => self.editing = None,
                KeyCode::Enter => return self.commit(),
                _ => {}
            }
            return FormOutcome::Handled;
        }
        match code {
            KeyCode::Up => self.selected = self.selected.saturating_sub(1),
            KeyCode::Down => self.selected = (self.selected + 1).min(self.fields.len().saturating_sub(1)),
            KeyCode::Enter => match self.fields.get_mut(self.selected) {
                Some(Field::Number { .. }) => self.editing = Some(String::new()),
                Some(Field::Choice { options, selected, .. }) if options.len() > 1 => {
                    *selected = (*selected + 1) % options.len();
                    return FormOutcome::Changed(self.selected);
                }
                _ => {}
            },
            _ => return FormOutcome::Ignored,
        }
        FormOutcome::Handled
    }

    /// Take the typed text as the field's new value, if it is a number in range.
    fn commit(&mut self) -> FormOutcome {
        let typed = self.editing.take().unwrap_or_default();
        let Some(Field::Number { label, value, min, max }) = self.fields.get_mut(self.selected) else {
            return FormOutcome::Handled;
        };
        if typed.is_empty() {
            return FormOutcome::Handled;
        }
        match typed.parse::<usize>() {
            Ok(number) if (*min..=*max).contains(&number) => {
                *value = number;
                FormOutcome::Changed(self.selected)
            }
            _ => FormOutcome::Refused(format!("{label} must be between {min} and {max}")),
        }
    }

    /// One line per field. `enabled` is false while the settings are in use by a running job.
    pub fn lines(&self, enabled: bool) -> Vec<Line<'static>> {
        let label_width = self.fields.iter().map(|field| field.label().len()).max().unwrap_or(0);
        self.fields
            .iter()
            .enumerate()
            .map(|(index, field)| {
                let under_cursor = enabled && index == self.selected;
                let (value, style) = match &self.editing {
                    Some(typed) if under_cursor => (format!("{typed}_"), text::warning()),
                    _ if under_cursor => (field.text(), text::accent()),
                    _ if enabled => (field.text(), Default::default()),
                    _ => (field.text(), text::dim()),
                };
                let marker = if under_cursor { ">" } else { " " };
                Line::styled(format!("{marker} {:<label_width$}  {value}", field.label()), style)
            })
            .collect()
    }
}
