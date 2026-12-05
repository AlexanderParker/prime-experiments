//! Email when the best loop finds a new unique best formula. Port of `email_notifier.py`.
//!
//! Settings come from the environment, then from `.env` in the data folder:
//! `SMTP_SERVER` (default smtp.gmail.com), `SMTP_PORT` (default 587), `SENDER_EMAIL`,
//! `SENDER_PASSWORD`, `RECIPIENT_EMAIL`, `EMAIL_SUBJECT_PREFIX`.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use lettre::message::Mailbox;
use lettre::message::header::ContentType;
use lettre::transport::smtp::authentication::Credentials;
use lettre::{Message, SmtpTransport, Transport};

#[derive(Clone, PartialEq)]
pub struct EmailConfig {
    pub smtp_server: String,
    pub smtp_port: u16,
    pub sender_email: String,
    pub sender_password: String,
    pub recipient_email: String,
    pub subject_prefix: String,
}

impl fmt::Debug for EmailConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmailConfig")
            .field("smtp_server", &self.smtp_server)
            .field("smtp_port", &self.smtp_port)
            .field("sender_email", &self.sender_email)
            .field("sender_password", &"<hidden>")
            .field("recipient_email", &self.recipient_email)
            .field("subject_prefix", &self.subject_prefix)
            .finish()
    }
}

impl EmailConfig {
    /// Build from a key lookup. `Ok(None)` when sender, password or recipient is not set:
    /// email is simply off.
    pub fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Option<EmailConfig>, String> {
        let get = |key: &str| lookup(key).filter(|value| !value.is_empty());
        let (Some(sender_email), Some(sender_password), Some(recipient_email)) =
            (get("SENDER_EMAIL"), get("SENDER_PASSWORD"), get("RECIPIENT_EMAIL"))
        else {
            return Ok(None);
        };
        let smtp_port = match get("SMTP_PORT") {
            Some(text) => text.trim().parse().map_err(|_| format!("SMTP_PORT is not a port number: `{text}`"))?,
            None => 587,
        };
        Ok(Some(EmailConfig {
            smtp_server: get("SMTP_SERVER").unwrap_or_else(|| "smtp.gmail.com".to_string()),
            smtp_port,
            sender_email,
            sender_password,
            recipient_email,
            subject_prefix: get("EMAIL_SUBJECT_PREFIX").unwrap_or_default(),
        }))
    }

    /// Read the environment and `.env` in `data_dir`. Environment variables win.
    pub fn load(data_dir: &Path) -> Result<Option<EmailConfig>, String> {
        let path = data_dir.join(".env");
        let mut file_values = HashMap::new();
        if path.is_file() {
            let entries = dotenvy::from_path_iter(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            for entry in entries {
                let (key, value) = entry.map_err(|e| format!("{}: {e}", path.display()))?;
                file_values.insert(key, value);
            }
        }
        Self::from_lookup(&|key| std::env::var(key).ok().or_else(|| file_values.get(key).cloned()))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Email {
    pub subject: String,
    pub body: String,
}

/// The message announcing a new best formula.
pub fn new_match_email(subject_prefix: &str, matches: usize, fitness: f64, expression: &str, run: usize) -> Email {
    let subject = format!("🎯 New Best Match Found: {matches} primes!");
    let subject = if subject_prefix.is_empty() { subject } else { format!("{subject_prefix} {subject}") };
    let body = format!(
        "\nNew Best Match Found!\n=====================\n\nRun: #{run}\nMatches: {matches} primes\nFitness: {fitness:.4}\nExpression: {expression}\n\nThis is a new unique best result that has been added to seeds.csv.\n"
    );
    Email { subject, body }
}

/// Something that can announce a new best formula. The best loop takes one of these, so it
/// can run without a mail server.
pub trait Notifier: Send + Sync {
    fn new_best(&self, matches: usize, fitness: f64, expression: &str, run: usize) -> Result<(), String>;
}

/// Sends through an SMTP server with STARTTLS and a login, as the Python notifier does.
pub struct SmtpNotifier {
    config: EmailConfig,
}

impl SmtpNotifier {
    pub fn new(config: EmailConfig) -> SmtpNotifier {
        SmtpNotifier { config }
    }

    pub fn build_message(&self, email: &Email) -> Result<Message, String> {
        let sender: Mailbox =
            self.config.sender_email.parse().map_err(|e| format!("SENDER_EMAIL is not an address: {e}"))?;
        let recipient: Mailbox =
            self.config.recipient_email.parse().map_err(|e| format!("RECIPIENT_EMAIL is not an address: {e}"))?;
        Message::builder()
            .from(sender)
            .to(recipient)
            .subject(email.subject.clone())
            .header(ContentType::TEXT_PLAIN)
            .body(email.body.clone())
            .map_err(|e| format!("could not build the message: {e}"))
    }
}

impl Notifier for SmtpNotifier {
    fn new_best(&self, matches: usize, fitness: f64, expression: &str, run: usize) -> Result<(), String> {
        let email = new_match_email(&self.config.subject_prefix, matches, fitness, expression, run);
        let message = self.build_message(&email)?;
        let transport = SmtpTransport::starttls_relay(&self.config.smtp_server)
            .map_err(|e| format!("{}: {e}", self.config.smtp_server))?
            .port(self.config.smtp_port)
            .credentials(Credentials::new(self.config.sender_email.clone(), self.config.sender_password.clone()))
            .build();
        transport.send(&message).map(|_| ()).map_err(|e| format!("send failed: {e}"))
    }
}
