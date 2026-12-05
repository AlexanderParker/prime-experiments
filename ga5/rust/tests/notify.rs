//! Email notification: configuration and message text. Nothing here connects to a server.

use std::collections::HashMap;
use std::fs;

use ga5::notify::{EmailConfig, SmtpNotifier, new_match_email};

fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    move |key| map.get(key).cloned()
}

const REQUIRED: [(&str, &str); 3] = [
    ("SENDER_EMAIL", "sender@example.com"),
    ("SENDER_PASSWORD", "app-password"),
    ("RECIPIENT_EMAIL", "recipient@example.com"),
];

#[test]
fn message_text_matches_the_python_notifier() {
    let email = new_match_email("", 2, -45.0, "(1 - neg(n))", 7);

    assert_eq!(email.subject, "🎯 New Best Match Found: 2 primes!");
    assert_eq!(
        email.body,
        "\nNew Best Match Found!\n=====================\n\nRun: #7\nMatches: 2 primes\nFitness: -45.0000\nExpression: (1 - neg(n))\n\nThis is a new unique best result that has been added to seeds.csv.\n"
    );
}

#[test]
fn subject_prefix_goes_in_front_of_the_subject() {
    let email = new_match_email("[ga5]", 3, -130.0, "sin(n)", 1);
    assert_eq!(email.subject, "[ga5] 🎯 New Best Match Found: 3 primes!");
}

#[test]
fn config_uses_gmail_defaults_for_server_and_port() {
    let config = EmailConfig::from_lookup(&lookup(&REQUIRED)).unwrap().unwrap();

    assert_eq!(config.smtp_server, "smtp.gmail.com");
    assert_eq!(config.smtp_port, 587);
    assert_eq!(config.sender_email, "sender@example.com");
    assert_eq!(config.sender_password, "app-password");
    assert_eq!(config.recipient_email, "recipient@example.com");
    assert_eq!(config.subject_prefix, "");
}

#[test]
fn config_reads_every_key() {
    let mut pairs = REQUIRED.to_vec();
    pairs.extend([("SMTP_SERVER", "mail.example.com"), ("SMTP_PORT", "2525"), ("EMAIL_SUBJECT_PREFIX", "[primes]")]);

    let config = EmailConfig::from_lookup(&lookup(&pairs)).unwrap().unwrap();

    assert_eq!(config.smtp_server, "mail.example.com");
    assert_eq!(config.smtp_port, 2525);
    assert_eq!(config.subject_prefix, "[primes]");
}

#[test]
fn config_is_absent_when_a_required_key_is_missing_or_empty() {
    for missing in ["SENDER_EMAIL", "SENDER_PASSWORD", "RECIPIENT_EMAIL"] {
        let without: Vec<_> = REQUIRED.iter().copied().filter(|(key, _)| *key != missing).collect();
        assert_eq!(EmailConfig::from_lookup(&lookup(&without)).unwrap(), None, "without {missing}");

        let mut emptied = without.clone();
        emptied.push((missing, ""));
        assert_eq!(EmailConfig::from_lookup(&lookup(&emptied)).unwrap(), None, "empty {missing}");
    }
}

#[test]
fn config_rejects_a_port_that_is_not_a_number() {
    let mut pairs = REQUIRED.to_vec();
    pairs.push(("SMTP_PORT", "five"));

    let error = EmailConfig::from_lookup(&lookup(&pairs)).unwrap_err();

    assert!(error.contains("SMTP_PORT"), "{error}");
}

#[test]
fn config_loads_from_the_env_file_in_the_data_folder() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".env"),
        "SMTP_SERVER=mail.example.com\nSMTP_PORT=2525\nSENDER_EMAIL=sender@example.com\nSENDER_PASSWORD=\"app password\"\nRECIPIENT_EMAIL=recipient@example.com\n",
    )
    .unwrap();

    let config = EmailConfig::load(dir.path()).unwrap().unwrap();

    assert_eq!(config.smtp_server, "mail.example.com");
    assert_eq!(config.smtp_port, 2525);
    assert_eq!(config.sender_password, "app password");
}

#[test]
fn config_is_absent_when_the_data_folder_has_no_env_file() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(EmailConfig::load(dir.path()).unwrap(), None);
}

#[test]
fn debug_output_does_not_show_the_password() {
    let config = EmailConfig::from_lookup(&lookup(&REQUIRED)).unwrap().unwrap();

    let shown = format!("{config:?}");

    assert!(!shown.contains("app-password"), "{shown}");
    assert!(shown.contains("sender@example.com"));
}

#[test]
fn outgoing_message_carries_sender_recipient_and_text() {
    let config = EmailConfig::from_lookup(&lookup(&REQUIRED)).unwrap().unwrap();
    let notifier = SmtpNotifier::new(config);

    let message = notifier.build_message(&new_match_email("", 2, -45.0, "(1 - neg(n))", 7)).unwrap();
    let text = String::from_utf8(message.formatted()).unwrap();

    assert!(text.contains("From: sender@example.com"), "{text}");
    assert!(text.contains("To: recipient@example.com"), "{text}");
    assert!(text.contains("Subject: "), "{text}");
}

#[test]
fn outgoing_message_rejects_a_malformed_address() {
    let mut pairs = REQUIRED.to_vec();
    pairs[2] = ("RECIPIENT_EMAIL", "not an address");
    let notifier = SmtpNotifier::new(EmailConfig::from_lookup(&lookup(&pairs)).unwrap().unwrap());

    let error = notifier.build_message(&new_match_email("", 2, -45.0, "sin(n)", 1)).unwrap_err();

    assert!(error.contains("RECIPIENT_EMAIL"), "{error}");
}
