//! Read-only adapter for the copy of Juliette's data in `datasets/juliette/`.
//! Nothing here writes: notes are indexed in memory only.

use std::path::Path;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::Deserialize;

use crate::embed::fnv1a;
use crate::memory::{load_dir, Role, Turn};
use crate::note::{parse_time, Note, NoteType, Source};

#[cfg(test)]
mod tests {
    #[test]
    fn finds_dates_in_text() {
        let t = super::first_date("Opened 2026-10-12, evening.").unwrap();
        assert_eq!(t.to_rfc3339(), "2026-10-12T00:00:00+00:00");
        let t = super::first_date("# Log — 2026-10-23T09:35:16+02:00").unwrap();
        assert_eq!(t.to_rfc3339(), "2026-10-23T07:35:16+00:00");
        assert!(super::first_date("no date here 12345").is_none());
    }
}

/// Juliette's vault as Mneme notes. Folder decides the type; ids are derived from the
/// relative path, so they are stable across runs.
pub fn load_vault(root: &Path) -> Result<Vec<Note>> {
    let mut notes = load_dir(root).with_context(|| format!("loading {}", root.display()))?;
    for n in &mut notes {
        let rel = n
            .path
            .as_ref()
            .and_then(|p| p.strip_prefix(root).ok())
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let folder = rel.split('/').next().unwrap_or("");
        n.id = format!("j-{:016x}", fnv1a(rel.as_bytes()));
        // Juliette titles every remembered fact "Remembered about you"; use its first line.
        if n.title == "Remembered about you" {
            if let Some(line) = n.body.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with('#')) {
                n.title = crate::text::snippet(line, 90);
            }
        }
        if n.created.is_none() {
            n.created = first_date(&n.title).or_else(|| first_date(&n.body.chars().take(400).collect::<String>()));
        }
        // Last resort: the file's own creation time (kept by robocopy; reset by plain copies).
        if n.created.is_none() && std::env::var("MNEME_FS_DATES").is_ok() {
            n.created = n
                .path
                .as_ref()
                .and_then(|p| std::fs::metadata(p).ok())
                .and_then(|m| m.created().ok())
                .map(DateTime::<Utc>::from);
        }
        // People notes are facts about the user, not entity records.
        n.note_type = match folder {
            "Preferences" => NoteType::Preference,
            "Assistant" => NoteType::SelfNote,
            "Daily" | "Inbox" => NoteType::Episode,
            _ => NoteType::Fact,
        };
        n.source = Source::Imported;
        n.tags.push(folder.to_string());
        // Juliette's own read path; Mneme notes never point back into her folder.
        n.path = None;
    }
    Ok(notes)
}

const BOILERPLATE: [&str; 2] = [
    "Generated view. Edit through Juliette's character panel. External edits are preserved.",
    "Juliette's fictional background, not the user's biography or a shared encounter.",
];

/// Words that start with a capital in titles but are not names.
const NOT_NAMES: [&str; 40] = [
    "The", "And", "For", "With", "What", "Who", "Why", "How", "When", "His", "Her", "She", "Remembered", "About",
    "You", "Your", "Secret", "Room", "Notes", "Note", "Open", "Items", "Working", "Together", "Tools", "Limits",
    "Methods", "Creative", "Work", "Wants", "Prefers", "Has", "Likes", "Loves", "Writes", "Dislikes", "Among",
    "When", "Social", "Music",
];

/// Reshape Juliette's notes the way Mneme expects memories to look, without an LLM:
/// drop generated boilerplate, index long chapter texts by their opening only (they are
/// documents the memories point at, not memories), and turn names in titles into aliases.
/// The user's and companion's own names are skipped: every note is about them.
/// Only boilerplate removal is on by default: on the E1 labels, truncating chapters and
/// title-name aliases both lowered recall (TRAINING.md §8).
pub fn restructure(notes: &mut [Note]) {
    restructure_parts(notes, "boilerplate");
}

/// `restructure` with only the named parts (comma-separated), for ablations.
pub fn restructure_parts(notes: &mut [Note], parts: &str) {
    let on = |p: &str| parts.split(',').any(|x| x.trim() == p);
    for n in notes.iter_mut() {
        let mut body = n.body.clone();
        if on("boilerplate") {
            for b in BOILERPLATE {
                body = body.replace(b, "");
            }
        }
        let folder = n.tags.first().cloned().unwrap_or_default();
        if on("documents") && folder == "Projects" && body.len() > 12_000 {
            let cut: String = body.chars().take(1500).collect();
            body = format!("{cut}\n[full chapter text kept as a document, not indexed]");
            n.tags.push("document".into());
        }
        n.body = body;
        if !on("aliases") {
            continue;
        }
        for w in n.title.split(|c: char| !c.is_alphanumeric() && c != '\'') {
            let starts_upper = w.chars().next().is_some_and(char::is_uppercase);
            let is_name = starts_upper
                && w.chars().count() >= 3
                && !NOT_NAMES.contains(&w)
                && w != "Juliette" // the companion's own name is in every title
                && !w.chars().all(|c| c.is_uppercase() || c.is_ascii_digit());
            if is_name && !n.aliases.iter().any(|a| a == w) {
                n.aliases.push(w.to_string());
            }
        }
    }
}

/// First `YYYY-MM-DD` (optionally followed by `THH:MM:SS±HH:MM`) in `s`. Juliette notes
/// often carry their date only in the text ("Opened 2026-10-12", "creation date: …").
fn first_date(s: &str) -> Option<DateTime<Utc>> {
    let b = s.as_bytes();
    let digit = |i: usize| b.get(i).is_some_and(u8::is_ascii_digit);
    for i in 0..b.len().saturating_sub(9) {
        let is_date = (0..4).all(|k| digit(i + k)) && b[i + 4] == b'-' && digit(i + 5) && digit(i + 6) && b[i + 7] == b'-' && digit(i + 8) && digit(i + 9);
        if !is_date || (i > 0 && digit(i - 1)) {
            continue;
        }
        let rest = &s[i..];
        let long: String = rest.chars().take(25).collect();
        if let Some(t) = parse_time(&long) {
            return Some(t);
        }
        if let Some(t) = parse_time(&rest[..10]) {
            return Some(t);
        }
    }
    None
}

#[derive(Deserialize)]
struct RawMessage {
    #[serde(default)]
    id: Option<String>,
    role: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    at: Option<String>,
}

#[derive(Deserialize)]
struct RawConversation {
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    created: Option<String>,
    #[serde(default)]
    messages: Vec<RawMessage>,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub id: String,
    pub role: Role,
    pub text: String,
    pub at: Option<DateTime<Utc>>,
}

#[derive(Clone, Debug)]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub created: Option<DateTime<Utc>>,
    pub messages: Vec<Message>,
}

impl Conversation {
    /// The turns up to and including message `i`, as resolve() input.
    pub fn turns_until(&self, i: usize) -> Vec<Turn> {
        self.messages[..=i]
            .iter()
            .map(|m| Turn { role: m.role, text: m.text.clone() })
            .collect()
    }
}

pub fn load_conversations(dir: &Path) -> Result<Vec<Conversation>> {
    let mut out = Vec::new();
    let mut paths: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    for p in paths {
        let raw: RawConversation =
            serde_json::from_str(&std::fs::read_to_string(&p)?).with_context(|| format!("parsing {}", p.display()))?;
        let messages = raw
            .messages
            .into_iter()
            .enumerate()
            .filter_map(|(i, m)| {
                let role = match m.role.as_str() {
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    _ => return None,
                };
                Some(Message {
                    id: m.id.unwrap_or_else(|| format!("{}#{i}", raw.id)),
                    role,
                    text: m.text,
                    at: m.at.as_deref().and_then(parse_time),
                })
            })
            .collect();
        out.push(Conversation { id: raw.id, title: raw.title, created: raw.created.as_deref().and_then(parse_time), messages });
    }
    out.sort_by_key(|c| c.created);
    Ok(out)
}
