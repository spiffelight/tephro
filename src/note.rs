use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_yaml::{Mapping, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoteType {
    Episode,
    Fact,
    Preference,
    Entity,
    /// The AI's own statements and self-knowledge.
    #[serde(rename = "self")]
    SelfNote,
}

impl NoteType {
    pub fn as_str(self) -> &'static str {
        match self {
            NoteType::Episode => "episode",
            NoteType::Fact => "fact",
            NoteType::Preference => "preference",
            NoteType::Entity => "entity",
            NoteType::SelfNote => "self",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "episode" => NoteType::Episode,
            "fact" => NoteType::Fact,
            "preference" => NoteType::Preference,
            "entity" => NoteType::Entity,
            "self" => NoteType::SelfNote,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    UserStated,
    Inferred,
    Companion,
    Imported,
    /// A stretch of the chat log itself (`Tephro::log_turn`).
    Transcript,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::UserStated => "user_stated",
            Source::Inferred => "inferred",
            Source::Companion => "companion",
            Source::Imported => "imported",
            Source::Transcript => "transcript",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim() {
            "user_stated" => Source::UserStated,
            "inferred" => Source::Inferred,
            "companion" => Source::Companion,
            "imported" => Source::Imported,
            "transcript" => Source::Transcript,
            _ => return None,
        })
    }
}

/// A (subject, attribute, value) fact, which lets the write path decide updates by rule.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Slot {
    pub subject: String,
    pub attribute: String,
    pub value: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimeSpan {
    pub lo: DateTime<Utc>,
    pub hi: DateTime<Utc>,
}

impl TimeSpan {
    pub fn overlaps(&self, other: &TimeSpan) -> bool {
        self.lo <= other.hi && other.lo <= self.hi
    }
}

/// Explicit lifecycle state of a memory across writes, supersession, contradiction, and deletion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoteLifecycle {
    /// Current memory with no active contradiction.
    Active,
    /// Current memory that conflicts with another memory at the same time; both stay visible and flagged.
    Contradicted,
    /// Historical version closed by a newer memory (`valid_to` is set).
    Superseded,
    /// Tombstoned in-memory slot awaiting compaction (never returned by `Tephro::note`).
    Deleted,
}

#[derive(Clone, Debug)]
pub struct Note {
    pub id: String,
    pub title: String,
    pub note_type: NoteType,
    pub source: Source,
    pub confidence: f32,
    pub entities: Vec<String>,
    pub aliases: Vec<String>,
    pub slot: Option<Slot>,
    pub event_time: Option<TimeSpan>,
    pub created: Option<DateTime<Utc>>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_to: Option<DateTime<Utc>>,
    pub supersedes: Option<String>,
    pub superseded_by: Option<String>,
    /// Notes this one conflicts with at the same time; both stay current and flagged.
    pub contradicts: Vec<String>,
    /// Host-supplied id of the write operation, for idempotent retries.
    pub op_id: Option<String>,
    /// The conversation turn this memory was written from.
    pub about_turn: Option<String>,
    pub tags: Vec<String>,
    pub body: String,
    /// Where the note lives in the vault, when it has a file.
    pub path: Option<PathBuf>,
    /// Frontmatter keys Tephro doesn't use (Obsidian's `cssclasses`, `publish`, a user's
    /// own fields), kept so rewriting a note never drops them.
    pub extra: Mapping,
}

/// Frontmatter keys Tephro reads itself; everything else goes to `Note::extra`.
const KNOWN_KEYS: [&str; 19] = [
    "id", "title", "type", "source", "confidence", "entities", "aliases", "slot", "event_time", "created", "valid_from",
    "valid_to", "supersedes", "superseded_by", "contradicts", "op_id", "about_turn", "tags", "path",
];

impl Note {
    pub fn new(id: impl Into<String>, title: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            note_type: NoteType::Fact,
            source: Source::UserStated,
            confidence: 1.0,
            entities: Vec::new(),
            aliases: Vec::new(),
            slot: None,
            event_time: None,
            created: None,
            valid_from: None,
            valid_to: None,
            supersedes: None,
            superseded_by: None,
            contradicts: Vec::new(),
            op_id: None,
            about_turn: None,
            tags: Vec::new(),
            body: body.into(),
            path: None,
            extra: Mapping::new(),
        }
    }

    pub fn lifecycle(&self) -> NoteLifecycle {
        if self.valid_to.is_some() {
            NoteLifecycle::Superseded
        } else if !self.contradicts.is_empty() {
            NoteLifecycle::Contradicted
        } else {
            NoteLifecycle::Active
        }
    }

    pub fn is_current(&self) -> bool {
        matches!(self.lifecycle(), NoteLifecycle::Active | NoteLifecycle::Contradicted)
    }

    /// The time a query's time span is compared against: when it happened, else when written.
    pub fn when(&self) -> Option<TimeSpan> {
        self.event_time.or_else(|| self.created.map(|t| TimeSpan { lo: t, hi: t }))
    }

    /// Serialize as Markdown with YAML frontmatter.
    pub fn to_markdown(&self) -> Result<String> {
        let mut m = Mapping::new();
        let mut put = |k: &str, v: Value| {
            m.insert(Value::String(k.into()), v);
        };
        put("id", self.id.clone().into());
        put("title", self.title.clone().into());
        put("type", self.note_type.as_str().into());
        put("source", self.source.as_str().into());
        put("confidence", Value::Number((self.confidence as f64).into()));
        let list = |xs: &[String]| Value::Sequence(xs.iter().cloned().map(Value::String).collect());
        if !self.entities.is_empty() {
            put("entities", list(&self.entities));
        }
        if !self.aliases.is_empty() {
            put("aliases", list(&self.aliases));
        }
        if let Some(s) = &self.slot {
            put("slot", serde_yaml::to_value(s)?);
        }
        if let Some(t) = &self.event_time {
            put("event_time", serde_yaml::to_value(t)?);
        }
        let ts = |t: &DateTime<Utc>| Value::String(t.to_rfc3339());
        if let Some(t) = &self.created {
            put("created", ts(t));
        }
        if let Some(t) = &self.valid_from {
            put("valid_from", ts(t));
        }
        if let Some(t) = &self.valid_to {
            put("valid_to", ts(t));
        }
        if let Some(s) = &self.supersedes {
            put("supersedes", s.clone().into());
        }
        if let Some(s) = &self.superseded_by {
            put("superseded_by", s.clone().into());
        }
        if !self.contradicts.is_empty() {
            put("contradicts", list(&self.contradicts));
        }
        if let Some(s) = &self.op_id {
            put("op_id", s.clone().into());
        }
        if let Some(s) = &self.about_turn {
            put("about_turn", s.clone().into());
        }
        if !self.tags.is_empty() {
            put("tags", list(&self.tags));
        }
        for (k, v) in &self.extra {
            if !m.contains_key(k) {
                m.insert(k.clone(), v.clone());
            }
        }
        let fm =serde_yaml::to_string(&Value::Mapping(m))?;
        Ok(format!("---\n{}---\n{}\n", fm, self.body.trim_end()))
    }

    /// Write atomically: temp file first, then rename over the target.
    pub fn write_atomic(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("md.tmp");
        std::fs::write(&tmp, self.to_markdown()?)?;
        std::fs::rename(&tmp, path).with_context(|| format!("renaming into {}", path.display()))?;
        Ok(())
    }
}

/// Lenient time parsing: RFC 3339, "YYYY-MM-DD HH:MM:SS+TZ", naive datetimes or dates.
pub fn parse_time(s: &str) -> Option<DateTime<Utc>> {
    let s = s.trim().trim_matches('"').trim_matches('\'');
    if let Ok(t) = DateTime::parse_from_rfc3339(s) {
        return Some(t.with_timezone(&Utc));
    }
    let t_sep = s.replacen(' ', "T", 1);
    if let Ok(t) = DateTime::parse_from_rfc3339(&t_sep) {
        return Some(t.with_timezone(&Utc));
    }
    for fmt in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"] {
        if let Ok(t) = NaiveDateTime::parse_from_str(&t_sep, fmt) {
            return Some(t.and_utc());
        }
    }
    NaiveDate::parse_from_str(s, "%Y-%m-%d").ok().map(|d| d.and_hms_opt(0, 0, 0).unwrap().and_utc())
}

/// Split Markdown into (frontmatter mapping, body). Invalid YAML falls back to a
/// line-based `key: value` parse, because real vaults contain hand-edited frontmatter.
pub fn split_frontmatter(text: &str) -> (Mapping, String) {
    let text = text.replace("\r\n", "\n");
    let Some(rest) = text.strip_prefix("---\n") else {
        return (Mapping::new(), text);
    };
    let Some(end) = rest.find("\n---") else {
        return (Mapping::new(), text);
    };
    let fm_text = &rest[..end];
    let after = rest[end + 4..].trim_start_matches('-');
    let body = after.strip_prefix('\n').unwrap_or(after).to_string();
    let mapping = match serde_yaml::from_str::<Value>(fm_text) {
        Ok(Value::Mapping(m)) => m,
        _ => {
            let mut m = Mapping::new();
            for line in fm_text.lines() {
                if line.starts_with([' ', '\t', '-']) {
                    continue;
                }
                if let Some((k, v)) = line.split_once(':') {
                    m.insert(Value::String(k.trim().into()), Value::String(v.trim().into()));
                }
            }
            m
        }
    };
    (mapping, body)
}

fn get_str(m: &Mapping, key: &str) -> Option<String> {
    match m.get(key)? {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn get_list(m: &Mapping, key: &str) -> Vec<String> {
    match m.get(key) {
        Some(Value::Sequence(xs)) => xs
            .iter()
            .filter_map(|x| match x {
                Value::String(s) => Some(s.clone()),
                Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
            .collect(),
        Some(Value::String(s)) => s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        _ => Vec::new(),
    }
}

/// The note's title: frontmatter `title`, else the first `# heading`, else `fallback`.
pub fn title_of(m: &Mapping, body: &str, fallback: &str) -> String {
    if let Some(t) = get_str(m, "title") {
        if !t.trim().is_empty() {
            return t.trim().to_string();
        }
    }
    for line in body.lines().take(20) {
        if let Some(h) = line.strip_prefix("# ") {
            return h.trim().to_string();
        }
    }
    fallback.to_string()
}

/// Parse a Tephro note. `fallback_id` is used when the frontmatter has no `id`.
pub fn parse_note(text: &str, path: Option<&Path>, fallback_id: &str) -> Note {
    let (m, body) = split_frontmatter(text);
    let stem = path.and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut note = Note::new(
        get_str(&m, "id").unwrap_or_else(|| fallback_id.to_string()),
        title_of(&m, &body, &stem),
        body,
    );
    note.note_type = get_str(&m, "type").and_then(|s| NoteType::parse(&s)).unwrap_or(NoteType::Fact);
    note.source = get_str(&m, "source").and_then(|s| Source::parse(&s)).unwrap_or(Source::UserStated);
    note.confidence = get_str(&m, "confidence").and_then(|s| s.parse().ok()).unwrap_or(1.0);
    note.entities = get_list(&m, "entities");
    note.aliases = get_list(&m, "aliases");
    note.tags = get_list(&m, "tags");
    note.slot = m.get("slot").and_then(|v| serde_yaml::from_value(v.clone()).ok());
    note.event_time = m.get("event_time").and_then(|v| serde_yaml::from_value(v.clone()).ok());
    note.created = get_str(&m, "created").and_then(|s| parse_time(&s));
    note.valid_from = get_str(&m, "valid_from").and_then(|s| parse_time(&s));
    note.valid_to = get_str(&m, "valid_to").and_then(|s| parse_time(&s));
    note.supersedes = get_str(&m, "supersedes");
    note.superseded_by = get_str(&m, "superseded_by");
    note.contradicts = get_list(&m, "contradicts");
    note.op_id = get_str(&m, "op_id");
    note.about_turn = get_str(&m, "about_turn");
    note.path = path.map(Path::to_path_buf);
    note.extra = m.into_iter().filter(|(k, _)| !k.as_str().is_some_and(|k| KNOWN_KEYS.contains(&k))).collect();
    note
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_markdown() {
        let mut n = Note::new("01ABC", "Anna moved", "Anna moved to Paris.");
        n.slot = Some(Slot { subject: "anna".into(), attribute: "lives_in".into(), value: "Paris".into() });
        n.created = parse_time("2026-10-24T10:12:00Z");
        let md = n.to_markdown().unwrap();
        let back = parse_note(&md, None, "x");
        assert_eq!(back.id, "01ABC");
        assert_eq!(back.title, "Anna moved");
        assert_eq!(back.slot, n.slot);
        assert_eq!(back.created, n.created);
        assert_eq!(back.body.trim(), "Anna moved to Paris.");
    }

    #[test]
    fn invalid_yaml_falls_back() {
        let text = "---\ntitle: The Burial\nsynopsis: The facility, the retrieval. Designation: UNBURIED.\n---\n# Heading\nBody";
        let n = parse_note(text, None, "fallback");
        assert_eq!(n.title, "The Burial");
        assert_eq!(n.id, "fallback");
    }

    #[test]
    fn parses_space_separated_timestamps() {
        let t = parse_time("2026-10-12 02:19:35+02:00").unwrap();
        assert_eq!(t.to_rfc3339(), "2026-10-12T00:19:35+00:00");
    }
}
