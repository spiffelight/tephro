use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::types::Role;
use super::Tephro;
use crate::note::{Note, NoteType, Source, TimeSpan};
use crate::text;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct LogTurn {
    pub role: Role,
    pub text: String,
    pub at: DateTime<Utc>,
}

/// Ephemeral provenance for the caller that ingested the turns. Offsets
/// address the rendered note body, after relative-date annotation.
#[derive(Serialize)]
pub(crate) struct TurnSpan {
    id: String,
    role: Role,
    at: DateTime<Utc>,
    start: usize,
    end: usize,
}

impl Tephro {
    /// Add one chat turn to the conversation's log. Turns are buffered (and persisted to
    /// `.tephro/log-buffer.json`, so a crash loses nothing) until about `passage_chars` of
    /// text has gathered; then they become one `episode` note with source `transcript`,
    /// dated by its turns, under `chat/`. Returns the note's id when one was written.
    pub fn log_turn(&mut self, conv: &str, role: Role, text: &str, at: Option<DateTime<Utc>>) -> Result<Option<String>> {
        self.log_traced(conv, role, text, at, None)
    }

    pub(crate) fn log_traced(&mut self, conv: &str, role: Role, text: &str, at: Option<DateTime<Utc>>, spans: Option<&mut Vec<TurnSpan>>) -> Result<Option<String>> {
        let text = text.trim();
        if text.is_empty() {
            return Ok(None);
        }
        let at = at.unwrap_or_else(|| (self.clock)());
        let text = if self.cfg.resolve_dates { crate::timeparse::annotate_dates(text, at) } else { text.to_string() };
        let buf = self.log.entry(conv.to_string()).or_default();
        buf.push(LogTurn { role, text, at });
        let full = buf.iter().map(|t| t.text.len()).sum::<usize>() >= self.cfg.passage_chars;
        let id = if full { self.flush_log(conv, spans)? } else { None };
        self.save_log_buffer()?;
        Ok(id)
    }

    /// Transcript notes next to `id` in its conversation (up to `n` before and after), in
    /// time order and including `id` itself. Answers often span neighbouring turns.
    pub fn neighbours(&self, id: &str, n: usize) -> Vec<String> {
        let Some(&idx) = self.by_id.get(id) else { return Vec::new() };
        let note = &self.notes[idx as usize].note;
        let Some(list) = note.tags.get(1).filter(|_| note.source == Source::Transcript).and_then(|c| self.chats.get(c)) else {
            return vec![id.to_string()];
        };
        let Some(pos) = list.iter().position(|(_, i)| *i == idx) else { return vec![id.to_string()] };
        list[pos.saturating_sub(n)..(pos + n + 1).min(list.len())]
            .iter()
            .filter(|(_, i)| self.notes[*i as usize].is_live())
            .map(|(_, i)| self.notes[*i as usize].note.id.clone())
            .collect()
    }

    /// Whether this vault already has stored transcript chunks for conversation `conv`.
    pub fn has_conversation(&self, conv: &str) -> bool {
        self.chats.get(conv).is_some_and(|list| list.iter().any(|(_, i)| self.notes[*i as usize].is_live()))
    }

    /// Discard a conversation's buffered turns without writing them (the user asked for
    /// something said in it to be forgotten, or the chat was private).
    pub fn drop_log(&mut self, conv: &str) -> Result<()> {
        self.log.remove(conv);
        self.save_log_buffer()
    }

    /// Write every buffered conversation log out as notes. Returns the new ids.
    pub fn flush_logs(&mut self) -> Result<Vec<String>> {
        self.flush_traced(None)
    }

    pub(crate) fn flush_traced(&mut self, mut spans: Option<&mut Vec<TurnSpan>>) -> Result<Vec<String>> {
        let convs: Vec<String> = self.log.keys().cloned().collect();
        let mut ids = Vec::new();
        for c in convs {
            ids.extend(self.flush_log(&c, spans.as_deref_mut())?);
        }
        self.save_log_buffer()?;
        Ok(ids)
    }

    fn flush_log(&mut self, conv: &str, mut spans: Option<&mut Vec<TurnSpan>>) -> Result<Option<String>> {
        let Some(turns) = self.log.remove(conv) else { return Ok(None) };
        let (Some(first), Some(last)) = (turns.first(), turns.last()) else { return Ok(None) };
        let name = |r: Role| if r == Role::User { self.cfg.log_user_name.as_str() } else { self.cfg.log_assistant_name.as_str() };
        let opener = turns.iter().find(|t| t.role == Role::User).unwrap_or(first);
        let title = format!("Chat {}: {}", first.at.format("%Y-%m-%d %H:%M"), text::snippet(&opener.text, 70));
        let id = ulid::Ulid::new().to_string();
        let mut body = String::new();
        for t in &turns {
            if !body.is_empty() {
                body.push_str("\n\n");
            }
            let start = body.len();
            body.push_str(name(t.role));
            body.push_str(": ");
            body.push_str(&t.text);
            if let Some(out) = &mut spans {
                out.push(TurnSpan { id: id.clone(), role: t.role, at: t.at, start, end: body.len() });
            }
        }
        let mut note = Note::new(id.clone(), title, body);
        note.note_type = NoteType::Episode;
        note.source = Source::Transcript;
        note.created = Some(first.at);
        note.valid_from = Some(first.at);
        note.event_time = Some(TimeSpan { lo: first.at, hi: last.at });
        note.tags = vec!["chat".into(), conv.to_string()];
        let hash = self.write_new(&mut note)?;
        let idx = self.index_note(note, false);
        self.notes[idx as usize].src_hash = hash;
        Ok(Some(id))
    }

    fn save_log_buffer(&self) -> Result<()> {
        let Some(vault) = self.backend.path() else { return Ok(()) };
        let path = vault.join(".tephro").join("log-buffer.json");
        if self.log.is_empty() {
            let _ = std::fs::remove_file(&path);
            return Ok(());
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&self.log)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    /// Turns buffered by a previous process belong to a finished conversation: write them out.
    pub(super) fn recover_log_buffer(&mut self) -> Result<()> {
        let Some(vault) = self.backend.path() else { return Ok(()) };
        let Ok(bytes) = std::fs::read(vault.join(".tephro").join("log-buffer.json")) else { return Ok(()) };
        if let Ok(log) = serde_json::from_slice(&bytes) {
            self.log = log;
            self.flush_logs()?;
        }
        Ok(())
    }
}
