//! Universal importer for ChatGPT (`conversations.json`), Claude (`conversations.json`),
//! OpenAI / ShareGPT JSON & JSONL transcripts, and plain `.txt` / `.md` files or folders.
//!
//! Imports are idempotent: conversations get deterministic IDs so re-running an import skips
//! already-ingested threads (`skipped_existing`), and imported text notes carry deterministic
//! `op_id`s.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::Serialize;
use serde_json::Value;

use crate::embed::fnv1a;
use crate::note::{parse_note, parse_time, NoteType, Source};
use crate::{Tephro, NewNote, Relation, Role};

#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct ImportReport {
    pub conversations: usize,
    pub turns: usize,
    pub transcript_chunks: usize,
    pub notes: usize,
    pub skipped_existing: usize,
}

impl ImportReport {
    pub fn add(&mut self, other: ImportReport) {
        self.conversations += other.conversations;
        self.turns += other.turns;
        self.transcript_chunks += other.transcript_chunks;
        self.notes += other.notes;
        self.skipped_existing += other.skipped_existing;
    }
}

struct ParsedTurn {
    role: Role,
    text: String,
    at: Option<DateTime<Utc>>,
}

struct ParsedConv {
    id: String,
    turns: Vec<ParsedTurn>,
}

fn parse_any_time(v: &Value) -> Option<DateTime<Utc>> {
    if let Some(f) = v.as_f64() {
        if f > 0.0 {
            let secs = f.trunc() as i64;
            let nanos = ((f.fract().abs()) * 1e9) as u32;
            return DateTime::from_timestamp(secs, nanos.min(999_999_999));
        }
    }
    if let Some(i) = v.as_i64() {
        if i > 10_000_000_000 {
            return DateTime::from_timestamp_millis(i);
        } else if i > 0 {
            return DateTime::from_timestamp(i, 0);
        }
    }
    v.as_str().and_then(parse_time)
}

fn parse_role(s: &str) -> Option<Role> {
    match s.trim().to_ascii_lowercase().as_str() {
        "user" | "human" | "prompter" => Some(Role::User),
        "assistant" | "gpt" | "bot" | "model" | "claude" | "ai" => Some(Role::Assistant),
        _ => None,
    }
}

fn extract_chatgpt_text(msg: &Value) -> String {
    let content = &msg["content"];
    if let Some(parts) = content["parts"].as_array() {
        let mut pieces = Vec::new();
        for p in parts {
            if let Some(s) = p.as_str() {
                if !s.trim().is_empty() {
                    pieces.push(s.trim().to_string());
                }
            } else if let Some(s) = p["text"].as_str() {
                if !s.trim().is_empty() {
                    pieces.push(s.trim().to_string());
                }
            }
        }
        return pieces.join("\n");
    }
    content["text"].as_str().unwrap_or_default().trim().to_string()
}

fn parse_chatgpt_conv(obj: &Value) -> Option<ParsedConv> {
    let mapping = obj.get("mapping")?.as_object()?;
    let mut ordered_nodes: Vec<&Value> = Vec::new();
    if let Some(mut cur) = obj["current_node"].as_str() {
        let mut guard = 0usize;
        while let Some(node) = mapping.get(cur) {
            ordered_nodes.push(node);
            guard += 1;
            if guard > mapping.len() + 2 {
                break;
            }
            match node["parent"].as_str() {
                Some(p) if !p.is_empty() => cur = p,
                _ => break,
            }
        }
        ordered_nodes.reverse();
    } else {
        let mut keyed: Vec<(Option<DateTime<Utc>>, &String, &Value)> = mapping
            .iter()
            .map(|(k, n)| (parse_any_time(&n["message"]["create_time"]), k, n))
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        ordered_nodes.extend(keyed.into_iter().map(|(_, _, n)| n));
    }

    let conv_created = parse_any_time(&obj["create_time"]);
    let mut turns = Vec::new();
    for node in ordered_nodes {
        let msg = &node["message"];
        if msg.is_null() {
            continue;
        }
        let Some(role) = msg["author"]["role"].as_str().and_then(parse_role) else { continue };
        let text = extract_chatgpt_text(msg);
        if text.is_empty() {
            continue;
        }
        let at = parse_any_time(&msg["create_time"]).or(conv_created);
        turns.push(ParsedTurn { role, text, at });
    }
    if turns.is_empty() {
        return None;
    }
    let raw_id = obj["id"]
        .as_str()
        .or_else(|| obj["conversation_id"].as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{:016x}", hash_turns(&turns)));
    Some(ParsedConv { id: format!("imp-{raw_id}"), turns })
}

fn parse_claude_conv(obj: &Value) -> Option<ParsedConv> {
    let msgs = obj.get("chat_messages")?.as_array()?;
    let conv_created = parse_any_time(&obj["created_at"]);
    let mut turns = Vec::new();
    for m in msgs {
        let Some(role) = m["sender"].as_str().or_else(|| m["role"].as_str()).and_then(parse_role) else {
            continue;
        };
        let mut text = m["text"].as_str().unwrap_or_default().trim().to_string();
        if text.is_empty() {
            if let Some(arr) = m["content"].as_array() {
                let parts: Vec<&str> = arr
                    .iter()
                    .filter(|b| b["type"].as_str().unwrap_or("text") == "text")
                    .filter_map(|b| b["text"].as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                text = parts.join("\n");
            }
        }
        if text.is_empty() {
            continue;
        }
        let at = parse_any_time(&m["created_at"]).or_else(|| parse_any_time(&m["updated_at"])).or(conv_created);
        turns.push(ParsedTurn { role, text, at });
    }
    if turns.is_empty() {
        return None;
    }
    let raw_id = obj["uuid"]
        .as_str()
        .or_else(|| obj["id"].as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{:016x}", hash_turns(&turns)));
    Some(ParsedConv { id: format!("imp-{raw_id}"), turns })
}

fn parse_turn_item(item: &Value, fallback_at: Option<DateTime<Utc>>) -> Option<ParsedTurn> {
    let role_str = item["role"].as_str().or_else(|| item["from"].as_str()).or_else(|| item["sender"].as_str())?;
    let role = parse_role(role_str)?;
    let text = item["content"]
        .as_str()
        .or_else(|| item["text"].as_str())
        .or_else(|| item["value"].as_str())
        .unwrap_or_default()
        .trim()
        .to_string();
    if text.is_empty() {
        return None;
    }
    let at = parse_any_time(&item["at"])
        .or_else(|| parse_any_time(&item["created_at"]))
        .or_else(|| parse_any_time(&item["create_time"]))
        .or_else(|| parse_any_time(&item["timestamp"]))
        .or(fallback_at);
    Some(ParsedTurn { role, text, at })
}

fn parse_generic_conv(obj: &Value) -> Option<ParsedConv> {
    let arr = obj["messages"]
        .as_array()
        .or_else(|| obj["turns"].as_array())
        .or_else(|| obj["conversations"].as_array())?;
    let base_at = parse_any_time(&obj["created"])
        .or_else(|| parse_any_time(&obj["created_at"]))
        .or_else(|| parse_any_time(&obj["create_time"]));
    let turns: Vec<ParsedTurn> = arr.iter().filter_map(|t| parse_turn_item(t, base_at)).collect();
    if turns.is_empty() {
        return None;
    }
    let raw_id = obj["id"]
        .as_str()
        .or_else(|| obj["conv"].as_str())
        .or_else(|| obj["uuid"].as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{:016x}", hash_turns(&turns)));
    Some(ParsedConv { id: format!("imp-{raw_id}"), turns })
}

fn hash_turns(turns: &[ParsedTurn]) -> u64 {
    let mut buf = Vec::new();
    for t in turns {
        buf.push(match t.role {
            Role::User => b'u',
            Role::Assistant => b'a',
        });
        buf.extend_from_slice(t.text.as_bytes());
        buf.push(b'\n');
    }
    fnv1a(&buf)
}

fn ingest_conv(m: &mut Tephro, conv: ParsedConv, report: &mut ImportReport) -> Result<()> {
    if m.has_conversation(&conv.id) {
        report.skipped_existing += 1;
        return Ok(());
    }
    let mut chunks = 0usize;
    let n_turns = conv.turns.len();
    for t in conv.turns {
        if m.log_turn(&conv.id, t.role, &t.text, t.at)?.is_some() {
            chunks += 1;
        }
    }
    chunks += m.flush_logs()?.len();
    report.conversations += 1;
    report.turns += n_turns;
    report.transcript_chunks += chunks;
    Ok(())
}

fn ingest_note_obj(m: &mut Tephro, obj: &Value, report: &mut ImportReport) -> Result<bool> {
    let title = obj["title"].as_str().unwrap_or_default().trim();
    let body = obj["body"]
        .as_str()
        .or_else(|| obj["text"].as_str())
        .or_else(|| obj["content"].as_str())
        .unwrap_or_default()
        .trim();
    if title.is_empty() && body.is_empty() {
        return Ok(false);
    }
    let eff_title = if title.is_empty() { crate::text::snippet(body, 60) } else { title.to_string() };
    let mut n = NewNote::new(&eff_title, body);
    n.source = Source::Imported;
    if let Some(t) = obj["type"].as_str() {
        n.note_type = match t {
            "episode" => NoteType::Episode,
            "preference" => NoteType::Preference,
            "entity" => NoteType::Entity,
            "self" => NoteType::SelfNote,
            _ => NoteType::Fact,
        };
    }
    n.created = parse_any_time(&obj["created"]).or_else(|| parse_any_time(&obj["created_at"]));
    n.op_id = Some(
        obj["op_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("imp-n-{:016x}", fnv1a(format!("{eff_title}\n{body}").as_bytes()))),
    );
    let r = m.remember(n)?;
    if r.relation == Relation::Duplicate {
        report.skipped_existing += 1;
    } else {
        report.notes += 1;
    }
    Ok(true)
}

/// Import conversations or notes from a parsed JSON value (ChatGPT export, Claude export,
/// ShareGPT/OpenAI array or object, or `{"notes": [...]}`).
pub fn import_json(m: &mut Tephro, val: &Value) -> Result<ImportReport> {
    let mut report = ImportReport::default();
    match val {
        Value::Array(items) => {
            if items.is_empty() {
                return Ok(report);
            }
            // Check if the array itself is a single flat conversation (`[{"role": "user", "content": ...}]`).
            if items.first().and_then(|x| parse_turn_item(x, None)).is_some() {
                let turns: Vec<ParsedTurn> = items.iter().filter_map(|x| parse_turn_item(x, None)).collect();
                if !turns.is_empty() {
                    let id = format!("imp-{:016x}", hash_turns(&turns));
                    ingest_conv(m, ParsedConv { id, turns }, &mut report)?;
                }
                return Ok(report);
            }
            for item in items {
                if let Some(c) = parse_chatgpt_conv(item).or_else(|| parse_claude_conv(item)).or_else(|| parse_generic_conv(item)) {
                    ingest_conv(m, c, &mut report)?;
                } else {
                    ingest_note_obj(m, item, &mut report)?;
                }
            }
        }
        Value::Object(map) => {
            if let Some(c) = parse_chatgpt_conv(val).or_else(|| parse_claude_conv(val)).or_else(|| parse_generic_conv(val)) {
                ingest_conv(m, c, &mut report)?;
                return Ok(report);
            }
            for key in ["conversations", "data", "items", "threads", "chats"] {
                if let Some(sub) = map.get(key) {
                    if sub.is_array() {
                        report.add(import_json(m, sub)?);
                        return Ok(report);
                    }
                }
            }
            for key in ["notes", "memories", "texts"] {
                if let Some(arr) = map.get(key).and_then(Value::as_array) {
                    for item in arr {
                        ingest_note_obj(m, item, &mut report)?;
                    }
                    return Ok(report);
                }
            }
            ingest_note_obj(m, val, &mut report)?;
        }
        _ => bail!("expected a JSON array or object to import"),
    }
    Ok(report)
}

/// Import newline-delimited JSON (`.jsonl` / `.ndjson`): either one conversation/note per
/// line or one message turn per line.
pub fn import_jsonl(m: &mut Tephro, raw: &str) -> Result<ImportReport> {
    let mut report = ImportReport::default();
    let mut loose_turns: Vec<ParsedTurn> = Vec::new();
    for (line_no, line) in raw.lines().enumerate() {
        let line = line.trim_start_matches('\u{feff}').trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).with_context(|| format!("invalid JSON on line {}", line_no + 1))?;
        if let Some(t) = parse_turn_item(&v, None) {
            loose_turns.push(t);
        } else {
            if !loose_turns.is_empty() {
                let turns = std::mem::take(&mut loose_turns);
                let id = format!("imp-{:016x}", hash_turns(&turns));
                ingest_conv(m, ParsedConv { id, turns }, &mut report)?;
            }
            report.add(import_json(m, &v)?);
        }
    }
    if !loose_turns.is_empty() {
        let id = format!("imp-{:016x}", hash_turns(&loose_turns));
        ingest_conv(m, ParsedConv { id, turns: loose_turns }, &mut report)?;
    }
    Ok(report)
}

/// Import a plain `.txt` or `.md` document as an idempotent `Imported` memory note.
pub fn import_text_doc(m: &mut Tephro, label: &str, raw: &str, is_markdown: bool) -> Result<ImportReport> {
    let mut report = ImportReport::default();
    let trimmed = raw.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Ok(report);
    }
    let fallback_stem = Path::new(label)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Imported note".into());
    let mut new_note = if is_markdown {
        let parsed = parse_note(trimmed, None, "tmp");
        let title = if parsed.title.trim().is_empty() || parsed.title == "tmp" {
            fallback_stem
        } else {
            parsed.title
        };
        let mut n = NewNote::new(title, parsed.body);
        n.note_type = parsed.note_type;
        n.aliases = parsed.aliases;
        n.tags = parsed.tags;
        n.event_time = parsed.event_time;
        n.created = parsed.created;
        n.valid_from = parsed.valid_from;
        n
    } else {
        let mut lines = trimmed.lines();
        let first = lines.next().unwrap_or_default().trim();
        let rest = lines.collect::<Vec<_>>().join("\n").trim().to_string();
        let (title, body) = if !rest.is_empty() && first.len() <= 80 {
            (first.trim_start_matches('#').trim().to_string(), rest)
        } else {
            (fallback_stem, trimmed.to_string())
        };
        NewNote::new(title, body)
    };
    new_note.source = Source::Imported;
    new_note.op_id = Some(format!("imp-f-{:016x}", fnv1a(format!("{label}\n{trimmed}").as_bytes())));
    let r = m.remember(new_note)?;
    if r.relation == Relation::Duplicate {
        report.skipped_existing += 1;
    } else {
        report.notes += 1;
    }
    Ok(report)
}

/// Import a file or directory (`.json`, `.jsonl`, `.ndjson`, `.txt`, `.md`).
pub fn import_path(m: &mut Tephro, path: &Path) -> Result<ImportReport> {
    if !path.exists() {
        bail!("import path does not exist: {}", path.display());
    }
    if path.is_dir() {
        // If it is an extracted ChatGPT/Claude export folder with `conversations.json` at top,
        // import `conversations.json` directly rather than miscellaneous metadata JSON files.
        let conv_json = path.join("conversations.json");
        if conv_json.is_file() {
            return import_path(m, &conv_json);
        }
        let mut files: Vec<PathBuf> = Vec::new();
        let mut stack = vec![path.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir)? {
                let entry = entry?;
                let p = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') {
                    continue;
                }
                if entry.file_type()?.is_dir() {
                    stack.push(p);
                } else {
                    files.push(p);
                }
            }
        }
        files.sort();
        let mut total = ImportReport::default();
        for f in files {
            let ext = f.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            if matches!(ext.as_str(), "json" | "jsonl" | "ndjson" | "txt" | "md") {
                let rel = f.strip_prefix(path).unwrap_or(&f).to_string_lossy().replace('\\', "/");
                total.add(import_single_file(m, &f, &rel)?);
            }
        }
        return Ok(total);
    }
    let label = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "import".into());
    import_single_file(m, path, &label)
}

fn import_single_file(m: &mut Tephro, file: &Path, label: &str) -> Result<ImportReport> {
    let ext = file.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let raw = std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
    match ext.as_str() {
        "json" => {
            let val: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
                .with_context(|| format!("parsing JSON {}", file.display()))?;
            import_json(m, &val)
        }
        "jsonl" | "ndjson" => import_jsonl(m, &raw),
        "md" => import_text_doc(m, label, &raw, true),
        "txt" => import_text_doc(m, label, &raw, false),
        other => bail!("unsupported import file extension .{other} (expected .json, .jsonl, .txt, or .md)"),
    }
}

/// Export helper map for quick inspection in tests.
pub fn supported_formats() -> HashMap<&'static str, &'static str> {
    HashMap::from([
        ("chatgpt", "ChatGPT conversations.json export (mapping tree)"),
        ("claude", "Claude conversations.json export (chat_messages)"),
        ("openai_jsonl", "OpenAI / ShareGPT JSON or JSONL messages"),
        ("text_markdown", "Plain .txt and .md files or directories"),
    ])
}
