//! Derived data kept next to the vault in `<vault>/.tephro/`: the feedback log, the
//! passage-vector cache for slow embedders, and fitted decision parameters. Every record
//! names the memories it derives from, so `forget` can purge it (lineage).

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::reclog::RecordLog;

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::decision::DecisionParams;

/// One candidate as it was shown, with its rank, probability and features (numbers only).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Shown {
    pub id: String,
    pub rank: u32,
    pub p: f32,
    pub feats: Vec<f32>,
}

/// One turn's feedback. Holds ids and numbers, never memory or turn text.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FeedbackRow {
    pub turn_id: String,
    pub at: DateTime<Utc>,
    pub conv: Option<String>,
    pub shown: Vec<Shown>,
    pub g: Vec<f32>,
    pub none_p: f32,
    /// Probability that the shown order was used (1.0 without exploration).
    pub propensity: f32,
    pub used: Vec<String>,
    pub rejected: Vec<String>,
    /// The memory that was actually meant, when the host or user said so.
    pub correct: Option<String>,
    /// True when the host or user said no memory was meant.
    pub correct_none: bool,
}

impl FeedbackRow {
    pub fn mentions(&self, id: &str) -> bool {
        self.shown.iter().any(|s| s.id == id)
            || self.used.iter().any(|u| u == id)
            || self.rejected.iter().any(|u| u == id)
            || self.correct.as_deref() == Some(id)
    }
}

#[derive(Serialize, Deserialize)]
struct VecEntry {
    h: u64,
    u: String,
    v: Vec<f32>,
}

/// One correction suggesting that `term` is another name for memory `note`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AliasEvidence {
    pub term: String,
    pub note: String,
    pub turn: String,
    pub conv: Option<String>,
    pub at: DateTime<Utc>,
}

/// A learned alias: adopted after enough independent corrections; expires when unused.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LearnedAlias {
    pub term: String,
    pub note: String,
    pub learned_at: DateTime<Utc>,
    pub last_used: DateTime<Utc>,
}

/// Decision parameters with a version, so upgrades never change behaviour silently.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParamsFile {
    pub version: u32,
    pub params: DecisionParams,
    pub fitted_at: Option<DateTime<Utc>>,
    pub n_labels: usize,
    /// Set when a memory the fit was trained on has been forgotten.
    pub stale: bool,
    pub note: String,
}

pub struct Store {
    dir: PathBuf,
    snap: Mutex<Option<RecordLog>>,
    index: Mutex<Option<RecordLog>>,
    /// Held for the store's lifetime: one process per vault.
    _lock: std::fs::File,
}

/// One vault file as last seen: its path relative to the vault, size, modification time
/// and raw bytes. A file whose size and mtime still match is loaded from here, unopened.
#[derive(Clone, Debug)]
pub struct SnapEntry {
    pub rel: String,
    pub size: u64,
    pub mtime_ns: u64,
    pub bytes: Vec<u8>,
}

const SNAP_MAGIC: &[u8] = b"TPSNAP2\n";
const INDEX_MAGIC: &[u8] = b"TPINDEX1\n";

fn with_log<T>(slot: &Mutex<Option<RecordLog>>, f: impl FnOnce(&mut RecordLog) -> Result<T>) -> Result<T> {
    match slot.lock().unwrap().as_mut() {
        Some(l) => f(l),
        None => anyhow::bail!("log not opened"),
    }
}

fn read_lines<T: for<'de> Deserialize<'de>>(path: &Path) -> Vec<T> {
    std::fs::read_to_string(path)
        .map(|s| s.lines().filter_map(|l| serde_json::from_str(l).ok()).collect())
        .unwrap_or_default()
}

fn write_lines<T: Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    for r in rows {
        writeln!(f, "{}", serde_json::to_string(r)?)?;
    }
    f.flush()?;
    f.into_inner()?.sync_all()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

impl Store {
    pub fn open(vault: &Path) -> Result<Self> {
        let dir = vault.join(".tephro");
        std::fs::create_dir_all(&dir)?;
        // An OS file lock (released automatically if the process dies), so a second
        // process fails cleanly instead of corrupting the logs.
        let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("lock"))?;
        if lock.try_lock().is_err() {
            anyhow::bail!("the vault {} is already open in another process", vault.display());
        }
        Ok(Self { dir, snap: Mutex::new(None), index: Mutex::new(None), _lock: lock })
    }

    fn feedback_path(&self) -> PathBuf {
        self.dir.join("feedback.jsonl")
    }

    fn vectors_path(&self, model: &str) -> PathBuf {
        let safe: String = model.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
        self.dir.join(format!("vectors-{safe}.jsonl"))
    }

    fn params_path(&self) -> PathBuf {
        self.dir.join("params.json")
    }

    pub fn append_feedback(&self, row: &FeedbackRow) -> Result<()> {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(self.feedback_path())?;
        writeln!(f, "{}", serde_json::to_string(row)?)?;
        Ok(())
    }

    pub fn feedback(&self) -> Vec<FeedbackRow> {
        read_lines(&self.feedback_path())
    }

    /// Cached passage vectors for `model`: text hash → (memory id, vector).
    pub fn load_vectors(&self, model: &str) -> HashMap<u64, (String, Vec<f32>)> {
        read_lines::<VecEntry>(&self.vectors_path(model)).into_iter().map(|e| (e.h, (e.u, e.v))).collect()
    }

    pub fn append_vectors(&self, model: &str, entries: &[(u64, String, Vec<f32>)]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut f = std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(self.vectors_path(model))?);
        for (h, u, v) in entries {
            writeln!(f, "{}", serde_json::to_string(&VecEntry { h: *h, u: u.clone(), v: v.clone() })?)?;
        }
        Ok(())
    }

    pub fn alias_evidence(&self) -> Vec<AliasEvidence> {
        read_lines(&self.dir.join("alias-evidence.jsonl"))
    }

    pub fn add_alias_evidence(&self, e: &AliasEvidence) -> Result<()> {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(self.dir.join("alias-evidence.jsonl"))?;
        writeln!(f, "{}", serde_json::to_string(e)?)?;
        Ok(())
    }

    pub fn learned_aliases(&self) -> Vec<LearnedAlias> {
        read_lines(&self.dir.join("aliases.jsonl"))
    }

    pub fn save_learned_aliases(&self, all: &[LearnedAlias]) -> Result<()> {
        write_lines(&self.dir.join("aliases.jsonl"), all)
    }

    pub fn load_params(&self) -> Option<ParamsFile> {
        std::fs::read_to_string(self.params_path()).ok().and_then(|s| serde_json::from_str(&s).ok())
    }

    pub fn save_params(&self, p: &ParamsFile) -> Result<()> {
        let tmp = self.params_path().with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(p)?)?;
        std::fs::rename(&tmp, self.params_path())?;
        Ok(())
    }

    /// Open the vault snapshot log and return every file in it, keyed by relative path.
    /// A snapshot in the old whole-file format (`snapshot.bin`) is deleted: it is rebuilt
    /// from the vault on this open.
    pub fn load_snapshot(&self) -> Result<HashMap<String, SnapEntry>> {
        let _ = std::fs::remove_file(self.dir.join("snapshot.bin"));
        let (log, payloads) = RecordLog::open_or_reset(&self.dir.join("snapshot.log"), SNAP_MAGIC)?;
        *self.snap.lock().unwrap() = Some(log);
        Ok(payloads
            .into_iter()
            .filter_map(|(rel, p)| {
                let size = u64::from_le_bytes(p.get(0..8)?.try_into().ok()?);
                let mtime_ns = u64::from_le_bytes(p.get(8..16)?.try_into().ok()?);
                Some((rel.clone(), SnapEntry { rel, size, mtime_ns, bytes: p[16..].to_vec() }))
            })
            .collect())
    }

    /// Insert or replace one file in the snapshot; the previous copy is scrubbed in place.
    pub fn snapshot_put(&self, e: &SnapEntry) -> Result<()> {
        let mut payload = Vec::with_capacity(16 + e.bytes.len());
        payload.extend_from_slice(&e.size.to_le_bytes());
        payload.extend_from_slice(&e.mtime_ns.to_le_bytes());
        payload.extend_from_slice(&e.bytes);
        with_log(&self.snap, |l| l.put(&e.rel, &payload))
    }

    /// Insert or replace many files in one batched write syscall.
    pub fn snapshot_put_batch(&self, entries: &[&SnapEntry]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let items: Vec<(&str, Vec<u8>)> = entries
            .iter()
            .map(|e| {
                let mut payload = Vec::with_capacity(16 + e.bytes.len());
                payload.extend_from_slice(&e.size.to_le_bytes());
                payload.extend_from_slice(&e.mtime_ns.to_le_bytes());
                payload.extend_from_slice(&e.bytes);
                (e.rel.as_str(), payload)
            })
            .collect();
        with_log(&self.snap, |l| l.put_batch(&items))
    }

    /// Drop one file from the snapshot, scrubbing its bytes in place.
    pub fn snapshot_remove(&self, rel: &str) -> Result<bool> {
        with_log(&self.snap, |l| l.remove(rel))
    }

    /// Open the index log: per note (keyed by relative path), its file hash and indexed data.
    pub fn load_index(&self) -> Result<HashMap<String, Vec<u8>>> {
        let (log, payloads) = RecordLog::open_or_reset(&self.dir.join("index.log"), INDEX_MAGIC)?;
        *self.index.lock().unwrap() = Some(log);
        Ok(payloads)
    }

    pub fn index_put(&self, rel: &str, payload: &[u8]) -> Result<()> {
        with_log(&self.index, |l| l.put(rel, payload))
    }

    pub fn index_put_batch(&self, entries: &[(String, Vec<u8>)]) -> Result<()> {
        with_log(&self.index, |l| l.put_batch(entries))
    }

    pub fn index_remove(&self, rel: &str) -> Result<bool> {
        with_log(&self.index, |l| l.remove(rel))
    }

    /// fsync both logs, and compact any that is more than 30% dead (and over 1 MB dead).
    pub fn checkpoint(&self) -> Result<Vec<String>> {
        let mut compacted = Vec::new();
        for (name, slot) in [("snapshot", &self.snap), ("index", &self.index)] {
            if let Some(l) = slot.lock().unwrap().as_mut() {
                l.flush()?;
                if l.compact_if(0.3, 1 << 20)? {
                    compacted.push(name.to_string());
                }
            }
        }
        Ok(compacted)
    }

    /// fsync both logs (used before reporting a `forget` as done).
    pub fn flush(&self) -> Result<()> {
        for slot in [&self.snap, &self.index] {
            if let Some(l) = slot.lock().unwrap().as_mut() {
                l.flush()?;
            }
        }
        Ok(())
    }

    /// Remove everything derived from memory `id`. Returns what was touched.
    pub fn purge(&self, id: &str) -> Result<Vec<String>> {
        let mut purged = Vec::new();
        let ev = self.alias_evidence();
        let keep: Vec<&AliasEvidence> = ev.iter().filter(|e| e.note != id).collect();
        if keep.len() < ev.len() {
            write_lines(&self.dir.join("alias-evidence.jsonl"), &keep)?;
            purged.push(format!("alias_evidence:{}", ev.len() - keep.len()));
        }
        let al = self.learned_aliases();
        let keep: Vec<LearnedAlias> = al.iter().filter(|a| a.note != id).cloned().collect();
        if keep.len() < al.len() {
            self.save_learned_aliases(&keep)?;
            purged.push(format!("learned_aliases:{}", al.len() - keep.len()));
        }
        let rows = self.feedback();
        let keep: Vec<FeedbackRow> = rows.iter().filter(|r| !r.mentions(id)).cloned().collect();
        let dropped = rows.len() - keep.len();
        if dropped > 0 {
            write_lines(&self.feedback_path(), &keep)?;
            purged.push(format!("feedback_log:{dropped}"));
            if let Some(mut p) = self.load_params() {
                if p.fitted_at.is_some() {
                    p.stale = true;
                    p.note = format!("trained on rows that mentioned a forgotten memory; refit to clear ({id})");
                    self.save_params(&p)?;
                    purged.push("params:marked_stale".into());
                }
            }
        }
        for entry in std::fs::read_dir(&self.dir)? {
            let path = entry?.path();
            let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            if name.starts_with("vectors-") && name.ends_with(".jsonl") {
                let all: Vec<VecEntry> = read_lines(&path);
                let keep: Vec<&VecEntry> = all.iter().filter(|e| e.u != id).collect();
                if keep.len() < all.len() {
                    write_lines(&path, &keep)?;
                    purged.push(format!("vector_cache:{}", all.len() - keep.len()));
                }
            }
        }
        Ok(purged)
    }
}
