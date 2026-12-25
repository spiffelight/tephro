use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::{DateTime, Utc};
use rayon::prelude::*;

use super::learn::Session;
use super::types::{CheckpointReport, Config, OpenReport, SyncReport};
use super::{Tephro, VaultBackend, VaultWatch};
use crate::alias::AliasIndex;
use crate::bm25::Bm25;
use crate::embed::{fnv1a, Embedder};
use crate::index::{Bits, VecIndex};
use crate::note::{parse_note, Note, NoteType};
use crate::store::{SnapEntry, Store};

/// One note's indexed data, as stored in the index log: the file hash it was built from
/// and, per passage, the token count, term counts and vector.
struct IndexRecord {
    hash: u64,
    model: String,
    passage_chars: u32,
    passages: Vec<(u32, Vec<(String, u16)>, Vec<f32>)>,
}

impl IndexRecord {
    fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend_from_slice(&self.hash.to_le_bytes());
        o.extend_from_slice(&(self.model.len() as u16).to_le_bytes());
        o.extend_from_slice(self.model.as_bytes());
        o.extend_from_slice(&self.passage_chars.to_le_bytes());
        o.extend_from_slice(&(self.passages.len() as u32).to_le_bytes());
        for (tokens, terms, vec) in &self.passages {
            o.extend_from_slice(&tokens.to_le_bytes());
            o.extend_from_slice(&(terms.len() as u32).to_le_bytes());
            for (t, n) in terms {
                o.extend_from_slice(&(t.len() as u16).to_le_bytes());
                o.extend_from_slice(t.as_bytes());
                o.extend_from_slice(&n.to_le_bytes());
            }
            o.extend_from_slice(&(vec.len() as u32).to_le_bytes());
            vec.iter().for_each(|x| o.extend_from_slice(&x.to_le_bytes()));
        }
        o
    }

    fn decode(b: &[u8]) -> Option<Self> {
        let mut i = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> {
            let s = b.get(i..i + n)?;
            i += n;
            Some(s)
        };
        let u16_ = |s: &[u8]| u16::from_le_bytes([s[0], s[1]]);
        let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
        let hash = u64::from_le_bytes(take(8)?.try_into().ok()?);
        let ml = u16_(take(2)?) as usize;
        let model = String::from_utf8(take(ml)?.to_vec()).ok()?;
        let passage_chars = u32_(take(4)?);
        let np = u32_(take(4)?) as usize;
        let mut passages = Vec::with_capacity(np);
        for _ in 0..np {
            let tokens = u32_(take(4)?);
            let nt = u32_(take(4)?) as usize;
            let mut terms = Vec::with_capacity(nt);
            for _ in 0..nt {
                let tl = u16_(take(2)?) as usize;
                let t = String::from_utf8(take(tl)?.to_vec()).ok()?;
                terms.push((t, u16_(take(2)?)));
            }
            let d = u32_(take(4)?) as usize;
            let vec = take(d * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            passages.push((tokens, terms, vec));
        }
        Some(Self { hash, model, passage_chars, passages })
    }

    /// Lightweight decode skipping `Vec<f32>` allocations when vectors come from a zero-copy `mmap` slab.
    fn decode_terms_only(b: &[u8], expected_dim: usize) -> Option<(u64, String, u32, Vec<(u32, Vec<(String, u16)>)>)> {
        let mut i = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> {
            let s = b.get(i..i + n)?;
            i += n;
            Some(s)
        };
        let u16_ = |s: &[u8]| u16::from_le_bytes([s[0], s[1]]);
        let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
        let hash = u64::from_le_bytes(take(8)?.try_into().ok()?);
        let ml = u16_(take(2)?) as usize;
        let model = String::from_utf8(take(ml)?.to_vec()).ok()?;
        let passage_chars = u32_(take(4)?);
        let np = u32_(take(4)?) as usize;
        let mut passages = Vec::with_capacity(np);
        for _ in 0..np {
            let tokens = u32_(take(4)?);
            let nt = u32_(take(4)?) as usize;
            let mut terms = Vec::with_capacity(nt);
            for _ in 0..nt {
                let tl = u16_(take(2)?) as usize;
                let t = String::from_utf8(take(tl)?.to_vec()).ok()?;
                terms.push((t, u16_(take(2)?)));
            }
            let d = u32_(take(4)?) as usize;
            if d != expected_dim {
                return None;
            }
            let _ = take(d * 4)?;
            passages.push((tokens, terms));
        }
        Some((hash, model, passage_chars, passages))
    }
}

fn slab_fingerprint(model: &str, passage_chars: u32, dim: usize, ordered_notes: &[(String, u64, usize)]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(b"TPVSLAB1:");
    mix(model.as_bytes());
    mix(&passage_chars.to_le_bytes());
    mix(&(dim as u32).to_le_bytes());
    mix(&(ordered_notes.len() as u64).to_le_bytes());
    for (rel, src_hash, n_parts) in ordered_notes {
        mix(rel.as_bytes());
        mix(&[0]);
        mix(&src_hash.to_le_bytes());
        mix(&(*n_parts as u32).to_le_bytes());
    }
    h
}

fn read_current_slab_path(vault: &Path) -> Option<PathBuf> {
    let cur = std::fs::read_to_string(vault.join(".tephro").join("vecs.current")).ok()?;
    let name = cur.trim();
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return None;
    }
    let p = vault.join(".tephro").join(name);
    p.exists().then_some(p)
}

fn write_current_slab_pointer(vault: &Path, filename: &str) -> Result<()> {
    use std::io::Write;
    let dir = vault.join(".tephro");
    std::fs::create_dir_all(&dir)?;
    let tmp = dir.join("vecs.current.tmp");
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(filename.as_bytes())?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, dir.join("vecs.current"))?;
    Ok(())
}

fn cleanup_old_slabs(vault: &Path, keep_name: &str) {
    let dir = vault.join(".tephro");
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("vecs-") && name.ends_with(".slab") && name != keep_name {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

impl Tephro {
    /// Index notes, reusing cached vectors and term counts when file hash, embedder, and
    /// passage size match. When a valid `TPVSLAB1` matches the vault fingerprint, maps the
    /// quantized vector & IVF slab zero-copy via `mmap` (skipping all f32 vector decoding and
    /// k-means IVF rebuild). Returns `(reused, reindexed, from_mmap_slab)`.
    pub(super) fn load_notes(&mut self, notes: Vec<Note>, hashes: Vec<u64>, cached: HashMap<String, Vec<u8>>) -> (usize, usize, bool) {
        for (i, n) in notes.iter().enumerate() {
            if n.note_type == NoteType::Entity {
                self.alias.add(&n.title, i as u32);
            }
            for a in &n.aliases {
                self.alias.add(a, i as u32);
            }
        }
        self.alias.build();
        // The in-memory constructor has no persisted vectors to reconcile. Bound
        // temporary embeddings without splitting alias discovery or changing row order.
        if self.backend.path().is_none() && hashes.is_empty() && cached.is_empty() && notes.len() > 4096 {
            let count = notes.len();
            self.notes.reserve(count);
            self.bulk_loading = true;
            self.vecs.set_defer_ivf(true);
            let mut iter = notes.into_iter();
            loop {
                let batch: Vec<_> = iter.by_ref().take(4096).collect();
                if batch.is_empty() { break; }
                let parts: Vec<_> = batch.par_iter().map(|n| self.passages_of(n)).collect();
                let mut vectors = self.embed_passages(&batch, &parts).into_iter();
                let mut secondary = self.rerank.as_ref().map(|(r, _)|
                    r.embed_batch(&parts.iter().flatten().cloned().collect::<Vec<_>>()).into_iter());
                for (note, passages) in batch.into_iter().zip(parts) {
                    if let (Some((_, index)), Some(rows)) = (&mut self.rerank, &mut secondary) {
                        for row in rows.by_ref().take(passages.len()) { index.push(&row); }
                    }
                    let rows = vectors.by_ref().take(passages.len()).collect();
                    self.index_note_with(note, false, &passages, rows, None);
                }
            }
            self.bulk_loading = false;
            self.by_created.sort_unstable_by_key(|&(t, _)| t);
            self.vecs.finalize_ivf();
            if self.obsidian { self.resolve_all_obsidian_links(); }
            return (0, count, false);
        }
        let model = self.index_model();
        let pc = self.cfg.effective_index_passage_chars() as u32;
        let dim = self.embedder.dim();
        let parts: Vec<Vec<String>> = notes.par_iter().map(|n| self.passages_of(n)).collect();

        // Fast zero-copy `mmap` path: when no secondary reranker is configured and `.tephro/vecs.current`
        // points to a `TPVSLAB1` whose fingerprint and row count match the live vault exactly, map the
        // quantized vector + IVF slab directly and decode only BM25 term counts (zero f32 decode/IVF build).
        if self.rerank.is_none() && !notes.is_empty() {
            if let Some(vault) = self.backend.path().map(Path::to_path_buf) {
                if let Some(slab_path) = read_current_slab_path(&vault) {
                    let ordered: Option<Vec<(String, u64, usize)>> = notes
                        .iter()
                        .zip(&parts)
                        .enumerate()
                        .map(|(k, (n, p))| Some((self.rel_of(n)?, hashes.get(k).copied()?, p.len())))
                        .collect();
                    if let Some(ordered) = ordered {
                        let total_rows: usize = ordered.iter().map(|x| x.2).sum();
                        let fp = slab_fingerprint(&model, pc, dim, &ordered);
                        if let Ok(Some(slab)) = VecIndex::load_mmap_slab(&slab_path, fp, self.cfg.int8_threshold) {
                            if slab.len() == total_rows {
                                let decoded_terms: Vec<Option<Vec<(Vec<(String, u16)>, u32)>>> = ordered
                                    .par_iter()
                                    .map(|(rel, h, np)| {
                                        let (rh, rm, rpc, ps) = IndexRecord::decode_terms_only(cached.get(rel)?, dim)?;
                                        (rh == *h && rm == model && rpc == pc && ps.len() == *np)
                                            .then(|| ps.into_iter().map(|(tok, t)| (t, tok)).collect())
                                    })
                                    .collect();
                                if decoded_terms.iter().all(Option::is_some) {
                                    let count = notes.len();
                                    self.vecs = slab;
                                    self.notes.reserve(count);
                                    self.bulk_loading = true;
                                    let mut row_cursor = 0u32;
                                    for (k, ((n, p), t_opt)) in notes.into_iter().zip(parts).zip(decoded_terms).enumerate() {
                                        let idx = self.index_note_mapped(n, &p, &mut row_cursor, t_opt);
                                        self.notes[idx as usize].src_hash = hashes.get(k).copied().unwrap_or(0);
                                    }
                                    self.bulk_loading = false;
                                    self.by_created.sort_unstable_by_key(|&(t, _)| t);
                                    if self.obsidian {
                                        self.resolve_all_obsidian_links();
                                    }
                                    return (count, 0, true);
                                }
                            }
                        }
                    }
                }
            }
        }

        let reuse: Vec<Option<IndexRecord>> = notes
            .par_iter()
            .zip(&parts)
            .enumerate()
            .map(|(k, (n, p))| {
                let rel = self.rel_of(n)?;
                let r = IndexRecord::decode(cached.get(&rel)?)?;
                let dim_ok = r.passages.iter().all(|x| x.2.len() == dim);
                (r.hash == hashes.get(k).copied()? && r.model == model && r.passage_chars == pc && r.passages.len() == p.len() && dim_ok)
                    .then_some(r)
            })
            .collect();
        let fresh_notes: Vec<Note> = notes.iter().zip(&reuse).filter(|(_, r)| r.is_none()).map(|(n, _)| n.clone()).collect();
        let fresh_parts: Vec<Vec<String>> = parts.iter().zip(&reuse).filter(|(_, r)| r.is_none()).map(|(p, _)| p.clone()).collect();
        let mut fresh_vecs = self.embed_passages(&fresh_notes, &fresh_parts).into_iter();
        let mut rvecs = match &self.rerank {
            Some((r, _)) => r.embed_batch(&parts.iter().flatten().cloned().collect::<Vec<_>>()).into_iter(),
            None => Vec::new().into_iter(),
        };
        let (mut reused, mut reindexed) = (0, 0);
        self.notes.reserve(notes.len());
        self.bulk_loading = true;
        self.vecs.set_defer_ivf(true);
        for (k, ((n, p), rec)) in notes.into_iter().zip(parts).zip(reuse).enumerate() {
            if let Some((_, rv)) = &mut self.rerank {
                for x in rvecs.by_ref().take(p.len()) {
                    rv.push(&x);
                }
            }
            let rel = self.rel_of(&n);
            let idx = match rec {
                Some(r) => {
                    reused += 1;
                    let (vecs, terms): (Vec<Vec<f32>>, Vec<(Vec<(String, u16)>, u32)>) =
                        r.passages.into_iter().map(|(tokens, terms, v)| (v, (terms, tokens))).unzip();
                    self.index_note_with(n, false, &p, vecs, Some(terms))
                }
                None => {
                    reindexed += 1;
                    let v: Vec<Vec<f32>> = fresh_vecs.by_ref().take(p.len()).collect();
                    if let Some(rel) = &rel {
                        self.dirty.insert(rel.clone());
                    }
                    self.index_note_with(n, false, &p, v, None)
                }
            };
            self.notes[idx as usize].src_hash = hashes.get(k).copied().unwrap_or(0);
        }
        self.bulk_loading = false;
        self.by_created.sort_unstable_by_key(|&(t, _)| t);
        self.vecs.finalize_ivf();
        if self.obsidian {
            self.resolve_all_obsidian_links();
        }
        (reused, reindexed, false)
    }

    pub(super) fn rel_of(&self, n: &Note) -> Option<String> {
        Some(rel_path(self.backend.path()?, n.path.as_ref()?))
    }

    /// Persist what changed since the last checkpoint: index records for re-indexed
    /// notes, automatic in-memory tombstone compaction when dead passages exceed 40%,
    /// and fsync plus compaction of the snapshot and index logs.
    pub fn checkpoint(&mut self) -> Result<CheckpointReport> {
        let t = Instant::now();
        let mut report = CheckpointReport::default();
        let dead_rows = self.dead.count_ones();
        let total_rows = self.vecs.len();
        if dead_rows >= 512 && dead_rows * 5 >= total_rows * 2 && self.compact()? {
            report.compacted.push("memory".into());
        }
        if self.backend.store().is_none() {
            report.ms = t.elapsed().as_secs_f64() * 1000.0;
            return Ok(report);
        }
        let model = self.index_model();
        let pc = self.cfg.effective_index_passage_chars() as u32;
        let stem_bm25 = self.cfg.stem_bm25;
        let dirty: Vec<String> = self.dirty.drain().collect();
        let Some((vault, store)) = self.backend.open_parts() else { unreachable!() };
        let encoded: Vec<(String, Vec<u8>)> = dirty
            .par_iter()
            .filter_map(|rel| {
                let &idx = self.by_path.get(&vault.join(rel))?;
                let rec = &self.notes[idx as usize];
                if !rec.is_live() || rec.src_hash == 0 {
                    return None;
                }
                let parts = self.passages_of(&rec.note);
                if parts.len() != rec.rows.len() {
                    return None;
                }
                let passages = parts
                    .iter()
                    .zip(&rec.rows)
                    .map(|(p, row)| {
                        let (tokens, counts) = crate::bm25::passage_term_counts(p, stem_bm25);
                        (tokens, counts, self.vecs.row_f32(*row as usize))
                    })
                    .collect();
                let ir = IndexRecord { hash: rec.src_hash, model: model.clone(), passage_chars: pc, passages };
                Some((rel.clone(), ir.encode()))
            })
            .collect();
        report.index_written = encoded.len();
        store.index_put_batch(&encoded)?;
        report.compacted.extend(store.checkpoint()?);

        // Persist a generation-named zero-copy `TPVSLAB1` mmap slab whenever vectors are quantized
        // (int8) and either unmapped, updated since last checkpoint, or missing `vecs.current`.
        // Reorders rows into `stat_walk` path order if needed so the very next `open()` hits mmap.
        let vault_path = vault.to_path_buf();
        let slab_needed = self.vecs.is_int8()
            && self.rerank.is_none()
            && (!self.vecs.is_mapped()
                || report.index_written > 0
                || self.vecs.tail_bytes() > 0
                || read_current_slab_path(&vault_path).is_none());
        if slab_needed {
            let mut live_by_path: Vec<(PathBuf, String, u64, Vec<usize>)> = Vec::new();
            let mut all_valid = true;
            for rec in &self.notes {
                if !rec.is_live() {
                    continue;
                }
                let Some(ref p) = rec.note.path else {
                    all_valid = false;
                    break;
                };
                if rec.src_hash == 0 {
                    all_valid = false;
                    break;
                }
                let rel = rel_path(&vault_path, p);
                live_by_path.push((p.clone(), rel, rec.src_hash, rec.rows.iter().map(|&r| r as usize).collect()));
            }
            if all_valid && !live_by_path.is_empty() {
                live_by_path.sort_by(|a, b| a.0.cmp(&b.0));
                let ordered_meta: Vec<(String, u64, usize)> = live_by_path
                    .iter()
                    .map(|(_, rel, h, rows)| (rel.clone(), *h, rows.len()))
                    .collect();
                let row_order: Vec<usize> = live_by_path.iter().flat_map(|x| x.3.iter().copied()).collect();
                let is_identity = self.dead.count_ones() == 0
                    && row_order.len() == self.vecs.len()
                    && row_order.iter().enumerate().all(|(i, &r)| i == r);
                let fp = slab_fingerprint(&model, pc, self.embedder.dim(), &ordered_meta);
                let slab_name = format!("vecs-{}.slab", ulid::Ulid::new());
                let slab_path = vault_path.join(".tephro").join(&slab_name);
                if self.vecs.save_slab_reordered(&slab_path, fp, &row_order)? {
                    write_current_slab_pointer(&vault_path, &slab_name)?;
                    if is_identity {
                        if let Some(mapped) = VecIndex::load_mmap_slab(&slab_path, fp, self.cfg.int8_threshold)? {
                            // Swap drops the previous Arc<Mmap> handle BEFORE deleting old slabs (Windows-safe!).
                            self.vecs = mapped;
                        }
                    }
                    cleanup_old_slabs(&vault_path, &slab_name);
                }
            }
        }

        report.ms = t.elapsed().as_secs_f64() * 1000.0;
        Ok(report)
    }

    pub(super) fn index_model(&self) -> String {
        let mut m = self.embedder.name();
        if self.obsidian {
            m.push_str("+obsidian");
        }
        if self.cfg.stem_bm25 {
            m.push_str("+stem2");
        }
        m
    }

    /// Open a vault directory: every `*.md` file below it, skipping dot-directories.
    pub fn open(vault: &Path, embedder: Box<dyn Embedder>, cfg: Config) -> Result<Self> {
        Self::open_with_clock(vault, embedder, cfg, Box::new(Utc::now))
    }

    /// `open` with an injected clock, in effect from the start (alias expiry reads it).
    pub fn open_with_clock(
        vault: &Path,
        embedder: Box<dyn Embedder>,
        cfg: Config,
        clock: Box<dyn Fn() -> DateTime<Utc> + Send + Sync>,
    ) -> Result<Self> {
        let mut m = Self::new(embedder, cfg);
        m.clock = clock;
        let store = Store::open(vault)?;
        let t = Instant::now();
        m.obsidian = m.cfg.obsidian.unwrap_or_else(|| crate::obsidian::is_vault(vault));
        if m.obsidian {
            m.attach = crate::obsidian::attachment_index(vault);
        }
        m.marks = std::fs::read(vault.join(".tephro").join("marks.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let (mut notes, hashes, mut report) = load_vault_snapshot(vault, &store)?;
        for n in &mut notes {
            if let Some(mk) = m.marks.get(&n.id) {
                mk.apply(n);
            }
        }
        let cached = store.load_index()?;
        let live: HashSet<String> = notes.iter().filter_map(|n| n.path.as_ref().map(|p| rel_path(vault, p))).collect();
        for rel in cached.keys().filter(|k| !live.contains(*k)) {
            store.index_remove(rel)?;
        }
        report.load_ms = t.elapsed().as_secs_f64() * 1000.0;
        if let Some(p) = store.load_params() {
            m.cfg.maxsim_weight = p.params.w[12];
            m.cfg.speaker_weight = p.params.w[13];
            m.cfg.params = p.params;
            m.params_version = p.version;
        }
        m.backend = VaultBackend::Open { path: vault.to_path_buf(), store, watch: None };
        let t = Instant::now();
        let (reused, reindexed, from_mmap_slab) = m.load_notes(notes, hashes, cached);
        report.from_index = reused;
        report.reindexed = reindexed;
        report.from_mmap_slab = from_mmap_slab;
        report.index_ms = t.elapsed().as_secs_f64() * 1000.0;
        m.last_open = report;
        m.load_learned_aliases()?;
        m.recover_log_buffer()?;
        Ok(m)
    }

    pub fn open_report(&self) -> &OpenReport {
        &self.last_open
    }

    /// Start watching the vault for edits made outside Tephro (an editor, Obsidian, sync).
    pub fn watch(&mut self) -> Result<()> {
        use notify::Watcher;
        let VaultBackend::Open { path, watch, .. } = &mut self.backend else { bail!("watch needs a vault") };
        let (tx, rx) = std::sync::mpsc::channel();
        let root = path.clone();
        // Some backends (macOS FSEvents) report resolved paths, e.g. /private/var/... for a
        // vault opened as /var/...; map those back under the vault path we index by.
        let canon = std::fs::canonicalize(&root).ok().filter(|c| *c != root);
        let mut w = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            if let Ok(ev) = res {
                for p in ev.paths {
                    let p = match canon.as_ref().and_then(|c| p.strip_prefix(c).ok()) {
                        Some(rel) => root.join(rel),
                        None => p,
                    };
                    if is_note_path(&root, &p) {
                        let _ = tx.send(p);
                    }
                }
            }
        })?;
        w.watch(path, notify::RecursiveMode::Recursive)?;
        *watch = Some(VaultWatch { _watcher: w, events: Mutex::new(rx) });
        Ok(())
    }

    /// Apply queued file-system events: re-index edited notes, index new ones, and drop
    /// deleted ones (with their derived data, as `forget` would).
    pub fn sync(&mut self) -> Result<SyncReport> {
        let mut report = SyncReport::default();
        let (vault, mut paths): (PathBuf, Vec<PathBuf>) = match &self.backend {
            VaultBackend::Open { path, watch: Some(w), .. } => (path.clone(), w.events.lock().unwrap().try_iter().collect()),
            _ => return Ok(report),
        };
        paths.sort();
        paths.dedup();
        for path in paths {
            let rel = rel_path(&vault, &path);
            let existing = self.by_path.get(&path).copied();
            match std::fs::read(&path) {
                Ok(bytes) => {
                    let h = fnv1a(&bytes);
                    if existing.is_some_and(|i| self.notes[i as usize].src_hash == h) {
                        continue;
                    }
                    let text = String::from_utf8_lossy(&bytes);
                    let mut note = parse_note(&text, Some(&path), &fallback_id(&rel));
                    if let Some(mk) = self.marks.get(&note.id) {
                        mk.apply(&mut note);
                    }
                    let id = note.id.clone();
                    if let Some(i) = existing {
                        self.unindex(i);
                        report.updated.push(id);
                    } else {
                        if let Some(&i) = self.by_id.get(&id) {
                            self.unindex(i);
                        }
                        report.added.push(id);
                    }
                    let idx = self.index_note(note, true);
                    self.notes[idx as usize].src_hash = h;
                    self.dirty.insert(rel.clone());
                    if let (Some(store), Ok(md)) = (self.backend.store(), std::fs::metadata(&path)) {
                        store.snapshot_put(&SnapEntry { rel: rel.clone(), size: md.len(), mtime_ns: mtime_ns(&md), bytes })?;
                    }
                }
                Err(_) => {
                    let Some(i) = existing else { continue };
                    let id = self.notes[i as usize].note.id.clone();
                    self.unindex(i);
                    self.dirty.remove(&rel);
                    if let Some(store) = self.backend.store() {
                        store.purge(&id)?;
                        store.snapshot_remove(&rel)?;
                        store.index_remove(&rel)?;
                        store.flush()?;
                    }
                    report.removed.push(id);
                }
            }
        }
        Ok(report)
    }

    /// Rebuild the whole index from the vault. Session state is cleared.
    pub fn rebuild(&mut self) -> Result<()> {
        let Some(vault) = self.backend.path().map(Path::to_path_buf) else { bail!("no vault to rebuild from") };
        let watching = self.backend.is_watching();
        if let VaultBackend::Open { watch, .. } = &mut self.backend {
            *watch = None;
        }
        self.checkpoint()?;
        self.backend = VaultBackend::InMemory;
        let embedder = std::mem::replace(&mut self.embedder, Box::new(crate::embed::HashEmbedder::new(1)));
        let clock = std::mem::replace(&mut self.clock, Box::new(Utc::now));
        let mut fresh = Self::open(&vault, embedder, self.cfg.clone())?;
        fresh.clock = clock;
        *self = fresh;
        if watching {
            self.watch()?;
        }
        Ok(())
    }

    /// Reclaim tombstoned rows and deleted note slots in memory without re-embedding,
    /// touching disk locks, or dropping live session / ACT-R / log-buffer state.
    pub fn compact(&mut self) -> Result<bool> {
        if self.dead.count_ones() == 0 && self.notes.iter().all(|r| r.is_live()) {
            return Ok(false);
        }
        let saved_sessions: Vec<(String, u64, Vec<(String, u64)>, Vec<String>)> = self
            .sessions
            .iter()
            .map(|(conv, s)| {
                let touched = s
                    .touched
                    .iter()
                    .filter_map(|(&idx, &turn)| {
                        let r = self.notes.get(idx as usize)?;
                        r.is_live().then(|| (r.note.id.clone(), turn))
                    })
                    .collect();
                let rejected = s
                    .rejected
                    .iter()
                    .filter_map(|&idx| {
                        let r = self.notes.get(idx as usize)?;
                        r.is_live().then(|| r.note.id.clone())
                    })
                    .collect();
                (conv.clone(), s.turn, touched, rejected)
            })
            .collect();

        let mut live_items = Vec::new();
        for rec in &self.notes {
            if !rec.is_live() {
                continue;
            }
            let vecs: Vec<Vec<f32>> = rec.rows.iter().map(|&r| self.vecs.row_f32(r as usize)).collect();
            let rvecs: Option<Vec<Vec<f32>>> =
                self.rerank.as_ref().map(|(_, rv)| rec.rows.iter().map(|&r| rv.row_f32(r as usize)).collect());
            live_items.push((rec.note.clone(), rec.src_hash, rec.uses, rec.last_used, vecs, rvecs));
        }

        self.notes.clear();
        self.by_id.clear();
        self.by_op.clear();
        self.row_note.clear();
        self.snips.clear();
        self.vecs = VecIndex::new(self.embedder.dim(), self.cfg.int8_threshold);
        self.bm25 = Bm25::default();
        self.alias = AliasIndex::default();
        self.mentions.clear();
        self.dead = Bits::default();
        self.type_rows = Default::default();
        self.tx_rows = Bits::default();
        self.dialogue_turns.clear();
        self.chats.clear();
        self.slots.clear();
        self.by_created.clear();
        self.by_path.clear();
        self.by_title.clear();
        self.note_toks.lock().unwrap().clear();
        if let Some((r, rv)) = &mut self.rerank {
            *rv = VecIndex::new(r.dim(), self.cfg.int8_threshold);
        }

        for (i, (n, _, _, _, _, _)) in live_items.iter().enumerate() {
            if n.note_type == NoteType::Entity {
                self.alias.add(&n.title, i as u32);
            }
            for a in &n.aliases {
                self.alias.add(a, i as u32);
            }
        }
        self.alias.build();

        for (n, hash, uses, last_used, vecs, rvecs) in live_items {
            let parts = self.passages_of(&n);
            if let (Some((_, rv)), Some(rvs)) = (&mut self.rerank, rvecs) {
                for x in rvs {
                    rv.push(&x);
                }
            }
            let idx = self.index_note_with(n, false, &parts, vecs, None);
            let rec = &mut self.notes[idx as usize];
            rec.src_hash = hash;
            rec.uses = uses;
            rec.last_used = last_used;
        }
        if self.obsidian {
            self.resolve_all_obsidian_links();
        }
        if let Some(store) = self.backend.store() {
            let now = (self.clock)();
            let ttl = chrono::Duration::days(self.cfg.alias_ttl_days);
            for a in store.learned_aliases() {
                if now - a.last_used <= ttl {
                    if let Some(&idx) = self.by_id.get(&a.note) {
                        self.alias.add(&a.term, idx);
                    }
                }
            }
            self.alias.build();
        }

        self.sessions.clear();
        for (conv, turn, touched, rejected) in saved_sessions {
            let mut s = Session { turn, ..Default::default() };
            for (id, t) in touched {
                if let Some(&idx) = self.by_id.get(&id) {
                    s.touched.insert(idx, t);
                }
            }
            for id in rejected {
                if let Some(&idx) = self.by_id.get(&id) {
                    s.rejected.insert(idx);
                }
            }
            self.sessions.insert(conv, s);
        }
        Ok(true)
    }
}

/// The vault-relative path with `/` separators.
pub(super) fn rel_path(root: &Path, p: &Path) -> String {
    p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/")
}

/// The id a note without frontmatter `id` gets: a hash of its relative path.
pub(super) fn fallback_id(rel: &str) -> String {
    format!("p-{:016x}", fnv1a(rel.as_bytes()))
}

pub(super) fn mtime_ns(md: &std::fs::Metadata) -> u64 {
    md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64)
}

fn is_note_path(root: &Path, p: &Path) -> bool {
    p.extension().is_some_and(|x| x == "md")
        && p.strip_prefix(root).is_ok_and(|r| r.components().all(|c| !c.as_os_str().to_string_lossy().starts_with('.')))
}

fn stat_walk(root: &Path) -> Result<Vec<(PathBuf, u64, u64)>> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let md = entry.metadata()?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if md.is_dir() {
                if !name.starts_with('.') {
                    stack.push(entry.path());
                }
            } else if name.ends_with(".md") {
                out.push((entry.path(), md.len(), mtime_ns(&md)));
            }
        }
    }
    out.sort();
    Ok(out)
}

fn load_vault_snapshot(root: &Path, store: &Store) -> Result<(Vec<Note>, Vec<u64>, OpenReport)> {
    let mut snap = store.load_snapshot()?;
    let files = stat_walk(root)?;
    let mut report = OpenReport { files: files.len(), ..Default::default() };
    let mut cached_slots: Vec<Option<SnapEntry>> = Vec::with_capacity(files.len());
    let mut to_read: Vec<(usize, &PathBuf, String, u64, u64)> = Vec::new();
    for (i, (path, size, mtime)) in files.iter().enumerate() {
        let rel = rel_path(root, path);
        match snap.remove(&rel) {
            Some(e) if e.size == *size && e.mtime_ns == *mtime => {
                report.from_snapshot += 1;
                cached_slots.push(Some(e));
            }
            _ => {
                report.read += 1;
                cached_slots.push(None);
                to_read.push((i, path, rel, *size, *mtime));
            }
        }
    }
    if !to_read.is_empty() {
        let freshly_read: Result<Vec<(usize, SnapEntry)>> = to_read
            .into_par_iter()
            .map(|(i, path, rel, size, mtime_ns)| {
                let bytes = std::fs::read(path)?;
                Ok((i, SnapEntry { rel, size, mtime_ns, bytes }))
            })
            .collect();
        let freshly_read = freshly_read?;
        let batch_refs: Vec<&SnapEntry> = freshly_read.iter().map(|(_, e)| e).collect();
        store.snapshot_put_batch(&batch_refs)?;
        for (i, e) in freshly_read {
            cached_slots[i] = Some(e);
        }
    }
    let entries: Vec<SnapEntry> = cached_slots.into_iter().map(Option::unwrap).collect();
    report.removed = snap.len();
    for rel in snap.keys() {
        store.snapshot_remove(rel)?;
    }
    if report.read > 0 || report.removed > 0 {
        store.flush()?;
    }
    let parsed: Vec<(Note, u64)> = entries
        .par_iter()
        .map(|e| {
            let path = root.join(&e.rel);
            let note = parse_note(&String::from_utf8_lossy(&e.bytes), Some(&path), &fallback_id(&e.rel));
            let h = fnv1a(&e.bytes);
            (note, h)
        })
        .collect();
    let (notes, hashes): (Vec<Note>, Vec<u64>) = parsed.into_iter().unzip();
    Ok((notes, hashes, report))
}

/// Load every `*.md` note below `root`, skipping dot-directories. Notes without an `id`
/// get a stable one derived from their relative path.
pub fn load_dir(root: &Path) -> Result<Vec<Note>> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if entry.file_type()?.is_dir() {
                if !name.starts_with('.') {
                    stack.push(path);
                }
            } else if name.ends_with(".md") {
                files.push(path);
            }
        }
    }
    files.sort();
    let mut notes = Vec::with_capacity(files.len());
    for path in files {
        let text = std::fs::read_to_string(&path)?;
        let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        notes.push(parse_note(&text, Some(&path), &format!("p-{:016x}", fnv1a(rel.as_bytes()))));
    }
    Ok(notes)
}
