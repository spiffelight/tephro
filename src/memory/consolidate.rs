//! Zero-LLM, non-destructive, reversible, incremental memory consolidation.
//!
//! Operates strictly on Tephro's `Marks` layer (`valid_to`, `superseded_by`, `contradicts`)
//! without ever deleting or mutating raw vault notes. Every applied batch writes an `op_id`
//! journal entry storing prior marks so `undo_consolidate(op_id)` rolls back atomically.
//!
//! Complexity is `O(N_new * K)` via ANN neighbor scans and a per-note content-hash watermark,
//! making repeated maintenance passes idempotent and sustainable on 100k+ note vaults.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::*;

fn default_dup_cosine() -> f32 {
    0.90
}
fn default_update_cosine() -> f32 {
    0.68
}
fn default_min_age_days() -> i64 {
    7
}
fn default_neighbors() -> usize {
    12
}

/// Configuration for a `consolidate` maintenance pass.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsolidateOpts {
    /// Preview planned actions without mutating marks, watermarks, or the undo journal.
    #[serde(default)]
    pub dry_run: bool,
    /// Minimum cosine similarity for near-duplicate supersession (default `0.90`).
    #[serde(default = "default_dup_cosine")]
    pub dup_cosine: f32,
    /// Minimum cosine similarity for temporal update / conflict detection (default `0.68`).
    #[serde(default = "default_update_cosine")]
    pub update_cosine: f32,
    /// Minimum timestamp separation (days) before a newer note can supersede an older one (default `7`).
    #[serde(default = "default_min_age_days")]
    pub min_age_days: i64,
    /// ANN neighbors scanned per active note (keeps complexity `O(N * K)`, default `12`).
    #[serde(default = "default_neighbors")]
    pub neighbors: usize,
    /// Ignore the incremental watermark and rescan all live notes (default `false`).
    #[serde(default)]
    pub full_scan: bool,
    /// Include `Source::Transcript` chat-log notes (default `false`).
    #[serde(default)]
    pub include_transcripts: bool,
}

impl Default for ConsolidateOpts {
    fn default() -> Self {
        Self {
            dry_run: false,
            dup_cosine: default_dup_cosine(),
            update_cosine: default_update_cosine(),
            min_age_days: default_min_age_days(),
            neighbors: default_neighbors(),
            full_scan: false,
            include_transcripts: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsolidateKind {
    Duplicate,
    Supersede,
    Contradict,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsolidateAction {
    pub kind: ConsolidateKind,
    /// Note marked superseded (or first note in a contradiction pair).
    pub target_id: String,
    /// Canonical / newer note superseding `target_id` (or second note in a contradiction pair).
    pub canonical_id: String,
    pub cosine: f32,
    pub lexical_overlap: f32,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsolidateReport {
    pub op_id: String,
    pub dry_run: bool,
    pub scanned: usize,
    pub skipped_watermark: usize,
    pub duplicates: usize,
    pub superseded: usize,
    pub contradictions: usize,
    pub actions: Vec<ConsolidateAction>,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UndoReport {
    pub op_id: String,
    pub restored_notes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ConsolidateBatch {
    pub op_id: String,
    pub created_at: DateTime<Utc>,
    /// Exact snapshot of each modified note's prior `Marks` (None = had no entry in `self.marks`).
    pub prior_marks: Vec<(String, Option<Marks>)>,
    pub actions: Vec<ConsolidateAction>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct ConsolidateState {
    /// Note ID -> `src_hash` already scanned by a non-dry-run consolidation pass.
    #[serde(default)]
    pub watermark: HashMap<String, u64>,
    /// Chronological reversible audit journal.
    #[serde(default)]
    pub journal: Vec<ConsolidateBatch>,
}

const UPDATE_CUES: &[&str] = &[
    "migrated",
    "switched",
    "replaced",
    "moved",
    "upgraded",
    "instead",
    "deprecated",
    "consolidated",
    "transferred",
    "now",
    "currently",
    "changed",
    "updated",
    "retired",
    "dropped",
    "replaced",
];

const NEGATION_WORDS: &[&str] = &[
    "not", "never", "no", "dont", "doesn", "doesnt", "didnt", "wont", "cant", "cannot", "without", "avoid", "forbidden",
    "disabled", "off", "removed", "stopped",
];

/// Strip common versioning/status parenthetical suffixes (`(Legacy)`, `(Update)`, `(Old)`, `(v2)`)
/// so temporal update pairs sharing a topic title normalize to the same stem.
fn topic_title_stem(title: &str) -> String {
    let mut s = title.trim();
    if let Some((head, tail)) = s.rsplit_once('(') {
        if tail.trim_end().ends_with(')') {
            let inner = tail.trim_end().trim_end_matches(')').trim().to_ascii_lowercase();
            let is_status = matches!(
                inner.as_str(),
                "legacy" | "old" | "new" | "update" | "updated" | "current" | "deprecated" | "archived" | "v1" | "v2" | "v3"
            ) || inner.starts_with("20");
            if is_status && !head.trim().is_empty() {
                s = head.trim();
            }
        }
    }
    text::words(s).join(" ")
}

fn content_tokens(s: &str) -> HashSet<String> {
    text::words(s)
        .into_iter()
        .filter(|w| w.len() >= 3 && !STOPWORDS.contains(&w.as_str()))
        .collect()
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.intersection(b).count();
    let uni = a.len() + b.len() - inter;
    if uni == 0 {
        0.0
    } else {
        inter as f32 / uni as f32
    }
}

fn extract_numbers(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() || (ch == '.' && !cur.is_empty()) {
            cur.push(ch);
        } else if !cur.is_empty() {
            let trimmed = cur.trim_end_matches('.');
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        let trimmed = cur.trim_end_matches('.');
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out.sort();
    out.dedup();
    out
}

fn has_negation(s: &str) -> bool {
    text::words(s).iter().any(|w| NEGATION_WORDS.contains(&w.as_str()))
}

fn has_update_cue(s: &str) -> bool {
    text::words(s).iter().any(|w| UPDATE_CUES.contains(&w.as_str()))
}

/// Strip leading `[YYYY-MM-DD]` bracket prefix so date markers don't distort number comparison.
fn strip_leading_date(s: &str) -> &str {
    let t = s.trim_start();
    if t.starts_with('[') {
        if let Some(end) = t.find(']') {
            let inner = &t[1..end];
            if inner.len() >= 10 && inner.as_bytes()[4] == b'-' && inner.as_bytes()[7] == b'-' {
                return t[end + 1..].trim_start();
            }
        }
    }
    t
}

fn note_timestamp(n: &Note) -> Option<DateTime<Utc>> {
    n.valid_from.or(n.created)
}

fn note_hash(rec: &NoteRec) -> u64 {
    if rec.src_hash != 0 {
        return rec.src_hash;
    }
    // In-memory / non-file notes compute a deterministic FNV-1a hash over title+body+dates.
    let mut h = 0xcbf29ce484222325u64;
    for b in rec.note.title.as_bytes().iter().chain(b"\0").chain(rec.note.body.as_bytes()) {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn atomic_write_json<T: Serialize>(path: &std::path::Path, val: &T) -> Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(val)?;
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

impl Tephro {
    pub(super) fn load_consolidate_state(&self) -> ConsolidateState {
        if let Some(dir) = self.vault_dir() {
            let p = dir.join(".tephro").join("consolidate_state.json");
            if let Ok(bytes) = std::fs::read(&p) {
                if let Ok(st) = serde_json::from_slice::<ConsolidateState>(&bytes) {
                    return st;
                }
            }
        }
        self.consolidate_state.clone()
    }

    fn sync_notes_from_marks(&mut self, ids: &[String], marks: &HashMap<String, Marks>) {
        for nid in ids {
            if let Some(&idx) = self.by_id.get(nid) {
                let n = &mut self.notes[idx as usize].note;
                match marks.get(nid) {
                    Some(mk) => {
                        n.valid_to = mk.valid_to;
                        n.superseded_by = mk.superseded_by.clone();
                        n.contradicts = mk.contradicts.clone();
                    }
                    None => {
                        n.valid_to = None;
                        n.superseded_by = None;
                        n.contradicts.clear();
                    }
                }
            }
        }
    }

    /// Forward WAL commit for `consolidate`: persists `consolidate_state.json` (undo journal)
    /// **before** `marks.json` and mutates in-memory state only after both disk writes succeed.
    /// If `consolidate_state.json` fails, `marks.json` and memory remain untouched; if `marks.json`
    /// fails, `consolidate_state.json` is rolled back best-effort and memory remains untouched.
    fn commit_consolidate(
        &mut self,
        next_marks: HashMap<String, Marks>,
        next_state: ConsolidateState,
        prev_state: &ConsolidateState,
        changed_ids: &[String],
    ) -> Result<()> {
        if let Some(dir) = self.vault_dir().map(Path::to_path_buf) {
            let tephro_dir = dir.join(".tephro");
            let state_path = tephro_dir.join("consolidate_state.json");
            let marks_path = tephro_dir.join("marks.json");
            atomic_write_json(&state_path, &next_state)?;
            if let Err(err) = atomic_write_json(&marks_path, &next_marks) {
                let _ = atomic_write_json(&state_path, prev_state);
                return Err(err);
            }
        }
        self.sync_notes_from_marks(changed_ids, &next_marks);
        self.marks = next_marks;
        self.consolidate_state = next_state;
        Ok(())
    }

    /// Reverse WAL commit for `undo_consolidate`: persists restored `marks.json` **before**
    /// pruning the journal entry from `consolidate_state.json`. If `marks.json` fails, nothing
    /// changes; if `consolidate_state.json` fails, restored marks are preserved and retrying
    /// `undo_consolidate(op_id)` is idempotent.
    fn commit_undo(
        &mut self,
        next_marks: HashMap<String, Marks>,
        next_state: ConsolidateState,
        restored_ids: &[String],
    ) -> Result<()> {
        if let Some(dir) = self.vault_dir().map(Path::to_path_buf) {
            let tephro_dir = dir.join(".tephro");
            atomic_write_json(&tephro_dir.join("marks.json"), &next_marks)?;
            self.sync_notes_from_marks(restored_ids, &next_marks);
            self.marks = next_marks;
            atomic_write_json(&tephro_dir.join("consolidate_state.json"), &next_state)?;
            self.consolidate_state = next_state;
        } else {
            self.sync_notes_from_marks(restored_ids, &next_marks);
            self.marks = next_marks;
            self.consolidate_state = next_state;
        }
        Ok(())
    }

    /// Run a deterministic, non-destructive, reversible zero-LLM consolidation pass.
    ///
    /// Identifies near-duplicates, temporal supersessions, and unresolvable contradictions
    /// using `O(N_new * K)` ANN scans and records an atomic `op_id` undo batch in the journal.
    pub fn consolidate(&mut self, opts: &ConsolidateOpts) -> Result<ConsolidateReport> {
        let t0 = Instant::now();
        let now = (self.clock)();
        let mut state = self.load_consolidate_state();

        // Collect all eligible live current notes.
        // Note: `VecIndex::scan` treats `mask.get(r) == true` as EXCLUDED.
        let mut live_indices: Vec<u32> = Vec::new();
        let mut eligible = vec![false; self.vecs.len()];
        for (i, rec) in self.notes.iter().enumerate() {
            if !rec.is_live_current() {
                continue;
            }
            if !opts.include_transcripts && rec.note.source == Source::Transcript {
                continue;
            }
            live_indices.push(i as u32);
            for &r in &rec.rows {
                if let Some(slot) = eligible.get_mut(r as usize) {
                    *slot = true;
                }
            }
        }
        let mut mask = crate::index::Bits::default();
        for ok in eligible {
            mask.push(!ok);
        }

        // Incremental watermark filter: only probe notes not yet scanned at their current hash.
        let mut seeds: Vec<u32> = Vec::new();
        let mut skipped_watermark = 0usize;
        for &idx in &live_indices {
            let rec = &self.notes[idx as usize];
            let h = note_hash(rec);
            if !opts.full_scan && state.watermark.get(&rec.note.id).copied() == Some(h) {
                skipped_watermark += 1;
            } else {
                seeds.push(idx);
            }
        }

        // Build candidate pairs via O(N_new * K) ANN scan + exact topic-stem grouping (O(N)).
        let k_scan = (opts.neighbors.max(4) * 3).min(64);
        let mut pairs: HashMap<(u32, u32), f32> = HashMap::new();

        // 1. Exact topic-stem / slot index for O(N) guaranteed discovery even when wording shifted heavily.
        let mut by_topic: HashMap<String, Vec<u32>> = HashMap::new();
        let mut by_slot: HashMap<(String, String), Vec<u32>> = HashMap::new();
        for &idx in &live_indices {
            let n = &self.notes[idx as usize].note;
            let stem = topic_title_stem(&n.title);
            if stem.len() >= 4 {
                by_topic.entry(stem).or_default().push(idx);
            }
            if let Some(sl) = &n.slot {
                by_slot
                    .entry((text::normalize(&sl.subject), text::normalize(&sl.attribute)))
                    .or_default()
                    .push(idx);
            }
        }
        let seed_set: HashSet<u32> = seeds.iter().copied().collect();
        for group in by_topic.values().chain(by_slot.values()) {
            if group.len() < 2 || group.len() > 32 {
                continue;
            }
            if !group.iter().any(|idx| seed_set.contains(idx)) {
                continue;
            }
            for a_i in 0..group.len() {
                for b_i in (a_i + 1)..group.len() {
                    let (u, v) = if group[a_i] < group[b_i] {
                        (group[a_i], group[b_i])
                    } else {
                        (group[b_i], group[a_i])
                    };
                    let cos = self.note_cosine(u, v);
                    let entry = pairs.entry((u, v)).or_insert(cos);
                    if cos > *entry {
                        *entry = cos;
                    }
                }
            }
        }

        // 2. ANN neighbor scan for every seed note.
        for &idx in &seeds {
            let rec = &self.notes[idx as usize];
            let Some(&row0) = rec.rows.first() else { continue };
            let qvec = self.vecs.row_f32(row0 as usize);
            if qvec.is_empty() {
                continue;
            }
            let scan = self.vecs.scan(&qvec, k_scan, &mask);
            for (row, cos) in scan.top {
                if cos < opts.update_cosine.min(0.45) {
                    continue;
                }
                let other = self.row_note[row as usize];
                if other == idx {
                    continue;
                }
                let (u, v) = if idx < other { (idx, other) } else { (other, idx) };
                let entry = pairs.entry((u, v)).or_insert(cos);
                if cos > *entry {
                    *entry = cos;
                }
            }
        }

        // Deterministic pair ordering by (note_id_a, note_id_b).
        let mut sorted_pairs: Vec<(u32, u32, f32)> = pairs.into_iter().map(|((u, v), c)| (u, v, c)).collect();
        sorted_pairs.sort_by(|a, b| {
            self.notes[a.0 as usize]
                .note
                .id
                .cmp(&self.notes[b.0 as usize].note.id)
                .then_with(|| self.notes[a.1 as usize].note.id.cmp(&self.notes[b.1 as usize].note.id))
        });

        let mut actions: Vec<ConsolidateAction> = Vec::new();
        let mut closed_this_pass: HashSet<u32> = HashSet::new();

        for (u, v, cos) in sorted_pairs {
            if closed_this_pass.contains(&u) || closed_this_pass.contains(&v) {
                continue;
            }
            let na = &self.notes[u as usize].note;
            let nb = &self.notes[v as usize].note;

            let body_a = strip_leading_date(&na.body);
            let body_b = strip_leading_date(&nb.body);
            let norm_a = text::normalize(body_a);
            let norm_b = text::normalize(body_b);
            let toks_a = content_tokens(&format!("{} {}", na.title, body_a));
            let toks_b = content_tokens(&format!("{} {}", nb.title, body_b));
            let lex = jaccard(&toks_a, &toks_b);

            let ts_a = note_timestamp(na);
            let ts_b = note_timestamp(nb);
            let age_diff_days = match (ts_a, ts_b) {
                (Some(a), Some(b)) => Some((a - b).num_days().abs()),
                _ => None,
            };

            let nums_a = extract_numbers(body_a);
            let nums_b = extract_numbers(body_b);
            let same_nums = nums_a == nums_b;
            let neg_a = has_negation(body_a);
            let neg_b = has_negation(body_b);
            let same_neg = neg_a == neg_b;

            let stem_a = topic_title_stem(&na.title);
            let stem_b = topic_title_stem(&nb.title);
            let same_topic = !stem_a.is_empty() && stem_a == stem_b;

            let same_slot_diff_val = match (&na.slot, &nb.slot) {
                (Some(sa), Some(sb)) => {
                    text::normalize(&sa.subject) == text::normalize(&sb.subject)
                        && text::normalize(&sa.attribute) == text::normalize(&sb.attribute)
                        && text::normalize(&sa.value) != text::normalize(&sb.value)
                }
                _ => false,
            };

            // Pass 1: Exact or guarded near-duplicate supersession.
            let exact_dup = !norm_a.is_empty() && norm_a == norm_b && na.note_type == nb.note_type;
            let title_toks_a = content_tokens(&na.title);
            let title_toks_b = content_tokens(&nb.title);
            let title_jac = jaccard(&title_toks_a, &title_toks_b);
            let near_dup = !same_slot_diff_val
                && na.note_type == nb.note_type
                && cos >= opts.dup_cosine
                && lex >= 0.80
                && (same_topic || title_jac >= 0.60)
                && same_nums
                && same_neg
                && age_diff_days.is_none_or(|d| d < opts.min_age_days);
            if exact_dup || near_dup {
                // Keep the newer note (or longer body on tie, then lexicographically smaller ID).
                let a_is_canonical = match (ts_a, ts_b) {
                    (Some(a), Some(b)) if a != b => a > b,
                    _ if na.body.len() != nb.body.len() => na.body.len() > nb.body.len(),
                    _ => na.id < nb.id,
                };
                let (canon_idx, target_idx) = if a_is_canonical { (u, v) } else { (v, u) };
                closed_this_pass.insert(target_idx);
                actions.push(ConsolidateAction {
                    kind: ConsolidateKind::Duplicate,
                    target_id: self.notes[target_idx as usize].note.id.clone(),
                    canonical_id: self.notes[canon_idx as usize].note.id.clone(),
                    cosine: cos,
                    lexical_overlap: lex,
                    reason: if exact_dup {
                        "exact normalized body duplicate".into()
                    } else {
                        format!("near-duplicate (cos={cos:.3}, jaccard={lex:.2}, compatible numbers/polarity)")
                    },
                });
                continue;
            }

            // Pass 2: Temporal slot or topic update supersession.
            if let (Some(ta), Some(tb)) = (ts_a, ts_b) {
                if ta != tb {
                    let (older_idx, _newer_idx, older_n, newer_n, older_body, newer_body) = if ta < tb {
                        (u, v, na, nb, body_a, body_b)
                    } else {
                        (v, u, nb, na, body_b, body_a)
                    };
                    let days = (ta - tb).num_days().abs();
                    let explicit_slot_update = same_slot_diff_val;
                    let topic_update = same_topic && days >= opts.min_age_days && (cos >= 0.42 || lex >= 0.15);
                    let semantic_update = days >= opts.min_age_days
                        && cos >= opts.update_cosine
                        && ((lex >= 0.25 && has_update_cue(newer_body))
                            || (lex >= 0.45 && (!same_nums || !same_neg || has_update_cue(newer_body))))
                        && older_body != newer_body;
                    if explicit_slot_update || topic_update || semantic_update {
                        closed_this_pass.insert(older_idx);
                        let why = if explicit_slot_update {
                            "explicit slot updated by newer note".into()
                        } else if topic_update {
                            format!("same topic '{stem_a}' updated {days}d later (cos={cos:.3})")
                        } else {
                            format!("temporal update detected {days}d later (cos={cos:.3}, jaccard={lex:.2})")
                        };
                        actions.push(ConsolidateAction {
                            kind: ConsolidateKind::Supersede,
                            target_id: older_n.id.clone(),
                            canonical_id: newer_n.id.clone(),
                            cosine: cos,
                            lexical_overlap: lex,
                            reason: why,
                        });
                        continue;
                    }
                }
            }

            // Pass 3: Honest conflict surfacing (incompatible facts on the SAME subject/topic
            // without clear temporal precedence). Never flags distinct titled notes that merely
            // share boilerplate prose or numbered series titles (`Part 1` vs `Part 2`).
            let unclear_order = age_diff_days.is_none_or(|d| d < opts.min_age_days);
            let value_conflict = same_slot_diff_val
                || (same_topic && cos >= 0.75 && lex >= 0.50 && (!same_neg || !same_nums));
            if unclear_order && value_conflict {
                let already_marked = na.contradicts.contains(&nb.id) && nb.contradicts.contains(&na.id);
                if !already_marked {
                    actions.push(ConsolidateAction {
                        kind: ConsolidateKind::Contradict,
                        target_id: na.id.clone(),
                        canonical_id: nb.id.clone(),
                        cosine: cos,
                        lexical_overlap: lex,
                        reason: if same_slot_diff_val {
                            "conflicting slot values without temporal precedence".into()
                        } else if !same_neg {
                            format!("conflicting negation polarity (cos={cos:.3}, jaccard={lex:.2})")
                        } else {
                            format!("conflicting numeric values (cos={cos:.3}, jaccard={lex:.2})")
                        },
                    });
                }
            }
        }

        let op_id = format!("cons-{}", ulid::Ulid::new());
        let mut duplicates = 0usize;
        let mut superseded = 0usize;
        let mut contradictions = 0usize;
        for act in &actions {
            match act.kind {
                ConsolidateKind::Duplicate => duplicates += 1,
                ConsolidateKind::Supersede => superseded += 1,
                ConsolidateKind::Contradict => contradictions += 1,
            }
        }

        if !opts.dry_run {
            let prev_state = state.clone();
            let mut next_marks = self.marks.clone();
            let mut prior_map: HashMap<String, Option<Marks>> = HashMap::new();
            let mut changed_ids: Vec<String> = Vec::new();
            let mut changed_set: HashSet<String> = HashSet::new();

            for act in &actions {
                match act.kind {
                    ConsolidateKind::Duplicate | ConsolidateKind::Supersede => {
                        prior_map
                            .entry(act.target_id.clone())
                            .or_insert_with(|| self.marks.get(&act.target_id).cloned());
                        if changed_set.insert(act.target_id.clone()) {
                            changed_ids.push(act.target_id.clone());
                        }
                        let valid_to = self
                            .by_id
                            .get(&act.canonical_id)
                            .and_then(|&ci| note_timestamp(&self.notes[ci as usize].note))
                            .unwrap_or(now);
                        if let Some(&ti) = self.by_id.get(&act.target_id) {
                            let base = next_marks.get(&act.target_id).cloned().unwrap_or_else(|| {
                                let n = &self.notes[ti as usize].note;
                                Marks {
                                    valid_to: n.valid_to,
                                    superseded_by: n.superseded_by.clone(),
                                    contradicts: n.contradicts.clone(),
                                }
                            });
                            let mk = Marks {
                                valid_to: Some(valid_to),
                                superseded_by: Some(act.canonical_id.clone()),
                                contradicts: base.contradicts,
                            };
                            next_marks.insert(act.target_id.clone(), mk);
                        }
                    }
                    ConsolidateKind::Contradict => {
                        for (a_id, b_id) in [(&act.target_id, &act.canonical_id), (&act.canonical_id, &act.target_id)] {
                            prior_map
                                .entry(a_id.clone())
                                .or_insert_with(|| self.marks.get(a_id).cloned());
                            if changed_set.insert(a_id.clone()) {
                                changed_ids.push(a_id.clone());
                            }
                            if let Some(&ai) = self.by_id.get(a_id) {
                                let mut mk = next_marks.get(a_id).cloned().unwrap_or_else(|| {
                                    let n = &self.notes[ai as usize].note;
                                    Marks {
                                        valid_to: n.valid_to,
                                        superseded_by: n.superseded_by.clone(),
                                        contradicts: n.contradicts.clone(),
                                    }
                                });
                                if !mk.contradicts.contains(b_id) {
                                    mk.contradicts.push(b_id.clone());
                                }
                                next_marks.insert(a_id.clone(), mk);
                            }
                        }
                    }
                }
            }

            // Advance incremental watermark for all scanned seeds.
            for &idx in &seeds {
                let rec = &self.notes[idx as usize];
                state.watermark.insert(rec.note.id.clone(), note_hash(rec));
            }
            if !actions.is_empty() {
                let mut prior_marks: Vec<(String, Option<Marks>)> = prior_map.into_iter().collect();
                prior_marks.sort_by(|a, b| a.0.cmp(&b.0));
                state.journal.push(ConsolidateBatch {
                    op_id: op_id.clone(),
                    created_at: now,
                    prior_marks,
                    actions: actions.clone(),
                });
            }
            self.commit_consolidate(next_marks, state, &prev_state, &changed_ids)?;
        }

        Ok(ConsolidateReport {
            op_id,
            dry_run: opts.dry_run,
            scanned: seeds.len(),
            skipped_watermark,
            duplicates,
            superseded,
            contradictions,
            actions,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Atomically roll back a previous consolidation batch by its `op_id`.
    pub fn undo_consolidate(&mut self, op_id: &str) -> Result<UndoReport> {
        let mut state = self.load_consolidate_state();
        let Some(pos) = state.journal.iter().position(|b| b.op_id == op_id) else {
            bail!("unknown consolidate op_id: {op_id}");
        };
        let batch = state.journal.remove(pos);
        let mut next_marks = self.marks.clone();
        let mut restored_ids = Vec::with_capacity(batch.prior_marks.len());
        for (nid, prior) in batch.prior_marks {
            state.watermark.remove(&nid);
            match prior {
                Some(mk) => {
                    next_marks.insert(nid.clone(), mk);
                }
                None => {
                    next_marks.remove(&nid);
                }
            }
            restored_ids.push(nid);
        }
        let restored = restored_ids.len();
        self.commit_undo(next_marks, state, &restored_ids)?;
        Ok(UndoReport {
            op_id: op_id.to_string(),
            restored_notes: restored,
        })
    }

    /// Compute cosine similarity between two notes' primary embedding rows.
    fn note_cosine(&self, a: u32, b: u32) -> f32 {
        let Some(&ra) = self.notes[a as usize].rows.first() else { return 0.0 };
        let Some(&rb) = self.notes[b as usize].rows.first() else { return 0.0 };
        let va = self.vecs.row_f32(ra as usize);
        if va.is_empty() {
            return 0.0;
        }
        self.vecs.score_row(&va, rb as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;
    use chrono::TimeZone;

    fn make_mem() -> Tephro {
        Tephro::new(Box::new(HashEmbedder::new(128)), Config::default())
    }

    #[test]
    fn consolidate_handles_duplicates_temporal_updates_conflicts_and_undo() {
        let mut m = make_mem();
        let d_old = Utc.with_ymd_and_hms(2024, 3, 10, 12, 0, 0).unwrap();
        let d_new = Utc.with_ymd_and_hms(2025, 11, 18, 12, 0, 0).unwrap();

        // 1. Temporal update pair (same topic title stem, 600+ days apart)
        let mut old_note = NewNote::new(
            "Rate Limiter Backend (Legacy)",
            "[2024-03-10] Rate limiter stores sliding-window counters in Redis Cluster.",
        );
        old_note.valid_from = Some(d_old);
        old_note.created = Some(d_old);
        let id_old = m.remember(old_note).unwrap().id;

        let mut new_note = NewNote::new(
            "Rate Limiter Backend (Update)",
            "[2025-11-18] Migrated rate limiter off Redis to an in-process DashMap token bucket.",
        );
        new_note.valid_from = Some(d_new);
        new_note.created = Some(d_new);
        let id_new = m.remember(new_note).unwrap().id;

        // 2. Undated conflict pair (same topic, opposite polarity)
        let mut c1 = NewNote::new("Telemetry Export", "Telemetry export is enabled on port 4317.");
        c1.valid_from = Some(d_new);
        c1.created = Some(d_new);
        let id_c1 = m.remember(c1).unwrap().id;

        let mut c2 = NewNote::new("Telemetry Export", "Telemetry export is not enabled on port 4317.");
        c2.valid_from = Some(d_new);
        c2.created = Some(d_new);
        let id_c2 = m.remember(c2).unwrap().id;

        // Dry run should report actions without mutating marks.
        let dry = m.consolidate(&ConsolidateOpts { dry_run: true, ..Default::default() }).unwrap();
        assert_eq!(dry.superseded, 1, "expected 1 supersession: {:?}", dry.actions);
        assert_eq!(dry.contradictions, 1, "expected 1 contradiction: {:?}", dry.actions);
        assert!(m.note(&id_old).unwrap().superseded_by.is_none());

        // Real run applies marks and advances watermark.
        let rep = m.consolidate(&ConsolidateOpts::default()).unwrap();
        assert_eq!(rep.superseded, 1);
        assert_eq!(rep.contradictions, 1);
        assert_eq!(m.note(&id_old).unwrap().superseded_by.as_deref(), Some(id_new.as_str()));
        assert!(m.note(&id_c1).unwrap().contradicts.contains(&id_c2));
        assert!(m.note(&id_c2).unwrap().contradicts.contains(&id_c1));

        // Second run is idempotent (all notes skipped via watermark).
        let rep2 = m.consolidate(&ConsolidateOpts::default()).unwrap();
        assert_eq!(rep2.scanned, 0);
        assert!(rep2.actions.is_empty());

        // Undo rolls back atomically.
        let undo = m.undo_consolidate(&rep.op_id).unwrap();
        assert!(undo.restored_notes >= 3);
        assert!(m.note(&id_old).unwrap().superseded_by.is_none());
        assert!(m.note(&id_old).unwrap().valid_to.is_none());
        assert!(m.note(&id_c1).unwrap().contradicts.is_empty());
    }

    #[test]
    fn consolidate_state_write_failure_leaves_marks_clean_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let d_old = Utc.with_ymd_and_hms(2024, 3, 10, 12, 0, 0).unwrap();
        let d_new = Utc.with_ymd_and_hms(2025, 11, 18, 12, 0, 0).unwrap();

        let (id_old, id_new) = {
            let mut m = Tephro::open(dir.path(), Box::new(HashEmbedder::new(128)), Config::default()).unwrap();
            let mut old_note = NewNote::new(
                "Rate Limiter Backend (Legacy)",
                "[2024-03-10] Rate limiter stores sliding-window counters in Redis Cluster.",
            );
            old_note.valid_from = Some(d_old);
            old_note.created = Some(d_old);
            let id_old = m.remember(old_note).unwrap().id;

            let mut new_note = NewNote::new(
                "Rate Limiter Backend (Update)",
                "[2025-11-18] Migrated rate limiter off Redis to an in-process DashMap token bucket.",
            );
            new_note.valid_from = Some(d_new);
            new_note.created = Some(d_new);
            let id_new = m.remember(new_note).unwrap().id;

            // Inject failure on consolidate_state.json write via blocking `.tmp` directory.
            let blocker = dir.path().join(".tephro").join("consolidate_state.json.tmp");
            std::fs::create_dir_all(&blocker).unwrap();

            assert!(m.consolidate(&ConsolidateOpts::default()).is_err());
            // In-memory state must remain untouched on error.
            assert!(m.note(&id_old).unwrap().superseded_by.is_none());
            assert!(m.note(&id_old).unwrap().valid_to.is_none());
            assert!(!m.marks.contains_key(&id_old));
            std::fs::remove_dir(&blocker).unwrap();
            (id_old, id_new)
        };

        // Reopen vault: neither marks.json nor consolidate_state.json may contain orphaned supersession.
        let mut m2 = Tephro::open(dir.path(), Box::new(HashEmbedder::new(128)), Config::default()).unwrap();
        assert!(m2.note(&id_old).unwrap().superseded_by.is_none());
        assert!(m2.note(&id_old).unwrap().valid_to.is_none());

        // Retry now succeeds cleanly and creates a valid reversible undo batch.
        let rep = m2.consolidate(&ConsolidateOpts::default()).unwrap();
        assert_eq!(rep.superseded, 1);
        assert_eq!(m2.note(&id_old).unwrap().superseded_by.as_deref(), Some(id_new.as_str()));

        // Inject failure on marks.json write during undo: nothing should change, retry succeeds.
        let marks_blocker = dir.path().join(".tephro").join("marks.json.tmp");
        std::fs::create_dir_all(&marks_blocker).unwrap();
        assert!(m2.undo_consolidate(&rep.op_id).is_err());
        assert_eq!(m2.note(&id_old).unwrap().superseded_by.as_deref(), Some(id_new.as_str()));
        std::fs::remove_dir(&marks_blocker).unwrap();

        // Inject failure on consolidate_state.json write during undo: marks restore & retry is idempotent.
        let state_blocker = dir.path().join(".tephro").join("consolidate_state.json.tmp");
        std::fs::create_dir_all(&state_blocker).unwrap();
        assert!(m2.undo_consolidate(&rep.op_id).is_err());
        assert!(m2.note(&id_old).unwrap().superseded_by.is_none());
        std::fs::remove_dir(&state_blocker).unwrap();

        let undo = m2.undo_consolidate(&rep.op_id).unwrap();
        assert_eq!(undo.restored_notes, 1);
        assert!(m2.note(&id_old).unwrap().superseded_by.is_none());
    }

    #[test]
    fn consolidate_marks_write_failure_rolls_back_state_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let d_old = Utc.with_ymd_and_hms(2024, 3, 10, 12, 0, 0).unwrap();
        let d_new = Utc.with_ymd_and_hms(2025, 11, 18, 12, 0, 0).unwrap();

        let id_old = {
            let mut m = Tephro::open(dir.path(), Box::new(HashEmbedder::new(128)), Config::default()).unwrap();
            let mut old_note = NewNote::new(
                "Rate Limiter Backend (Legacy)",
                "[2024-03-10] Rate limiter stores sliding-window counters in Redis Cluster.",
            );
            old_note.valid_from = Some(d_old);
            old_note.created = Some(d_old);
            let id_old = m.remember(old_note).unwrap().id;

            let mut new_note = NewNote::new(
                "Rate Limiter Backend (Update)",
                "[2025-11-18] Migrated rate limiter off Redis to an in-process DashMap token bucket.",
            );
            new_note.valid_from = Some(d_new);
            new_note.created = Some(d_new);
            let _ = m.remember(new_note).unwrap().id;

            let marks_blocker = dir.path().join(".tephro").join("marks.json.tmp");
            std::fs::create_dir_all(&marks_blocker).unwrap();
            assert!(m.consolidate(&ConsolidateOpts::default()).is_err());
            assert!(m.note(&id_old).unwrap().superseded_by.is_none());
            std::fs::remove_dir(&marks_blocker).unwrap();
            id_old
        };

        let mut m2 = Tephro::open(dir.path(), Box::new(HashEmbedder::new(128)), Config::default()).unwrap();
        assert!(m2.note(&id_old).unwrap().superseded_by.is_none());
        let rep = m2.consolidate(&ConsolidateOpts::default()).unwrap();
        assert_eq!(rep.superseded, 1);
    }
}
