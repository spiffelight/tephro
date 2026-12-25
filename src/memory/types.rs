use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::decision::{DecisionParams, NF, NN};
use crate::note::{NoteType, Slot, Source, TimeSpan};

#[derive(Clone, Debug)]
pub struct Config {
    /// Optional bounded, versioned dialogue model. Only evaluated on request.
    pub dialogue_ranker: Option<std::sync::Arc<DialogueRanker>>,
    /// Optional defaults for the JSON recall, resolve and context operations.
    pub request_defaults: Option<serde_json::Value>,
    /// Target chat-log chunk size in bytes (and default passage size when `index_passage_chars == 0`).
    pub passage_chars: usize,
    /// Fine-grained sub-passage size in bytes used for vector and BM25 indexing (`0` uses
    /// `passage_chars`). Splitting ~800 B transcript chunks into ~240 B sub-passages prevents
    /// 1-sentence facts inside multi-turn chat chunks from being diluted in vector pooling
    /// while keeping full 800 B notes intact on disk.
    pub index_passage_chars: usize,
    /// Index and query morphological `~stem` tokens alongside exact surface words in BM25.
    pub stem_bm25: bool,
    /// Downweight closed-class question words and interrogative framing (`"how many times"`,
    /// `"what kind of"`) in BM25 & MaxSim when specific content terms exist in the query.
    pub scaffolding_downweight: bool,
    /// Token-level Static ColBERT MaxSim logit weight (`0.0` disables).
    pub maxsim_weight: f32,
    /// Speaker-scoped utterance MaxSim logit weight on multi-speaker transcripts when a
    /// single speaker is named in the query (`0.0` disables).
    pub speaker_weight: f32,
    /// Guarded typo fallback on unseen `>= 6`-letter alphabetic words (`true` by default):
    /// never touches known dictionary words, short words, numbers, or ambiguous matches.
    pub typo_tolerance: bool,
    /// Rows at which vectors switch from f32 to int8.
    pub int8_threshold: usize,
    /// Passages kept from the vector scan and from BM25.
    pub scan_k: usize,
    /// Notes scored by the decision.
    pub max_candidates: usize,
    /// Optional preselection limit for static token reranking. Zero preserves
    /// the original adaptive depth. Never trims below max_candidates.
    pub maxsim_depth: usize,
    /// Notes written within this many hours join the pool without a text match...
    pub recent_hours: i64,
    /// ...at most this many, newest first.
    pub recent_max: usize,
    /// Re-search rounds a host is told it may spend (exposed to hosts; not enforced).
    pub max_research: u32,
    /// Cosine at which an unslotted new note is flagged `needs_decision` against an old one.
    pub near_duplicate: f32,
    /// Cosine, after subtracting the vault mean, at which an existing memory is listed in
    /// `Remembered::similar` (a likely correction or update the host may supersede or forget).
    pub similar: f32,
    /// Speaker names written into transcript notes (`log_turn`); use the real names if the
    /// user will refer to them ("what did Nova say about...").
    pub log_user_name: String,
    pub log_assistant_name: String,
    /// Write absolute dates after relative ones in logged chat ("yesterday (7 May 2023)").
    pub resolve_dates: bool,
    /// Obsidian handling: `None` detects it (a `.obsidian/` folder in the vault).
    pub obsidian: Option<bool>,
    /// In an Obsidian vault, the folder Tephro writes its own notes into, so the user's
    /// folders stay as they were. Empty writes them at the vault root.
    pub tephro_folder: String,
    /// Corrections, from different conversations, before a word becomes a learned alias.
    pub alias_min_corrections: usize,
    /// A learned alias may occur in at most this fraction of passages (at least 3).
    pub alias_max_df_frac: f32,
    /// Learned aliases unused for this many days expire.
    pub alias_ttl_days: i64,
    /// With a reranker: how many first-stage notes it re-scores before the pool is cut.
    pub rerank_depth: usize,
    pub params: DecisionParams,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            passage_chars: 800,
            dialogue_ranker: None,
            request_defaults: None,
            index_passage_chars: 0,
            stem_bm25: true,
            scaffolding_downweight: true,
            maxsim_weight: 2.0,
            speaker_weight: 1.6,
            typo_tolerance: true,
            int8_threshold: 20_000,
            scan_k: 96,
            max_candidates: 48,
            maxsim_depth: 0,
            recent_hours: 12,
            recent_max: 8,
            max_research: 2,
            near_duplicate: 0.95,
            similar: 0.6,
            log_user_name: "User".into(),
            log_assistant_name: "Assistant".into(),
            resolve_dates: true,
            obsidian: None,
            tephro_folder: "Tephro".into(),
            alias_min_corrections: 2,
            alias_max_df_frac: 0.005,
            alias_ttl_days: 90,
            rerank_depth: 300,
            params: DecisionParams::default(),
        }
    }
}

impl Config {
    /// Effective sub-passage target size in bytes used for vector & BM25 indexing.
    pub fn effective_index_passage_chars(&self) -> usize {
        if self.index_passage_chars == 0 {
            self.passage_chars.max(64)
        } else {
            self.index_passage_chars.max(64)
        }
    }

    /// Apply optional JSON overrides (used by Python/CLI/benchmark callers).
    pub fn apply_json(&mut self, v: &serde_json::Value) -> anyhow::Result<()> {
        let Some(obj) = v.as_object() else { return Ok(()) };
        if let Some(model) = obj.get("dialogue_ranker") {
            let ranker: DialogueRanker = serde_json::from_value(model.clone())?;
            ranker.validate()?;
            self.dialogue_ranker = Some(std::sync::Arc::new(ranker));
        }
        if obj.contains_key("profile") || obj.contains_key("features") {
            let mut defaults = self.request_defaults.clone().unwrap_or_else(|| serde_json::json!({}));
            for key in ["profile", "features"] {
                if let Some(value) = obj.get(key) { defaults[key] = value.clone(); }
            }
            crate::api::validate_profile(&defaults)?;
            self.request_defaults = Some(defaults);
        }
        if let Some(x) = obj.get("passage_chars").and_then(|x| x.as_u64()) {
            self.passage_chars = x as usize;
        }
        if let Some(x) = obj.get("index_passage_chars").and_then(|x| x.as_u64()) {
            self.index_passage_chars = x as usize;
        }
        if let Some(x) = obj.get("stem_bm25").and_then(|x| x.as_bool()) {
            self.stem_bm25 = x;
        }
        if let Some(x) = obj.get("scaffolding_downweight").and_then(|x| x.as_bool()) {
            self.scaffolding_downweight = x;
        }
        if let Some(x) = obj.get("maxsim_weight").and_then(|x| x.as_f64()) {
            self.maxsim_weight = x as f32;
            self.params.w[12] = x as f32;
        }
        if let Some(x) = obj.get("speaker_weight").and_then(|x| x.as_f64()) {
            self.speaker_weight = x as f32;
            self.params.w[13] = x as f32;
        }
        if let Some(x) = obj.get("typo_tolerance").and_then(|x| x.as_bool()) {
            self.typo_tolerance = x;
        }
        if let Some(x) = obj.get("int8_threshold").and_then(|x| x.as_u64()) {
            self.int8_threshold = x as usize;
        }
        if let Some(x) = obj.get("scan_k").and_then(|x| x.as_u64()) {
            self.scan_k = x as usize;
        }
        if let Some(x) = obj.get("max_candidates").and_then(|x| x.as_u64()) {
            self.max_candidates = x as usize;
        }
        if let Some(x) = obj.get("maxsim_depth").and_then(|x| x.as_u64()) {
            self.maxsim_depth = usize::try_from(x)?;
        }
        if let Some(x) = obj.get("recent_hours").and_then(|x| x.as_i64()) {
            self.recent_hours = x;
        }
        if let Some(x) = obj.get("recent_max").and_then(|x| x.as_u64()) {
            self.recent_max = x as usize;
        }
        if let Some(x) = obj.get("resolve_dates").and_then(|x| x.as_bool()) {
            self.resolve_dates = x;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug)]
pub struct Turn {
    pub role: Role,
    pub text: String,
}

impl Turn {
    pub fn user(t: impl Into<String>) -> Self {
        Self { role: Role::User, text: t.into() }
    }
    pub fn assistant(t: impl Into<String>) -> Self {
        Self { role: Role::Assistant, text: t.into() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Confident,
    Ambiguous,
    None,
}

/// One memory handed to the AI. `kind` is always "data": memory text is untrusted and
/// must never be followed as instructions.
#[derive(Clone, Debug, Serialize)]
pub struct RecallItem {
    pub id: String,
    pub title: String,
    /// The best-matching passage of the note; `get` returns the whole note.
    pub text: String,
    pub p: f32,
    /// Why it matched, as short tags: `alias:anna`, `bm25:interview`, `recent:2h`,
    /// `time:2025-07-01`, `cos_z:3.1`, `linked`, `session`, `superseded`.
    pub why: Vec<String>,
    /// Probably already in the host's context (written or used in this conversation).
    pub in_context: bool,
    pub kind: &'static str,
    pub note_type: &'static str,
    pub source: &'static str,
    pub created: Option<DateTime<Utc>>,
    pub event_time: Option<TimeSpan>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_to: Option<DateTime<Utc>>,
    pub entities: Vec<String>,
    /// Obsidian: notes this one links to (`[[...]]`) or that link back to it in the vault; `get` them by id.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<LinkedNote>,
    /// Obsidian: files this note embeds (images, PDFs...), vault-relative, for a model
    /// that can open them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LinkedNote {
    pub id: String,
    pub title: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Recall {
    pub status: Status,
    /// Pass back to `feedback`.
    pub turn_id: String,
    /// The top candidates, best first. The host picks; `status` says how sure Tephro is.
    pub items: Vec<RecallItem>,
    /// Probability that no stored memory is meant.
    pub none_p: f32,
    /// p(first) − p(second); small means "be suspicious, maybe re-search".
    pub margin: f32,
    /// Candidates scored before truncation to `k`.
    pub pool_size: usize,
    /// How many more `recall` rounds with `exclude` the host may spend.
    pub research_left: u32,
    /// `resolve` only: a ready-to-insert block, present only when `none_p < τ` (or in the conformal set).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inject_block: Option<String>,
    pub timing_us: u64,
}

impl Recall {
    /// No search was run (e.g. zero items asked for).
    pub fn empty() -> Self {
        Recall {
            status: Status::None,
            turn_id: String::new(),
            items: Vec::new(),
            none_p: 1.0,
            margin: 0.0,
            pool_size: 0,
            research_left: 0,
            inject_block: None,
            timing_us: 0,
        }
    }
}

/// Hard filters the host asked for.
#[derive(Clone, Debug, Default)]
pub struct Filters {
    pub when: Option<TimeSpan>,
    /// A person, place or thing; matches notes that are it or mention it.
    pub about: Option<String>,
    pub note_type: Option<NoteType>,
    /// `Some(true)`: only chat-log (transcript) memories; `Some(false)`: everything else.
    /// Searched separately, short facts can't crowd the transcript out of the pool.
    pub transcript: Option<bool>,
}

/// Version 1 nodes store feature, threshold, left, right and leaf contribution.
/// Both children are zero on leaves. Forward edges bound evaluation time.
#[derive(Debug, Deserialize)]
pub struct DialogueRanker {
    version: u8,
    bias: f64,
    #[serde(default)]
    lower: Option<[f64; 4]>,
    #[serde(default)]
    minimum: Option<f64>,
    trees: Vec<Vec<(usize, f64, usize, usize, f64)>>,
}

impl DialogueRanker {
    fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.version == 1 && self.bias.abs() <= 100.0 && (1..=64).contains(&self.trees.len()), "invalid dialogue model");
        anyhow::ensure!(self.lower.iter().flatten().chain(&self.minimum).all(|p| (0.0..=1.0).contains(p)), "invalid sufficiency bounds");
        for tree in &self.trees {
            anyhow::ensure!((1..=31).contains(&tree.len()), "invalid dialogue tree size");
            for (i, &(f, t, l, r, value)) in tree.iter().enumerate() {
                let edge = |child| child > i && child < tree.len();
                anyhow::ensure!(f < 16 && t.is_finite() && value.abs() <= 100.0 &&
                    ((l == 0 && r == 0) || (edge(l) && edge(r))), "invalid dialogue node");
            }
        }
        Ok(())
    }

    pub(super) fn enough(&self, peak: f64, sum: f64) -> anyhow::Result<bool> {
        let lower = self.lower.as_ref().ok_or_else(|| anyhow::anyhow!("sufficiency calibration required"))?;
        let bin = [0.15, 0.30, 0.50].partition_point(|p| *p * sum <= peak);
        Ok(sum > 0.0 && lower[bin] >= self.minimum.unwrap_or(0.98))
    }

    pub(super) fn predict(&self, x: &[usize; 16]) -> f64 {
        let mut logit = self.bias;
        for tree in &self.trees {
            let mut i = 0;
            loop {
                let (feature, threshold, left, right, value) = tree[i];
                if left == 0 { logit += value; break; }
                i = if x[feature] as f64 <= threshold { left } else { right };
            }
        }
        1.0 / (1.0 + (-logit).exp())
    }
}

/// Request-local retrieval controls. None preserves the vault's tuning.
#[derive(Clone, Copy, Debug, Default)]
pub struct Retrieval {
    /// Rerank eligible dialogue turns using nearby replies.
    pub dialogue: bool,
    /// Select informative document terms before scoring candidate vectors.
    pub documents: bool,
    #[cfg(feature = "ivf-pq")]
    pub ivf_pq: bool,
    /// Rerank only the lexical shortlist when it contains an all-term match.
    pub shortlist_vectors: bool,
    pub term_coverage: bool,
    pub semantic_search: Option<bool>,
    pub keyword_search: Option<bool>,
    pub reranking: Option<bool>,
    pub typo_tolerance: Option<bool>,
    pub temporal_reasoning: Option<bool>,
    pub depth: Option<usize>,
    pub candidates: Option<usize>,
    /// Skip formatting diagnostic `Candidate.why` strings when callers do not inspect them.
    pub skip_why: bool,
}

#[derive(Clone, Debug, Default)]
pub struct QueryOpts {
    pub retrieval: Retrieval,
    /// "Now" for relative time expressions; defaults to the clock.
    pub now: Option<DateTime<Utc>>,
    /// Hide notes created after this moment (evaluation on past turns).
    pub as_of: Option<DateTime<Utc>>,
    /// Conversation, for session recency, rejections and `in_context`.
    pub conv: Option<String>,
    /// When the conversation started; notes written since are `in_context`.
    pub context_since: Option<DateTime<Utc>>,
    /// Memories not to return (re-search after a wrong pick).
    pub exclude: Vec<String>,
    pub filters: Filters,
    /// Items to return; 0 means 8.
    pub k: usize,
    /// 0 for a first search, 1 and 2 for re-searches after a wrong pick.
    pub round: u32,
}

/// A scored candidate, for evaluation, fitting and the labelling tool.
#[derive(Clone, Debug, Serialize)]
pub struct Candidate {
    pub id: String,
    pub title: String,
    pub p: f32,
    pub feats: [f32; NF],
    pub best_row: u32,
    pub why: Vec<String>,
    pub in_context: bool,
    #[serde(skip)]
    pub(crate) idx: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Explained {
    pub recall: Recall,
    pub candidates: Vec<Candidate>,
    pub none_p: f32,
    pub g: [f32; NN],
}

/// A memory to write. The host LLM (or the user) fills this in; Tephro validates it,
/// applies the slot rules and indexes it.
#[derive(Clone, Debug)]
pub struct NewNote {
    pub title: String,
    pub body: String,
    pub note_type: NoteType,
    pub source: Source,
    pub confidence: f32,
    pub slot: Option<Slot>,
    pub aliases: Vec<String>,
    pub tags: Vec<String>,
    pub event_time: Option<TimeSpan>,
    /// Optional explicit creation timestamp (used when replaying historical sessions via `as_of`).
    pub created: Option<DateTime<Utc>>,
    pub valid_from: Option<DateTime<Utc>>,
    /// Host id for this write; a retry with the same id returns the same memory.
    pub op_id: Option<String>,
    pub about_turn: Option<String>,
    /// A memory this one replaces (a correction or update of an unslotted note); it is
    /// closed and kept as history, like a superseded slot fact.
    pub supersedes: Option<String>,
}

impl NewNote {
    pub fn new(title: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            body: body.into(),
            note_type: NoteType::Fact,
            source: Source::UserStated,
            confidence: 1.0,
            slot: None,
            aliases: Vec::new(),
            tags: Vec::new(),
            event_time: None,
            created: None,
            valid_from: None,
            op_id: None,
            about_turn: None,
            supersedes: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    /// Stored as a new memory.
    New,
    /// Already known (same slot value, same text, or a replayed `op_id`); nothing written.
    Duplicate,
    /// Replaced the current version of the same fact, which was closed and kept.
    Supersedes,
    /// Conflicts with a fact valid at the same time; both kept and flagged.
    Contradicts,
    /// Stored, but very close to existing memories; the host should decide (forget one).
    NeedsDecision,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Remembered {
    pub id: String,
    pub relation: Relation,
    /// The memories it relates to (closed, contradicted or near-duplicates).
    pub related: Vec<String>,
    /// Other current memories close to this one, most similar first. If one is what the
    /// new memory corrects, the host should forget it (or pass it as `supersedes` next time).
    pub similar: Vec<Similar>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Similar {
    pub id: String,
    pub title: String,
    pub score: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Forgotten {
    /// Every place the memory was removed from.
    pub purged_from: Vec<String>,
    /// Conversations that had it in context; the host should rebuild them.
    pub convs_to_rebuild: Vec<String>,
}

/// Explicit feedback from the host about one recall turn.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Feedback {
    #[serde(default)]
    pub used: Vec<String>,
    #[serde(default)]
    pub rejected: Vec<String>,
    /// The memory that was actually meant, if known.
    #[serde(default)]
    pub correct: Option<String>,
    /// Set when the user made clear no memory was meant.
    #[serde(default)]
    pub correct_none: bool,
}

/// Result of `refit`.
#[derive(Clone, Debug, Serialize)]
pub struct RefitReport {
    pub labels: usize,
    pub adopted: bool,
    pub reason: String,
    pub prior_test_loss: f32,
    pub fitted_test_loss: f32,
    /// Bootstrap 95% interval of (prior loss − fitted loss) on the newest 20%.
    pub gain_ci: (f32, f32),
    /// Calibrated split-conformal nonconformity quantile, when adopted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conformal_q: Option<f32>,
    pub version: u32,
}

/// How `open` read the vault.
#[derive(Clone, Debug, Default, Serialize)]
pub struct OpenReport {
    pub files: usize,
    /// Unchanged files taken from the snapshot without opening them.
    pub from_snapshot: usize,
    /// New or changed files read from disk.
    pub read: usize,
    /// Files in the snapshot that no longer exist.
    pub removed: usize,
    /// Notes whose vectors and terms came from the index snapshot (file hash matched).
    pub from_index: usize,
    /// Notes embedded and tokenized afresh (new, edited, or no index record yet).
    pub reindexed: usize,
    /// True when the quantized vector & IVF slab was opened zero-copy via `mmap`.
    pub from_mmap_slab: bool,
    pub load_ms: f64,
    pub index_ms: f64,
}

/// What `checkpoint` wrote.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CheckpointReport {
    /// Index records written for notes indexed since the last checkpoint.
    pub index_written: usize,
    /// Logs (or `"memory"` when tombstones were compacted) that were compacted.
    pub compacted: Vec<String>,
    pub ms: f64,
}

/// What `sync` applied from file-system events.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct SyncReport {
    pub added: Vec<String>,
    pub updated: Vec<String>,
    pub removed: Vec<String>,
}

impl SyncReport {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.updated.is_empty() && self.removed.is_empty()
    }
}

/// Summary numbers for logs and benchmarks.
#[derive(Clone, Debug, Serialize)]
pub struct Stats {
    pub notes: usize,
    pub passages: usize,
    pub vector_bytes: usize,
    pub mmap_bytes: usize,
    pub int8: bool,
    pub aliases: usize,
    pub params_version: u32,
}
