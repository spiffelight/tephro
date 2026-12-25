// The embedding cache only wraps transformer embedders.
#![cfg_attr(not(feature = "transformer"), allow(dead_code, unused_variables))]
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use clap::{Parser, Subcommand};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::json;

use tephro::decision::{self, DecisionParams, Example, NF, NN};
use tephro::embed::fnv1a;
use tephro::note::parse_time;
use tephro::{api, Config, Embedder, HashEmbedder, Tephro, NewNote, Note, QueryOpts, Role, StaticEmbedder, Status, Turn};

#[derive(Parser)]
#[command(name = "tephro", version, about = "Tephro CLI: inspect, query, benchmark, and evaluate local memory vaults")]
struct Cli {
    /// Embedding model directory (defaults to $TEPHRO_MODEL, ./models/ember-v4-q8, or OS cache).
    #[arg(long, global = true)]
    model: Option<PathBuf>,
    /// Decision parameters (JSON) to override vault/default parameters during evaluation.
    #[arg(long, global = true)]
    params: Option<PathBuf>,
    /// Optional second, stronger embedder (e.g. models/all-MiniLM-L6-v2) that re-scores the deep pool.
    #[arg(long, global = true)]
    rerank: Option<PathBuf>,
    /// Optional 102 KB pure-Rust Ember-Cross contextual reranker weights (ember-cross.bin).
    #[arg(long, global = true)]
    ember_cross: Option<PathBuf>,
    /// Fusion weight for Ember-Cross reranker logits.
    #[arg(long, global = true, default_value_t = 0.25)]
    ember_cross_alpha: f32,
    /// Optional pure-Rust INT8 neural cross-encoder (`l2`, `l6`, or path to `EMBX0003` .bin) or $TEPHRO_NEURAL_CROSS.
    #[arg(long, global = true)]
    neural_cross: Option<PathBuf>,
    /// Fusion weight for `--neural-cross` logits.
    #[arg(long, global = true, default_value_t = 0.65)]
    neural_cross_alpha: f32,
    /// Number of Stage-1 candidates rescored by `--neural-cross`.
    #[arg(long, global = true, default_value_t = 32)]
    neural_cross_top_n: usize,
    /// How many first-stage notes the reranker re-scores.
    #[arg(long, global = true, default_value_t = 300)]
    rerank_depth: usize,
    /// Passages kept from each of the vector scan and BM25.
    #[arg(long, global = true, default_value_t = 64)]
    scan_k: usize,
    /// Notes scored by the decision (the candidate pool).
    #[arg(long, global = true, default_value_t = 30)]
    max_cands: usize,
    /// Distractors for --pad: "recombine" (vault sentences) or "chatter" (assistant turns).
    #[arg(long, global = true, default_value = "recombine")]
    pad_mode: String,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show vault statistics (notes, passages, vector bytes, quantization, aliases).
    Stats { vault: PathBuf },
    /// Search a vault with a query (`recall` path) and print JSON results.
    Recall {
        vault: PathBuf,
        query: String,
        #[arg(short, default_value_t = 8)]
        k: usize,
    },
    /// Explain how a query ranked top memories (14-feature breakdown, matched terms, optional `--compare`).
    Explain {
        vault: PathBuf,
        query: String,
        #[arg(short, default_value_t = 8)]
        k: usize,
        /// Optional memory ID to compare head-to-head against rank #1.
        #[arg(long)]
        compare: Option<String>,
    },
    /// Build the system-prompt memory block for a user message (`context` path).
    Context {
        vault: PathBuf,
        message: String,
        #[arg(long, default_value = "cli")]
        conv: String,
        #[arg(long, default_value = "full")]
        mode: String,
    },
    /// Save a new memory note into a vault.
    Remember {
        vault: PathBuf,
        title: String,
        body: String,
        #[arg(long = "type", default_value = "fact")]
        note_type: String,
    },
    /// Read full Markdown text of one or more memory IDs.
    Get {
        vault: PathBuf,
        #[arg(required = true)]
        ids: Vec<String>,
    },
    /// Permanently forget a memory by ID across the vault, logs, and caches.
    Forget { vault: PathBuf, id: String },
    /// Incrementally ingest a code repository or folder (respecting `.gitignore`, extracting code symbols).
    Ingest {
        vault: PathBuf,
        dir: PathBuf,
        /// Comma-separated file extensions to include (default: common code & doc formats).
        #[arg(long)]
        ext: Option<String>,
        /// Maximum file size in bytes (default 262144).
        #[arg(long, default_value_t = 262_144)]
        max_bytes: usize,
        /// Do not apply `.gitignore` / `.ignore` rules.
        #[arg(long)]
        no_gitignore: bool,
    },
    /// Incrementally ingest recent git commit messages and file stats from a repository.
    IngestGit {
        vault: PathBuf,
        repo: PathBuf,
        #[arg(long, default_value_t = 100)]
        max_commits: usize,
    },
    /// Print ready-to-paste MCP client configuration for Claude Code, Cursor, Windsurf, or Antigravity.
    InitMcp {
        vault: PathBuf,
        /// Optional shared global user-memory vault for federated project + global search.
        #[arg(long)]
        global: Option<PathBuf>,
        /// Target client snippet format (`claude`, `cursor`, `generic`).
        #[arg(long, default_value = "generic")]
        client: String,
    },
    /// Verify vault health, marks/journal consistency, stale `.tmp` artifacts, and model SHA-256 sums.
    Doctor {
        vault: PathBuf,
        /// Clean stale `.tmp`/`.part`/`.compact` artifacts, unreferenced slabs, and orphaned marks.
        #[arg(long)]
        repair: bool,
    },
    /// Import chat exports (ChatGPT/Claude `conversations.json`, OpenAI/ShareGPT JSON/JSONL)
    /// or `.txt` / `.md` files and folders into a vault (idempotent on re-runs).
    Import {
        vault: PathBuf,
        source: PathBuf,
        #[arg(long)]
        user: Option<String>,
        #[arg(long)]
        assistant: Option<String>,
    },
    /// Print every note in a vault: id, type, created, title, and snippet.
    Catalog { vault: PathBuf },
    /// For every note in a vault, list other notes `remember` would flag as `similar` (JSONL).
    SimilarAudit { vault: PathBuf },
    /// Refit the decision parameters of a vault from its feedback log.
    Refit {
        vault: PathBuf,
        #[arg(long, default_value_t = 50)]
        min_labels: usize,
    },
    /// Zero-LLM reversible memory hygiene: deduplicate, supersede outdated facts, and surface conflicts.
    Consolidate {
        vault: PathBuf,
        /// Preview planned actions without modifying marks or the undo journal.
        #[arg(long)]
        dry_run: bool,
        /// Roll back a previous consolidation batch by its op_id.
        #[arg(long)]
        undo: Option<String>,
        /// Minimum cosine similarity for near-duplicate merging.
        #[arg(long, default_value_t = 0.90)]
        dup_cosine: f32,
        /// Minimum cosine similarity for temporal updates / conflicts.
        #[arg(long, default_value_t = 0.68)]
        update_cosine: f32,
        /// Minimum separation in days before a newer note supersedes an older one.
        #[arg(long, default_value_t = 7)]
        min_age_days: i64,
        /// ANN neighbors scanned per note.
        #[arg(long, default_value_t = 12)]
        neighbors: usize,
        /// Ignore the incremental watermark and rescan all live notes.
        #[arg(long)]
        full_scan: bool,
        /// Include chat transcript notes.
        #[arg(long)]
        include_transcripts: bool,
    },
    /// Export user turns with context and candidate notes for human/LLM labelling.
    Turns {
        vault: PathBuf,
        #[arg(long)]
        conversations: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Label conversation turns interactively against a vault (appends JSONL labels).
    Label {
        vault: PathBuf,
        #[arg(long)]
        conversations: PathBuf,
        #[arg(long)]
        labels: PathBuf,
    },
    /// Evaluate `resolve` on labelled conversation turns; optionally fit decision weights.
    Eval {
        vault: PathBuf,
        #[arg(long)]
        conversations: PathBuf,
        #[arg(long)]
        labels: PathBuf,
        /// Fit with 5-fold cross-validation by conversation, then on all data.
        #[arg(long)]
        fit: bool,
        /// Where to save fitted parameters when --fit is passed.
        #[arg(long)]
        save: Option<PathBuf>,
        /// Add synthetic distractor notes to test scale.
        #[arg(long, default_value_t = 0)]
        pad: usize,
    },
    /// Export each labelled turn with top-k candidates for an LLM reranker experiment.
    ExportPick {
        vault: PathBuf,
        #[arg(long)]
        conversations: PathBuf,
        #[arg(long)]
        labels: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 20)]
        k: usize,
        #[arg(long, value_delimiter = ',')]
        skip_conv: Vec<String>,
    },
    /// Score an LLM's picks (`{"msg_id", "pick": id | "none"}`) against gold labels.
    ScorePick {
        vault: PathBuf,
        #[arg(long)]
        conversations: PathBuf,
        #[arg(long)]
        labels: PathBuf,
        #[arg(long)]
        picks: PathBuf,
    },
    /// Startup cost microbenchmark: per-file open vs sequential snapshot vs metadata walk.
    StartupBench {
        #[arg(long, value_delimiter = ',', default_value = "1000,10000,50000")]
        sizes: Vec<usize>,
        #[arg(long)]
        dir: PathBuf,
    },
    /// Time `Tephro::open` (cold, warm, single-file edit), `forget`, and file-watcher latency.
    OpenBench { vault: PathBuf },
    /// Recall and remember latency benchmark on synthetic vaults (1k, 10k, 100k notes).
    Bench {
        #[arg(long, value_delimiter = ',', default_value = "1000,10000,100000")]
        sizes: Vec<usize>,
        #[arg(long, default_value_t = 300)]
        queries: usize,
    },
}

#[derive(Deserialize)]
struct RawMessage {
    #[serde(default)]
    id: Option<String>,
    role: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    content: String,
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
struct Message {
    id: String,
    role: Role,
    text: String,
    at: Option<DateTime<Utc>>,
}

#[derive(Clone, Debug)]
struct Conversation {
    id: String,
    title: String,
    created: Option<DateTime<Utc>>,
    messages: Vec<Message>,
}

impl Conversation {
    fn turns_until(&self, i: usize) -> Vec<Turn> {
        self.messages[..=i].iter().map(|m| Turn { role: m.role, text: m.text.clone() }).collect()
    }
}

fn load_conversations(dir: &Path) -> Result<Vec<Conversation>> {
    let mut out = Vec::new();
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("reading conversations directory {}", dir.display()))?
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
                let text = if m.text.is_empty() { m.content } else { m.text };
                Some(Message {
                    id: m.id.unwrap_or_else(|| format!("{}#{i}", raw.id)),
                    role,
                    text,
                    at: m.at.as_deref().and_then(parse_time),
                })
            })
            .collect();
        out.push(Conversation { id: raw.id, title: raw.title, created: raw.created.as_deref().and_then(parse_time), messages });
    }
    out.sort_by_key(|c| c.created);
    Ok(out)
}

#[derive(Serialize, Deserialize, Clone)]
struct Label {
    conv_id: String,
    msg_id: String,
    #[serde(default)]
    at: Option<String>,
    /// Note ids the turn refers to; empty means no memory was meant.
    referents: Vec<String>,
    #[serde(default)]
    labeller: String,
    #[serde(default)]
    comment: String,
}

type Cache = Arc<Mutex<HashMap<u64, Vec<f32>>>>;

/// Disk-backed cache in front of a slow embedder for offline evaluation runs.
struct CachedEmbedder {
    inner: Box<dyn Embedder>,
    cache: Cache,
}

impl CachedEmbedder {
    fn many(&self, kind: &[u8], texts: &[String], f: impl Fn(&[String]) -> Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let key = |t: &String| fnv1a(&[kind, t.as_bytes()].concat());
        let missing: Vec<String> = {
            let c = self.cache.lock().unwrap();
            let mut seen = HashSet::new();
            texts.iter().filter(|t| !c.contains_key(&key(t)) && seen.insert(key(t))).cloned().collect()
        };
        if !missing.is_empty() {
            let fresh = f(&missing);
            let mut c = self.cache.lock().unwrap();
            for (t, v) in missing.iter().zip(fresh) {
                c.insert(key(t), v);
            }
        }
        let c = self.cache.lock().unwrap();
        texts.iter().map(|t| c[&key(t)].clone()).collect()
    }
}

impl Embedder for CachedEmbedder {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        self.embed_batch(&[text.to_string()]).pop().unwrap()
    }
    fn embed_query(&self, text: &str) -> Vec<f32> {
        self.embed_queries(&[text.to_string()]).pop().unwrap()
    }
    fn embed_batch(&self, texts: &[String]) -> Vec<Vec<f32>> {
        self.many(b"p:", texts, |t| self.inner.embed_batch(t))
    }
    fn embed_queries(&self, texts: &[String]) -> Vec<Vec<f32>> {
        self.many(b"q:", texts, |t| self.inner.embed_queries(t))
    }
    fn name(&self) -> String {
        self.inner.name()
    }
}

static CACHES: Mutex<Vec<(PathBuf, Cache)>> = Mutex::new(Vec::new());

fn load_cache(path: &Path) -> HashMap<u64, Vec<f32>> {
    let mut map = HashMap::new();
    let Ok(b) = std::fs::read(path) else { return map };
    let mut i = 0;
    while i + 12 <= b.len() {
        let key = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let dim = u32::from_le_bytes(b[i + 8..i + 12].try_into().unwrap()) as usize;
        i += 12;
        if i + dim * 4 > b.len() {
            break;
        }
        map.insert(key, b[i..i + dim * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
        i += dim * 4;
    }
    map
}

fn save_cache() {
    for (path, cache) in CACHES.lock().unwrap().iter() {
        let c = cache.lock().unwrap();
        let mut out = Vec::with_capacity(c.len() * (12 + 384 * 4));
        for (k, v) in c.iter() {
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
        }
        let _ = std::fs::write(path, out);
    }
}

fn embedder(explicit: Option<&Path>, cache_dir: &Path) -> Box<dyn Embedder> {
    let model = api::resolve_model_dir(explicit);
    let kind = std::fs::read_to_string(model.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v["model_type"].as_str().map(str::to_string))
        .unwrap_or_default();
    #[cfg(not(feature = "transformer"))]
    if kind == "bert" {
        eprintln!("embedder: {} is a transformer; rebuild with the `transformer` feature", model.display());
    }
    #[cfg(feature = "transformer")]
    if kind == "bert" {
        match tephro::bert::TransformerEmbedder::load_auto(&model) {
            Ok(e) => {
                let name = model.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                let _ = std::fs::create_dir_all(cache_dir);
                let path = cache_dir.join(format!("embcache-{name}.bin"));
                let cache: Cache = Arc::new(Mutex::new(load_cache(&path)));
                CACHES.lock().unwrap().push((path, cache.clone()));
                return Box::new(CachedEmbedder { inner: Box::new(e), cache });
            }
            Err(err) => eprintln!("embedder: transformer failed to load ({err:#})"),
        }
    }
    match StaticEmbedder::load(&model) {
        Ok(e) => Box::new(e),
        Err(err) => {
            eprintln!("embedder: no model at {} ({err:#}); using hashing fallback", model.display());
            Box::new(HashEmbedder::new(256))
        }
    }
}

fn load_params(path: &Option<PathBuf>) -> Result<DecisionParams> {
    match path {
        Some(p) => Ok(serde_json::from_str(&std::fs::read_to_string(p)?)?),
        None => Ok(DecisionParams::default()),
    }
}

fn base_cfg(cli: &Cli) -> Result<Config> {
    Ok(Config {
        params: load_params(&cli.params)?,
        scan_k: cli.scan_k,
        max_candidates: cli.max_cands,
        rerank_depth: cli.rerank_depth,
        ..Config::default()
    })
}

fn open_live_vault(cli: &Cli, vault: &Path) -> Result<Tephro> {
    std::fs::create_dir_all(vault)?;
    let model_dir = api::resolve_model_dir(cli.model.as_deref());
    let mut m = Tephro::open(vault, api::embedder(&model_dir), base_cfg(cli)?)?;
    let cross_path = cli
        .ember_cross
        .clone()
        .or_else(|| std::env::var_os("TEPHRO_EMBER_CROSS").map(PathBuf::from));
    if let Some(wp) = cross_path {
        m.load_ember_cross(&wp, &model_dir, cli.ember_cross_alpha)?;
    }
    let neural_path = cli
        .neural_cross
        .clone()
        .or_else(|| std::env::var_os("TEPHRO_NEURAL_CROSS").map(PathBuf::from));
    if let Some(np) = neural_path {
        m.load_neural_cross(&np, cli.neural_cross_alpha, cli.neural_cross_top_n)?;
    }
    Ok(m)
}

fn distractors(notes: &[Note], n: usize) -> Vec<Note> {
    use unicode_segmentation::UnicodeSegmentation;
    let sentences: Vec<String> =
        notes.iter().flat_map(|x| x.body.unicode_sentences().map(str::trim).filter(|s| s.len() > 30).map(str::to_string).collect::<Vec<_>>()).collect();
    if sentences.is_empty() || n == 0 {
        return Vec::new();
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(99);
    let base = DateTime::parse_from_rfc3339("2025-01-01T00:00:00Z").unwrap().with_timezone(&Utc);
    (0..n)
        .map(|i| {
            let body: Vec<&str> = (0..rng.gen_range(2..5)).map(|_| sentences[rng.gen_range(0..sentences.len())].as_str()).collect();
            let mut d = Note::new(format!("pad-{i}"), tephro::text::snippet(body[0], 60), body.join(" "));
            d.created = Some(base + chrono::Duration::minutes(rng.gen_range(0..400_000)));
            d.tags.push("Padding".into());
            d
        })
        .collect()
}

fn chatter_distractors(convs: &[Conversation], n: usize) -> Vec<Note> {
    use unicode_segmentation::UnicodeSegmentation;
    let sentences: Vec<String> = convs
        .iter()
        .flat_map(|c| c.messages.iter().filter(|m| m.role == Role::Assistant))
        .flat_map(|m| m.text.unicode_sentences().map(str::trim).filter(|s| s.len() > 30).map(str::to_string).collect::<Vec<_>>())
        .collect();
    if sentences.is_empty() || n == 0 {
        return Vec::new();
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let base = DateTime::parse_from_rfc3339("2025-01-01T00:00:00Z").unwrap().with_timezone(&Utc);
    (0..n)
        .map(|i| {
            let body: Vec<&str> = (0..rng.gen_range(2..5)).map(|_| sentences[rng.gen_range(0..sentences.len())].as_str()).collect();
            let mut d = Note::new(format!("pad-{i}"), tephro::text::snippet(body[0], 60), body.join(" "));
            d.created = Some(base + chrono::Duration::minutes(rng.gen_range(0..400_000)));
            d.tags.push("Padding".into());
            d
        })
        .collect()
}

/// Read-only in-memory open for offline evaluations (supports padding and optional reranker
/// without mutating or locking the target vault directory).
fn open_readonly_eval(cli: &Cli, vault: &Path, convs: Option<&[Conversation]>, pad: usize) -> Result<Tephro> {
    let t = Instant::now();
    let mut notes = tephro::memory::load_dir(vault).with_context(|| format!("loading notes from {}", vault.display()))?;
    if pad > 0 {
        let extra = match (cli.pad_mode.as_str(), convs) {
            ("chatter", Some(cs)) => chatter_distractors(cs, pad),
            _ => distractors(&notes, pad),
        };
        notes.extend(extra);
    }
    let cache_dir = api::cache_dir().join("eval-cache");
    let reranker = cli.rerank.as_ref().map(|r| embedder(Some(r.as_path()), &cache_dir));
    let m = Tephro::from_notes_reranked(notes, embedder(cli.model.as_deref(), &cache_dir), reranker, base_cfg(cli)?);
    eprintln!("indexed {:?} in {:.0} ms", m.stats(), t.elapsed().as_secs_f64() * 1000.0);
    Ok(m)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.cmd {
        Cmd::Stats { vault } => {
            let m = open_live_vault(&cli, vault)?;
            println!("{}", serde_json::to_string_pretty(&m.stats())?);
        }
        Cmd::Recall { vault, query, k } => {
            let mut m = open_live_vault(&cli, vault)?;
            let v = api::call(&mut m, "recall", &json!({"query": query, "k": k}))?;
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        Cmd::Explain { vault, query, k, compare } => {
            let mut m = open_live_vault(&cli, vault)?;
            let v = api::call(&mut m, "explain", &json!({"query": query, "k": k, "compare": compare}))?;
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        Cmd::Context { vault, message, conv, mode } => {
            let mut m = open_live_vault(&cli, vault)?;
            let v = api::call(&mut m, "context", &json!({"conv": conv, "mode": mode, "turns": [{"role": "user", "text": message}]}))?;
            println!("{}", v["block"].as_str().unwrap_or_default());
        }
        Cmd::Remember { vault, title, body, note_type } => {
            let mut m = open_live_vault(&cli, vault)?;
            let v = api::call(&mut m, "remember", &json!({"title": title, "body": body, "type": note_type}))?;
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        Cmd::Get { vault, ids } => {
            let mut m = open_live_vault(&cli, vault)?;
            let v = api::call(&mut m, "get", &json!({"ids": ids}))?;
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        Cmd::Forget { vault, id } => {
            let mut m = open_live_vault(&cli, vault)?;
            let v = api::call(&mut m, "forget", &json!({"id": id}))?;
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        Cmd::Ingest { vault, dir, ext, max_bytes, no_gitignore } => {
            let mut m = open_live_vault(&cli, vault)?;
            let extensions = ext
                .as_deref()
                .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
                .unwrap_or_default();
            let opts = tephro::import::IngestDirOpts {
                extensions,
                max_file_bytes: *max_bytes,
                respect_gitignore: !*no_gitignore,
            };
            let rep = tephro::import::ingest_dir(&mut m, dir, &opts)?;
            m.checkpoint()?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Cmd::IngestGit { vault, repo, max_commits } => {
            let mut m = open_live_vault(&cli, vault)?;
            let rep = tephro::import::ingest_git(&mut m, repo, *max_commits)?;
            m.checkpoint()?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Cmd::InitMcp { vault, global, client } => {
            let exe = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.join(if cfg!(windows) { "tephro-mcp.exe" } else { "tephro-mcp" })))
                .filter(|p| p.exists())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "tephro-mcp".to_string());
            let mut argv = vec![vault.to_string_lossy().into_owned()];
            if let Some(g) = global {
                argv.push("--global".into());
                argv.push(g.to_string_lossy().into_owned());
            }
            if let Some(nc) = &cli.neural_cross {
                argv.push("--neural-cross".into());
                argv.push(nc.to_string_lossy().into_owned());
            }
            let cfg = json!({
                "mcpServers": {
                    "tephro": {
                        "command": exe,
                        "args": argv
                    }
                }
            });
            eprintln!("# Paste into your {client} MCP config (e.g. ~/.claude.json, .cursor/mcp.json, or mcp_config.json):");
            println!("{}", serde_json::to_string_pretty(&cfg)?);
        }
        Cmd::Doctor { vault, repair } => {
            let model_dir = api::resolve_model_dir(cli.model.as_deref());
            let mut m = open_live_vault(&cli, vault)?;
            if *repair {
                let rr = m.doctor_repair()?;
                let rep = m.doctor(Some(&model_dir));
                println!("{}", serde_json::to_string_pretty(&json!({"repair": rr, "report": rep}))?);
                if !rep.ok {
                    std::process::exit(1);
                }
            } else {
                let rep = m.doctor(Some(&model_dir));
                println!("{}", serde_json::to_string_pretty(&rep)?);
                if !rep.ok {
                    std::process::exit(1);
                }
            }
        }
        Cmd::Import { vault, source, user, assistant } => {
            std::fs::create_dir_all(vault)?;
            let mut cfg = base_cfg(&cli)?;
            if let Some(u) = user {
                cfg.log_user_name = u.clone();
            }
            if let Some(a) = assistant {
                cfg.log_assistant_name = a.clone();
            }
            let mut m = Tephro::open(vault, api::embedder(&api::resolve_model_dir(cli.model.as_deref())), cfg)?;
            let rep = tephro::import::import_path(&mut m, source)?;
            m.checkpoint()?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Cmd::Catalog { vault } => {
            let m = open_live_vault(&cli, vault)?;
            let mut notes: Vec<_> = m.notes().collect();
            notes.sort_by_key(|n| (n.note_type.as_str(), n.created));
            for n in notes {
                println!(
                    "{} | {} | {} | {} | {}",
                    n.id,
                    n.note_type.as_str(),
                    n.created.map(|c| c.format("%Y-%m-%d %H:%M").to_string()).unwrap_or_else(|| "-".into()),
                    n.title,
                    tephro::text::snippet(&n.body, 220)
                );
            }
        }
        Cmd::SimilarAudit { vault } => {
            let m = open_live_vault(&cli, vault)?;
            for n in m.notes() {
                let sim: Vec<_> = m.similar(&format!("{}\n\n{}", n.title, n.body), 4).into_iter().filter(|s| s.id != n.id).take(3).collect();
                println!("{}", json!({"id": n.id, "title": n.title, "similar": sim}));
            }
        }
        Cmd::Refit { vault, min_labels } => {
            let mut m = open_live_vault(&cli, vault)?;
            println!("{}", serde_json::to_string_pretty(&m.refit(*min_labels)?)?);
        }
        Cmd::Consolidate {
            vault,
            dry_run,
            undo,
            dup_cosine,
            update_cosine,
            min_age_days,
            neighbors,
            full_scan,
            include_transcripts,
        } => {
            let mut m = open_live_vault(&cli, vault)?;
            if let Some(op_id) = undo {
                println!("{}", serde_json::to_string_pretty(&m.undo_consolidate(op_id)?)?);
            } else {
                let opts = tephro::ConsolidateOpts {
                    dry_run: *dry_run,
                    dup_cosine: *dup_cosine,
                    update_cosine: *update_cosine,
                    min_age_days: *min_age_days,
                    neighbors: *neighbors,
                    full_scan: *full_scan,
                    include_transcripts: *include_transcripts,
                };
                println!("{}", serde_json::to_string_pretty(&m.consolidate(&opts)?)?);
            }
        }
        Cmd::Turns { vault, conversations, out } => export_turns(&cli, vault, conversations, out)?,
        Cmd::Label { vault, conversations, labels } => label(&cli, vault, conversations, labels)?,
        Cmd::Eval { vault, conversations, labels, fit, save, pad } => eval(&cli, vault, conversations, labels, *fit, save.as_deref(), *pad)?,
        Cmd::ExportPick { vault, conversations, labels, out, k, skip_conv } => {
            export_pick(&cli, vault, conversations, labels, out, *k, skip_conv)?
        }
        Cmd::ScorePick { vault, conversations, labels, picks } => score_pick(&cli, vault, conversations, labels, picks)?,
        Cmd::Bench { sizes, queries } => bench(&cli, sizes, *queries)?,
        Cmd::StartupBench { sizes, dir } => startup_bench(sizes, dir)?,
        Cmd::OpenBench { vault } => open_bench(&cli, vault)?,
    }
    save_cache();
    Ok(())
}

fn user_turns(convs: &[Conversation]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (ci, c) in convs.iter().enumerate() {
        for (mi, msg) in c.messages.iter().enumerate() {
            if msg.role == Role::User && !msg.text.trim().is_empty() {
                out.push((ci, mi));
            }
        }
    }
    out
}

fn opts_at(c: &Conversation, mi: usize) -> QueryOpts {
    let at = c.messages[mi].at.or(c.created);
    QueryOpts { now: at, as_of: at, ..Default::default() }
}

fn export_turns(cli: &Cli, vault: &Path, convs_dir: &Path, out: &Path) -> Result<()> {
    let convs = load_conversations(convs_dir)?;
    let m = open_readonly_eval(cli, vault, Some(&convs), 0)?;
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    let turns = user_turns(&convs);
    for (n, (ci, mi)) in turns.iter().enumerate() {
        let c = &convs[*ci];
        let msg = &c.messages[*mi];
        writeln!(f, "### T{n} conv={} msg={} at={}", c.id, msg.id, msg.at.map(|t| t.to_rfc3339()).unwrap_or_default())?;
        writeln!(f, "title: {}", c.title)?;
        for prev in c.messages[mi.saturating_sub(2)..*mi].iter() {
            let who = if prev.role == Role::User { "user" } else { "assistant" };
            writeln!(f, "prev [{who}]: {}", tephro::text::snippet(&prev.text, 220))?;
        }
        writeln!(f, "USER: {}", tephro::text::snippet(&msg.text, 500))?;
        let ex = m.explain_resolve(&c.turns_until(*mi), &opts_at(c, *mi));
        let mut cands: Vec<_> = ex.candidates.iter().take(10).collect();
        cands.sort_by(|a, b| a.id.cmp(&b.id));
        let list: Vec<&str> = cands.iter().map(|c| c.id.as_str()).collect();
        writeln!(f, "pool: {}\n", list.join(" "))?;
    }
    eprintln!("wrote {} turns to {}", turns.len(), out.display());
    Ok(())
}

fn read_labels(path: &Path) -> Result<Vec<Label>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for (i, line) in std::fs::read_to_string(path)?.lines().enumerate() {
        let line = line.trim_start_matches('\u{feff}');
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(line).with_context(|| format!("{}:{}", path.display(), i + 1))?);
    }
    Ok(out)
}

fn label(cli: &Cli, vault: &Path, convs_dir: &Path, labels_path: &Path) -> Result<()> {
    let convs = load_conversations(convs_dir)?;
    let m = open_readonly_eval(cli, vault, Some(&convs), 0)?;
    let done: HashSet<String> = read_labels(labels_path)?.into_iter().map(|l| l.msg_id).collect();
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(labels_path)?;
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    println!("Commands: numbers (e.g. `2 5`) = referents, n = none, /words = search, v N = view, s = skip, q = quit");
    for (ci, mi) in user_turns(&convs) {
        let c = &convs[ci];
        let msg = &c.messages[mi];
        if done.contains(&msg.id) {
            continue;
        }
        let opts = opts_at(c, mi);
        println!("\n=== {} ({}) ===", c.title, msg.at.map(|t| t.to_rfc3339()).unwrap_or_default());
        for prev in c.messages[mi.saturating_sub(3)..mi].iter() {
            println!("  [{:?}] {}", prev.role, tephro::text::snippet(&prev.text, 300));
        }
        println!("> USER: {}", tephro::text::snippet(&msg.text, 800));
        let ex = m.explain_resolve(&c.turns_until(mi), &opts);
        let mut pool: Vec<String> = ex.candidates.iter().take(10).map(|c| c.id.clone()).collect();
        pool.shuffle(&mut rand::rngs::StdRng::seed_from_u64(fnv1a(msg.id.as_bytes())));
        loop {
            for (i, id) in pool.iter().enumerate() {
                let n = m.note(id).unwrap();
                println!("  {i:>2}. [{}] {} — {}", n.note_type.as_str(), n.title, tephro::text::snippet(&n.body, 140));
            }
            print!("label> ");
            std::io::stdout().flush()?;
            let Some(line) = lines.next() else { return Ok(()) };
            let line = line?;
            let line = line.trim();
            if line == "q" {
                return Ok(());
            } else if line == "s" {
                break;
            } else if let Some(q) = line.strip_prefix('/') {
                for c in m.explain_recall(q, &opts).candidates.into_iter().take(8) {
                    if !pool.contains(&c.id) {
                        pool.push(c.id);
                    }
                }
                continue;
            } else if let Some(k) = line.strip_prefix("v ") {
                if let Some(id) = k.trim().parse::<usize>().ok().and_then(|i| pool.get(i)) {
                    println!("{}", tephro::text::snippet(&m.note(id).unwrap().body, 3000));
                }
                continue;
            }
            let referents: Vec<String> = if line == "n" {
                Vec::new()
            } else {
                let picks: Vec<Option<&String>> =
                    line.split([' ', ',']).filter(|s| !s.is_empty()).map(|s| s.parse::<usize>().ok().and_then(|i| pool.get(i))).collect();
                if picks.is_empty() || picks.iter().any(Option::is_none) {
                    println!("?");
                    continue;
                }
                picks.into_iter().flatten().cloned().collect()
            };
            let l = Label {
                conv_id: c.id.clone(),
                msg_id: msg.id.clone(),
                at: msg.at.map(|t| t.to_rfc3339()),
                referents,
                labeller: "human".into(),
                comment: String::new(),
            };
            writeln!(out, "{}", serde_json::to_string(&l)?)?;
            out.flush()?;
            break;
        }
    }
    Ok(())
}

#[derive(Clone)]
struct Case {
    conv: String,
    feats: Vec<[f32; NF]>,
    g: [f32; NN],
    gold_idx: Vec<usize>,
    gold_none: bool,
    gold_in_context: bool,
    rounds: Option<u8>,
    channel: (Option<usize>, Option<usize>),
}

#[derive(Default, Serialize)]
struct Metrics {
    turns: usize,
    referent_turns: usize,
    none_turns: usize,
    recall_at_1: f32,
    recall_at_5: f32,
    recall_in_pool: f32,
    confident_rate: f32,
    ambiguous_rate: f32,
    false_injection_rate: f32,
    missed_rate: f32,
    none_correct_rate: f32,
    ece: f32,
}

fn metrics(cases: &[Case], p: &DecisionParams) -> Metrics {
    let pairs: Vec<(&Case, &DecisionParams)> = cases.iter().map(|c| (c, p)).collect();
    metrics_pairs(&pairs)
}

fn metrics_pairs(cases: &[(&Case, &DecisionParams)]) -> Metrics {
    let mut m = Metrics { turns: cases.len(), ..Default::default() };
    let (mut r1, mut r5, mut pool, mut conf, mut amb, mut fi, mut missed, mut nc) = (0, 0, 0, 0, 0, 0, 0, 0);
    let mut bins = [(0.0f32, 0.0f32, 0usize); 10];
    for (c, p) in cases {
        let (probs, pn) = p.probabilities(&c.feats, &c.g);
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]));
        let top = order.first().copied();
        let ptop = top.map_or(0.0, |t| probs[t]);
        let pred_none = top.is_none() || pn >= ptop;
        let status = if !pred_none && ptop >= p.confident {
            Status::Confident
        } else if !pred_none && order.iter().take(5).map(|i| probs[*i]).sum::<f32>() >= p.ambiguous_mass {
            Status::Ambiguous
        } else {
            Status::None
        };
        let top_correct = top.is_some_and(|t| c.gold_idx.contains(&t));
        if c.gold_none {
            m.none_turns += 1;
            nc += (status == Status::None) as usize;
        } else {
            m.referent_turns += 1;
            r1 += top_correct as usize;
            r5 += order.iter().take(5).any(|i| c.gold_idx.contains(i)) as usize;
            pool += (!c.gold_idx.is_empty()) as usize;
            missed += (status == Status::None) as usize;
        }
        conf += (status == Status::Confident) as usize;
        amb += (status == Status::Ambiguous) as usize;
        fi += (status == Status::Confident && !top_correct) as usize;
        let (confidence, correct) = if pred_none { (pn, c.gold_none) } else { (ptop, top_correct) };
        let b = ((confidence * 10.0) as usize).min(9);
        bins[b].0 += confidence;
        bins[b].1 += correct as u8 as f32;
        bins[b].2 += 1;
    }
    let n = cases.len().max(1) as f32;
    let nr = m.referent_turns.max(1) as f32;
    m.recall_at_1 = r1 as f32 / nr;
    m.recall_at_5 = r5 as f32 / nr;
    m.recall_in_pool = pool as f32 / nr;
    m.confident_rate = conf as f32 / n;
    m.ambiguous_rate = amb as f32 / n;
    m.false_injection_rate = fi as f32 / n;
    m.missed_rate = missed as f32 / nr;
    m.none_correct_rate = nc as f32 / m.none_turns.max(1) as f32;
    m.ece = bins.iter().map(|(s, k, c)| if *c > 0 { (s - k).abs() } else { 0.0 }).sum::<f32>() / n;
    m
}

fn aurc(cases: &[(&Case, &DecisionParams)]) -> f32 {
    let mut scored: Vec<(f32, bool)> = cases
        .iter()
        .map(|(c, p)| {
            let (probs, pn) = p.probabilities(&c.feats, &c.g);
            let (ti, pt) = probs.iter().enumerate().fold((None, 0.0f32), |b, (i, x)| if *x > b.1 { (Some(i), *x) } else { b });
            if ti.is_none() || pn >= pt {
                (pn, c.gold_none)
            } else {
                (pt, ti.is_some_and(|i| c.gold_idx.contains(&i)))
            }
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut errors = 0.0;
    let mut total = 0.0;
    for (k, (_, ok)) in scored.iter().enumerate() {
        errors += (!ok) as u8 as f32;
        total += errors / (k + 1) as f32;
    }
    total / scored.len().max(1) as f32
}

fn examples(cases: &[&Case]) -> Vec<Example> {
    cases
        .iter()
        .filter_map(|c| {
            if c.gold_none {
                Some(Example { feats: c.feats.clone(), g: c.g, gold: None })
            } else {
                c.gold_idx.first().map(|i| Example { feats: c.feats.clone(), g: c.g, gold: Some(*i) })
            }
        })
        .collect()
}

fn print_metrics(name: &str, m: &Metrics) {
    println!(
        "{name:<22} n={:<4} ref={:<4} none={:<4} R@1={:.3} R@5={:.3} pool={:.3} conf={:.3} amb={:.3} falseinj={:.3} missed={:.3} none_ok={:.3} ECE={:.3}",
        m.turns, m.referent_turns, m.none_turns, m.recall_at_1, m.recall_at_5, m.recall_in_pool, m.confident_rate,
        m.ambiguous_rate, m.false_injection_rate, m.missed_rate, m.none_correct_rate, m.ece
    );
}

fn eval(cli: &Cli, vault: &Path, convs_dir: &Path, labels_path: &Path, fit: bool, save: Option<&Path>, pad: usize) -> Result<()> {
    let convs = load_conversations(convs_dir)?;
    let m = open_readonly_eval(cli, vault, Some(&convs), pad)?;
    let labels = read_labels(labels_path)?;
    if labels.is_empty() {
        bail!("no labels in {}", labels_path.display());
    }
    let mut pos: HashMap<&str, (usize, usize)> = HashMap::new();
    for (ci, c) in convs.iter().enumerate() {
        for (mi, msg) in c.messages.iter().enumerate() {
            pos.insert(msg.id.as_str(), (ci, mi));
        }
    }
    let mut cases = Vec::new();
    let mut lat = Vec::new();
    for l in &labels {
        let Some(&(ci, mi)) = pos.get(l.msg_id.as_str()) else {
            eprintln!("label for unknown message {}", l.msg_id);
            continue;
        };
        let c = &convs[ci];
        let turns = c.turns_until(mi);
        let opts = opts_at(c, mi);
        let t = Instant::now();
        let ex = m.explain_resolve(&turns, &opts);
        lat.push(t.elapsed().as_secs_f64() * 1e6);
        let gold: HashSet<&str> = l.referents.iter().map(String::as_str).collect();
        let start = c.created.or(c.messages.first().and_then(|x| x.at));
        let gold_in_context = l.referents.iter().any(|id| match (m.note(id).and_then(|n| n.created), start) {
            (Some(cr), Some(s)) => cr >= s,
            _ => false,
        });
        let mut rounds = None;
        if !gold.is_empty() {
            let mut exclude: Vec<String> = Vec::new();
            let mut top = ex.candidates.first().map(|x| x.id.clone());
            for round in 0..=2u8 {
                match &top {
                    Some(id) if gold.contains(id.as_str()) => {
                        rounds = Some(round);
                        break;
                    }
                    Some(id) if round < 2 => {
                        exclude.push(id.clone());
                        let o = QueryOpts { exclude: exclude.clone(), round: round as u32 + 1, ..opts.clone() };
                        top = m.explain_resolve(&turns, &o).candidates.first().map(|x| x.id.clone());
                    }
                    _ => break,
                }
            }
        }
        let channel = if gold.is_empty() { (None, None) } else { m.channel_ranks(&turns, &opts, &l.referents, 3000) };
        cases.push(Case {
            conv: l.conv_id.clone(),
            gold_idx: ex.candidates.iter().enumerate().filter(|(_, x)| gold.contains(x.id.as_str())).map(|(i, _)| i).collect(),
            gold_none: gold.is_empty(),
            feats: ex.candidates.iter().map(|x| x.feats).collect(),
            g: ex.g,
            gold_in_context,
            rounds,
            channel,
        });
    }
    lat.sort_by(f64::total_cmp);
    let pct = |q: f64| lat[((lat.len() as f64 - 1.0) * q) as usize];
    println!("resolve latency (incl. as_of masking): p50={:.0} µs p99={:.0} µs", pct(0.5), pct(0.99));
    let base = load_params(&cli.params)?;
    print_metrics("v1 (given params)", &metrics(&cases, &base));
    println!("AURC (given params; lower is better): {:.3}", aurc(&cases.iter().map(|c| (c, &base)).collect::<Vec<_>>()));
    let refs: Vec<&Case> = cases.iter().filter(|c| !c.gold_none).collect();
    for (name, part) in [
        ("referent already in context", refs.iter().filter(|c| c.gold_in_context).copied().collect::<Vec<_>>()),
        ("referent from before", refs.iter().filter(|c| !c.gold_in_context).copied().collect::<Vec<_>>()),
    ] {
        let owned: Vec<Case> = part.iter().map(|c| (*c).clone()).collect();
        let mm = metrics(&owned, &base);
        println!("  {name:<28} n={:<3} R@1={:.3} R@5={:.3} pool={:.3}", owned.len(), mm.recall_at_1, mm.recall_at_5, mm.recall_in_pool);
    }
    let at = |pick: &dyn Fn(&Case) -> Option<usize>, k: usize| refs.iter().filter(|c| pick(c).is_some_and(|r| r < k)).count() as f32 / refs.len().max(1) as f32;
    let vec_r = |c: &Case| c.channel.0;
    let bm_r = |c: &Case| c.channel.1;
    let either = |c: &Case| match c.channel {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    for (name, f) in [("vector only", &vec_r as &dyn Fn(&Case) -> Option<usize>), ("bm25 only", &bm_r), ("best of both", &either)] {
        let ks = [10, 30, 100, 300, 1000, 3000];
        let line: Vec<String> = ks.iter().map(|k| format!("@{k}={:.2}", at(f, *k))).collect();
        println!("  channel recall, {name:<13} {}", line.join(" "));
    }
    let within = |r: u8| refs.iter().filter(|c| c.rounds.is_some_and(|x| x <= r)).count() as f32 / refs.len().max(1) as f32;
    println!(
        "re-search (host excludes a wrong top pick, up to 2 times): found in round 1 {:.3}, within 2 {:.3}, within 3 {:.3}",
        within(0),
        within(1),
        within(2)
    );
    if fit {
        let folds = 5;
        let fold_of = |c: &str| (fnv1a(c.as_bytes()) % folds) as usize;
        let fold_params: Vec<DecisionParams> = (0..folds as usize)
            .map(|k| {
                let train: Vec<Example> = examples(&cases.iter().filter(|c| fold_of(&c.conv) != k).collect::<Vec<_>>());
                decision::fit(&train, &base, 400, 0.05, 0.02)
            })
            .collect();
        let pairs: Vec<(&Case, &DecisionParams)> = cases.iter().map(|c| (c, &fold_params[fold_of(&c.conv)])).collect();
        print_metrics("v1 fitted (5-fold CV)", &metrics_pairs(&pairs));
        println!("AURC (fitted, CV): {:.3}", aurc(&pairs));
        if let Some(save_path) = save {
            let all = decision::fit(&examples(&cases.iter().collect::<Vec<_>>()), &base, 400, 0.05, 0.02);
            std::fs::write(save_path, serde_json::to_string_pretty(&all)?)?;
            println!("saved parameters fitted on all {} turns to {}", cases.len(), save_path.display());
        }
    }
    Ok(())
}

const WORDS: &[&str] = &[
    "anna", "cabin", "lake", "summer", "winter", "coffee", "guitar", "piano", "song", "album", "movie", "book", "chapter",
    "work", "office", "meeting", "deadline", "project", "code", "server", "garden", "tomato", "dog", "cat", "walk",
    "forest", "rain", "snow", "birthday", "gift", "cake", "dinner", "kitchen", "recipe", "soup", "bread", "train",
    "airport", "flight", "hotel", "beach", "sauna", "swim", "run", "marathon", "knee", "doctor", "dentist", "sleep",
    "dream", "night", "morning", "brother", "sister", "mother", "father", "friend", "wedding", "party", "game",
    "painting", "photo", "camera", "phone", "laptop", "keyboard", "desk", "chair", "window", "balcony", "plant",
    "music", "concert", "ticket", "festival", "bike", "car", "repair", "garage", "school", "teacher", "exam", "course",
    "language", "french", "swedish", "english", "letter", "email", "message", "call", "visit", "move", "apartment",
    "city", "paris", "berlin", "stockholm", "london", "river", "bridge", "museum", "history", "war", "peace", "story",
];

fn stat_walk(root: &Path) -> Vec<(PathBuf, u64, std::time::SystemTime)> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let Ok(md) = e.metadata() else { continue };
            if md.is_dir() {
                if !e.file_name().to_string_lossy().starts_with('.') {
                    stack.push(e.path());
                }
            } else if e.path().extension().is_some_and(|x| x == "md") {
                out.push((e.path(), md.len(), md.modified().unwrap_or(std::time::UNIX_EPOCH)));
            }
        }
    }
    out
}

fn label_positions(convs: &[Conversation]) -> HashMap<String, (usize, usize)> {
    let mut pos = HashMap::new();
    for (ci, c) in convs.iter().enumerate() {
        for (mi, msg) in c.messages.iter().enumerate() {
            pos.insert(msg.id.clone(), (ci, mi));
        }
    }
    pos
}

fn export_pick(cli: &Cli, vault: &Path, convs_dir: &Path, labels_path: &Path, out: &Path, k: usize, skip: &[String]) -> Result<()> {
    let convs = load_conversations(convs_dir)?;
    let m = open_readonly_eval(cli, vault, Some(&convs), 0)?;
    let pos = label_positions(&convs);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut n = 0;
    for l in read_labels(labels_path)? {
        if skip.contains(&l.conv_id) {
            continue;
        }
        let Some(&(ci, mi)) = pos.get(&l.msg_id) else { continue };
        let c = &convs[ci];
        let ex = m.explain_resolve(&c.turns_until(mi), &opts_at(c, mi));
        writeln!(f, "### turn msg={}", l.msg_id)?;
        for prev in c.messages[mi.saturating_sub(2)..mi].iter() {
            writeln!(f, "prev [{}]: {}", if prev.role == Role::User { "user" } else { "assistant" }, tephro::text::snippet(&prev.text, 220))?;
        }
        writeln!(f, "USER: {}", tephro::text::snippet(&c.messages[mi].text, 500))?;
        writeln!(f, "candidates:")?;
        for cand in ex.candidates.iter().take(k) {
            let note = m.note(&cand.id).unwrap();
            writeln!(f, "- {} | {} | {}", cand.id, tephro::text::snippet(&note.title, 80), tephro::text::snippet(&note.body, 160))?;
        }
        writeln!(f)?;
        n += 1;
    }
    eprintln!("wrote {n} turns to {}", out.display());
    Ok(())
}

fn score_pick(cli: &Cli, vault: &Path, convs_dir: &Path, labels_path: &Path, picks_path: &Path) -> Result<()> {
    let convs = load_conversations(convs_dir)?;
    let m = open_readonly_eval(cli, vault, Some(&convs), 0)?;
    let pos = label_positions(&convs);
    let mut picks: HashMap<String, String> = HashMap::new();
    for line in std::fs::read_to_string(picks_path)?.lines() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim_start_matches('\u{feff}')) {
            if let (Some(id), Some(p)) = (v["msg_id"].as_str(), v["pick"].as_str()) {
                picks.insert(id.to_string(), p.to_string());
            }
        }
    }
    let (mut n_ref, mut n_none) = (0, 0);
    let mut s = [[0usize; 3]; 3];
    for l in read_labels(labels_path)? {
        let (Some(pick), Some(&(ci, mi))) = (picks.get(&l.msg_id), pos.get(&l.msg_id)) else { continue };
        let c = &convs[ci];
        let ex = m.explain_resolve(&c.turns_until(mi), &opts_at(c, mi));
        let gold: HashSet<&str> = l.referents.iter().map(String::as_str).collect();
        let top = ex.candidates.first().map(|x| x.id.as_str());
        let v1_none = ex.recall.status != Status::Confident;
        let llm = if pick == "none" { None } else { Some(pick.as_str()) };
        let systems = [top, if v1_none { None } else { top }, llm];
        if gold.is_empty() {
            n_none += 1;
        } else {
            n_ref += 1;
        }
        for (k, sys) in systems.iter().enumerate() {
            match (gold.is_empty(), sys) {
                (false, Some(p)) if gold.contains(p) => s[k][0] += 1,
                (true, None) => s[k][1] += 1,
                (_, Some(_)) if gold.is_empty() || !gold.contains(sys.unwrap()) => s[k][2] += 1,
                _ => {}
            }
        }
    }
    println!("turns scored: {} ({n_ref} with a referent, {n_none} without)", n_ref + n_none);
    for (k, name) in ["v1 top-1 (always picks)", "v1 decision (confident only)", "LLM picks from top 20"].iter().enumerate() {
        println!(
            "  {name:<26} R@1 {:.3}  none correct {:.3}  wrong memory injected {:.3} of all turns",
            s[k][0] as f32 / n_ref.max(1) as f32,
            s[k][1] as f32 / n_none.max(1) as f32,
            s[k][2] as f32 / (n_ref + n_none).max(1) as f32
        );
    }
    Ok(())
}

fn open_bench(cli: &Cli, vault: &Path) -> Result<()> {
    for f in ["snapshot.bin", "snapshot.log", "index.log"] {
        let _ = std::fs::remove_file(vault.join(".tephro").join(f));
    }
    let run = |label: &str| -> Result<Tephro> {
        let t = Instant::now();
        let mut m = Tephro::open(vault, embedder(cli.model.as_deref(), &std::env::temp_dir()), Config::default())?;
        let open_ms = t.elapsed().as_secs_f64() * 1000.0;
        let r = m.open_report().clone();
        let c = m.checkpoint()?;
        println!(
            "{label:<24} open {open_ms:>7.0} ms (load {:>6.0}, index {:>6.0})  read {:>5} from snapshot {:>5}  index reused {:>5} rebuilt {:>5} | checkpoint {:>5.0} ms ({} records{})",
            r.load_ms,
            r.index_ms,
            r.read,
            r.from_snapshot,
            r.from_index,
            r.reindexed,
            c.ms,
            c.index_written,
            if c.compacted.is_empty() { String::new() } else { format!(", compacted {:?}", c.compacted) }
        );
        Ok(m)
    };
    drop(run("cold (no logs)")?);
    drop(run("warm (both logs)")?);
    let first = stat_walk(vault).into_iter().next().map(|x| x.0).context("empty vault")?;
    std::thread::sleep(std::time::Duration::from_millis(20));
    let text = std::fs::read_to_string(&first)?;
    std::fs::write(&first, format!("{text}\nEdited for the benchmark.\n"))?;
    let mut m = run("warm, one file edited")?;
    let victim = m.notes().last().map(|n| n.id.clone()).context("no notes")?;
    let t = Instant::now();
    let f = m.forget(&victim)?;
    println!("forget one note: {:.1} ms, purged from {:?}", t.elapsed().as_secs_f64() * 1000.0, f.purged_from);
    m.watch()?;
    let target = vault.join("bench-watch.md");
    let t = Instant::now();
    std::fs::write(&target, "---\nid: bench-watch\n---\n# Watch\nZebra quartz lantern.\n")?;
    let mut applied = None;
    while t.elapsed() < std::time::Duration::from_secs(5) {
        if m.sync()?.added.iter().any(|a| a == "bench-watch") {
            applied = Some(t.elapsed());
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    std::fs::remove_file(&target)?;
    let t = Instant::now();
    let mut deleted = None;
    while t.elapsed() < std::time::Duration::from_secs(5) {
        if m.sync()?.removed.iter().any(|a| a == "bench-watch") {
            deleted = Some(t.elapsed());
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    std::thread::sleep(std::time::Duration::from_millis(200));
    let _ = m.sync()?;
    let t2 = Instant::now();
    let idle = m.sync()?;
    let ms = |d: Option<std::time::Duration>| d.map_or("not seen in 5 s".into(), |d| format!("{:.0} ms", d.as_secs_f64() * 1000.0));
    println!(
        "watcher: external write → indexed in {}; external delete → purged in {}; idle sync {:.0} µs ({} changes)",
        ms(applied),
        ms(deleted),
        t2.elapsed().as_secs_f64() * 1e6,
        idle.added.len() + idle.updated.len() + idle.removed.len()
    );
    Ok(())
}

fn startup_bench(sizes: &[usize], dir: &Path) -> Result<()> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    for &n in sizes {
        let vault = dir.join(format!("vault-{n}"));
        if !vault.exists() {
            for i in 0..n {
                let sub = vault.join(format!("f{}", i % 20));
                std::fs::create_dir_all(&sub)?;
                let body: Vec<&str> = (0..rng.gen_range(30..120)).map(|_| *WORDS.choose(&mut rng).unwrap()).collect();
                let md = format!("---\nid: n{i}\ntype: fact\ncreated: 2026-01-01T00:00:00Z\n---\n# Note {i}\n{}\n", body.join(" "));
                std::fs::write(sub.join(format!("note-{i}.md")), md)?;
            }
        }
        let t = Instant::now();
        let notes = tephro::memory::load_dir(&vault)?;
        let per_file = t.elapsed().as_secs_f64() * 1000.0;
        let snap = dir.join(format!("snapshot-{n}.bin"));
        if !snap.exists() {
            let mut out = Vec::new();
            for (p, _, _) in stat_walk(&vault) {
                let b = std::fs::read(&p)?;
                let ps = p.to_string_lossy();
                out.extend_from_slice(&(ps.len() as u32).to_le_bytes());
                out.extend_from_slice(ps.as_bytes());
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(&b);
            }
            std::fs::write(&snap, out)?;
        }
        let t = Instant::now();
        let b = std::fs::read(&snap)?;
        let mut i = 0;
        let mut parsed = 0;
        while i + 4 <= b.len() {
            let pl = u32::from_le_bytes(b[i..i + 4].try_into()?) as usize;
            let path = std::str::from_utf8(&b[i + 4..i + 4 + pl])?;
            i += 4 + pl;
            let cl = u32::from_le_bytes(b[i..i + 4].try_into()?) as usize;
            let text = std::str::from_utf8(&b[i + 4..i + 4 + cl])?;
            i += 4 + cl;
            let _ = tephro::note::parse_note(text, Some(Path::new(path)), "x");
            parsed += 1;
        }
        let snapshot_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let stats = stat_walk(&vault);
        let stat_ms = t.elapsed().as_secs_f64() * 1000.0;
        let texts: Vec<String> = stats.iter().take(n).map(|(p, _, _)| std::fs::read_to_string(p).unwrap_or_default()).collect();
        let t = Instant::now();
        for s in &texts {
            let _ = tephro::note::parse_note(s, None, "x");
        }
        let parse_ms = t.elapsed().as_secs_f64() * 1000.0;
        println!(
            "n={n:<6} open+read+parse each file {per_file:>8.0} ms | snapshot read+parse {snapshot_ms:>7.0} ms | stat-only walk {stat_ms:>6.0} ms | parse only {parse_ms:>6.0} ms  ({} notes, {parsed} parsed, snapshot {:.1} MB)",
            notes.len(),
            b.len() as f64 / 1e6
        );
    }
    Ok(())
}

fn bench(cli: &Cli, sizes: &[usize], queries: usize) -> Result<()> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    for &n in sizes {
        let texts: Vec<String> = (0..n)
            .map(|_| {
                let len = rng.gen_range(12..40);
                (0..len).map(|_| *WORDS.choose(&mut rng).unwrap()).collect::<Vec<_>>().join(" ")
            })
            .collect();
        let t = Instant::now();
        let mut m = Tephro::new(embedder(cli.model.as_deref(), &std::env::temp_dir()), Config::default());
        for (i, body) in texts.iter().enumerate() {
            m.remember(NewNote::new(format!("note {i}"), body.clone()))?;
        }
        let build_ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut wr: Vec<f64> = Vec::new();
        let mut ws: Vec<f64> = Vec::new();
        for i in 0..200 {
            let body = texts[rng.gen_range(0..n)].clone() + " extra";
            let t = Instant::now();
            m.remember(NewNote::new(format!("write {i}"), body))?;
            wr.push(t.elapsed().as_secs_f64() * 1e6);
            let slot = tephro::Slot { subject: format!("person {}", i % 50), attribute: "city".into(), value: format!("city {i}") };
            let t = Instant::now();
            m.remember(NewNote { slot: Some(slot), ..NewNote::new(format!("slot {i}"), format!("lives in city {i}")) })?;
            ws.push(t.elapsed().as_secs_f64() * 1e6);
        }
        wr.sort_by(f64::total_cmp);
        ws.sort_by(f64::total_cmp);
        let p = |v: &[f64], q: f64| v[((v.len() as f64 - 1.0) * q) as usize];
        println!("n={n:<7} remember p50={:>6.0} µs p95={:>6.0} µs   slot remember p50={:>6.0} µs p95={:>6.0} µs",
            p(&wr, 0.5), p(&wr, 0.95), p(&ws, 0.5), p(&ws, 0.95));
        if let Some(wp) = cli.ember_cross.as_deref() {
            let mdir = cli.model.as_deref().expect("--ember-cross requires --model");
            m.load_ember_cross(wp, mdir, cli.ember_cross_alpha)?;
        }
        let mut lat = Vec::with_capacity(queries);
        let mut hits = 0;
        for _ in 0..queries {
            let target = rng.gen_range(0..n);
            let words: Vec<&str> = texts[target].split(' ').collect();
            let q: Vec<&str> = words.choose_multiple(&mut rng, 6.min(words.len())).copied().collect();
            let q_str = q.join(" ");
            let t = Instant::now();
            let ex = m.explain_recall(&q_str, &QueryOpts { k: if cli.ember_cross.is_some() { 20 } else { 8 }, ..Default::default() });
            let top_title = ex.candidates.first().map(|c| c.title.clone());
            lat.push(t.elapsed().as_secs_f64() * 1e6);
            if top_title.as_deref() == Some(format!("note {target}").as_str()) {
                hits += 1;
            }
        }
        lat.sort_by(f64::total_cmp);
        let pct = |q: f64| lat[((lat.len() as f64 - 1.0) * q) as usize];
        let s = m.stats();
        println!(
            "n={n:<7} build={build_ms:>8.0} ms  recall p50={:>6.0} µs p95={:>6.0} µs p99={:>6.0} µs  top1={:.2}  vectors={:.1} MB int8={}",
            pct(0.5), pct(0.95), pct(0.99), hits as f32 / queries as f32, s.vector_bytes as f64 / 1e6, s.int8
        );
    }
    Ok(())
}
