//! Tephro HTTP server: single-vault localhost sidecar (for JS/TS, C#, Godot, Unity, Tauri)
//! or multi-tenant service (`--tenants-dir`) with an LRU pool of isolated per-user vaults
//! sharing one embedding model in RAM.
//!
//! Single-vault:
//!   tephro-server <vault-dir> [--model <dir>] [--port 7701] [--cors "*"]
//!
//! Multi-tenant:
//!   tephro-server --tenants-dir <root-dir> [--max-open 64] [--port 7701]
//!   Routes: POST /v1/tenants/<tenant>/<op>, or header `X-Tephro-Tenant: <tenant>`,
//!   or JSON field `{"tenant": "<tenant>", ...}`.

use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::Parser;
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use tephro::{api, Config, Embedder, Tephro};

#[derive(Parser)]
#[command(name = "tephro-server", version, about = "Local or multi-tenant HTTP server for Tephro")]
struct Args {
    /// Single-vault directory (mutually exclusive with --tenants-dir).
    vault: Option<PathBuf>,
    /// Multi-tenant root directory: each tenant `<id>` gets an isolated vault at `<tenants-dir>/<id>`.
    #[arg(long)]
    tenants_dir: Option<PathBuf>,
    /// Maximum concurrently open tenant vaults in memory (LRU eviction checkpoints and closes idle vaults).
    #[arg(long, default_value_t = 64)]
    max_open: usize,
    /// Embedding model directory (defaults to $TEPHRO_MODEL, ./models/ember-v4-q8, or OS cache).
    #[arg(long)]
    model: Option<PathBuf>,
    /// Optional 102 KB pure-Rust Ember-Cross contextual reranker weights (or $TEPHRO_EMBER_CROSS).
    #[arg(long)]
    ember_cross: Option<PathBuf>,
    /// Fusion weight for Ember-Cross reranker logits.
    #[arg(long, default_value_t = 0.25)]
    ember_cross_alpha: f32,
    /// Optional pure-Rust INT8 neural cross-encoder (`EMBX0003`, e.g. TinyBERT-L-2 / MiniLM-L-2 / Ember-Neural-Cross) or $TEPHRO_NEURAL_CROSS.
    #[arg(long)]
    neural_cross: Option<PathBuf>,
    /// Fusion weight for neural cross-encoder logits.
    #[arg(long, default_value_t = 0.65)]
    neural_cross_alpha: f32,
    /// Number of top Stage-1 candidates reranked by neural cross-encoder.
    #[arg(long, default_value_t = 32)]
    neural_cross_top_n: usize,
    /// Bind address (defaults to 127.0.0.1 for safety).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// TCP port to listen on.
    #[arg(long, default_value_t = 7701)]
    port: u16,
    /// Concurrent HTTP worker threads.
    #[arg(long, default_value_t = 4)]
    workers: usize,
    /// Maximum request body size in bytes (default 4 MiB).
    #[arg(long, default_value_t = 4 * 1024 * 1024)]
    max_body: usize,
    /// Optional `Access-Control-Allow-Origin` header value (e.g. `*` or `http://localhost:3000`).
    #[arg(long)]
    cors: Option<String>,
    /// Watch open vaults for external Markdown edits.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    watch: bool,
}

struct VaultSlot {
    tephro: Tephro,
    calls: u32,
    last_checkpoint: Instant,
}

impl VaultSlot {
    fn open(
        dir: &Path,
        embedder: Arc<dyn Embedder>,
        cross: Option<(Arc<tephro::ember_cross::EmberCross>, f32)>,
        neural: Option<(Arc<tephro::neural_cross::NeuralCross>, f32, usize)>,
        watch: bool,
    ) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let mut tephro = Tephro::open(dir, Box::new(embedder), Config::default())?;
        if let Some((cx, alpha)) = cross {
            tephro.set_ember_cross(cx, alpha);
        }
        if let Some((nc, alpha, top_n)) = neural {
            tephro.set_neural_cross(nc, alpha, top_n);
        }
        if watch {
            if let Err(e) = tephro.watch() {
                eprintln!("tephro-server: file watching unavailable on {} ({e:#})", dir.display());
            }
        }
        Ok(Self { tephro, calls: 0, last_checkpoint: Instant::now() })
    }

    fn maybe_checkpoint(&mut self, idle_secs: u64) {
        if self.calls > 0 && self.last_checkpoint.elapsed() >= Duration::from_secs(idle_secs) {
            if let Err(e) = self.tephro.checkpoint() {
                eprintln!("tephro-server: checkpoint failed ({e:#})");
            }
            self.calls = 0;
            self.last_checkpoint = Instant::now();
        }
    }
}

struct TenantPool {
    root: PathBuf,
    embedder: Arc<dyn Embedder>,
    cross: Option<(Arc<tephro::ember_cross::EmberCross>, f32)>,
    neural: Option<(Arc<tephro::neural_cross::NeuralCross>, f32, usize)>,
    max_open: usize,
    watch: bool,
    inner: Mutex<(HashMap<String, Arc<Mutex<VaultSlot>>>, VecDeque<String>)>,
}

fn is_valid_tenant(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id != "."
        && id != ".."
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

impl TenantPool {
    fn get_or_open(&self, tenant: &str) -> Result<Arc<Mutex<VaultSlot>>> {
        if !is_valid_tenant(tenant) {
            bail!("invalid tenant id (use 1..=128 ASCII letters, digits, '-', '_', '.')");
        }
        let mut guard = self.inner.lock().unwrap();
        if let Some(slot) = guard.0.get(tenant).cloned() {
            if let Some(pos) = guard.1.iter().position(|k| k == tenant) {
                guard.1.remove(pos);
            }
            guard.1.push_back(tenant.to_string());
            return Ok(slot);
        }
        // Evict idle LRU vaults when at capacity (`strong_count == 1` means no active worker holds it).
        let cap = self.max_open.max(1);
        if guard.0.len() >= cap {
            let victim = guard
                .1
                .iter()
                .position(|k| guard.0.get(k).is_some_and(|arc| Arc::strong_count(arc) == 1));
            if let Some(idx) = victim {
                let key = guard.1.remove(idx).unwrap();
                guard.0.remove(&key); // Drop flushes chat logs and checkpoints the evicted vault.
            }
        }
        let dir = self.root.join(tenant);
        let slot = Arc::new(Mutex::new(VaultSlot::open(
            &dir,
            Arc::clone(&self.embedder),
            self.cross.clone(),
            self.neural.clone(),
            self.watch,
        )?));
        guard.0.insert(tenant.to_string(), Arc::clone(&slot));
        guard.1.push_back(tenant.to_string());
        Ok(slot)
    }

    fn checkpoint_idle(&self) {
        let slots: Vec<Arc<Mutex<VaultSlot>>> = self.inner.lock().unwrap().0.values().cloned().collect();
        for s in slots {
            if let Ok(mut guard) = s.try_lock() {
                guard.maybe_checkpoint(30);
            }
        }
    }

    fn flush_all(&self) {
        let mut guard = self.inner.lock().unwrap();
        guard.1.clear();
        guard.0.clear();
    }

    fn open_count(&self) -> usize {
        self.inner.lock().unwrap().0.len()
    }
}

enum Backend {
    Single(Arc<Mutex<VaultSlot>>),
    Multi(TenantPool),
}

struct AppState {
    backend: Backend,
    token: Option<String>,
    max_body: usize,
    cors: Option<String>,
    stopping: AtomicBool,
}

fn respond_json(req: Request, code: u16, body: Value, cors: Option<&str>) {
    let mut resp = Response::from_string(body.to_string())
        .with_status_code(code)
        .with_header(Header::from_bytes("Content-Type", "application/json").unwrap());
    if let Some(origin) = cors {
        resp = resp
            .with_header(Header::from_bytes("Access-Control-Allow-Origin", origin.as_bytes()).unwrap())
            .with_header(Header::from_bytes("Access-Control-Allow-Methods", "GET, POST, OPTIONS").unwrap())
            .with_header(Header::from_bytes("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Tephro-Tenant").unwrap());
    }
    let _ = req.respond(resp);
}

fn parse_route(url: &str) -> (Option<String>, String) {
    let path = url.split('?').next().unwrap_or_default();
    let rest = path.strip_prefix("/v1/").unwrap_or_default();
    if let Some(after) = rest.strip_prefix("tenants/") {
        if let Some((tenant, op)) = after.split_once('/') {
            return (Some(tenant.to_string()), op.to_string());
        }
    }
    (None, rest.to_string())
}

const INSPECTOR_HTML: &str = include_str!("ui.html");

fn handle_request(mut req: Request, state: &AppState) {
    let cors = state.cors.as_deref();
    let req_path = req.url().split('?').next().unwrap_or_default();
    if req.method() == &Method::Get && (req_path == "/ui" || req_path == "/ui/" || req_path == "/") {
        let resp = Response::from_string(INSPECTOR_HTML)
            .with_status_code(200)
            .with_header(Header::from_bytes("Content-Type", "text/html; charset=utf-8").unwrap())
            .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap());
        let _ = req.respond(resp);
        return;
    }
    if req.method() == &Method::Options {
        let mut resp = Response::empty(204);
        if let Some(origin) = cors {
            resp = resp
                .with_header(Header::from_bytes("Access-Control-Allow-Origin", origin.as_bytes()).unwrap())
                .with_header(Header::from_bytes("Access-Control-Allow-Methods", "GET, POST, OPTIONS").unwrap())
                .with_header(Header::from_bytes("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Tephro-Tenant").unwrap());
        }
        let _ = req.respond(resp);
        return;
    }

    let authorized = state.token.as_ref().is_none_or(|t| {
        req.headers().iter().any(|h| h.field.equiv("Authorization") && h.value.as_str() == format!("Bearer {t}"))
    });
    if !authorized {
        respond_json(req, 401, json!({"error": "missing or wrong bearer token"}), cors);
        return;
    }

    let (path_tenant, op) = parse_route(req.url());
    let header_tenant = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("X-Tephro-Tenant"))
        .map(|h| h.value.as_str().trim().to_string())
        .filter(|s| !s.is_empty());

    // Read body bounded by `max_body + 1` bytes so oversized payloads fail fast with 413.
    let mut raw = Vec::new();
    if req.as_reader().take((state.max_body + 1) as u64).read_to_end(&mut raw).is_err() {
        respond_json(req, 400, json!({"error": "failed to read request body"}), cors);
        return;
    }
    if raw.len() > state.max_body {
        respond_json(req, 413, json!({"error": format!("request body exceeds {} bytes", state.max_body)}), cors);
        return;
    }

    // Stateless endpoints that need no vault lock.
    match (req.method(), op.as_str()) {
        (Method::Get, "tools") => return respond_json(req, 200, api::tools(), cors),
        (Method::Get, "openai_tools") => return respond_json(req, 200, api::openai_tools(), cors),
        (Method::Get, "instructions") => return respond_json(req, 200, json!(api::INSTRUCTIONS), cors),
        (Method::Post, "shutdown") => {
            state.stopping.store(true, Ordering::SeqCst);
            return respond_json(req, 200, json!({"ok": true, "shutting_down": true}), cors);
        }
        _ => {}
    }

    let parsed_body: Option<Value> = if raw.iter().all(u8::is_ascii_whitespace) {
        Some(json!({}))
    } else {
        serde_json::from_slice(&raw).ok().filter(|v: &Value| v.is_object())
    };

    let body_tenant = parsed_body.as_ref().and_then(|v| v["tenant"].as_str().map(str::to_string));
    let tenant = path_tenant.or(header_tenant).or(body_tenant);

    if req.method() == &Method::Get && op == "health" {
        match (&state.backend, tenant.as_deref()) {
            (Backend::Single(slot), _) => {
                let guard = slot.lock().unwrap();
                return respond_json(req, 200, json!({"ok": true, "mode": "single", "stats": guard.tephro.stats()}), cors);
            }
            (Backend::Multi(pool), None) => {
                return respond_json(req, 200, json!({"ok": true, "mode": "multi_tenant", "open_tenants": pool.open_count()}), cors);
            }
            (Backend::Multi(pool), Some(t)) => match pool.get_or_open(t) {
                Ok(slot) => {
                    let guard = slot.lock().unwrap();
                    return respond_json(req, 200, json!({"ok": true, "tenant": t, "stats": guard.tephro.stats()}), cors);
                }
                Err(e) => return respond_json(req, 400, json!({"error": format!("{e:#}")}), cors),
            },
        }
    }

    if req.method() != &Method::Post || op.is_empty() {
        respond_json(req, 404, json!({"error": "use POST /v1/<operation>, POST /v1/tenants/<id>/<operation>, or GET /v1/health"}), cors);
        return;
    }

    let Some(args_json) = parsed_body else {
        respond_json(req, 400, json!({"error": "body must be a JSON object of arguments"}), cors);
        return;
    };

    let slot = match (&state.backend, tenant.as_deref()) {
        (Backend::Single(s), _) => Arc::clone(s),
        (Backend::Multi(pool), Some(t)) => match pool.get_or_open(t) {
            Ok(s) => s,
            Err(e) => return respond_json(req, 400, json!({"error": format!("{e:#}")}), cors),
        },
        (Backend::Multi(_), None) => {
            return respond_json(
                req,
                400,
                json!({"error": "multi-tenant server requires tenant id via /v1/tenants/<id>/<op>, X-Tephro-Tenant header, or \"tenant\" JSON field"}),
                cors,
            );
        }
    };

    let (code, resp_body) = {
        let mut guard = slot.lock().unwrap();
        if let Err(e) = guard.tephro.sync() {
            eprintln!("tephro-server: sync failed ({e:#})");
        }
        let res = match api::call(&mut guard.tephro, &op, &args_json) {
            Ok(v) => (200, v),
            Err(e) => (400, json!({"error": format!("{e:#}")})),
        };
        guard.calls += 1;
        if guard.calls >= 20 {
            let _ = guard.tephro.checkpoint();
            guard.calls = 0;
            guard.last_checkpoint = Instant::now();
        }
        res
    };
    respond_json(req, code, resp_body, cors);
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.vault.is_some() == args.tenants_dir.is_some() {
        bail!("pass either <vault> (single-vault mode) or --tenants-dir <dir> (multi-tenant mode)");
    }
    let model_dir = api::resolve_model_dir(args.model.as_deref());
    let embedder = api::embedder_arc(&model_dir);
    let cross_path = args
        .ember_cross
        .clone()
        .or_else(|| std::env::var_os("TEPHRO_EMBER_CROSS").map(PathBuf::from));
    let cross = cross_path
        .map(|wp| {
            if !wp.exists() {
                bail!("ember-cross weights not found: {}", wp.display());
            }
            Ok((
                Arc::new(tephro::ember_cross::EmberCross::load_with_vocab(&wp, &model_dir, embedder.quantized_vocab())),
                args.ember_cross_alpha,
            ))
        })
        .transpose()?;

    let neural_path = args
        .neural_cross
        .clone()
        .or_else(|| std::env::var_os("TEPHRO_NEURAL_CROSS").map(PathBuf::from));
    let neural = neural_path
        .map(|np| {
            let resolved = tephro::api::resolve_neural_cross(&np)?;
            let nc = tephro::neural_cross::NeuralCross::load(&resolved)?;
            eprintln!("tephro-server: neural-cross enabled ({}, alpha={}, top_n={})", nc.summary(), args.neural_cross_alpha, args.neural_cross_top_n);
            Ok::<_, anyhow::Error>((Arc::new(nc), args.neural_cross_alpha, args.neural_cross_top_n))
        })
        .transpose()?;

    let backend = if let Some(vault) = &args.vault {
        let slot = VaultSlot::open(vault, embedder, cross, neural, args.watch)?;
        eprintln!("tephro-server: single-vault {:?} on http://{}:{}/v1/", slot.tephro.stats(), args.host, args.port);
        Backend::Single(Arc::new(Mutex::new(slot)))
    } else {
        let root = args.tenants_dir.clone().context("--tenants-dir")?;
        std::fs::create_dir_all(&root)?;
        eprintln!(
            "tephro-server: multi-tenant root {} (max_open={}) on http://{}:{}/v1/",
            root.display(),
            args.max_open,
            args.host,
            args.port
        );
        Backend::Multi(TenantPool {
            root,
            embedder,
            cross,
            neural,
            max_open: args.max_open.max(1),
            watch: args.watch,
            inner: Mutex::new((HashMap::new(), VecDeque::new())),
        })
    };

    let token = std::env::var("TEPHRO_TOKEN").ok().filter(|t| !t.is_empty());
    let server = Arc::new(
        Server::http((args.host.as_str(), args.port))
            .map_err(|e| anyhow::anyhow!("cannot listen on {}:{}: {e}", args.host, args.port))?,
    );
    let state = Arc::new(AppState {
        backend,
        token,
        max_body: args.max_body,
        cors: args.cors,
        stopping: AtomicBool::new(false),
    });

    let n_workers = args.workers.clamp(1, 64);
    std::thread::scope(|s| {
        // Periodic idle checkpoint sweeper.
        {
            let state = Arc::clone(&state);
            s.spawn(move || {
                while !state.stopping.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(500));
                    match &state.backend {
                        Backend::Single(slot) => {
                            if let Ok(mut g) = slot.try_lock() {
                                g.maybe_checkpoint(30);
                            }
                        }
                        Backend::Multi(pool) => pool.checkpoint_idle(),
                    }
                }
            });
        }
        for _ in 0..n_workers {
            let server = Arc::clone(&server);
            let state = Arc::clone(&state);
            s.spawn(move || {
                while !state.stopping.load(Ordering::Relaxed) {
                    match server.recv_timeout(Duration::from_millis(250)) {
                        Ok(Some(req)) => handle_request(req, &state),
                        Ok(None) => {}
                        Err(_) => break,
                    }
                }
            });
        }
    });

    // Cleanly flush and checkpoint any open vaults before exiting.
    match &state.backend {
        Backend::Single(slot) => {
            if let Ok(mut g) = slot.lock() {
                let _ = g.tephro.flush_logs();
                let _ = g.tephro.checkpoint();
            }
        }
        Backend::Multi(pool) => pool.flush_all(),
    }
    Ok(())
}
