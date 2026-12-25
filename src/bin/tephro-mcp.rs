//! Tephro as an MCP server over stdio (newline-delimited JSON-RPC 2.0).
//!
//! Usage: tephro-mcp <vault-dir> [--model <model-dir>] [--user-name <name>] [--assistant-name <name>]
//! Tools: recall, resolve, get, remember, forget, feedback (see `tephro::api`).

use std::io::{BufRead, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use tephro::api::{self, INSTRUCTIONS};
use tephro::{Config, Tephro};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut vault = None;
    let mut model = None;
    let mut ember_cross = std::env::var_os("TEPHRO_EMBER_CROSS").map(PathBuf::from);
    let mut ember_cross_alpha = 0.25f32;
    let mut neural_cross = std::env::var_os("TEPHRO_NEURAL_CROSS").map(PathBuf::from);
    let mut neural_cross_alpha = 0.65f32;
    let mut neural_cross_top_n = 32usize;
    let mut user_name = String::from("User");
    let mut assistant_name = String::from("Assistant");
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next().map(PathBuf::from),
            "--ember-cross" => ember_cross = args.next().map(PathBuf::from),
            "--ember-cross-alpha" => {
                ember_cross_alpha = args.next().context("--ember-cross-alpha needs a value")?.parse()?;
            }
            "--neural-cross" => neural_cross = args.next().map(PathBuf::from),
            "--neural-cross-alpha" => {
                neural_cross_alpha = args.next().context("--neural-cross-alpha needs a value")?.parse()?;
            }
            "--neural-cross-top-n" => {
                neural_cross_top_n = args.next().context("--neural-cross-top-n needs a value")?.parse()?;
            }
            "--user-name" => user_name = args.next().context("--user-name needs a value")?,
            "--assistant-name" => assistant_name = args.next().context("--assistant-name needs a value")?,
            _ => vault = Some(PathBuf::from(a)),
        }
    }
    let vault = vault.context("usage: tephro-mcp <vault-dir> [--model <dir>] [--ember-cross <weights.bin>] [--neural-cross <embx3.bin>] [--user-name <name>] [--assistant-name <name>]")?;
    std::fs::create_dir_all(&vault)?;
    let model = api::resolve_model_dir(model.as_deref());
    let cfg = Config { log_user_name: user_name, log_assistant_name: assistant_name, ..Config::default() };
    let mut m = Tephro::open(&vault, api::embedder(&model), cfg)?;
    if let Some(wp) = ember_cross.as_deref() {
        m.load_ember_cross(wp, &model, ember_cross_alpha)?;
        eprintln!("tephro-mcp: ember-cross enabled ({}, alpha={ember_cross_alpha})", wp.display());
    }
    if let Some(np) = neural_cross.as_deref() {
        m.load_neural_cross(np, neural_cross_alpha, neural_cross_top_n)?;
        eprintln!("tephro-mcp: neural-cross enabled ({}, alpha={neural_cross_alpha}, top_n={neural_cross_top_n})", np.display());
    }
    eprintln!("tephro-mcp: {:?} {:?}", m.stats(), m.open_report());
    if let Err(e) = m.watch() {
        eprintln!("tephro-mcp: file watching unavailable ({e:#}); restart to see external edits");
    }

    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    let mut calls = 0u32;
    for line in stdin.lock().lines() {
        if calls > 0 && calls % 20 == 0 {
            if let Err(e) = m.checkpoint() {
                eprintln!("tephro-mcp: checkpoint failed ({e:#})");
            }
        }
        calls += 1;
        let line = line?;
        let line = line.trim_start_matches('\u{feff}');
        if line.trim().is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(line) else {
            writeln!(out, "{}", json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "parse error"}}))?;
            out.flush()?;
            continue;
        };
        let id = req.get("id").cloned();
        let method = req["method"].as_str().unwrap_or_default();
        let result = match method {
            "initialize" => Some(Ok(json!({
                "protocolVersion": req["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "tephro", "version": env!("CARGO_PKG_VERSION")},
                "instructions": INSTRUCTIONS
            }))),
            "tools/list" => Some(Ok(json!({"tools": api::tools()}))),
            "tools/call" => {
                match m.sync() {
                    Ok(r) if !r.is_empty() => eprintln!("tephro-mcp: synced external edits {r:?}"),
                    Err(e) => eprintln!("tephro-mcp: sync failed ({e:#})"),
                    _ => {}
                }
                let name = req["params"]["name"].as_str().unwrap_or_default();
                let args = req["params"]["arguments"].clone();
                Some(Ok(match api::call(&mut m, name, &args) {
                    Ok(v) => json!({"content": [{"type": "text", "text": serde_json::to_string(&v)?}], "isError": false}),
                    Err(e) => json!({"content": [{"type": "text", "text": format!("{e:#}")}], "isError": true}),
                }))
            }
            "ping" => Some(Ok(json!({}))),
            _ if id.is_none() => None,
            other => Some(Err(other.to_string())),
        };
        if let (Some(id), Some(res)) = (id, result) {
            let msg = match res {
                Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
                Err(m) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": format!("method not found: {m}")}}),
            };
            writeln!(out, "{msg}")?;
            out.flush()?;
        }
    }
    Ok(())
}
