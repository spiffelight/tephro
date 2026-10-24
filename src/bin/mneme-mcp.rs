//! Mneme as an MCP server over stdio (newline-delimited JSON-RPC 2.0).
//!
//! Usage: mneme-mcp <vault-dir> [--model <model-dir>]
//! Tools: recall, resolve, get, remember, forget, feedback (see `mneme::api`).

use std::io::{BufRead, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use mneme::api::{self, INSTRUCTIONS};
use mneme::{Config, Mneme};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut vault = None;
    let mut model = None;
    while let Some(a) = args.next() {
        if a == "--model" {
            model = args.next().map(PathBuf::from);
        } else {
            vault = Some(PathBuf::from(a));
        }
    }
    let vault = vault.context("usage: mneme-mcp <vault-dir> [--model <dir>]")?;
    std::fs::create_dir_all(&vault)?;
    let model = model.unwrap_or_else(|| PathBuf::from("models/potion-base-8M"));
    let mut m = Mneme::open(&vault, api::embedder(&model), Config::default())?;
    eprintln!("mneme-mcp: {:?} {:?}", m.stats(), m.open_report());
    // Pick up edits made in an editor (Obsidian, sync tools) while the server runs.
    if let Err(e) = m.watch() {
        eprintln!("mneme-mcp: file watching unavailable ({e:#}); restart to see external edits");
    }

    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    let mut calls = 0u32;
    for line in stdin.lock().lines() {
        // Persist index records and fsync the logs every 20 calls (and on exit, via drop).
        if calls > 0 && calls % 20 == 0 {
            if let Err(e) = m.checkpoint() {
                eprintln!("mneme-mcp: checkpoint failed ({e:#})");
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
                "serverInfo": {"name": "mneme", "version": env!("CARGO_PKG_VERSION")},
                "instructions": INSTRUCTIONS
            }))),
            "tools/list" => Some(Ok(json!({"tools": api::tools()}))),
            "tools/call" => {
                match m.sync() {
                    Ok(r) if !r.is_empty() => eprintln!("mneme-mcp: synced external edits {r:?}"),
                    Err(e) => eprintln!("mneme-mcp: sync failed ({e:#})"),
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
            _ if id.is_none() => None, // notifications (e.g. notifications/initialized)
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
