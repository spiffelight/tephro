//! Mneme as a local HTTP server, for apps in any language (JS, C#, Godot, Unity, ...).
//!
//! Usage: mneme-server <vault-dir> [--model <model-dir>] [--port 7701]
//!
//! Binds 127.0.0.1 only. Every operation in `mneme::api` is `POST /v1/<name>` with a JSON
//! body of arguments, answering JSON (`400 {"error": ...}` on failure). `GET /v1/tools`
//! and `GET /v1/openai_tools` list the model tools; `GET /v1/health` reports stats.
//! Set MNEME_TOKEN to require `Authorization: Bearer <token>` on every request.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use serde_json::{json, Value};
use tiny_http::{Header, Method, Response, Server};

use mneme::api;
use mneme::{Config, Mneme};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut vault, mut model, mut port) = (None, None, 7701u16);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next().map(PathBuf::from),
            "--port" => port = args.next().context("--port needs a number")?.parse()?,
            _ => vault = Some(PathBuf::from(a)),
        }
    }
    let vault = vault.context("usage: mneme-server <vault-dir> [--model <dir>] [--port 7701]")?;
    std::fs::create_dir_all(&vault)?;
    let model = model.unwrap_or_else(|| PathBuf::from("models/potion-base-8M"));
    let mut m = Mneme::open(&vault, api::embedder(&model), Config::default())?;
    if let Err(e) = m.watch() {
        eprintln!("mneme-server: file watching unavailable ({e:#})");
    }
    let token = std::env::var("MNEME_TOKEN").ok().filter(|t| !t.is_empty());
    let server = Server::http(("127.0.0.1", port)).map_err(|e| anyhow::anyhow!("cannot listen on 127.0.0.1:{port}: {e}"))?;
    eprintln!("mneme-server: {:?} on http://127.0.0.1:{port}/v1/", m.stats());
    let json_header = Header::from_bytes("Content-Type", "application/json").unwrap();
    let mut calls = 0u32;
    loop {
        // Persist index records when idle for 30 s, and every 20 calls.
        let Some(mut req) = server.recv_timeout(Duration::from_secs(30))? else {
            if let Err(e) = m.checkpoint() {
                eprintln!("mneme-server: checkpoint failed ({e:#})");
            }
            continue;
        };
        calls += 1;
        if calls % 20 == 0 {
            let _ = m.checkpoint();
        }
        let authorized = token.as_ref().is_none_or(|t| {
            req.headers().iter().any(|h| h.field.equiv("Authorization") && h.value.as_str() == format!("Bearer {t}"))
        });
        let (code, body) = if !authorized {
            (401, json!({"error": "missing or wrong bearer token"}))
        } else {
            let path = req.url().split('?').next().unwrap_or_default().to_string();
            let name = path.strip_prefix("/v1/").unwrap_or_default().to_string();
            let mut raw = String::new();
            let _ = req.as_reader().read_to_string(&mut raw);
            if let Err(e) = m.sync() {
                eprintln!("mneme-server: sync failed ({e:#})");
            }
            match (req.method(), name.as_str()) {
                (Method::Get, "health") => (200, json!({"ok": true, "stats": m.stats()})),
                (Method::Get, "tools" | "openai_tools" | "instructions") => (200, api::call(&mut m, &name, &Value::Null)?),
                (Method::Post, n) if !n.is_empty() => {
                    let args: Value = if raw.trim().is_empty() { json!({}) } else { serde_json::from_str(&raw).unwrap_or(Value::Null) };
                    if args.is_null() {
                        (400, json!({"error": "body must be a JSON object of arguments"}))
                    } else {
                        match api::call(&mut m, n, &args) {
                            Ok(v) => (200, v),
                            Err(e) => (400, json!({"error": format!("{e:#}")})),
                        }
                    }
                }
                _ => (404, json!({"error": "use POST /v1/<operation> or GET /v1/tools"})),
            }
        };
        let resp = Response::from_string(body.to_string()).with_status_code(code).with_header(json_header.clone());
        let _ = req.respond(resp);
    }
}
