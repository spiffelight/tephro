//! Tephro as an MCP server over stdio (newline-delimited JSON-RPC 2.0).
//!
//! Usage:
//!   tephro-mcp <vault-dir> [--global <global-vault-dir>] [--model <model-dir>]
//!              [--ember-cross <weights.bin>] [--neural-cross <l2|l6|path>]
//!              [--user-name <name>] [--assistant-name <name>]
//!
//! When `--global <dir>` is supplied, `recall` and `explain` federate across both the project
//! vault and the shared global vault (tagging each item with `"scope": "project" | "global"`),
//! while `remember` routes by optional `"scope": "global"` (defaults to `"project"`).

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use tephro::api::{self, INSTRUCTIONS};
use tephro::{Config, Tephro};

fn dispatch_federated(project: &mut Tephro, global: Option<&mut Tephro>, name: &str, args: &Value) -> Result<Value> {
    let Some(g) = global else {
        return api::call(project, name, args);
    };
    let scope = args.get("scope").and_then(Value::as_str).unwrap_or("both");
    match name {
        "recall" | "explain" if scope == "both" => {
            let mut p_res = api::call(project, name, args)?;
            let g_res = api::call(g, name, args)?;
            let k = args.get("k").and_then(Value::as_u64).unwrap_or(8) as usize;
            let mut merged: Vec<Value> = Vec::new();
            for (src, label) in [(&p_res, "project"), (&g_res, "global")] {
                if let Some(arr) = src.get("items").and_then(Value::as_array) {
                    for it in arr {
                        let mut obj = it.clone();
                        if let Some(map) = obj.as_object_mut() {
                            map.insert("scope".into(), json!(label));
                        }
                        merged.push(obj);
                    }
                }
            }
            merged.sort_by(|a, b| {
                let pb = b.get("p").and_then(Value::as_f64).unwrap_or(0.0);
                let pa = a.get("p").and_then(Value::as_f64).unwrap_or(0.0);
                pb.total_cmp(&pa)
            });
            merged.truncate(k);
            if name == "explain" {
                for (i, it) in merged.iter_mut().enumerate() {
                    if let Some(map) = it.as_object_mut() {
                        map.insert("rank".into(), json!(i + 1));
                    }
                }
            }
            if let Some(map) = p_res.as_object_mut() {
                map.insert("items".into(), Value::Array(merged));
                map.insert("scopes".into(), json!(["project", "global"]));
            }
            Ok(p_res)
        }
        "recall" | "explain" if scope == "global" => api::call(g, name, args),
        "remember" if scope == "global" => api::call(g, name, args),
        "get" => {
            let mut p_arr = api::call(project, "get", args)?;
            if let Some(items) = p_arr.as_array_mut() {
                let missing: Vec<String> = items
                    .iter()
                    .filter(|x| x.get("text").is_none_or(Value::is_null))
                    .filter_map(|x| x.get("id").and_then(Value::as_str).map(str::to_string))
                    .collect();
                if !missing.is_empty() {
                    if let Ok(Value::Array(g_items)) = api::call(g, "get", &json!({"ids": missing})) {
                        let g_map: std::collections::HashMap<String, Value> = g_items
                            .into_iter()
                            .filter_map(|x| Some((x.get("id")?.as_str()?.to_string(), x)))
                            .collect();
                        for it in items.iter_mut() {
                            if it.get("text").is_none_or(Value::is_null) {
                                if let Some(id) = it.get("id").and_then(Value::as_str) {
                                    if let Some(found) = g_map.get(id) {
                                        *it = found.clone();
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(p_arr)
        }
        "forget" => {
            let id = args.get("id").and_then(Value::as_str).unwrap_or("");
            if project.note(id).is_some() {
                api::call(project, "forget", args)
            } else {
                api::call(g, "forget", args)
            }
        }
        _ if scope == "global" => api::call(g, name, args),
        _ => api::call(project, name, args),
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut vault = None;
    let mut global_vault = None;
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
            "--global" => global_vault = args.next().map(PathBuf::from),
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
    let vault = vault.context("usage: tephro-mcp <vault-dir> [--global <global-vault>] [--model <dir>] [--ember-cross <weights.bin>] [--neural-cross <l2|l6|path>] [--user-name <name>] [--assistant-name <name>]")?;
    std::fs::create_dir_all(&vault)?;
    let model = api::resolve_model_dir(model.as_deref());
    let shared_emb = api::embedder_arc(&model);
    let shared_cx = ember_cross
        .as_deref()
        .map(|wp| {
            anyhow::ensure!(wp.exists(), "ember-cross weights not found: {}", wp.display());
            let cx = tephro::ember_cross::EmberCross::load_with_vocab(wp, &model, shared_emb.quantized_vocab());
            eprintln!("tephro-mcp: ember-cross enabled ({}, alpha={ember_cross_alpha})", wp.display());
            Ok::<_, anyhow::Error>(Arc::new(cx))
        })
        .transpose()?;
    let shared_nc = neural_cross
        .as_deref()
        .map(|np| {
            let resolved = api::resolve_neural_cross(np)?;
            let nc = tephro::neural_cross::NeuralCross::load(&resolved)?;
            eprintln!("tephro-mcp: neural-cross enabled ({}, alpha={neural_cross_alpha}, top_n={neural_cross_top_n})", nc.summary());
            Ok::<_, anyhow::Error>(Arc::new(nc))
        })
        .transpose()?;

    let open_one = |dir: &PathBuf| -> Result<Tephro> {
        std::fs::create_dir_all(dir)?;
        let cfg = Config { log_user_name: user_name.clone(), log_assistant_name: assistant_name.clone(), ..Config::default() };
        let mut m = Tephro::open(dir, Box::new(Arc::clone(&shared_emb)), cfg)?;
        if let Some(ref cx) = shared_cx {
            m.set_ember_cross(Arc::clone(cx), ember_cross_alpha);
        }
        if let Some(ref nc) = shared_nc {
            m.set_neural_cross(Arc::clone(nc), neural_cross_alpha, neural_cross_top_n);
        }
        if let Err(e) = m.watch() {
            eprintln!("tephro-mcp: file watching unavailable for {} ({e:#})", dir.display());
        }
        Ok(m)
    };

    let mut m = open_one(&vault)?;
    eprintln!("tephro-mcp: project {:?} {:?}", m.stats(), m.open_report());
    let mut g_mem = match global_vault.as_ref() {
        Some(gv) if gv != &vault => {
            let gm = open_one(gv)?;
            eprintln!("tephro-mcp: global {:?} {:?}", gm.stats(), gm.open_report());
            Some(gm)
        }
        _ => None,
    };

    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    let mut calls = 0u32;
    for line in stdin.lock().lines() {
        if calls > 0 && calls % 20 == 0 {
            if let Err(e) = m.checkpoint() {
                eprintln!("tephro-mcp: checkpoint failed ({e:#})");
            }
            if let Some(ref mut g) = g_mem {
                let _ = g.checkpoint();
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
                if let Some(ref mut g) = g_mem {
                    let _ = g.sync();
                }
                let name = req["params"]["name"].as_str().unwrap_or_default();
                let args = req["params"]["arguments"].clone();
                Some(Ok(match dispatch_federated(&mut m, g_mem.as_mut(), name, &args) {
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
