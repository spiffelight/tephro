use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{TimeZone, Utc};
use serde_json::{json, Value};

use tephro::api::{self, call};
use tephro::{Config, Embedder, Feedback, HashEmbedder, Tephro, NewNote, QueryOpts, Role};

fn emb() -> Box<dyn Embedder> {
    Box::new(HashEmbedder::new(256))
}

#[test]
fn compact_reclaims_tombstones_and_preserves_sessions_and_actr() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = Tephro::open(dir.path(), emb(), Config::default()).unwrap();

    let keep = m.remember(NewNote::new("Keep", "Cobalt lighthouse beacon on the northern cliff.")).unwrap().id;
    let reject_me = m.remember(NewNote::new("Reject", "Cobalt lighthouse souvenir shop.")).unwrap().id;
    let mut doomed = Vec::new();
    for i in 0..25 {
        doomed.push(m.remember(NewNote::new(format!("Temp {i}"), format!("Ephemeral note number {i} about gravel."))).unwrap().id);
    }

    // Record session feedback: `keep` used, `reject_me` rejected in conversation "c1".
    let r1 = m.recall("cobalt lighthouse", &QueryOpts { conv: Some("c1".into()), ..Default::default() });
    m.feedback(
        &r1.turn_id,
        Feedback { used: vec![keep.clone()], rejected: vec![reject_me.clone()], ..Default::default() },
    )
    .unwrap();

    for id in &doomed {
        m.forget(id).unwrap();
    }
    assert_eq!(m.stats().notes, 2);
    assert!(m.compact().unwrap(), "compact should reclaim the 25 deleted notes");
    assert!(!m.compact().unwrap(), "second compact is a no-op");
    assert_eq!(m.stats().notes, 2);
    assert_eq!(m.stats().passages, 2);

    // `reject_me` remains hidden in "c1", while `keep` retains its ACT-R `used:1x` tag and `in_context`.
    let after = m.recall("cobalt lighthouse", &QueryOpts { conv: Some("c1".into()), ..Default::default() });
    assert!(after.items.iter().all(|it| it.id != reject_me), "session rejection survived compaction");
    let top = after.items.iter().find(|it| it.id == keep).expect("kept note still found");
    assert!(top.in_context, "session touched state survived compaction");
    assert!(top.why.iter().any(|w| w == "used:1x"), "ACT-R usage count survived compaction: {:?}", top.why);
}

#[test]
fn historical_extraction_sets_created_from_as_of() {
    let mut m = Tephro::new(emb(), Config::default());
    let past = "2023-05-08T14:00:00Z";
    let answer = r#"{"memories": [{"title": "Mentor", "body": "Caroline's mentor is Dr. Lin.", "type": "fact"}]}"#;
    let out = api::call(&mut m, "apply_extraction", &json!({"answer": answer, "as_of": past})).unwrap();
    let id = out["stored"][0]["result"]["id"].as_str().unwrap();
    let note = m.note(id).unwrap();
    assert_eq!(note.created, Some(Utc.with_ymd_and_hms(2023, 5, 8, 14, 0, 0).unwrap()));
    assert_eq!(note.valid_from, note.created);
}

#[test]
fn temporal_nms_avoids_wasting_chunk_slots_on_overlapping_neighbours() {
    let mut cfg = Config::default();
    cfg.passage_chars = 80;
    let mut m = Tephro::new(emb(), cfg);
    let base = Utc.with_ymd_and_hms(2024, 3, 1, 10, 0, 0).unwrap();

    // Session 1 has 2 adjacent chunks both repeating "ceramics glaze".
    for k in 0..2 {
        m.log_turn(
            "s1",
            Role::User,
            &format!("In workshop part {k} we mixed ceramics glaze cobalt oxide for stoneware bowls."),
            Some(base + chrono::Duration::minutes(k)),
        )
        .unwrap();
        m.flush_logs().unwrap();
    }
    // Session 2 has 1 chunk mentioning "ceramics" + "Kyoto".
    m.log_turn(
        "s2",
        Role::User,
        "Earlier ceramics trip to Kyoto inspired the kiln design.",
        Some(base + chrono::Duration::days(10)),
    )
    .unwrap();
    m.flush_logs().unwrap();

    // With chunks=2 and neighbours=1, naive top-2 would spend both slots inside s1;
    // Temporal NMS covers s1 in 1 slot (+neighbours) and uses slot 2 for s2 ("Kyoto")!
    let ctx = api::call(
        &mut m,
        "context",
        &json!({
            "conv": "live",
            "mode": "full",
            "facts": 0,
            "chunks": 2,
            "neighbours": 1,
            "turns": [{"role": "user", "text": "ceramics glaze cobalt stoneware"}]
        }),
    )
    .unwrap();
    let block = ctx["block"].as_str().unwrap();
    assert!(block.contains("Kyoto"), "Temporal NMS preserved slot for distinct session s2:\n{block}");
}

#[test]
fn obsidian_spreading_activation_surfaces_linked_note() {
    let dir = tempfile::tempdir().unwrap();
    let v = dir.path();
    std::fs::create_dir_all(v.join(".obsidian")).unwrap();
    std::fs::write(
        v.join("Deployment Runbook.md"),
        "# Deployment Runbook\n Before shipping to production, always check [[Canary Thresholds]] first.\n",
    )
    .unwrap();
    // Target note shares NO words with "shipping production runbook"!
    std::fs::write(
        v.join("Canary Thresholds.md"),
        "# Canary Thresholds\n Abort rollout if p99 latency exceeds 250 ms or 5xx exceeds 0.5 percent.\n",
    )
    .unwrap();

    let m = Tephro::open(v, Box::new(Arc::new(HashEmbedder::new(256))), Config::default()).unwrap();
    let r = m.recall("shipping production runbook", &QueryOpts { k: 5, ..Default::default() });
    let linked = r.items.iter().find(|it| it.title == "Canary Thresholds").expect("1-hop linked note surfaced in recall");
    assert!(linked.why.iter().any(|w| w == "linked"), "{:?}", linked.why);
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn http_raw(port: u16, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: {}\r\n", body.len());
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    stream.write_all(body).unwrap();
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).unwrap();
    let text = String::from_utf8_lossy(&resp);
    let (head, rest) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let code: u16 = head.lines().next().unwrap_or("").split_whitespace().nth(1).unwrap_or("0").parse().unwrap_or(0);
    (code, head.to_string(), rest.as_bytes().to_vec())
}

#[test]
fn multi_tenant_http_server_isolation_lru_cors_limits_and_auth() {
    let dir = tempfile::tempdir().unwrap();
    let port = free_port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_tephro-server"))
        .args([
            "--tenants-dir",
            dir.path().to_str().unwrap(),
            "--max-open",
            "2",
            "--port",
            &port.to_string(),
            "--cors",
            "*",
            "--max-body",
            "1024",
            "--watch",
            "false",
        ])
        .env("TEPHRO_TOKEN", "secret-tok")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    // Wait for server to accept connections.
    let started = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(started.elapsed() < Duration::from_secs(5), "tephro-server did not start");
        std::thread::sleep(Duration::from_millis(25));
    }

    // 1. CORS OPTIONS preflight works without auth.
    let (code, head, _) = http_raw(port, "OPTIONS", "/v1/recall", &[], b"");
    assert_eq!(code, 204);
    assert!(head.to_ascii_lowercase().contains("access-control-allow-origin: *"), "{head}");

    // 2. Missing bearer token -> 401.
    let (code, _, _) = http_raw(port, "GET", "/v1/health", &[], b"");
    assert_eq!(code, 401);

    let auth = [("Authorization", "Bearer secret-tok"), ("Content-Type", "application/json")];

    // 3. Path traversal tenant id -> 400.
    let (code, _, _) = http_raw(port, "POST", "/v1/tenants/..%2Fevil/stats", &auth, b"{}");
    assert_eq!(code, 400);
    let (code, _, _) = http_raw(port, "POST", "/v1/stats", &[auth[0], auth[1], ("X-Tephro-Tenant", "../evil")], b"{}");
    assert_eq!(code, 400);

    // 4. Oversized payload -> 413.
    let huge = vec![b'x'; 2048];
    let (code, _, _) = http_raw(port, "POST", "/v1/tenants/alice/remember", &auth, &huge);
    assert_eq!(code, 413);

    // 5. Tenant isolation + LRU eviction (`max_open = 2` across alice, bob, carol).
    let (code, _, _) = http_raw(
        port,
        "POST",
        "/v1/tenants/alice/remember",
        &auth,
        br#"{"title":"Pet","body":"Alice has a ferret named Bandit."}"#,
    );
    assert_eq!(code, 200);

    let (code, _, _) = http_raw(
        port,
        "POST",
        "/v1/tenants/bob/remember",
        &auth,
        br#"{"title":"Pet","body":"Bob has a parrot named Kiwi."}"#,
    );
    assert_eq!(code, 200);

    // Opening `carol` evicts `alice` cleanly to disk (`max_open = 2`).
    let (code, _, _) = http_raw(
        port,
        "POST",
        "/v1/tenants/carol/remember",
        &auth,
        br#"{"title":"Pet","body":"Carol has a tortoise named Shelley."}"#,
    );
    assert_eq!(code, 200);

    // Bob never sees Alice's ferret.
    let (code, _, body) = http_raw(port, "POST", "/v1/tenants/bob/recall", &auth, br#"{"query":"ferret Bandit"}"#);
    assert_eq!(code, 200);
    let bob_res: Value = serde_json::from_slice(&body).unwrap();
    assert!(!bob_res.to_string().contains("Bandit"));

    // Reopening evicted `alice` reloads her vault seamlessly from disk!
    let (code, _, body) = http_raw(
        port,
        "POST",
        "/v1/recall",
        &[auth[0], auth[1], ("X-Tephro-Tenant", "alice")],
        br#"{"query":"ferret Bandit"}"#,
    );
    assert_eq!(code, 200);
    let alice_res: Value = serde_json::from_slice(&body).unwrap();
    assert!(alice_res["items"][0]["text"].as_str().unwrap().contains("Bandit"));

    // 6. Graceful shutdown flushes all vaults and exits 0.
    let (code, _, _) = http_raw(port, "POST", "/v1/shutdown", &auth, b"{}");
    assert_eq!(code, 200);
    let status = child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn possessive_and_dual_stem_bm25_recalls_inflected_terms() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = Tephro::open(dir.path(), Box::new(HashEmbedder::new(256)), Config::default()).unwrap();
    let paint = m
        .remember(NewNote::new("Studio", "Caroline’s landscape painting won a local ribbon."))
        .unwrap()
        .id;
    m.remember(NewNote::new("Errands", "Bought groceries and detergent on Saturday.")).unwrap();
    m.remember(NewNote::new("Commute", "Took the morning train into town.")).unwrap();

    let r = m.recall("What has Caroline painted?", &QueryOpts::default());
    assert_eq!(r.items.first().map(|i| i.id.as_str()), Some(paint.as_str()), "{r:?}");
    assert!(
        r.items[0].why.iter().any(|w| w == "bm25:caroline" || w == "bm25:painted"),
        "expected stemmed/possessive bm25 tag in {:?}",
        r.items[0].why
    );
}

#[test]
fn guarded_typo_tolerance_catches_name_typos_without_false_word_collisions() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = Tephro::open(dir.path(), Box::new(HashEmbedder::new(256)), Config::default()).unwrap();
    let mirela = m
        .remember(NewNote::new("Pottery teacher", "Mirela praised the crackle glaze on the vase."))
        .unwrap()
        .id;
    let carrot = m
        .remember(NewNote::new("Garden", "Planted orange carrot rows behind the shed."))
        .unwrap()
        .id;
    let anna = m.remember(NewNote::new("Sister", "Anna works at the clinic.")).unwrap().id;
    m.remember(NewNote::new("Cousin A", "Marina lives in Gothenburg.")).unwrap();
    m.remember(NewNote::new("Cousin B", "Martina lives in Uppsala.")).unwrap();

    // 1. Genuine >= 6-char same-initial name typo (`Mirella` -> `mirela`, `Carolnie` style) resolves cleanly.
    let hit = m.recall("what did Mirella say about the glaze?", &QueryOpts::default());
    assert_eq!(hit.items.first().map(|i| i.id.as_str()), Some(mirela.as_str()));
    assert!(hit.items[0].why.iter().any(|w| w == "typo:mirella->mirela"), "{:?}", hit.items[0].why);

    // 2. Different first letter (`parrot` vs `carrot`) must NEVER match via typo fallback.
    let diff_init = m.explain_recall("parrot", &QueryOpts::default());
    assert!(
        diff_init.candidates.iter().all(|c| c.id != carrot || !c.why.iter().any(|w| w.starts_with("typo:"))),
        "{:?}",
        diff_init.candidates
    );

    // 3. Short words (< 6 chars: `Jana` vs `Anna`) must NEVER match via typo fallback.
    let short_word = m.explain_recall("Jana", &QueryOpts::default());
    assert!(
        short_word.candidates.iter().all(|c| c.id != anna || !c.why.iter().any(|w| w.starts_with("typo:"))),
        "{:?}",
        short_word.candidates
    );

    // 4. Ambiguous 1-edit word (`Marna` within 1 edit of BOTH `Marina` and `Martina`) must refuse!
    let ambig = m.explain_recall("Marna", &QueryOpts::default());
    assert!(ambig.candidates.iter().all(|c| !c.why.iter().any(|w| w.starts_with("typo:"))), "{:?}", ambig.candidates);
}

#[test]
fn living_entity_profile_consolidates_in_place_and_preserves_aliases() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = Tephro::open(dir.path(), Box::new(HashEmbedder::new(256)), Config::default()).unwrap();

    // Initial entity profile card with nickname alias.
    let a1 = json!({
        "memories": [{
            "title": "Melanie",
            "body": "Melanie is married and loves painting landscapes.",
            "type": "entity",
            "aliases": ["Mel"]
        }]
    })
    .to_string();
    let r1 = call(&mut m, "apply_extraction", &json!({"answer": a1})).unwrap();
    let id1 = r1["stored"][0]["result"]["id"].as_str().unwrap().to_string();

    // `extract_prompt` surfaces the living `[entity]` card when Melanie / Mel is mentioned.
    let ep = call(
        &mut m,
        "extract_prompt",
        &json!({"user_name": "Caroline", "turns": [{"role": "user", "text": "Mel also goes running to de-stress!"}]}),
    )
    .unwrap();
    let prompt = ep["prompt"].as_str().unwrap();
    assert!(prompt.contains(&id1) && prompt.contains("[entity]: Melanie"), "{prompt}");

    // Even if the LLM omits `supersedes`, updating `"type": "entity"` with the same title
    // supersedes the old card in place AND preserves the `"Mel"` alias!
    let a2 = json!({
        "memories": [{
            "title": "Melanie",
            "body": "Melanie is married, loves painting landscapes, and goes running to de-stress.",
            "type": "entity",
            "aliases": []
        }]
    })
    .to_string();
    let r2 = call(&mut m, "apply_extraction", &json!({"answer": a2})).unwrap();
    assert_eq!(r2["stored"][0]["result"]["relation"], "supersedes");
    let id2 = r2["stored"][0]["result"]["id"].as_str().unwrap().to_string();
    assert!(!m.note(&id1).unwrap().is_current(), "old entity card closed as history");
    assert_eq!(m.note(&id2).unwrap().aliases, vec!["Mel".to_string()], "aliases carried forward");
}

#[test]
fn universal_importer_handles_chatgpt_claude_jsonl_and_is_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = Tephro::open(dir.path(), Box::new(HashEmbedder::new(256)), Config::default()).unwrap();

    // 1. ChatGPT `conversations.json` mapping tree format.
    let chatgpt = json!([{
        "id": "cgpt-42",
        "title": "Sourdough tips",
        "create_time": 1715000000.0,
        "current_node": "n2",
        "mapping": {
            "root": {"id": "root", "parent": null, "message": null},
            "n1": {
                "id": "n1",
                "parent": "root",
                "message": {
                    "author": {"role": "user"},
                    "create_time": 1715000010.0,
                    "content": {"parts": ["My sourdough starter is named Archimedes."]}
                }
            },
            "n2": {
                "id": "n2",
                "parent": "n1",
                "message": {
                    "author": {"role": "assistant"},
                    "create_time": 1715000020.0,
                    "content": {"parts": ["Archimedes is a great name for a starter!"]}
                }
            }
        }
    }]);
    let rep1 = call(&mut m, "import", &json!({"data": chatgpt})).unwrap();
    assert_eq!((rep1["conversations"].as_u64(), rep1["turns"].as_u64()), (Some(1), Some(2)));
    // Re-importing the exact same export is idempotent.
    let rep_dup = call(&mut m, "import", &json!({"data": chatgpt})).unwrap();
    assert_eq!((rep_dup["conversations"].as_u64(), rep_dup["skipped_existing"].as_u64()), (Some(0), Some(1)));

    // 2. Claude `chat_messages` export format.
    let claude = json!([{
        "uuid": "claude-99",
        "created_at": "2025-04-12T10:00:00Z",
        "chat_messages": [
            {"sender": "human", "text": "We booked flights to Reykjavik in June.", "created_at": "2025-04-12T10:01:00Z"},
            {"sender": "assistant", "text": "Iceland in June has endless daylight!", "created_at": "2025-04-12T10:01:15Z"}
        ]
    }]);
    let rep2 = call(&mut m, "import", &json!({"data": claude})).unwrap();
    assert_eq!(rep2["conversations"], 1);

    assert!(!m.recall("Archimedes sourdough", &QueryOpts::default()).items.is_empty());
    assert!(!m.recall("Reykjavik flights", &QueryOpts::default()).items.is_empty());
}
