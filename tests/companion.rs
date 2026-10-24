//! The companion-facing layer: chat-log memory and the JSON host operations.
use chrono::{Duration, TimeZone, Utc};
use mneme::api::call;
use mneme::{Config, HashEmbedder, Mneme, QueryOpts, Role};
use serde_json::json;

fn open(dir: &std::path::Path) -> Mneme {
    let mut m = Mneme::open(dir, Box::new(HashEmbedder::new(256)), Config::default()).unwrap();
    m.set_clock(|| Utc.with_ymd_and_hms(2026, 10, 24, 12, 0, 0).unwrap());
    m
}

#[test]
fn chat_turns_become_dated_transcript_memories() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    let t0 = Utc.with_ymd_and_hms(2026, 9, 3, 20, 15, 0).unwrap();
    let mut written = Vec::new();
    for i in 0..16 {
        let (role, text) = if i % 2 == 0 {
            (Role::User, format!("Turn {i}: the lighthouse trip with Ines was windy, we climbed all 212 steps."))
        } else {
            (Role::Assistant, format!("Turn {i}: that sounds wonderful, did Ines manage the stairs?"))
        };
        written.extend(m.log_turn("c1", role, &text, Some(t0 + Duration::minutes(i))).unwrap());
    }
    assert!(!written.is_empty(), "a full chunk is written as a note");
    let n = m.note(&written[0]).unwrap();
    assert_eq!(n.source.as_str(), "transcript");
    assert_eq!(n.created, Some(t0));
    assert!(n.body.starts_with("User: Turn 0"), "{}", n.body);
    assert!(n.path.as_ref().unwrap().starts_with(dir.path().join("chat")));
    // The tail is buffered on disk until the chunk fills or the store closes.
    assert!(dir.path().join(".mneme/log-buffer.json").exists());
    drop(m);
    assert!(!dir.path().join(".mneme/log-buffer.json").exists(), "flushed on close");
    let m = open(dir.path());
    let r = m.recall("the windy lighthouse with Ines", &QueryOpts::default());
    assert!(r.items.iter().any(|it| written.contains(&it.id)), "{:?}", r.items.iter().map(|i| &i.title).collect::<Vec<_>>());
}

#[test]
fn a_buffer_left_by_a_crash_is_written_on_open() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join(".mneme")).unwrap();
    std::fs::write(
        dir.path().join(".mneme/log-buffer.json"),
        r#"{"c9": [{"role": "user", "text": "My bike got stolen outside the library.", "at": "2026-10-20T09:00:00Z"}]}"#,
    )
    .unwrap();
    let m = open(dir.path());
    let r = m.recall("bike stolen", &QueryOpts::default());
    assert!(r.items.iter().any(|it| it.source == "transcript"), "{:?}", r.items);
}

#[test]
fn drop_log_discards_unwritten_turns() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    m.log_turn("c1", Role::User, "A secret about the surprise party.", None).unwrap();
    m.drop_log("c1").unwrap();
    drop(m);
    assert!(!dir.path().join("chat").exists() || std::fs::read_dir(dir.path().join("chat")).unwrap().count() == 0);
}

#[test]
fn context_returns_a_prompt_block_with_the_candidates() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    let r = call(&mut m, "remember", &json!({"title": "Dog", "body": "The user's dog is a beagle called Pixel."})).unwrap();
    let id = r["id"].as_str().unwrap().to_string();
    let c = call(&mut m, "context", &json!({"conv": "c1", "turns": [{"role": "user", "text": "Pixel chewed my shoe again"}]})).unwrap();
    let block = c["block"].as_str().unwrap();
    assert!(block.contains(&id) && block.contains("Memory for this turn"), "{block}");
    assert!(c["turn_id"].as_str().is_some());
}

#[test]
fn extraction_answers_are_stored_once_and_tolerate_noise() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    let old = call(&mut m, "remember", &json!({"title": "Sister", "body": "The user's sister Anna lives in Oslo."})).unwrap();
    let p = call(&mut m, "extract_prompt", &json!({"turns": [{"role": "user", "text": "Anna moved from Oslo to Bergen last week!"}]})).unwrap();
    let prompt = p["prompt"].as_str().unwrap();
    assert!(prompt.contains(old["id"].as_str().unwrap()), "existing memory offered for supersedes");
    let answer = format!(
        "Sure!\n```json\n{}\n```",
        json!({"memories": [{"title": "Sister moved", "body": "The user's sister Anna moved from Oslo to Bergen.", "type": "fact",
                              "source": "user_stated", "supersedes": old["id"]}]})
    );
    let r = call(&mut m, "apply_extraction", &json!({"answer": answer})).unwrap();
    assert_eq!(r["stored"][0]["result"]["relation"], "supersedes");
    // Replaying the same answer stores nothing new.
    let again = call(&mut m, "apply_extraction", &json!({"answer": answer})).unwrap();
    assert_eq!(again["stored"][0]["result"]["relation"], "duplicate");
    // A supersedes id the model made up falls back to a plain new memory.
    let bad = json!({"memories": [{"title": "Cat", "body": "The user adopted a cat named Miso.", "supersedes": "nope"}]}).to_string();
    let r = call(&mut m, "apply_extraction", &json!({"answer": bad})).unwrap();
    assert_eq!(r["stored"][0]["result"]["relation"], "new");
    assert!(call(&mut m, "apply_extraction", &json!({"answer": "no json here"})).is_err());
}

#[test]
fn log_operation_takes_openai_style_messages() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    let r = call(&mut m, "log", &json!({"conv": "c1", "turns": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi!"}]})).unwrap();
    assert_eq!(r["written"], json!([]));
    assert_eq!(call(&mut m, "flush", &json!({})).unwrap()["written"].as_array().unwrap().len(), 1);
    let tools = call(&mut m, "openai_tools", &json!({})).unwrap();
    assert!(tools.as_array().unwrap().iter().all(|t| t["type"] == "function"));
}
