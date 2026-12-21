//! The companion-facing layer: chat-log memory and the JSON host operations.
use chrono::{Duration, TimeZone, Utc};
use tephro::api::call;
use tephro::{Config, HashEmbedder, Note, Tephro, QueryOpts, Role};
use serde_json::json;

fn open(dir: &std::path::Path) -> Tephro {
    let mut m = Tephro::open(dir, Box::new(HashEmbedder::new(256)), Config::default()).unwrap();
    m.set_clock(|| Utc.with_ymd_and_hms(2026, 10, 24, 12, 0, 0).unwrap());
    m
}

#[test]
fn marked_dialogue_only_borrows_from_visible_adjacent_turns() {
    let mut question = Note::new("ask", "Ari", "What did you name your telescope?");
    question.about_turn = Some("dialogue/astronomy/1".into());
    let mut reply = Note::new("reply", "Sam", "Orion");
    reply.about_turn = Some("dialogue/astronomy/2".into());
    let mut other = Note::new("other", "Sam", "Andromeda");
    other.about_turn = Some("dialogue/other/3".into());
    let mut gap = Note::new("gap", "Sam", "Lyra");
    gap.about_turn = Some("dialogue/other/5".into());
    let notes = vec![question, reply, other, gap];
    let memory = Tephro::from_notes(notes, Box::new(HashEmbedder::new(256)), Config::default());
    let boosted = |opts: &QueryOpts| {
        memory.recall("telescope", opts).items.into_iter()
            .filter(|item| item.why.iter().any(|why| why == "dialogue"))
            .map(|item| item.id)
            .collect::<Vec<_>>()
    };
    assert!(boosted(&QueryOpts::default()).contains(&"reply".to_string()));
    assert!(boosted(&QueryOpts { exclude: vec!["ask".into()], ..Default::default() }).is_empty());
    let result = memory.recall("telescope", &QueryOpts { exclude: vec!["reply".into()], ..Default::default() });
    assert!(result.items.iter().all(|item| !item.why.iter().any(|w| w == "dialogue")));
    assert!(result.items.iter().all(|item| item.id != "reply"));
}

#[test]
fn dialogue_speaker_and_date_signals_require_marked_turns() {
    let cfg = Config { log_user_name: "Ari".into(), log_assistant_name: "Sam".into(), ..Config::default() };
    let mut marked = Note::new("source", "Sam", "I adopted a kitten.");
    marked.about_turn = Some("dialogue/pets/1".into());
    marked.created = Some(Utc.with_ymd_and_hms(2024, 6, 2, 0, 0, 0).unwrap());
    let mut plain = marked.clone();
    plain.id = "plain".into();
    plain.about_turn = None;
    let mut unmarked = marked.clone();
    unmarked.about_turn = None;
    let baseline = Tephro::from_notes(vec![plain.clone(), unmarked], Box::new(HashEmbedder::new(256)), cfg.clone());
    let memory = Tephro::from_notes(vec![plain, marked], Box::new(HashEmbedder::new(256)), cfg);
    for query in ["Sam's kitten", "kitten in June 2024"] {
        let results = memory.recall(query, &QueryOpts::default());
        let control = baseline.recall(query, &QueryOpts::default());
        let before = control.items.iter().find(|item| item.id == "source").unwrap();
        let after = results.items.iter().find(|item| item.id == "source").unwrap();
        assert!(after.p > before.p);
        assert!(after.why.iter().any(|why| why == "dialogue"));
        let other = results.items.iter().find(|item| item.id == "plain").unwrap();
        assert!(!other.why.iter().any(|why| why == "dialogue"));
    }
    let both = memory.recall("Sam and Ari kitten", &QueryOpts::default());
    assert!(both.items.iter().all(|item| !item.why.iter().any(|why| why == "dialogue")));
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
    assert!(dir.path().join(".tephro/log-buffer.json").exists());
    drop(m);
    assert!(!dir.path().join(".tephro/log-buffer.json").exists(), "flushed on close");
    let m = open(dir.path());
    let r = m.recall("the windy lighthouse with Ines", &QueryOpts::default());
    assert!(r.items.iter().any(|it| written.contains(&it.id)), "{:?}", r.items.iter().map(|i| &i.title).collect::<Vec<_>>());
}

#[test]
fn a_buffer_left_by_a_crash_is_written_on_open() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join(".tephro")).unwrap();
    std::fs::write(
        dir.path().join(".tephro/log-buffer.json"),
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

#[test]
fn logged_turns_get_absolute_dates() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    let at = Utc.with_ymd_and_hms(2023, 5, 8, 13, 56, 0).unwrap();
    m.log_turn("c1", Role::User, "I went to the support group yesterday.", Some(at)).unwrap();
    let id = m.flush_logs().unwrap().remove(0);
    assert!(m.note(&id).unwrap().body.contains("yesterday (7 May 2023)"), "{}", m.note(&id).unwrap().body);
}

#[test]
fn full_context_keeps_chat_excerpts_and_their_neighbours_next_to_facts() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    // Many short facts about the topic: in one mixed search they would fill the pool.
    for i in 0..40 {
        call(&mut m, "remember", &json!({"title": format!("Pottery fact {i}"), "body": format!("Sam likes pottery class number {i}.")})).unwrap();
    }
    let t0 = Utc.with_ymd_and_hms(2026, 3, 1, 18, 0, 0).unwrap();
    let lines = [
        "We talked about the weather and the rain all week long, nothing special happening at all.",
        "Then Sam said the pottery class teacher Mirela praised the blue vase with the crackle glaze.",
        "Sam also mentioned the kiln broke the following Tuesday and the class moved to Thursdays.",
    ];
    let mut chunk_ids = Vec::new();
    for (k, l) in lines.iter().enumerate() {
        for j in 0..12 {
            m.log_turn("c1", Role::User, &format!("{l} ({k}.{j})"), Some(t0 + Duration::minutes((k * 12 + j) as i64))).unwrap();
        }
        chunk_ids.extend(m.flush_logs().unwrap());
    }
    assert_eq!(chunk_ids.len(), 3);
    let c = call(&mut m, "context", &json!({"conv": "c2", "turns": [{"role": "user", "text": "what did Mirela say about the vase?"}]})).unwrap();
    let block = c["block"].as_str().unwrap();
    assert!(block.contains("## Saved memories") && block.contains("## From earlier conversations"), "{block}");
    let ex: Vec<String> = c["excerpts"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    assert!(ex.contains(&chunk_ids[1]), "the matching excerpt is included");
    assert!(ex.contains(&chunk_ids[0]) && ex.contains(&chunk_ids[2]), "with its neighbours: {ex:?}");
    // Compact mode: chat excerpts only, no neighbours, no facts.
    let c = call(&mut m, "context", &json!({"conv": "c2", "mode": "compact", "turns": [{"role": "user", "text": "what did Mirela say about the vase?"}]})).unwrap();
    assert!(!c["block"].as_str().unwrap().contains("## Saved memories"));
    assert!(c["excerpts"].as_array().unwrap().iter().any(|v| v == &json!(chunk_ids[1])));
    // Shortlist mode still gives the short mixed list.
    let c = call(&mut m, "context", &json!({"conv": "c2", "mode": "shortlist", "turns": [{"role": "user", "text": "what did Mirela say about the vase?"}]})).unwrap();
    assert!(c["excerpts"].is_null() && c["items"].as_array().unwrap().len() <= 8);
}

#[test]
fn recall_can_search_only_the_chat_log_or_only_memories() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    call(&mut m, "remember", &json!({"title": "Bike", "body": "Sam's bike is a red road bike."})).unwrap();
    m.log_turn("c1", Role::User, "My red road bike got a flat tyre on the bridge today.", None).unwrap();
    m.flush_logs().unwrap();
    let mut only = |tx: bool| call(&mut m, "recall", &json!({"query": "red road bike", "transcript": tx})).unwrap()["items"].as_array().unwrap().iter().map(|i| i["source"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    let (tx, mem) = (only(true), only(false));
    assert!(tx.iter().all(|s| s == "transcript") && !tx.is_empty(), "{tx:?}");
    assert!(mem.iter().all(|s| s != "transcript") && !mem.is_empty(), "{mem:?}");
}
