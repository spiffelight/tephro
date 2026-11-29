use chrono::{Duration, TimeZone, Utc};
use tephro::{Config, Feedback, HashEmbedder, Tephro, NewNote, QueryOpts};

fn open(dir: &std::path::Path) -> Tephro {
    Tephro::open(dir, Box::new(HashEmbedder::new(256)), Config::default()).unwrap()
}

fn seed(m: &mut Tephro) -> String {
    m.remember(NewNote::new("Guitar", "Classical guitar lessons on Tuesdays.")).unwrap();
    m.remember(NewNote::new("Coffee", "Oat milk flat white, no sugar.")).unwrap();
    m.remember(NewNote::new("Marathon", "Training for the Stockholm marathon.")).unwrap();
    m.remember(NewNote::new("Summer trip", "A rainy week at grandfather's place by the lake up north.")).unwrap().id
}

/// The user says "the mökki"; the host corrects Tephro to the trip note.
fn correct(m: &mut Tephro, conv: &str, trip: &str) {
    let r = m.recall("how was the mökki", &QueryOpts { conv: Some(conv.into()), ..Default::default() });
    m.feedback(&r.turn_id, Feedback { correct: Some(trip.to_string()), ..Default::default() }).unwrap();
}

fn top(m: &Tephro, q: &str) -> (String, Vec<String>) {
    let ex = m.explain_recall(q, &QueryOpts::default());
    (ex.candidates[0].id.clone(), ex.candidates[0].why.clone())
}

#[test]
fn two_corrections_in_different_conversations_teach_an_alias() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    let trip = seed(&mut m);
    correct(&mut m, "c1", &trip);
    // One correction is not enough.
    assert!(!top(&m, "the mökki").1.iter().any(|w| w == "alias:mokki"));
    correct(&mut m, "c1", &trip);
    // A second correction in the same conversation is not independent.
    assert!(!top(&m, "the mökki").1.iter().any(|w| w == "alias:mokki"));
    correct(&mut m, "c2", &trip);
    let (id, why) = top(&m, "remember the mökki?");
    assert_eq!(id, trip);
    assert!(why.iter().any(|w| w == "alias:mokki"), "{why:?}");
    // It survives a restart.
    drop(m);
    let m = open(dir.path());
    assert!(top(&m, "the mökki").1.iter().any(|w| w == "alias:mokki"));
}

#[test]
fn words_the_note_already_contains_or_common_words_are_not_learned() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    let trip = seed(&mut m);
    for conv in ["a", "b", "c"] {
        let r = m.recall("the lake trip", &QueryOpts { conv: Some(conv.into()), ..Default::default() });
        m.feedback(&r.turn_id, Feedback { correct: Some(trip.clone()), ..Default::default() }).unwrap();
    }
    let ex = m.explain_recall("the lake", &QueryOpts::default());
    assert!(ex.candidates.iter().all(|c| !c.why.iter().any(|w| w.starts_with("alias:"))), "{:?}", ex.candidates[0].why);
}

#[test]
fn forget_removes_learned_aliases_and_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    let trip = seed(&mut m);
    correct(&mut m, "c1", &trip);
    correct(&mut m, "c2", &trip);
    let f = m.forget(&trip).unwrap();
    assert!(f.purged_from.iter().any(|p| p.starts_with("learned_aliases")), "{:?}", f.purged_from);
    assert!(f.purged_from.iter().any(|p| p.starts_with("alias_evidence")), "{:?}", f.purged_from);
    let al = std::fs::read_to_string(dir.path().join(".tephro/aliases.jsonl")).unwrap_or_default();
    let ev = std::fs::read_to_string(dir.path().join(".tephro/alias-evidence.jsonl")).unwrap_or_default();
    assert!(!al.contains(&trip) && !ev.contains(&trip));
}

#[test]
fn unused_learned_aliases_expire() {
    let dir = tempfile::tempdir().unwrap();
    let start = Utc.with_ymd_and_hms(2026, 1, 1, 12, 0, 0).unwrap();
    let mut m = open(dir.path());
    m.set_clock(move || start);
    let trip = seed(&mut m);
    correct(&mut m, "c1", &trip);
    correct(&mut m, "c2", &trip);
    drop(m);
    let al = std::fs::read_to_string(dir.path().join(".tephro/aliases.jsonl")).unwrap();
    assert!(al.contains("mokki"), "precondition: alias was learned");
    let soon = start + Duration::days(30);
    let m = Tephro::open_with_clock(dir.path(), Box::new(HashEmbedder::new(256)), Config::default(), Box::new(move || soon)).unwrap();
    assert!(top(&m, "the mökki").1.iter().any(|w| w == "alias:mokki"), "still fresh after 30 days");
    drop(m);
    let later = start + Duration::days(120);
    let m = Tephro::open_with_clock(dir.path(), Box::new(HashEmbedder::new(256)), Config::default(), Box::new(move || later)).unwrap();
    assert!(!top(&m, "the mökki").1.iter().any(|w| w == "alias:mokki"), "expired after 120 unused days");
}
