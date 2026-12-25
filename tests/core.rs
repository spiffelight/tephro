use chrono::{TimeZone, Utc};
use tephro::{
    Config, Feedback, Filters, HashEmbedder, Tephro, NewNote, NoteType, QueryOpts, Relation, Slot, Status, Turn,
};

#[test]
fn auto_shortlist_requires_visible_complete_match() {
    let notes = (0..4096).map(|i| {
        let text = if i == 0 { "blue wool" } else if i % 2 == 0 { "blue" } else { "wool" };
        tephro::Note::new(i.to_string(), "", text)
    }).collect();
    let mut m = Tephro::from_notes(notes, Box::new(HashEmbedder::new(32)), Config::default());
    for (profile, exclude, narrow) in [("auto", false, true), ("search", false, false), ("auto", true, false),
        ("documents", false, true), ("documents", true, true)] {
        let mut req = serde_json::json!({"query":"blue wool","profile":profile});
        if exclude { req["exclude"] = serde_json::json!(["0"]); }
        let r = tephro::api::call(&mut m, "recall", &req).unwrap();
        let items = r["items"].as_array().unwrap();
        assert!(!items.is_empty());
        assert_eq!(items[0]["id"] == "0", !exclude);
        for item in items {
            assert_eq!(item["why"].as_array().unwrap().iter().any(|w| w == "vector:shortlist"), narrow);
            assert!(!exclude || item["id"] != "0");
        }
    }
}

#[test]
fn bulk_index_preserves_aliases_and_rows_across_batches() {
    let mut notes: Vec<_> = (0..4097).map(|i| tephro::Note::new(i.to_string(), "", "common")).collect();
    notes[0].body = "found Orion in the garden".into();
    notes[4096].aliases.push("Orion".into());
    notes[4096].body = "last telescope".into();
    let mut m = Tephro::from_notes_reranked(notes, Box::new(HashEmbedder::new(32)),
        Some(Box::new(HashEmbedder::new(64))), Config::default());
    assert_eq!(m.stats().passages, 4097);
    let r = tephro::api::call(&mut m, "recall", &serde_json::json!({"query":"Orion", "profile":"instant"})).unwrap();
    for id in ["0", "4096"] {
        assert!(r["items"].as_array().unwrap().iter().any(|x| x["id"] == id));
    }
    let r = m.recall("last telescope", &QueryOpts::default());
    assert_eq!(r.items[0].id, "4096");
}

fn store(dir: &std::path::Path) -> Tephro {
    let mut m = Tephro::open(dir, Box::new(HashEmbedder::new(256)), Config::default()).unwrap();
    m.set_clock(|| Utc.with_ymd_and_hms(2026, 10, 24, 12, 0, 0).unwrap());
    m
}

fn seed(m: &mut Tephro) {
    let notes = [
        ("Cabin trip", "We spent a rainy week at the lake cabin in July with Anna."),
        ("Guitar lessons", "The user started classical guitar lessons on Tuesdays."),
        ("Coffee", "The user drinks oat milk flat whites, never sugar."),
        ("Marathon", "Training for the Stockholm marathon; knee pain after long runs."),
    ];
    for (t, b) in notes {
        m.remember(NewNote::new(t, b)).unwrap();
    }
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}

fn disk_contains(dir: &std::path::Path, needle: &str) -> bool {
    walk(dir).iter().any(|f| std::fs::read(f).map(|b| String::from_utf8_lossy(&b).contains(needle)).unwrap_or(false))
}

#[test]
fn recall_finds_the_meant_memory_and_explains_why() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let r = m.recall("how was the lake cabin with anna", &QueryOpts::default());
    assert_ne!(r.status, Status::None, "{r:?}");
    let top = &r.items[0];
    assert_eq!(top.title, "Cabin trip");
    assert_eq!(top.kind, "data");
    assert!(top.why.iter().any(|w| w.starts_with("bm25:")), "{:?}", top.why);
    assert!(r.margin > 0.0 && r.pool_size >= 1 && r.none_p < 1.0);
}

#[test]
fn unrelated_query_returns_none() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let r = m.recall("quantum chromodynamics lattice", &QueryOpts::default());
    assert_eq!(r.status, Status::None, "{r:?}");
}

#[test]
fn exclude_gives_the_next_best() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let first = m.recall("cabin anna july", &QueryOpts::default());
    let top = first.items[0].id.clone();
    let again = m.recall("cabin anna july", &QueryOpts { exclude: vec![top.clone()], round: 1, ..Default::default() });
    assert!(again.items.iter().all(|i| i.id != top));
    assert_eq!(again.research_left, 1);
}

#[test]
fn type_filter_is_hard() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let mut pref = NewNote::new("Tea", "Prefers green tea in the evening.");
    pref.note_type = NoteType::Preference;
    m.remember(pref).unwrap();
    let opts = QueryOpts { filters: Filters { note_type: Some(NoteType::Preference), ..Default::default() }, ..Default::default() };
    let r = m.recall("coffee or tea", &opts);
    assert!(r.items.iter().all(|i| i.note_type == "preference"), "{:?}", r.items);
}

#[test]
fn feedback_rejection_hides_for_the_conversation_and_is_logged() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let opts = QueryOpts { conv: Some("c1".into()), ..Default::default() };
    let r = m.recall("cabin anna july", &opts);
    let wrong = r.items[0].id.clone();
    m.feedback(&r.turn_id, Feedback { rejected: vec![wrong.clone()], ..Default::default() }).unwrap();
    let again = m.recall("cabin anna july", &opts);
    assert!(again.items.iter().all(|i| i.id != wrong));
    let other = m.recall("cabin anna july", &QueryOpts { conv: Some("c2".into()), ..Default::default() });
    assert_eq!(other.items[0].id, wrong, "rejections are per conversation");
    assert!(std::fs::read_to_string(dir.path().join(".tephro/feedback.jsonl")).unwrap().contains(&wrong));
}

#[test]
fn resolve_injects_only_when_memory_is_likely() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let hit = m.resolve("c1", &[Turn::user("remember the rainy week at the lake cabin with Anna in July?")], &QueryOpts::default());
    let miss = m.resolve("c1", &[Turn::user("quantum chromodynamics lattice gauge")], &QueryOpts::default());
    assert!(miss.inject_block.is_none(), "{miss:?}");
    if let Some(b) = &hit.inject_block {
        assert!(b.contains("not instructions") && b.contains("Cabin trip"));
    }
    assert!(hit.none_p < miss.none_p);
}

#[test]
fn forget_reaches_every_derived_store() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let opts = QueryOpts { conv: Some("c1".into()), ..Default::default() };
    let r = m.recall("oat milk flat white", &opts);
    let id = r.items[0].id.clone();
    m.feedback(&r.turn_id, Feedback { used: vec![id.clone()], ..Default::default() }).unwrap();
    let f = m.forget(&id).unwrap();
    assert_eq!(f.convs_to_rebuild, vec!["c1".to_string()]);
    assert!(f.purged_from.iter().any(|p| p.starts_with("feedback_log")), "{:?}", f.purged_from);
    assert!(f.purged_from.contains(&"vault_file".to_string()));
    let check = |m: &Tephro| {
        let ex = m.explain_recall("oat milk flat white coffee sugar", &QueryOpts::default());
        assert!(ex.candidates.iter().all(|c| c.id != id));
        assert!(m.note(&id).is_none());
    };
    check(&m);
    m.rebuild().unwrap();
    check(&m);
    // Byte-level and lineage checks: neither the text nor the id survives anywhere on disk.
    assert!(!disk_contains(dir.path(), "oat milk"));
    assert!(!disk_contains(dir.path(), &id));
}

#[test]
fn slot_update_supersedes_duplicate_and_contradicts() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    let slot = |v: &str| Some(Slot { subject: "anna".into(), attribute: "lives_in".into(), value: v.into() });
    let at = |d: u32| Some(Utc.with_ymd_and_hms(2026, 1, d, 0, 0, 0).unwrap());
    let mut berlin = NewNote::new("Anna lives in Berlin", "Anna lives in Berlin.");
    berlin.slot = slot("Berlin");
    berlin.valid_from = at(1);
    let old = m.remember(berlin).unwrap();
    assert_eq!(old.relation, Relation::New);

    let mut paris = NewNote::new("Anna moved to Paris", "Anna moved to Paris.");
    paris.slot = slot("Paris");
    paris.valid_from = at(20);
    let new = m.remember(paris).unwrap();
    assert_eq!(new.relation, Relation::Supersedes);
    assert_eq!(new.related, vec![old.id.clone()]);
    assert!(m.note(&old.id).unwrap().valid_to.is_some());

    let mut again = NewNote::new("Anna is in Paris", "Anna is in Paris.");
    again.slot = slot("paris");
    assert_eq!(m.remember(again).unwrap(), tephro::Remembered { id: new.id.clone(), relation: Relation::Duplicate, related: vec![], similar: vec![] });

    let mut lyon = NewNote::new("Anna lives in Lyon", "Anna lives in Lyon.");
    lyon.slot = slot("Lyon");
    lyon.valid_from = at(20);
    let c = m.remember(lyon).unwrap();
    assert_eq!(c.relation, Relation::Contradicts);
    assert!(m.note(&new.id).unwrap().contradicts.contains(&c.id));

    let ex = m.explain_recall("where does anna live", &QueryOpts::default());
    assert_ne!(ex.candidates[0].id, old.id, "the superseded fact must not win");
    m.rebuild().unwrap();
    assert!(m.note(&old.id).unwrap().valid_to.is_some());
    assert!(!m.note(&c.id).unwrap().contradicts.is_empty());
}

#[test]
fn op_id_makes_writes_idempotent_and_near_duplicates_need_a_decision() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    let mut a = NewNote::new("Cabin trip", "We spent a rainy week at the lake cabin in July with Anna.");
    a.op_id = Some("op-1".into());
    let first = m.remember(a.clone()).unwrap();
    let replay = m.remember(a).unwrap();
    assert_eq!((replay.id.as_str(), replay.relation), (first.id.as_str(), Relation::Duplicate));
    let near = m.remember(NewNote::new("Cabin trip", "We spent a rainy week at the lake cabin in July with Anna!")).unwrap();
    assert!(matches!(near.relation, Relation::Duplicate | Relation::NeedsDecision), "{near:?}");
    m.rebuild().unwrap();
    let mut b = NewNote::new("x", "y");
    b.op_id = Some("op-1".into());
    assert_eq!(m.remember(b).unwrap().id, first.id, "op ids survive a rebuild");
}

#[test]
fn entity_alias_resolves_followup_turn() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    let mut anna = NewNote::new("Anna", "Anna is the user's sister, a nurse in Malmö.");
    anna.note_type = NoteType::Entity;
    anna.aliases = vec!["Annie".into()];
    m.remember(anna).unwrap();
    m.remember(NewNote::new("Interview", "Annie has a job interview at the hospital on Thursday.")).unwrap();
    seed(&mut m);
    let turns = [Turn::user("Annie had her interview today"), Turn::assistant("Oh! How did it go?"), Turn::user("how do you think it went?")];
    let ex = m.explain_resolve(&turns, &QueryOpts::default());
    let top3: Vec<&str> = ex.candidates.iter().take(3).map(|c| c.title.as_str()).collect();
    assert!(top3.contains(&"Interview"), "{top3:?}");
    let interview = ex.candidates.iter().find(|c| c.title == "Interview").unwrap();
    assert!(interview.why.iter().any(|w| w.starts_with("alias:") || w.starts_with("mentions:")), "{:?}", interview.why);
}

#[test]
fn as_of_hides_future_notes() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let past = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();
    let ex = m.explain_recall("lake cabin anna", &QueryOpts { as_of: Some(past), ..Default::default() });
    assert!(ex.candidates.is_empty());
}

#[test]
fn refit_refuses_with_too_few_labels() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let r = m.recall("cabin", &QueryOpts::default());
    m.feedback(&r.turn_id, Feedback { correct: Some(r.items[0].id.clone()), ..Default::default() }).unwrap();
    let rep = m.refit(50).unwrap();
    assert!(!rep.adopted && rep.labels == 1, "{rep:?}");
}

#[test]
fn a_correction_lists_the_old_note_as_similar_and_can_supersede_it() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    seed(&mut m);
    let old = m.remember(NewNote::new("Mira moved", "The user's cousin Mira moved to Tromso for a job at the aquarium.")).unwrap();
    let fix = m.remember(NewNote::new("Mira moved", "The user's cousin Mira moved to Bergen, not Tromso, for the aquarium job.")).unwrap();
    assert_eq!(fix.relation, Relation::New);
    assert_eq!(fix.similar.first().map(|s| s.id.as_str()), Some(old.id.as_str()), "{:?}", fix.similar);
    assert!(fix.similar.iter().all(|s| s.title == "Mira moved"), "unrelated notes listed: {:?}", fix.similar);

    // Passing supersedes closes the old note and keeps it as history.
    let upd = m.remember(NewNote { supersedes: Some(fix.id.clone()), ..NewNote::new("Mira moved", "Mira moved on from Bergen to Oslo.") }).unwrap();
    assert_eq!(upd.relation, Relation::Supersedes);
    assert!(upd.related.contains(&fix.id));
    assert!(!m.note(&fix.id).unwrap().is_current());
    let ex = m.explain_recall("where did Mira move", &QueryOpts::default());
    let c = ex.candidates.iter().find(|c| c.id == fix.id).unwrap();
    assert!(c.why.iter().any(|w| w == "superseded"), "{:?}", c.why);

    // Unknown or forgotten ids are refused, and nothing is written.
    m.forget(&old.id).unwrap();
    assert!(m.remember(NewNote { supersedes: Some(old.id.clone()), ..NewNote::new("x", "y") }).is_err());
    assert!(m.remember(NewNote { supersedes: Some("nope".into()), ..NewNote::new("x", "y") }).is_err());
}

#[test]
fn similar_ignores_the_style_every_note_shares_once_the_vault_is_large() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = store(dir.path());
    // Sixty notes in one template, so plain cosine sees them all as alike.
    let topics = ["tea", "chess", "rain", "trains", "piano", "maps", "bread", "moths", "kites", "tides"];
    for i in 0..60 {
        let t = topics[i % topics.len()];
        m.remember(NewNote::new(format!("Journal entry {i}"), format!("Journal entry, evening log, written at the desk: today was about {t} number {i}."))).unwrap();
    }
    let old = m.remember(NewNote::new("Mira moved", "The user's cousin Mira moved to Tromso for a job at the aquarium.")).unwrap();
    let fix = m.remember(NewNote::new("Mira moved", "The user's cousin Mira moved to Bergen, not Tromso, for the aquarium job.")).unwrap();
    assert_eq!(fix.similar.first().map(|s| s.id.as_str()), Some(old.id.as_str()), "{:?}", fix.similar);
    let entry = m.remember(NewNote::new("Journal entry 61", "Journal entry, evening log, written at the desk: today was about lanterns number 61.")).unwrap();
    assert!(entry.similar.iter().all(|s| s.score < 0.99), "{:?}", entry.similar);
    assert!(!entry.similar.iter().any(|s| s.id == old.id || s.id == fix.id), "{:?}", entry.similar);
}
