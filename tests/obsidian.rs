//! Obsidian vaults: detected, read without being changed, links and attachments surfaced.
use tephro::{Config, HashEmbedder, Tephro, NewNote, QueryOpts};
use std::path::Path;

fn open(dir: &Path) -> Tephro {
    Tephro::open(dir, Box::new(HashEmbedder::new(256)), Config::default()).unwrap()
}

/// A small Obsidian vault: settings folder, linked notes, an attachment.
fn vault(dir: &Path) {
    std::fs::create_dir_all(dir.join(".obsidian")).unwrap();
    std::fs::create_dir_all(dir.join("Trips")).unwrap();
    std::fs::create_dir_all(dir.join("Attachments")).unwrap();
    std::fs::write(dir.join("Attachments/lighthouse.png"), b"\x89PNG").unwrap();
    std::fs::write(
        dir.join("Trips/Hornby weekend.md"),
        "---\naliases: [lighthouse trip]\ncssclasses: wide\npublish: true\n---\n# Hornby weekend\nWe climbed the [[Hornby Lighthouse|lighthouse]] with [[Ines]].\n![[lighthouse.png|400]]\n",
    )
    .unwrap();
    std::fs::write(dir.join("Ines.md"), "Ines is my climbing friend from university.\n").unwrap();
    std::fs::write(dir.join("Hornby Lighthouse.md"), "A lighthouse with 212 steps.\n").unwrap();
}

#[test]
fn links_and_attachments_are_surfaced_and_writes_go_to_the_tephro_folder() {
    let dir = tempfile::tempdir().unwrap();
    vault(dir.path());
    let mut m = open(dir.path());
    let r = m.recall("the weekend we climbed with Ines", &QueryOpts::default());
    let top = &r.items[0];
    assert_eq!(top.title, "Hornby weekend");
    assert!(!top.text.contains("[["), "indexed text is cleaned: {}", top.text);
    let linked: Vec<&str> = top.links.iter().map(|l| l.title.as_str()).collect();
    assert!(linked.contains(&"Ines") && linked.contains(&"Hornby Lighthouse"), "{linked:?}");
    assert_eq!(top.attachments, vec!["Attachments/lighthouse.png"]);
    let id = m.remember(NewNote::new("Ines' birthday", "Ines turns 30 on 4 May.")).unwrap().id;
    let path = m.note(&id).unwrap().path.clone().unwrap();
    assert!(path.starts_with(dir.path().join("Tephro")), "{path:?}");
}

#[test]
fn the_users_notes_are_never_rewritten() {
    let dir = tempfile::tempdir().unwrap();
    vault(dir.path());
    let file = dir.path().join("Ines.md");
    let before = std::fs::read(&file).unwrap();
    let mut m = open(dir.path());
    let ines = m.recall("climbing friend from university", &QueryOpts::default()).items[0].id.clone();
    let r = m.remember(NewNote { supersedes: Some(ines.clone()), ..NewNote::new("Ines", "Ines moved to Lisbon and now teaches climbing.") }).unwrap();
    assert_eq!(r.relation, tephro::Relation::Supersedes);
    assert_eq!(std::fs::read(&file).unwrap(), before, "the user's file is untouched");
    assert!(dir.path().join(".tephro/marks.json").exists());
    drop(m);
    let m = open(dir.path());
    assert!(!m.note(&ines).unwrap().is_current(), "the mark survives a restart");
}

#[test]
fn forgetting_a_users_note_moves_it_to_obsidians_trash() {
    let dir = tempfile::tempdir().unwrap();
    vault(dir.path());
    let mut m = open(dir.path());
    let id = m.recall("212 steps lighthouse", &QueryOpts::default()).items[0].id.clone();
    let f = m.forget(&id).unwrap();
    assert!(f.purged_from.iter().any(|p| p.contains(".trash")), "{:?}", f.purged_from);
    assert!(!dir.path().join("Hornby Lighthouse.md").exists());
    assert_eq!(std::fs::read_to_string(dir.path().join(".trash/Hornby Lighthouse.md")).unwrap(), "A lighthouse with 212 steps.\n");
    drop(m);
    let m = open(dir.path());
    assert!(m.note(&id).is_none(), "trash is not indexed");
}

#[test]
fn unknown_frontmatter_survives_a_rewrite_in_any_vault() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path()); // not an Obsidian vault
    let old = m.remember(NewNote::new("Tea", "The user drinks rooibos.")).unwrap().id;
    let path = m.note(&old).unwrap().path.clone().unwrap();
    assert!(!path.starts_with(dir.path().join("Tephro")), "no Tephro folder outside Obsidian");
    let text = std::fs::read_to_string(&path).unwrap().replacen("---\n", "---\nmood: cosy\nrating: 5\n", 1);
    std::fs::write(&path, text).unwrap();
    drop(m);
    let mut m = open(dir.path());
    m.remember(NewNote { supersedes: Some(old.clone()), ..NewNote::new("Tea", "The user switched to green tea.") }).unwrap();
    let after = std::fs::read_to_string(&path).unwrap();
    assert!(after.contains("mood: cosy") && after.contains("rating: 5") && after.contains("superseded_by"), "{after}");
}

#[test]
fn bidirectional_backlinks_and_two_hop_wikilink_spreading_work_and_detach_on_forget() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join(".obsidian")).unwrap();
    // 2-hop chain: Kickoff -> [[Auth Gateway]] -> [[Key Rotation Runbook]]
    // Querying "Kickoff" shares zero lexical tokens with "Key Rotation Runbook".
    std::fs::write(
        dir.path().join("Apollo Kickoff.md"),
        "# Apollo Kickoff\nInitial architecture meeting for Apollo.\nDepends on [[Auth Gateway]].\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("Auth Gateway.md"),
        "# Auth Gateway\nEdge proxy handling token verification.\nOperational procedures in [[Key Rotation Runbook]].\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("Key Rotation Runbook.md"),
        "# Key Rotation Runbook\nRotate asymmetric signing keys every ninety days.\n",
    )
    .unwrap();

    let mut m = open(dir.path());

    // 1. Querying "Apollo Kickoff" spreads 1 hop to "Auth Gateway" AND 2 hops to "Key Rotation Runbook".
    let r = m.recall("Apollo Kickoff architecture meeting", &QueryOpts { k: 5, ..Default::default() });
    let titles: Vec<&str> = r.items.iter().map(|it| it.title.as_str()).collect();
    assert_eq!(titles[0], "Apollo Kickoff");
    assert!(titles.contains(&"Auth Gateway"), "1-hop outgoing target missing: {titles:?}");
    assert!(titles.contains(&"Key Rotation Runbook"), "2-hop outgoing target missing: {titles:?}");
    let hop2 = r.items.iter().find(|it| it.title == "Key Rotation Runbook").unwrap();
    assert!(hop2.why.iter().any(|w| w == "linked"), "2-hop item should carry 'linked' tag: {:?}", hop2.why);

    // 2. Backlink surfacing + 1-hop incoming spreading: querying "Key Rotation Runbook" surfaces
    //    its incoming backlink ("Auth Gateway") in `.links` AND spreads activation backwards.
    let r_back = m.recall("asymmetric signing keys ninety days", &QueryOpts { k: 5, ..Default::default() });
    let top_back = &r_back.items[0];
    assert_eq!(top_back.title, "Key Rotation Runbook");
    let backlinks: Vec<&str> = top_back.links.iter().map(|l| l.title.as_str()).collect();
    assert!(backlinks.contains(&"Auth Gateway"), "incoming backlink missing from .links: {backlinks:?}");
    let back_titles: Vec<&str> = r_back.items.iter().map(|it| it.title.as_str()).collect();
    assert!(back_titles.contains(&"Auth Gateway"), "1-hop backlink spreading missing: {back_titles:?}");
    assert!(back_titles.contains(&"Apollo Kickoff"), "2-hop backlink spreading missing: {back_titles:?}");

    // 3. Forgetting the bridge ("Auth Gateway") detaches all graph edges cleanly without dangling links.
    let bridge_id = r.items.iter().find(|it| it.title == "Auth Gateway").unwrap().id.clone();
    m.forget(&bridge_id).unwrap();
    let r_after = m.recall("asymmetric signing keys ninety days", &QueryOpts { k: 5, ..Default::default() });
    assert!(
        r_after.items[0].links.iter().all(|l| l.title != "Auth Gateway"),
        "forgotten bridge must be detached from backlinks: {:?}",
        r_after.items[0].links
    );
}

#[test]
fn note_lifecycle_transitions_are_explicit_across_slot_updates_and_forget() {
    use chrono::TimeZone;
    use tephro::{NoteLifecycle, Slot};

    let mut m = Tephro::new(Box::new(HashEmbedder::new(128)), Config::default());
    let day1 = chrono::Utc.with_ymd_and_hms(2026, 5, 1, 9, 0, 0).unwrap();
    let day1_later = chrono::Utc.with_ymd_and_hms(2026, 5, 1, 14, 0, 0).unwrap();
    let day2 = chrono::Utc.with_ymd_and_hms(2026, 5, 2, 9, 0, 0).unwrap();

    let a = m
        .remember(NewNote {
            slot: Some(Slot { subject: "alex".into(), attribute: "city".into(), value: "Oslo".into() }),
            created: Some(day1),
            valid_from: Some(day1),
            ..NewNote::new("Alex city", "Alex lives in Oslo.")
        })
        .unwrap()
        .id;
    assert_eq!(m.note(&a).unwrap().lifecycle(), NoteLifecycle::Active);

    // Same-day conflicting slot value -> both become `Contradicted` (and stay current).
    let b = m
        .remember(NewNote {
            slot: Some(Slot { subject: "alex".into(), attribute: "city".into(), value: "Bergen".into() }),
            created: Some(day1_later),
            valid_from: Some(day1_later),
            ..NewNote::new("Alex city", "Alex lives in Bergen.")
        })
        .unwrap()
        .id;
    assert_eq!(m.note(&a).unwrap().lifecycle(), NoteLifecycle::Contradicted);
    assert_eq!(m.note(&b).unwrap().lifecycle(), NoteLifecycle::Contradicted);
    assert!(m.note(&a).unwrap().is_current());

    // Later-day slot update supersedes both prior versions -> `Superseded`, new one `Active`.
    let c = m
        .remember(NewNote {
            slot: Some(Slot { subject: "alex".into(), attribute: "city".into(), value: "Trondheim".into() }),
            created: Some(day2),
            valid_from: Some(day2),
            ..NewNote::new("Alex city", "Alex moved to Trondheim.")
        })
        .unwrap()
        .id;
    assert_eq!(m.note(&a).unwrap().lifecycle(), NoteLifecycle::Superseded);
    assert_eq!(m.note(&b).unwrap().lifecycle(), NoteLifecycle::Superseded);
    assert_eq!(m.note(&c).unwrap().lifecycle(), NoteLifecycle::Active);
    assert!(!m.note(&a).unwrap().is_current());

    // Forgetting removes the note from live view; compact reclaims tombstoned slots cleanly.
    m.forget(&a).unwrap();
    assert!(m.note(&a).is_none());
    assert!(m.compact().unwrap());
    assert_eq!(m.note(&c).unwrap().lifecycle(), NoteLifecycle::Active);
}
