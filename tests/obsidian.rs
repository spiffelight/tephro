//! Obsidian vaults: detected, read without being changed, links and attachments surfaced.
use mneme::{Config, HashEmbedder, Mneme, NewNote, QueryOpts};
use std::path::Path;

fn open(dir: &Path) -> Mneme {
    Mneme::open(dir, Box::new(HashEmbedder::new(256)), Config::default()).unwrap()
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
fn links_and_attachments_are_surfaced_and_writes_go_to_the_mneme_folder() {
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
    assert!(path.starts_with(dir.path().join("Mneme")), "{path:?}");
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
    assert_eq!(r.relation, mneme::Relation::Supersedes);
    assert_eq!(std::fs::read(&file).unwrap(), before, "the user's file is untouched");
    assert!(dir.path().join(".mneme/marks.json").exists());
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
    assert!(!path.starts_with(dir.path().join("Mneme")), "no Mneme folder outside Obsidian");
    let text = std::fs::read_to_string(&path).unwrap().replacen("---\n", "---\nmood: cosy\nrating: 5\n", 1);
    std::fs::write(&path, text).unwrap();
    drop(m);
    let mut m = open(dir.path());
    m.remember(NewNote { supersedes: Some(old.clone()), ..NewNote::new("Tea", "The user switched to green tea.") }).unwrap();
    let after = std::fs::read_to_string(&path).unwrap();
    assert!(after.contains("mood: cosy") && after.contains("rating: 5") && after.contains("superseded_by"), "{after}");
}
