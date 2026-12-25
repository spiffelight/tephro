use std::path::Path;
use std::time::{Duration, Instant};

use tephro::{Config, HashEmbedder, Tephro, NewNote, QueryOpts, SyncReport};

fn open(dir: &Path) -> Tephro {
    Tephro::open(dir, Box::new(HashEmbedder::new(256)), Config::default()).unwrap()
}

fn note(dir: &Path, name: &str, id: &str, body: &str) {
    std::fs::create_dir_all(dir.join("notes")).unwrap();
    std::fs::write(dir.join("notes").join(name), format!("---\nid: {id}\ntype: fact\n---\n# {id}\n{body}\n")).unwrap();
}

fn top(m: &Tephro, q: &str) -> Option<String> {
    m.explain_recall(q, &QueryOpts::default()).candidates.first().map(|c| c.id.clone())
}

fn disk_contains(dir: &Path, needle: &str) -> bool {
    fn walk(d: &Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(d).unwrap().flatten() {
            if e.path().is_dir() {
                walk(&e.path(), out)
            } else {
                out.push(e.path())
            }
        }
    }
    let mut files = Vec::new();
    walk(dir, &mut files);
    // The (empty) lock file can't be read while the vault is open; skip it.
    files.iter().any(|f| String::from_utf8_lossy(&std::fs::read(f).unwrap_or_default()).contains(needle))
}

/// Poll `sync` until `done` holds or two seconds pass; returns everything applied.
fn sync_until(m: &mut Tephro, done: impl Fn(&SyncReport) -> bool) -> SyncReport {
    let start = Instant::now();
    let mut all = SyncReport::default();
    while start.elapsed() < Duration::from_secs(2) {
        let r = m.sync().unwrap();
        all.added.extend(r.added);
        all.updated.extend(r.updated);
        all.removed.extend(r.removed);
        if done(&all) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    all
}

#[test]
fn snapshot_reuses_unchanged_files_and_sees_changes() {
    let dir = tempfile::tempdir().unwrap();
    note(dir.path(), "a.md", "a", "The cabin by the lake.");
    note(dir.path(), "b.md", "b", "Guitar lessons on Tuesdays.");
    note(dir.path(), "c.md", "c", "Oat milk flat white.");

    let r1 = open(dir.path()).open_report().clone();
    assert_eq!((r1.files, r1.read, r1.from_snapshot, r1.reindexed), (3, 3, 0, 3), "{r1:?}");

    let r2 = open(dir.path()).open_report().clone();
    assert_eq!((r2.read, r2.from_snapshot), (0, 3), "unchanged files come from the snapshot: {r2:?}");
    assert_eq!((r2.from_index, r2.reindexed), (3, 0), "and their index from the index log: {r2:?}");

    std::thread::sleep(Duration::from_millis(20));
    note(dir.path(), "b.md", "b", "Piano lessons on Thursdays, not guitar any more.");
    std::fs::remove_file(dir.path().join("notes/c.md")).unwrap();
    let m = open(dir.path());
    let r3 = m.open_report().clone();
    assert_eq!((r3.read, r3.from_snapshot, r3.removed), (1, 1, 1), "{r3:?}");
    assert_eq!((r3.from_index, r3.reindexed), (1, 1), "only the edited note is re-indexed: {r3:?}");
    assert_eq!(top(&m, "piano thursdays").as_deref(), Some("b"));
    assert!(m.note("c").is_none());
    drop(m);
    // The deleted note's text is scrubbed from both logs.
    assert!(!disk_contains(dir.path(), "Oat milk") && !disk_contains(dir.path(), "oat"));
    // The guitar version of b was replaced; its old text is gone from both logs too.
    assert!(!disk_contains(&dir.path().join(".tephro"), "Guitar") && !disk_contains(&dir.path().join(".tephro"), "guitar lessons"));
}

#[test]
fn index_snapshot_gives_identical_results() {
    let dir = tempfile::tempdir().unwrap();
    for i in 0..40 {
        note(dir.path(), &format!("n{i}.md"), &format!("n{i}"), &format!("Note {i} about topic{} and item{}.", i % 7, i % 5));
    }
    let q = "topic3 item2";
    let cold = open(dir.path());
    let a: Vec<(String, u32)> = cold.explain_recall(q, &QueryOpts::default()).candidates.iter().map(|c| (c.id.clone(), (c.p * 1e5) as u32)).collect();
    drop(cold);
    let warm = open(dir.path());
    assert_eq!(warm.open_report().from_index, 40);
    let b: Vec<(String, u32)> = warm.explain_recall(q, &QueryOpts::default()).candidates.iter().map(|c| (c.id.clone(), (c.p * 1e5) as u32)).collect();
    assert_eq!(a, b, "a reused index must rank exactly like a fresh one");
}

#[test]
fn old_whole_file_snapshot_is_replaced() {
    let dir = tempfile::tempdir().unwrap();
    note(dir.path(), "a.md", "a", "Hello.");
    std::fs::create_dir_all(dir.path().join(".tephro")).unwrap();
    std::fs::write(dir.path().join(".tephro/snapshot.bin"), b"MNSNAP1\nold format with OLDTEXT").unwrap();
    let m = open(dir.path());
    assert_eq!(m.open_report().read, 1);
    assert!(!dir.path().join(".tephro/snapshot.bin").exists());
    assert!(!disk_contains(dir.path(), "OLDTEXT"));
}

#[test]
fn watcher_applies_external_add_edit_delete() {
    let dir = tempfile::tempdir().unwrap();
    note(dir.path(), "a.md", "a", "The cabin by the lake.");
    let mut m = open(dir.path());
    m.watch().unwrap();

    note(dir.path(), "new.md", "fresh", "Sourdough starter named Gerald.");
    let r = sync_until(&mut m, |r| r.added.contains(&"fresh".to_string()));
    assert!(r.added.contains(&"fresh".to_string()), "{r:?}");
    assert_eq!(top(&m, "sourdough gerald").as_deref(), Some("fresh"));

    note(dir.path(), "new.md", "fresh", "Rye starter named Bertha.");
    let r = sync_until(&mut m, |r| r.updated.contains(&"fresh".to_string()));
    assert!(r.updated.contains(&"fresh".to_string()), "{r:?}");
    let ex = m.explain_recall("rye bertha", &QueryOpts::default());
    assert_eq!(ex.candidates[0].id, "fresh");
    assert!(!m.get(&["fresh".to_string()])[0].1.as_deref().unwrap().contains("Gerald"));

    std::fs::remove_file(dir.path().join("notes/new.md")).unwrap();
    let r = sync_until(&mut m, |r| r.removed.contains(&"fresh".to_string()));
    assert!(r.removed.contains(&"fresh".to_string()), "{r:?}");
    assert!(m.note("fresh").is_none());
    // The deleted note's text is gone from the snapshot too.
    assert!(!disk_contains(dir.path(), "Bertha"));
}

#[test]
fn own_writes_are_not_reapplied_by_sync() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    m.watch().unwrap();
    let id = m.remember(NewNote::new("Cabin", "A rainy week at the lake cabin.")).unwrap().id;
    let r = sync_until(&mut m, |_| false);
    assert!(!r.added.contains(&id) && !r.updated.contains(&id), "{r:?}");
    assert_eq!(top(&m, "rainy lake cabin").as_deref(), Some(id.as_str()));
}

#[test]
fn forget_removes_text_from_the_snapshot_and_index_logs() {
    let dir = tempfile::tempdir().unwrap();
    note(dir.path(), "secret.md", "s", "My locker code is 4417.");
    note(dir.path(), "other.md", "o", "Weather was fine.");
    drop(open(dir.path())); // writes both logs (index on drop)
    assert!(disk_contains(&dir.path().join(".tephro"), "4417"), "precondition: the logs hold the text");
    let mut m = open(dir.path());
    assert_eq!(m.open_report().from_index, 2);
    let f = m.forget("s").unwrap();
    assert!(f.purged_from.contains(&"snapshot".to_string()), "{:?}", f.purged_from);
    assert!(f.purged_from.contains(&"index_snapshot".to_string()), "{:?}", f.purged_from);
    assert!(!disk_contains(dir.path(), "4417"));
    assert!(!disk_contains(dir.path(), "locker"));
    drop(m);
    let m2 = open(dir.path());
    assert!(m2.note("s").is_none());
    assert!(m2.note("o").is_some());
}

#[test]
fn a_vault_can_only_be_open_once() {
    let dir = tempfile::tempdir().unwrap();
    let first = open(dir.path());
    let second = Tephro::open(dir.path(), Box::new(HashEmbedder::new(256)), Config::default());
    assert!(second.err().unwrap().to_string().contains("already open"));
    drop(first);
    assert!(Tephro::open(dir.path(), Box::new(HashEmbedder::new(256)), Config::default()).is_ok());
}

#[test]
fn own_writes_land_in_the_snapshot_and_reopen_without_rereading() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = open(dir.path());
    m.remember(NewNote::new("Cabin", "A rainy week at the lake cabin.")).unwrap();
    m.remember(NewNote::new("Tea", "Green tea in the evening.")).unwrap();
    drop(m);
    let r = open(dir.path()).open_report().clone();
    assert_eq!((r.read, r.from_snapshot, r.from_index), (0, 2, 2), "{r:?}");
}

#[test]
fn mmap_slab_checkpoint_reopen_update_forget_and_corrupt_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = || Config { int8_threshold: 32, ..Config::default() };

    let mut ids = Vec::new();
    let expected_top_id = {
        let mut m = Tephro::open(dir.path(), Box::new(HashEmbedder::new(128)), cfg()).unwrap();
        for i in 0..50 {
            let id = m
                .remember(NewNote::new(
                    format!("Topic {i:02}"),
                    format!("Detailed notes about subject alpha{i} and protocol beacon{i}."),
                ))
                .unwrap()
                .id;
            ids.push(id);
        }
        assert!(m.stats().int8);
        m.checkpoint().unwrap();
        assert!(dir.path().join(".tephro").join("vecs.current").exists());
        m.recall("protocol beacon27", &Default::default()).items[0].id.clone()
    };

    // Reopen must hit the zero-copy mmap slab path and match recall bit-exact.
    {
        let mut m = Tephro::open(dir.path(), Box::new(HashEmbedder::new(128)), cfg()).unwrap();
        let rep = m.open_report();
        assert!(rep.from_mmap_slab, "expected zero-copy mmap reopen: {rep:?}");
        assert!(m.stats().mmap_bytes > 0);
        assert_eq!(m.recall("protocol beacon27", &Default::default()).items[0].id, expected_top_id);

        // Post-mmap remember (appends to tail) + forget + second checkpoint cleans up old slab on Windows.
        let extra = m.remember(NewNote::new("Zephyr", "Brand new note after mmap open.")).unwrap().id;
        m.forget(&ids[0]).unwrap();
        m.checkpoint().unwrap();
        assert_eq!(m.recall("Brand new note after mmap open", &Default::default()).items[0].id, extra);
        let slabs: Vec<_> = std::fs::read_dir(dir.path().join(".tephro"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("vecs-") && e.file_name().to_string_lossy().ends_with(".slab"))
            .collect();
        assert_eq!(slabs.len(), 1, "old slab should be cleaned up cleanly on checkpoint");
    }

    // Corrupting the active slab falls back cleanly to standard open without failing.
    let cur = std::fs::read_to_string(dir.path().join(".tephro").join("vecs.current")).unwrap();
    std::fs::write(dir.path().join(".tephro").join(cur.trim()), b"CORRUPTED").unwrap();
    let m3 = Tephro::open(dir.path(), Box::new(HashEmbedder::new(128)), cfg()).unwrap();
    assert!(!m3.open_report().from_mmap_slab);
    assert_eq!(m3.recall("protocol beacon27", &Default::default()).items[0].id, expected_top_id);
}
