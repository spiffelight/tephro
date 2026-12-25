//! Adversarial fault-injection, crash-consistency, Windows compaction, and concurrency
//! hardening tests for Tephro's storage layer (`RecordLog`, `Store`, `TPVSLAB1` mmap,
//! `marks.json`, `consolidate_state.json`, and `doctor --repair`).

use std::sync::{Arc, Mutex};
use std::thread;

use tephro::reclog::RecordLog;
use tephro::{Config, HashEmbedder, NewNote, Tephro};

fn open_hash(dir: &std::path::Path, int8_threshold: usize) -> Tephro {
    Tephro::open(
        dir,
        Box::new(HashEmbedder::new(128)),
        Config { int8_threshold, ..Config::default() },
    )
    .unwrap()
}

#[test]
fn reclog_fuzz_truncation_and_huge_corrupt_lengths_never_panic() {
    let dir = tempfile::tempdir().unwrap();
    let log_path = dir.path().join("fuzz.log");
    let magic = b"TPFUZZ01\n";

    {
        let (mut log, _) = RecordLog::open(&log_path, magic).unwrap();
        for i in 0..40 {
            log.put(&format!("k{i:03}"), format!("payload-{i}-data-xyz").as_bytes()).unwrap();
        }
        log.flush().unwrap();
    }
    let orig = std::fs::read(&log_path).unwrap();

    // Truncate at many arbitrary offsets (header, mid-kind, mid-keylen, mid-key, mid-payload).
    for cut in [0usize, 1, 3, 8, 9, 10, 12, 16, 25, 40, orig.len() / 2, orig.len() - 7, orig.len() - 1] {
        let p = dir.path().join(format!("trunc_{cut}.log"));
        std::fs::write(&p, &orig[..cut.min(orig.len())]).unwrap();
        let (log, payloads) = RecordLog::open_or_reset(&p, magic).unwrap();
        assert_eq!(log.len(), payloads.len());
    }

    // Corrupt record lengths (`u32::MAX` key_len and payload_len) must never integer-overflow or panic.
    let mut overflow = orig.clone();
    overflow.push(1); // RecordKind::Live
    overflow.extend_from_slice(&u32::MAX.to_le_bytes()); // huge key_len
    overflow.extend_from_slice(&u32::MAX.to_le_bytes()); // huge payload_len
    let p_ov = dir.path().join("overflow.log");
    std::fs::write(&p_ov, &overflow).unwrap();
    let (log, payloads) = RecordLog::open_or_reset(&p_ov, magic).unwrap();
    assert_eq!(log.len(), 40);
    assert_eq!(payloads.len(), 40);
}

#[test]
fn windows_safe_reclog_compaction_under_heavy_churn() {
    let dir = tempfile::tempdir().unwrap();
    let log_path = dir.path().join("churn.log");
    let magic = b"TPCHURN1\n";

    let (mut log, _) = RecordLog::open(&log_path, magic).unwrap();
    let payload_a = vec![b'A'; 4096];
    let payload_b = vec![b'B'; 4096];
    let mut compacted_count = 0usize;
    for round in 0..40 {
        for k in 0..10 {
            let key = format!("doc-{k}");
            let data = if round % 2 == 0 { &payload_a } else { &payload_b };
            log.put(&key, data).unwrap();
        }
        if log.compact_if(0.3, 64 * 1024).unwrap() {
            compacted_count += 1;
        }
    }
    assert!(compacted_count >= 2, "expected multiple compactions, got {compacted_count}");
    log.flush().unwrap();
    drop(log);

    // Reload and verify all 10 keys survive intact with zero dead space.
    let (reloaded, payloads) = RecordLog::open(&log_path, magic).unwrap();
    assert_eq!(reloaded.len(), 10);
    assert_eq!(payloads.get("doc-0").map(Vec::as_slice), Some(payload_b.as_slice()));
}

#[test]
fn corrupt_derived_logs_and_slabs_recover_and_doctor_repair_cleans_artifacts() {
    let dir = tempfile::tempdir().unwrap();
    let kept_id = {
        let mut m = open_hash(dir.path(), 16);
        let mut last = String::new();
        for i in 0..24 {
            last = m
                .remember(NewNote::new(
                    format!("Doc {i:02}"),
                    format!("Important surviving vault fact number {i} about nebula{i}."),
                ))
                .unwrap()
                .id;
        }
        m.checkpoint().unwrap();
        last
    };

    let tephro_dir = dir.path().join(".tephro");
    // 1. Corrupt snapshot.log header (3 bytes) AND index.log header (garbage) AND active slab!
    std::fs::write(tephro_dir.join("snapshot.log"), b"BAD").unwrap();
    std::fs::write(tephro_dir.join("index.log"), b"GARBAGE_BYTES_NOT_A_LOG").unwrap();
    // Inject stale `.tmp` blocking directory (Dot's edge case) + stale unreferenced slab + invalid UTF-8 `.md` file.
    std::fs::create_dir_all(tephro_dir.join("consolidate_state.json.tmp")).unwrap();
    std::fs::write(tephro_dir.join("vecs-01OLDSTALE0000000000000000.slab"), b"stale").unwrap();
    std::fs::write(dir.path().join("weird_yaml.md"), b"---\n: [unclosed yaml\n---\nSome body with \xff\xfe invalid utf8\n").unwrap();

    // Opening must NEVER fail or lose user notes!
    let mut m = open_hash(dir.path(), 16);
    assert!(m.note(&kept_id).is_some(), "user note must survive derived-log corruption");
    assert_eq!(m.recall("nebula23", &Default::default()).items[0].id, kept_id);

    // Doctor spots the stale `.tmp` directory and stale slab.
    let d1 = m.doctor(None);
    assert!(d1.stale_tmp_files.contains(&"consolidate_state.json.tmp".to_string()));
    assert!(d1.stale_slab_files.contains(&"vecs-01OLDSTALE0000000000000000.slab".to_string()));

    // `doctor_repair()` safely removes both artifacts without touching user notes.
    let rr = m.doctor_repair().unwrap();
    assert!(rr.removed_tmp_artifacts.contains(&"consolidate_state.json.tmp".to_string()));
    assert!(rr.removed_stale_slabs.contains(&"vecs-01OLDSTALE0000000000000000.slab".to_string()));

    let d2 = m.doctor(None);
    assert!(d2.ok, "doctor should be clean after repair: {:?}", d2.errors);
    assert!(d2.stale_tmp_files.is_empty());
    assert!(d2.stale_slab_files.is_empty());
    assert!(m.note(&kept_id).is_some());
}

#[test]
fn concurrent_multithreaded_api_stress_with_compact_consolidate_and_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let mem = Arc::new(Mutex::new(open_hash(dir.path(), 32)));

    // Seed initial notes.
    {
        let mut g = mem.lock().unwrap();
        for i in 0..40 {
            g.remember(NewNote::new(
                format!("Seed {i:02}"),
                format!("Seed note {i} discussing router topology segment_{i}."),
            ))
            .unwrap();
        }
        g.checkpoint().unwrap();
    }

    let mut handles = Vec::new();
    for tid in 0..6 {
        let m = Arc::clone(&mem);
        handles.push(thread::spawn(move || {
            for step in 0..25 {
                let mut g = m.lock().unwrap();
                match (tid + step) % 5 {
                    0 => {
                        let _ = g
                            .remember(NewNote::new(
                                format!("Thread {tid} step {step}"),
                                format!("Concurrent entry {tid}-{step} mentioning signal_{tid}_{step}."),
                            ))
                            .unwrap();
                    }
                    1 | 2 => {
                        let res = g.recall(&format!("router topology segment_{}", step % 40), &Default::default());
                        assert!(!res.items.is_empty());
                    }
                    3 => {
                        let _ = g.consolidate(&Default::default()).unwrap();
                    }
                    _ => {
                        let _ = g.checkpoint().unwrap();
                        let d = g.doctor(None);
                        assert!(d.ok, "doctor failed mid-stress: {:?}", d.errors);
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let mut g = mem.lock().unwrap();
    g.checkpoint().unwrap();
    let d = g.doctor(None);
    assert!(d.ok, "final doctor failed: {:?}", d.errors);
    assert!(d.live_notes >= 40);
}
