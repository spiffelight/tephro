//! An append-only keyed record log with in-place scrub.
//!
//! Record: kind (1 = live, 0 = scrubbed) · u32 key length · key · u32 payload length ·
//! payload. A new version of a key is appended and the old record is scrubbed where it
//! sits: its kind, key and payload bytes are zeroed, the lengths stay so the log remains
//! walkable. Nothing that was scrubbed can be read back from the file. A torn tail (a
//! record cut short by a crash) is ignored on load and cut off before the next append.
//! When dead bytes pass a threshold, `compact` rewrites the live records to a new file.

use std::collections::HashMap;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecordKind {
    Scrubbed = 0,
    Live = 1,
}

impl RecordKind {
    #[inline]
    fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::Scrubbed),
            1 => Some(Self::Live),
            _ => None,
        }
    }
}

pub struct RecordLog {
    path: PathBuf,
    magic: &'static [u8],
    file: Option<std::fs::File>,
    end: u64,
    /// key → (record offset, key length, payload length)
    live: HashMap<String, (u64, u32, u32)>,
    dead: u64,
    unsynced: bool,
}

fn rec_len(key_len: u32, payload_len: u32) -> u64 {
    9 + key_len as u64 + payload_len as u64
}

impl RecordLog {
    /// Open (or create) the log, returning it with every live payload by key.
    pub fn open(path: &Path, magic: &'static [u8]) -> Result<(Self, HashMap<String, Vec<u8>>)> {
        Self::open_inner(path, magic, false)
    }

    /// Open a derived cache log, resetting cleanly to an empty log if its magic header is
    /// truncated or corrupted (so a damaged derived cache never prevents opening a vault).
    pub fn open_or_reset(path: &Path, magic: &'static [u8]) -> Result<(Self, HashMap<String, Vec<u8>>)> {
        Self::open_inner(path, magic, true)
    }

    fn open_inner(path: &Path, magic: &'static [u8], reset_on_bad_magic: bool) -> Result<(Self, HashMap<String, Vec<u8>>)> {
        let bytes = std::fs::read(path).unwrap_or_default();
        let mut payloads = HashMap::new();
        let mut live = HashMap::new();
        let mut dead = 0u64;
        let mut i = magic.len();
        if !bytes.starts_with(magic) {
            if !bytes.is_empty() && !reset_on_bad_magic {
                bail!("{} is not a {:?} log", path.display(), String::from_utf8_lossy(magic));
            }
            if !bytes.is_empty() {
                eprintln!(
                    "tephro: resetting corrupt derived log {} (will rebuild automatically)",
                    path.display()
                );
            }
            let mut f = std::fs::File::create(path)?;
            f.write_all(magic)?;
            f.sync_all()?;
        } else {
            let u32_at = |idx: usize| -> Option<u32> {
                let end = idx.checked_add(4)?;
                Some(u32::from_le_bytes(bytes.get(idx..end)?.try_into().ok()?))
            };
            loop {
                let start = i;
                let Some(kind) = bytes.get(i).copied().and_then(RecordKind::from_byte) else { break };
                let Some(kl) = u32_at(i.saturating_add(1)) else { break };
                let Some(k0) = i.checked_add(5) else { break };
                let Some(k1) = k0.checked_add(kl as usize) else { break };
                let Some(key) = bytes.get(k0..k1) else { break };
                let Some(pl) = u32_at(k1) else { break };
                let Some(p0) = k1.checked_add(4) else { break };
                let Some(p1) = p0.checked_add(pl as usize) else { break };
                let Some(payload) = bytes.get(p0..p1) else { break };
                i = p1;
                match kind {
                    RecordKind::Live => {
                        let key = String::from_utf8_lossy(key).into_owned();
                        if let Some((_, okl, opl)) = live.insert(key.clone(), (start as u64, kl, pl)) {
                            dead += rec_len(okl, opl);
                        }
                        payloads.insert(key, payload.to_vec());
                    }
                    RecordKind::Scrubbed => {
                        dead += rec_len(kl, pl);
                    }
                }
            }
        }
        let end = i.max(magic.len()) as u64;
        let file = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
        if file.metadata()?.len() != end {
            file.set_len(end)?; // drop a torn tail
        }
        let me = Self { path: path.to_path_buf(), magic, file: Some(file), end, live, dead, unsynced: false };
        // A key superseded inside the file but not scrubbed (crash between append and
        // scrub) is found by the walk above: scrub it now (skipped when dead == 0).
        if me.dead > 0 {
            me.scrub_shadowed(&bytes)?;
        }
        Ok((me, payloads))
    }

    fn file_mut(&mut self) -> Result<&mut std::fs::File> {
        if self.file.is_none() {
            self.file = Some(std::fs::OpenOptions::new().read(true).write(true).open(&self.path)?);
        }
        Ok(self.file.as_mut().unwrap())
    }

    fn scrub_shadowed(&self, bytes: &[u8]) -> Result<()> {
        let mut i = self.magic.len();
        let Some(ref f0) = self.file else { return Ok(()) };
        let mut f = f0.try_clone()?;
        while (i as u64) < self.end {
            let Some(kind) = bytes.get(i).copied().and_then(RecordKind::from_byte) else { break };
            let Some(k0) = i.checked_add(5) else { break };
            let Some(kl_b) = bytes.get(i + 1..k0) else { break };
            let kl = u32::from_le_bytes(kl_b.try_into().unwrap());
            let Some(k1) = k0.checked_add(kl as usize) else { break };
            let Some(p0) = k1.checked_add(4) else { break };
            let Some(pl_b) = bytes.get(k1..p0) else { break };
            let pl = u32::from_le_bytes(pl_b.try_into().unwrap());
            let Some(next) = p0.checked_add(pl as usize) else { break };
            if kind == RecordKind::Live {
                let key = String::from_utf8_lossy(&bytes[k0..k1]);
                if self.live.get(key.as_ref()).is_some_and(|(off, _, _)| *off != i as u64) {
                    scrub_at(&mut f, i as u64, kl, pl)?;
                }
            }
            i = next;
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.live.len()
    }

    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.live.contains_key(key)
    }

    /// Fraction of the file taken by scrubbed or superseded records.
    pub fn dead_fraction(&self) -> f64 {
        self.dead as f64 / self.end.max(1) as f64
    }

    pub fn file_len(&self) -> u64 {
        self.end
    }

    /// Write or replace `key`. The previous version is scrubbed in place.
    pub fn put(&mut self, key: &str, payload: &[u8]) -> Result<()> {
        let mut rec = Vec::with_capacity(rec_len(key.len() as u32, payload.len() as u32) as usize);
        rec.push(RecordKind::Live as u8);
        rec.extend_from_slice(&(key.len() as u32).to_le_bytes());
        rec.extend_from_slice(key.as_bytes());
        rec.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        rec.extend_from_slice(payload);
        let at = self.end;
        let f = self.file_mut()?;
        f.seek(SeekFrom::Start(at))?;
        f.write_all(&rec)?;
        self.end += rec.len() as u64;
        if let Some((off, kl, pl)) = self.live.insert(key.to_string(), (at, key.len() as u32, payload.len() as u32)) {
            let f = self.file_mut()?;
            scrub_at(f, off, kl, pl)?;
            self.dead += rec_len(kl, pl);
        }
        self.unsynced = true;
        Ok(())
    }

    /// Write or replace many keys in a single contiguous write syscall, scrubbing any
    /// superseded records in place afterwards.
    pub fn put_batch<K: AsRef<str>, P: AsRef<[u8]>>(&mut self, items: &[(K, P)]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let total: usize = items
            .iter()
            .map(|(k, p)| rec_len(k.as_ref().len() as u32, p.as_ref().len() as u32) as usize)
            .sum();
        let mut buf = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(items.len());
        let mut cur = self.end;
        for (k, p) in items {
            let kb = k.as_ref().as_bytes();
            let pb = p.as_ref();
            offsets.push((cur, kb.len() as u32, pb.len() as u32));
            buf.push(RecordKind::Live as u8);
            buf.extend_from_slice(&(kb.len() as u32).to_le_bytes());
            buf.extend_from_slice(kb);
            buf.extend_from_slice(&(pb.len() as u32).to_le_bytes());
            buf.extend_from_slice(pb);
            cur += rec_len(kb.len() as u32, pb.len() as u32);
        }
        let start = self.end;
        let f = self.file_mut()?;
        f.seek(SeekFrom::Start(start))?;
        f.write_all(&buf)?;
        self.end = cur;
        for ((k, _), (at, kl, pl)) in items.iter().zip(offsets) {
            if let Some((off, okl, opl)) = self.live.insert(k.as_ref().to_string(), (at, kl, pl)) {
                let f = self.file_mut()?;
                scrub_at(f, off, okl, opl)?;
                self.dead += rec_len(okl, opl);
            }
        }
        self.unsynced = true;
        Ok(())
    }

    /// Remove `key`: its record is scrubbed in place, so neither key nor payload remains.
    pub fn remove(&mut self, key: &str) -> Result<bool> {
        let Some((off, kl, pl)) = self.live.remove(key) else { return Ok(false) };
        let f = self.file_mut()?;
        scrub_at(f, off, kl, pl)?;
        self.dead += rec_len(kl, pl);
        self.unsynced = true;
        Ok(true)
    }

    /// Make every write so far durable.
    pub fn flush(&mut self) -> Result<()> {
        if self.unsynced {
            self.file_mut()?.sync_data()?;
            self.unsynced = false;
        }
        Ok(())
    }

    /// Rewrite only live records into a fresh file when dead space passes `threshold`.
    /// Drops the active file handle before renaming so NTFS/Windows never hits sharing violations.
    pub fn compact_if(&mut self, threshold: f64, min_dead_bytes: u64) -> Result<bool> {
        if self.dead_fraction() < threshold || self.dead < min_dead_bytes {
            return Ok(false);
        }
        self.flush()?;
        let bytes = std::fs::read(&self.path)?;
        let mut keys: Vec<(&String, &(u64, u32, u32))> = self.live.iter().collect();
        keys.sort_by_key(|(_, v)| v.0);
        let mut out = self.magic.to_vec();
        let mut live = HashMap::new();
        for (k, (off, kl, pl)) in keys {
            let r = &bytes[*off as usize..(*off + rec_len(*kl, *pl)) as usize];
            live.insert(k.clone(), (out.len() as u64, *kl, *pl));
            out.extend_from_slice(r);
        }
        let tmp = self.path.with_extension("compact");
        {
            let mut t = std::fs::File::create(&tmp)?;
            t.write_all(&out)?;
            t.sync_all()?;
        }
        // Close our open write handle before renaming over `self.path` (required on Windows NTFS).
        self.file = None;
        let res = std::fs::rename(&tmp, &self.path);
        self.file = Some(std::fs::OpenOptions::new().read(true).write(true).open(&self.path)?);
        res?;
        self.end = out.len() as u64;
        self.live = live;
        self.dead = 0;
        self.unsynced = false;
        Ok(true)
    }
}

fn scrub_at(f: &mut std::fs::File, off: u64, kl: u32, pl: u32) -> Result<()> {
    f.seek(SeekFrom::Start(off))?;
    f.write_all(&[RecordKind::Scrubbed as u8])?;
    f.seek(SeekFrom::Start(off + 5))?;
    f.write_all(&vec![0; kl as usize])?;
    f.seek(SeekFrom::Start(off + 9 + kl as u64))?;
    f.write_all(&vec![0; pl as usize])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: &[u8] = b"TESTLOG1\n";

    fn contains(path: &Path, needle: &str) -> bool {
        String::from_utf8_lossy(&std::fs::read(path).unwrap()).contains(needle)
    }

    #[test]
    fn put_replace_remove_and_reload() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.log");
        let (mut log, live) = RecordLog::open(&p, M).unwrap();
        assert!(live.is_empty());
        log.put("a", b"first SECRET-A").unwrap();
        log.put("b", b"keep me").unwrap();
        log.put("a", b"second").unwrap();
        log.put("gone.md", b"SECRET-B").unwrap();
        log.remove("gone.md").unwrap();
        log.flush().unwrap();
        assert!(!contains(&p, "SECRET-A") && !contains(&p, "SECRET-B") && !contains(&p, "gone.md"));
        let (_, live) = RecordLog::open(&p, M).unwrap();
        assert_eq!(live.len(), 2);
        assert_eq!(live["a"], b"second");
        assert_eq!(live["b"], b"keep me");
    }

    #[test]
    fn torn_tail_is_dropped_and_appends_continue() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.log");
        let (mut log, _) = RecordLog::open(&p, M).unwrap();
        log.put("a", b"alpha").unwrap();
        drop(log);
        let mut f = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        f.write_all(&[1, 3, 0, 0, 0, b'b', b'a']).unwrap(); // half a record
        drop(f);
        let (mut log, live) = RecordLog::open(&p, M).unwrap();
        assert_eq!(live.len(), 1);
        log.put("c", b"gamma").unwrap();
        let (_, live) = RecordLog::open(&p, M).unwrap();
        assert_eq!((live.len(), live["c"].as_slice()), (2, b"gamma".as_slice()));
    }

    #[test]
    fn unscrubbed_shadow_from_a_crash_is_scrubbed_on_open() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.log");
        // Two live versions of "a" in the file, as if a crash hit between append and scrub.
        let rec = |k: &str, v: &[u8]| {
            let mut r = vec![1];
            r.extend_from_slice(&(k.len() as u32).to_le_bytes());
            r.extend_from_slice(k.as_bytes());
            r.extend_from_slice(&(v.len() as u32).to_le_bytes());
            r.extend_from_slice(v);
            r
        };
        let mut b = M.to_vec();
        b.extend(rec("a", b"OLD-SECRET"));
        b.extend(rec("a", b"new"));
        std::fs::write(&p, b).unwrap();
        let (_, live) = RecordLog::open(&p, M).unwrap();
        assert_eq!(live["a"], b"new");
        assert!(!contains(&p, "OLD-SECRET"));
    }

    #[test]
    fn compaction_keeps_live_records_only() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.log");
        let (mut log, _) = RecordLog::open(&p, M).unwrap();
        for i in 0..50 {
            log.put("k", format!("version {i} {}", "x".repeat(100)).as_bytes()).unwrap();
        }
        log.put("other", b"stay").unwrap();
        let before = log.file_len();
        assert!(log.compact_if(0.3, 0).unwrap());
        assert!(log.file_len() < before / 10);
        log.put("k", b"after compaction").unwrap();
        let (_, live) = RecordLog::open(&p, M).unwrap();
        assert_eq!(live["k"], b"after compaction");
        assert_eq!(live["other"], b"stay");
    }
}
