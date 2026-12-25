//! Non-destructive vault & model diagnostics (`tephro doctor`).
//!
//! Verifies index health, marks/journal consistency (orphaned marks, dangling supersession
//! or contradiction references, stale `.tmp` artifacts in `.tephro/`, corrupt journal JSON),
//! and optional `SHA256SUMS.txt` model file integrity.

use std::path::Path;

use serde::Serialize;

use super::Tephro;
use crate::api::sha256_hex;

#[derive(Clone, Debug, Serialize)]
pub struct DoctorReport {
    pub ok: bool,
    pub live_notes: usize,
    pub current_notes: usize,
    pub superseded_notes: usize,
    pub contradicted_notes: usize,
    pub tombstones: usize,
    pub passages: usize,
    pub vector_bytes: usize,
    pub int8: bool,
    pub embedder: String,
    pub embedder_dim: usize,
    pub ember_cross: bool,
    pub neural_cross: Option<String>,
    pub journal_batches: usize,
    pub watermark_entries: usize,
    pub orphaned_marks: usize,
    pub dangling_refs: usize,
    pub stale_tmp_files: Vec<String>,
    pub verified_model_files: usize,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

impl Tephro {
    /// Inspect vault consistency, marks/journal health, and optional model `SHA256SUMS.txt` integrity.
    /// Read-only: never mutates notes, marks, or disk files.
    pub fn doctor(&self, model_dir: Option<&Path>) -> DoctorReport {
        let mut warnings = Vec::new();
        let mut errors = Vec::new();

        let mut live_notes = 0usize;
        let mut current_notes = 0usize;
        let mut superseded_notes = 0usize;
        let mut contradicted_notes = 0usize;
        let mut tombstones = 0usize;
        let mut dangling_refs = 0usize;

        for rec in &self.notes {
            if !rec.is_live() {
                tombstones += 1;
                continue;
            }
            live_notes += 1;
            if rec.is_live_current() {
                current_notes += 1;
            }
            if let Some(ref sup) = rec.note.superseded_by {
                superseded_notes += 1;
                if !self.by_id.contains_key(sup) {
                    dangling_refs += 1;
                    warnings.push(format!(
                        "note '{}' has superseded_by '{}' which does not exist in vault",
                        rec.note.id, sup
                    ));
                }
            }
            if !rec.note.contradicts.is_empty() {
                contradicted_notes += 1;
                for other in &rec.note.contradicts {
                    if !self.by_id.contains_key(other) {
                        dangling_refs += 1;
                        warnings.push(format!(
                            "note '{}' contradicts '{}' which does not exist in vault",
                            rec.note.id, other
                        ));
                    }
                }
            }
        }

        // Check for orphaned entries in marks.json referencing missing note IDs.
        let mut orphaned_marks = 0usize;
        for id in self.marks.keys() {
            if !self.by_id.contains_key(id) {
                orphaned_marks += 1;
            }
        }
        if orphaned_marks > 0 {
            warnings.push(format!(
                "marks.json contains {orphaned_marks} orphaned entr{} for deleted/missing note IDs",
                if orphaned_marks == 1 { "y" } else { "ies" }
            ));
        }

        // Check `.tephro/` on-disk hygiene: stale `.tmp` artifacts & consolidate journal readability.
        let mut stale_tmp_files = Vec::new();
        let mut journal_batches = self.consolidate_state.journal.len();
        let mut watermark_entries = self.consolidate_state.watermark.len();
        if let Some(dir) = self.vault_dir() {
            let tephro_dir = dir.join(".tephro");
            if let Ok(rd) = std::fs::read_dir(&tephro_dir) {
                for entry in rd.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.ends_with(".tmp") || name.ends_with(".part") {
                        stale_tmp_files.push(name);
                    }
                }
            }
            stale_tmp_files.sort();
            if !stale_tmp_files.is_empty() {
                warnings.push(format!(
                    "stale temporary artifact(s) in .tephro/: {}",
                    stale_tmp_files.join(", ")
                ));
            }
            let state_path = tephro_dir.join("consolidate_state.json");
            if state_path.exists() {
                match std::fs::read(&state_path)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<super::consolidate::ConsolidateState>(&b).ok())
                {
                    Some(st) => {
                        journal_batches = st.journal.len();
                        watermark_entries = st.watermark.len();
                    }
                    None => {
                        errors.push(format!(
                            "corrupt or unreadable {}",
                            state_path.display()
                        ));
                    }
                }
            }
        }

        // Verify optional model directory `SHA256SUMS.txt` when present.
        let mut verified_model_files = 0usize;
        if let Some(mdir) = model_dir {
            let sums_path = mdir.join("SHA256SUMS.txt");
            if sums_path.exists() {
                match std::fs::read_to_string(&sums_path) {
                    Ok(content) => {
                        for line in content.lines() {
                            let line = line.trim();
                            if line.is_empty() || line.starts_with('#') {
                                continue;
                            }
                            let mut parts = line.split_whitespace();
                            let Some(expected) = parts.next() else { continue };
                            let Some(fname) = parts.next() else { continue };
                            let fname = fname.trim_start_matches('*');
                            let target = mdir.join(fname);
                            if !target.exists() {
                                warnings.push(format!(
                                    "SHA256SUMS.txt lists missing file '{}'",
                                    target.display()
                                ));
                                continue;
                            }
                            match std::fs::read(&target) {
                                Ok(bytes) => {
                                    let actual = sha256_hex(&bytes);
                                    if actual.eq_ignore_ascii_case(expected) {
                                        verified_model_files += 1;
                                    } else {
                                        errors.push(format!(
                                            "SHA-256 mismatch for {}: expected {expected}, got {actual}",
                                            target.display()
                                        ));
                                    }
                                }
                                Err(e) => errors.push(format!("cannot read {}: {e}", target.display())),
                            }
                        }
                    }
                    Err(e) => errors.push(format!("cannot read {}: {e}", sums_path.display())),
                }
            }
        }

        let embedder = self.embedder.name().to_string();
        if embedder.contains("hash") {
            warnings.push("hashing fallback embedder active (no semantic embedding model loaded)".into());
        }

        DoctorReport {
            ok: errors.is_empty(),
            live_notes,
            current_notes,
            superseded_notes,
            contradicted_notes,
            tombstones,
            passages: self.vecs.len().saturating_sub(self.dead.count_ones()),
            vector_bytes: self.vecs.bytes(),
            int8: self.vecs.is_int8(),
            embedder,
            embedder_dim: self.embedder.dim(),
            ember_cross: self.ember_cross.is_some(),
            neural_cross: self.neural_cross.as_ref().map(|(nc, _, _)| nc.summary()),
            journal_batches,
            watermark_entries,
            orphaned_marks,
            dangling_refs,
            stale_tmp_files,
            verified_model_files,
            warnings,
            errors,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;
    use crate::{Config, NewNote};

    #[test]
    fn doctor_detects_stale_tmp_corrupt_journal_and_verifies_sha256sums() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Tephro::open(dir.path(), Box::new(HashEmbedder::new(128)), Config::default()).unwrap();
        m.remember(NewNote::new("Hello", "Body text")).unwrap();

        // Clean vault reports ok=true and 1 live note.
        let rep = m.doctor(None);
        assert!(rep.ok);
        assert_eq!(rep.live_notes, 1);
        assert!(rep.stale_tmp_files.is_empty());

        // Stale `.tmp` file produces a warning without breaking ok.
        let tmp_file = dir.path().join(".tephro").join("consolidate_state.json.tmp");
        std::fs::write(&tmp_file, b"leftover").unwrap();
        let rep2 = m.doctor(None);
        assert!(rep2.ok);
        assert_eq!(rep2.stale_tmp_files, vec!["consolidate_state.json.tmp"]);
        std::fs::remove_file(&tmp_file).unwrap();

        // Corrupt consolidate_state.json flags an error (ok=false).
        let state_file = dir.path().join(".tephro").join("consolidate_state.json");
        std::fs::write(&state_file, b"{not valid json").unwrap();
        let rep3 = m.doctor(None);
        assert!(!rep3.ok);
        assert!(!rep3.errors.is_empty());
        std::fs::remove_file(&state_file).unwrap();

        // Model SHA256SUMS verification passes on valid file and fails on tamper.
        let mdir = tempfile::tempdir().unwrap();
        let payload = b"tephro-model-bytes";
        std::fs::write(mdir.path().join("model.safetensors"), payload).unwrap();
        let digest = sha256_hex(payload);
        std::fs::write(
            mdir.path().join("SHA256SUMS.txt"),
            format!("{digest}  model.safetensors\n"),
        )
        .unwrap();
        let rep4 = m.doctor(Some(mdir.path()));
        assert!(rep4.ok);
        assert_eq!(rep4.verified_model_files, 1);

        std::fs::write(mdir.path().join("model.safetensors"), b"tampered").unwrap();
        let rep5 = m.doctor(Some(mdir.path()));
        assert!(!rep5.ok);
        assert!(rep5.errors.iter().any(|e| e.contains("SHA-256 mismatch")));
    }
}
