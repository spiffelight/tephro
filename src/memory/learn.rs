use std::collections::{HashMap, HashSet};

use anyhow::{bail, Result};
use chrono::{DateTime, Utc};

use super::types::{Candidate, Feedback, QueryOpts, RefitReport};
use super::{Tephro, STOPWORDS};
use crate::decision::{self, Example, NF, NN};
use crate::store::{FeedbackRow, ParamsFile, Shown};

#[derive(Default)]
pub(super) struct Session {
    pub turn: u64,
    pub touched: HashMap<u32, u64>,
    pub rejected: HashSet<u32>,
}

/// What a recall showed, kept briefly so `feedback` can log it.
pub(super) struct Pending {
    pub conv: Option<String>,
    pub at: DateTime<Utc>,
    pub shown: Vec<Shown>,
    pub g: Vec<f32>,
    pub none_p: f32,
    /// The query's rarest words, kept in memory only, for alias learning on correction.
    pub terms: Vec<String>,
}

pub(super) const PENDING_MAX: usize = 1000;

impl Tephro {
    pub(super) fn remember_pending(&self, turn_id: &str, opts: &QueryOpts, cands: &[Candidate], g: &[f32; NN], none_p: f32) {
        let shown = cands
            .iter()
            .enumerate()
            .map(|(i, c)| Shown { id: c.id.clone(), rank: i as u32, p: c.p, feats: c.feats.to_vec() })
            .collect();
        let mut guard = self.pending.lock().unwrap();
        let (order, map) = &mut *guard;
        order.push(turn_id.to_string());
        map.insert(
            turn_id.to_string(),
            Pending {
                conv: opts.conv.clone(),
                at: opts.now.unwrap_or_else(|| (self.clock)()),
                shown,
                g: g.to_vec(),
                none_p,
                terms: Vec::new(),
            },
        );
        while order.len() > PENDING_MAX {
            let old = order.remove(0);
            map.remove(&old);
        }
    }

    /// Remember a turn's rarest query words (≥ 3 letters, known to BM25, top 3 by IDF).
    pub(super) fn set_pending_terms(&self, turn_id: &str, words: &[String]) {
        let mut uniq: Vec<&String> = words
            .iter()
            .filter(|w| w.chars().count() >= 3 && w.chars().any(char::is_alphabetic) && !STOPWORDS.contains(&w.as_str()))
            .collect();
        uniq.sort();
        uniq.dedup();
        let mut scored: Vec<(f32, &String)> =
            uniq.into_iter().map(|w| (if self.bm25.df(w) == 0 { f32::MAX } else { self.bm25.idf(w) }, w)).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let terms: Vec<String> = scored.into_iter().take(3).map(|(_, w)| w.clone()).collect();
        if let Some(p) = self.pending.lock().unwrap().1.get_mut(turn_id) {
            p.terms = terms;
        }
    }

    fn learn_alias(&mut self, turn_id: &str, p: &Pending, note: &str) -> Result<Vec<String>> {
        let (Some(store), Some(&idx)) = (self.backend.store(), self.by_id.get(note)) else { return Ok(Vec::new()) };
        if p.shown.first().is_some_and(|s| s.id == note) {
            return Ok(Vec::new());
        }
        let rows = self.notes[idx as usize].rows.clone();
        let now = (self.clock)();
        let max_df = ((self.vecs.len() as f32 * self.cfg.alias_max_df_frac) as usize).max(3);
        let mut learned = Vec::new();
        for term in &p.terms {
            if rows.iter().any(|r| self.bm25.contains(term, *r)) {
                continue;
            }
            store.add_alias_evidence(&crate::store::AliasEvidence {
                term: term.clone(),
                note: note.to_string(),
                turn: turn_id.to_string(),
                conv: p.conv.clone(),
                at: now,
            })?;
            let ev: Vec<_> = store.alias_evidence().into_iter().filter(|e| &e.term == term && e.note == note).collect();
            let convs: HashSet<String> = ev.iter().map(|e| e.conv.clone().unwrap_or_else(|| e.turn.clone())).collect();
            let df = self.bm25.df(term);
            let mut all = store.learned_aliases();
            let known = all.iter().any(|a| &a.term == term && a.note == note);
            if !known && convs.len() >= self.cfg.alias_min_corrections && df <= max_df {
                all.push(crate::store::LearnedAlias { term: term.clone(), note: note.to_string(), learned_at: now, last_used: now });
                store.save_learned_aliases(&all)?;
                self.alias.add(term, idx);
                self.alias.build();
                learned.push(term.clone());
            }
        }
        Ok(learned)
    }

    /// Load learned aliases and ACT-R access history from the feedback log at open.
    pub(super) fn load_learned_aliases(&mut self) -> Result<()> {
        let Some(store) = self.backend.store() else { return Ok(()) };
        let now = (self.clock)();
        let all = store.learned_aliases();
        let ttl = chrono::Duration::days(self.cfg.alias_ttl_days);
        let keep: Vec<_> = all.iter().filter(|a| now - a.last_used <= ttl && self.by_id.contains_key(&a.note)).cloned().collect();
        if keep.len() != all.len() {
            store.save_learned_aliases(&keep)?;
        }
        for a in &keep {
            let idx = self.by_id[&a.note];
            self.alias.add(&a.term, idx);
        }
        if !keep.is_empty() {
            self.alias.build();
        }
        // Replay feedback usage counts for ACT-R base-level activation (`forget` scrubs
        // feedback.jsonl rows via `store.purge`, so lineage stays provably clean).
        for row in store.feedback() {
            for id in row.used.iter().chain(row.correct.iter()) {
                if let Some(&idx) = self.by_id.get(id) {
                    let rec = &mut self.notes[idx as usize];
                    rec.uses = rec.uses.saturating_add(1);
                    rec.last_used = Some(rec.last_used.map_or(row.at, |prev| prev.max(row.at)));
                }
            }
        }
        Ok(())
    }

    fn touch_learned(&self, p: &Pending, used: &[String]) -> Result<()> {
        let Some(store) = self.backend.store() else { return Ok(()) };
        let mut all = store.learned_aliases();
        let now = (self.clock)();
        let mut changed = false;
        for a in all.iter_mut() {
            if used.contains(&a.note) && p.terms.iter().any(|t| t == &a.term) {
                a.last_used = now;
                changed = true;
            }
        }
        if changed {
            store.save_learned_aliases(&all)?;
        }
        Ok(())
    }

    /// Record which memories the reply used, for session recency and ACT-R activation.
    pub fn after_turn(&mut self, conv: &str, used_ids: &[String]) {
        let now = (self.clock)();
        let idxs: Vec<u32> = used_ids.iter().filter_map(|id| self.by_id.get(id).copied()).collect();
        let s = self.sessions.entry(conv.to_string()).or_default();
        s.turn += 1;
        for i in idxs {
            s.touched.insert(i, s.turn);
            let rec = &mut self.notes[i as usize];
            rec.uses = rec.uses.saturating_add(1);
            rec.last_used = Some(now);
        }
    }

    /// Feedback on one recall turn. Rejected memories are hidden for the rest of that
    /// conversation; used ones count as in context and boost ACT-R base-level activation;
    /// the turn is logged (ids and numbers only) for `refit`.
    pub fn feedback(&mut self, turn_id: &str, fb: Feedback) -> Result<()> {
        let pending = self.pending.lock().unwrap().1.remove(turn_id);
        let Some(p) = pending else { bail!("unknown or expired turn {turn_id}") };
        let used_idxs: Vec<u32> = fb.used.iter().chain(fb.correct.iter()).filter_map(|id| self.by_id.get(id).copied()).collect();
        for &i in &used_idxs {
            let rec = &mut self.notes[i as usize];
            rec.uses = rec.uses.saturating_add(1);
            rec.last_used = Some(p.at);
        }
        if let Some(conv) = &p.conv {
            let rejected: Vec<u32> = fb.rejected.iter().filter_map(|id| self.by_id.get(id).copied()).collect();
            let s = self.sessions.entry(conv.clone()).or_default();
            for i in used_idxs {
                s.touched.insert(i, s.turn);
            }
            s.rejected.extend(rejected);
        }
        if let Some(c) = fb.correct.clone() {
            self.learn_alias(turn_id, &p, &c)?;
        }
        let used: Vec<String> = fb.used.iter().chain(fb.correct.iter()).cloned().collect();
        self.touch_learned(&p, &used)?;
        if let Some(store) = self.backend.store() {
            store.append_feedback(&FeedbackRow {
                turn_id: turn_id.to_string(),
                at: p.at,
                conv: p.conv,
                shown: p.shown,
                g: p.g,
                none_p: p.none_p,
                propensity: 1.0,
                used: fb.used,
                rejected: fb.rejected,
                correct: fb.correct,
                correct_none: fb.correct_none,
            })?;
        }
        Ok(())
    }

    /// Refit the decision from the feedback log: L2 shrinkage toward the current
    /// parameters, scaled by 1/N, adopted only if it beats them on the newest 20% of
    /// turns beyond its bootstrap interval. Also computes a split-conformal nonconformity
    /// quantile (`alpha = 0.10`) on the held-out split for finite-sample abstention control.
    pub fn refit(&mut self, min_labels: usize) -> Result<RefitReport> {
        let Some(store) = self.backend.store() else { bail!("refit needs a vault") };
        let rows = store.feedback();
        let mut examples: Vec<(DateTime<Utc>, Example)> = Vec::new();
        for r in &rows {
            let feats: Vec<[f32; NF]> = r.shown.iter().filter_map(|s| decision::unpack_feats(&s.feats)).collect();
            let Ok(g) = <[f32; NN]>::try_from(r.g.clone()) else { continue };
            let gold = if r.correct_none {
                Some(None)
            } else if let Some(c) = r.correct.as_ref().or(r.used.first()) {
                r.shown.iter().position(|s| &s.id == c).map(Some)
            } else {
                None
            };
            if let Some(gold) = gold {
                examples.push((r.at, Example { feats, g, gold }));
            }
        }
        examples.sort_by_key(|e| e.0);
        let prior = self.cfg.params.clone();
        let n = examples.len();
        let mut report = RefitReport {
            labels: n,
            adopted: false,
            reason: String::new(),
            prior_test_loss: f32::NAN,
            fitted_test_loss: f32::NAN,
            gain_ci: (f32::NAN, f32::NAN),
            conformal_q: None,
            version: self.params_version,
        };
        if n < min_labels {
            report.reason = format!("{n} labelled turns; need at least {min_labels}");
            return Ok(report);
        }
        let split = n * 4 / 5;
        let train: Vec<Example> = examples[..split].iter().map(|e| e.1.clone()).collect();
        let test: Vec<Example> = examples[split..].iter().map(|e| e.1.clone()).collect();
        let l2 = 0.05 * 50.0 / split.max(1) as f32;
        let fitted = decision::fit(&train, &prior, 400, 0.05, l2);
        let (gain, lo, hi) = decision::bootstrap_gain(&test, &prior, &fitted, 1000);
        report.prior_test_loss = decision::nll(&test, &prior);
        report.fitted_test_loss = decision::nll(&test, &fitted);
        report.gain_ci = (lo, hi);
        if gain > 0.0 && lo > 0.0 {
            let cq = decision::calibrate_conformal(&test, &fitted, 0.10);
            let all: Vec<Example> = examples.iter().map(|e| e.1.clone()).collect();
            let mut final_fit = decision::fit(&all, &prior, 400, 0.05, 0.05 * 50.0 / n as f32);
            final_fit.conformal_q = cq;
            self.params_version += 1;
            store.save_params(&ParamsFile {
                version: self.params_version,
                params: final_fit.clone(),
                fitted_at: Some((self.clock)()),
                n_labels: n,
                stale: false,
                note: format!("adopted: held-out log-loss gain {gain:.4} (95% CI {lo:.4}..{hi:.4}), conformal_q={cq:?}"),
            })?;
            self.cfg.maxsim_weight = final_fit.w[12];
            self.cfg.speaker_weight = final_fit.w[13];
            self.cfg.params = final_fit;
            report.adopted = true;
            report.conformal_q = cq;
            report.version = self.params_version;
            report.reason = "beat the current parameters on the newest 20% beyond the bootstrap interval".into();
        } else {
            report.reason = format!("kept current parameters: gain {gain:.4}, 95% CI {lo:.4}..{hi:.4}");
        }
        Ok(report)
    }
}
