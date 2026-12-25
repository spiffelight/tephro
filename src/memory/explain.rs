//! Human- and machine-readable ranking explainability (`Tephro::explain`).
//!
//! Runs the exact production `explain_recall` pipeline and decomposes every candidate's
//! score into its 14 named feature contributions (`w_i * f_i`), matched BM25 query terms,
//! reranker `why` tags (`ember_cross`, `neural_cross`, etc.), and optional head-to-head
//! comparison against a competing note ID.

use serde::Serialize;

use super::types::{QueryOpts, Status};
use super::Tephro;
use crate::decision::{FEATURES, NF};
use crate::text;

#[derive(Clone, Debug, Serialize)]
pub struct FeatureContrib {
    pub name: &'static str,
    pub value: f32,
    pub weight: f32,
    pub contribution: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct FeatureDelta {
    pub name: &'static str,
    pub winner_contrib: f32,
    pub compared_contrib: f32,
    pub delta: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExplainItem {
    pub rank: usize,
    pub id: String,
    pub title: String,
    pub snippet: String,
    pub p: f32,
    pub raw_logit: f32,
    pub matched_terms: Vec<String>,
    pub why: Vec<String>,
    pub features: Vec<FeatureContrib>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub contradicts: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExplainComparison {
    pub winner_id: String,
    pub compared_id: String,
    pub compared_rank: Option<usize>,
    pub logit_gap: f32,
    pub top_deltas: Vec<FeatureDelta>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExplainReport {
    pub query: String,
    pub status: Status,
    pub none_p: f32,
    pub margin: f32,
    pub timing_us: u64,
    pub pool_size: usize,
    pub embedder: String,
    pub ember_cross: bool,
    pub neural_cross: Option<String>,
    pub items: Vec<ExplainItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comparison: Option<ExplainComparison>,
}

impl Tephro {
    /// Explain how `query` ranked the top `opts.k` memories, optionally comparing Rank #1
    /// against `compare_id` (even if `compare_id` ranked outside `k`).
    pub fn explain(&self, query: &str, opts: &QueryOpts, compare_id: Option<&str>) -> ExplainReport {
        let ex = self.explain_recall(query, opts);
        let qwords = text::words(query);
        let weights = self.cfg.params.w;

        let build_item = |rank: usize, c: &super::types::Candidate| -> ExplainItem {
            let mut features = Vec::with_capacity(NF);
            let mut raw_logit = 0.0f32;
            for i in 0..NF {
                let value = c.feats[i];
                let weight = weights[i];
                let contribution = value * weight;
                raw_logit += contribution;
                if value.abs() > 1e-6 || contribution.abs() > 1e-6 {
                    features.push(FeatureContrib {
                        name: FEATURES[i],
                        value: (value * 10_000.0).round() / 10_000.0,
                        weight: (weight * 10_000.0).round() / 10_000.0,
                        contribution: (contribution * 10_000.0).round() / 10_000.0,
                    });
                }
            }
            features.sort_by(|a, b| b.contribution.abs().total_cmp(&a.contribution.abs()));

            let mut matched_terms = Vec::new();
            for w in &qwords {
                if self.bm25.contains(w, c.best_row) && !matched_terms.contains(w) {
                    matched_terms.push(w.clone());
                }
            }
            let n = &self.notes[c.idx as usize].note;
            let snippet = self
                .snips
                .get(c.best_row as usize)
                .map(|s| s.to_string())
                .unwrap_or_else(|| text::snippet(&n.body, 200));

            ExplainItem {
                rank,
                id: c.id.clone(),
                title: n.title.clone(),
                snippet,
                p: c.p,
                raw_logit: (raw_logit * 10_000.0).round() / 10_000.0,
                matched_terms,
                why: c.why.clone(),
                features,
                superseded_by: n.superseded_by.clone(),
                contradicts: n.contradicts.clone(),
            }
        };

        let k = opts.k.max(1);
        let items: Vec<ExplainItem> = ex
            .candidates
            .iter()
            .take(k)
            .enumerate()
            .map(|(i, c)| build_item(i + 1, c))
            .collect();

        let comparison = compare_id.and_then(|cid| {
            let winner = ex.candidates.first()?;
            let found = ex.candidates.iter().enumerate().find(|(_, c)| c.id == cid);
            let (comp_rank, comp_feats) = match found {
                Some((idx, c)) => (Some(idx + 1), c.feats),
                None => (None, [0.0f32; NF]),
            };
            let mut deltas = Vec::with_capacity(NF);
            let mut logit_gap = 0.0f32;
            for i in 0..NF {
                let wc = winner.feats[i] * weights[i];
                let cc = comp_feats[i] * weights[i];
                let delta = wc - cc;
                logit_gap += delta;
                if delta.abs() > 1e-4 {
                    deltas.push(FeatureDelta {
                        name: FEATURES[i],
                        winner_contrib: (wc * 10_000.0).round() / 10_000.0,
                        compared_contrib: (cc * 10_000.0).round() / 10_000.0,
                        delta: (delta * 10_000.0).round() / 10_000.0,
                    });
                }
            }
            deltas.sort_by(|a, b| b.delta.abs().total_cmp(&a.delta.abs()));
            deltas.truncate(6);
            Some(ExplainComparison {
                winner_id: winner.id.clone(),
                compared_id: cid.to_string(),
                compared_rank: comp_rank,
                logit_gap: (logit_gap * 10_000.0).round() / 10_000.0,
                top_deltas: deltas,
            })
        });

        ExplainReport {
            query: query.to_string(),
            status: ex.recall.status,
            none_p: ex.none_p,
            margin: ex.recall.margin,
            timing_us: ex.recall.timing_us,
            pool_size: ex.candidates.len(),
            embedder: self.embedder.name().to_string(),
            ember_cross: self.ember_cross.is_some(),
            neural_cross: self.neural_cross.as_ref().map(|(nc, _, _)| nc.summary()),
            items,
            comparison,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;
    use crate::{Config, NewNote};

    #[test]
    fn explain_returns_feature_contributions_terms_and_comparison_deltas() {
        let mut m = Tephro::new(Box::new(HashEmbedder::new(128)), Config::default());
        let id_a = m
            .remember(NewNote::new("Auth Token", "Verify JWT signature using Ed25519 public keys."))
            .unwrap()
            .id;
        let id_b = m
            .remember(NewNote::new("Garden", "Plant basil and rosemary in warm spring soil."))
            .unwrap()
            .id;

        let rep = m.explain("verify JWT signature Ed25519", &QueryOpts::default(), Some(&id_b));
        assert!(!rep.items.is_empty());
        assert_eq!(rep.items[0].id, id_a);
        assert!(rep.items[0].matched_terms.iter().any(|t| t == "jwt" || t == "signature"));
        assert!(!rep.items[0].features.is_empty());

        let cmp = rep.comparison.expect("comparison present");
        assert_eq!(cmp.winner_id, id_a);
        assert_eq!(cmp.compared_id, id_b);
        assert!(cmp.logit_gap > 0.0);
        assert!(!cmp.top_deltas.is_empty());
    }
}
