use serde::{Deserialize, Serialize};

/// Per-candidate features. All are signals; none is a hard filter.
pub const FEATURES: [&str; NF] = [
    "cosine",
    "cosine_z",
    "bm25_norm",
    "alias_hit",
    "time_overlap",
    "session_recency",
    "superseded",
    "vec_rank_inv",
    "bm25_rank_inv",
    "low_trust_source",
    "note_recency",
    "log_passages",
    "maxsim_rel",
    "speaker_rel",
];
pub const NF: usize = 14;
const LEGACY_NF: usize = 12;
pub const DEFAULT_MAXSIM_W: f32 = 2.0;
pub const DEFAULT_SPEAKER_W: f32 = 1.6;

/// Turn-level features that score the NONE option.
pub const NONE_FEATURES: [&str; NN] = ["best_cosine_z", "best_bm25_log", "any_alias"];
pub const NN: usize = 3;

fn deserialize_w<'de, D: serde::Deserializer<'de>>(d: D) -> Result<[f32; NF], D::Error> {
    let v: Vec<f32> = Vec::deserialize(d)?;
    if v.len() == NF {
        Ok(v.try_into().unwrap())
    } else if v.len() == LEGACY_NF {
        let mut out = [0.0f32; NF];
        out[..LEGACY_NF].copy_from_slice(&v);
        out[12] = DEFAULT_MAXSIM_W;
        out[13] = DEFAULT_SPEAKER_W;
        Ok(out)
    } else {
        Err(serde::de::Error::custom(format!("expected {NF} (or legacy {LEGACY_NF}) feature weights, got {}", v.len())))
    }
}

/// Unpack a stored feature vector (`NF=14` or legacy `NF=12` zero-padded) for `refit`.
pub fn unpack_feats(raw: &[f32]) -> Option<[f32; NF]> {
    if raw.len() == NF {
        raw.try_into().ok()
    } else if raw.len() == LEGACY_NF {
        let mut out = [0.0f32; NF];
        out[..LEGACY_NF].copy_from_slice(raw);
        Some(out)
    } else {
        None
    }
}

/// The decision layer: a softmax over the candidates plus NONE, optionally paired with a
/// split-conformal nonconformity quantile `conformal_q` for finite-sample abstention and
/// dynamic shortlist sizing.
/// s_i = w·f_i, s_none = none_bias + v·g, p = softmax(s).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionParams {
    #[serde(deserialize_with = "deserialize_w")]
    pub w: [f32; NF],
    pub none_bias: f32,
    pub v: [f32; NN],
    /// `confident` when the top candidate reaches this probability.
    pub confident: f32,
    /// `ambiguous` when the top 2–5 candidates together reach this probability.
    pub ambiguous_mass: f32,
    /// `resolve` emits an inject block only when P(NONE) is below this.
    #[serde(default = "default_tau")]
    pub inject_tau: f32,
    /// Split-conformal `(1 - alpha)` quantile of `1 - p_gold` on the held-out calibration
    /// time split (`None` until calibrated via `refit`). When present, prediction sets
    /// `{i : p_i >= 1 - conformal_q}` have finite-sample `(1 - alpha)` marginal coverage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conformal_q: Option<f32>,
}

fn default_tau() -> f32 {
    0.5
}

impl Default for DecisionParams {
    fn default() -> Self {
        Self {
            w: [
                3.0,
                0.6,
                1.5,
                1.2,
                0.6,
                0.8,
                -3.0,
                0.6,
                0.4,
                -0.2,
                1.0,
                -0.5,
                DEFAULT_MAXSIM_W,
                DEFAULT_SPEAKER_W,
            ],
            none_bias: 4.0,
            v: [-0.35, -0.25, -0.8],
            confident: 0.8,
            ambiguous_mass: 0.6,
            inject_tau: 0.5,
            conformal_q: None,
        }
    }
}

impl DecisionParams {
    fn score(&self, f: &[f32; NF]) -> f32 {
        self.w.iter().zip(f).map(|(a, b)| a * b).sum()
    }

    fn none_score(&self, g: &[f32; NN]) -> f32 {
        self.none_bias + self.v.iter().zip(g).map(|(a, b)| a * b).sum::<f32>()
    }

    /// Probabilities for each candidate, and for NONE.
    pub fn probabilities(&self, feats: &[[f32; NF]], g: &[f32; NN]) -> (Vec<f32>, f32) {
        let mut s: Vec<f32> = feats.iter().map(|f| self.score(f)).collect();
        s.push(self.none_score(g));
        let max = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = s.iter().map(|x| (x - max).exp()).collect();
        let z: f32 = exp.iter().sum();
        let mut p: Vec<f32> = exp.iter().map(|x| x / z).collect();
        let none = p.pop().unwrap_or(1.0);
        (p, none)
    }

    /// When calibrated via split conformal prediction (`conformal_q` is `Some`), returns
    /// `(included_candidate_count_in_sorted_probs, includes_none)` for `probs` sorted
    /// highest-first.
    pub fn conformal_set(&self, sorted_probs: &[f32], none_p: f32) -> Option<(usize, bool)> {
        let q = self.conformal_q?;
        let tau = (1.0 - q).clamp(0.01, 0.99);
        let count = sorted_probs.iter().take_while(|&&p| p >= tau).count();
        Some((count, none_p >= tau))
    }
}

/// One labelled turn for fitting: the candidate features and which one was meant.
#[derive(Clone, Debug)]
pub struct Example {
    pub feats: Vec<[f32; NF]>,
    pub g: [f32; NN],
    /// Index into `feats`, or `None` when nothing was meant.
    pub gold: Option<usize>,
}

/// Split-conformal finite-sample `(1 - alpha)` quantile of nonconformity `s = 1 - p_gold`
/// on held-out calibration turns (Sadinle et al., 2019; Angelopoulos & Bates, 2021).
pub fn calibrate_conformal(cal: &[Example], p: &DecisionParams, alpha: f32) -> Option<f32> {
    if cal.len() < 8 {
        return None;
    }
    let mut scores: Vec<f32> = cal
        .iter()
        .map(|ex| {
            let (probs, pnone) = p.probabilities(&ex.feats, &ex.g);
            let pg = match ex.gold {
                Some(i) => probs.get(i).copied().unwrap_or(0.0),
                None => pnone,
            };
            (1.0 - pg).clamp(0.0, 1.0)
        })
        .collect();
    scores.sort_by(f32::total_cmp);
    let n = scores.len();
    let rank = (((n + 1) as f32 * (1.0 - alpha)).ceil() as usize).saturating_sub(1);
    scores.get(rank).copied()
}

/// Fit the parameters by full-batch gradient descent on the listwise log-likelihood,
/// with L2 regularization towards the starting point. Thresholds are left unchanged.
pub fn fit(examples: &[Example], init: &DecisionParams, epochs: usize, lr: f32, l2: f32) -> DecisionParams {
    let mut p = init.clone();
    if examples.is_empty() {
        return p;
    }
    let n = examples.len() as f32;
    for _ in 0..epochs {
        let mut gw = [0.0f32; NF];
        let mut gv = [0.0f32; NN];
        let mut gb = 0.0f32;
        for ex in examples {
            let (probs, pnone) = p.probabilities(&ex.feats, &ex.g);
            for (i, f) in ex.feats.iter().enumerate() {
                let y = if ex.gold == Some(i) { 1.0 } else { 0.0 };
                let d = probs[i] - y;
                for j in 0..NF {
                    gw[j] += d * f[j];
                }
            }
            let d = pnone - if ex.gold.is_none() { 1.0 } else { 0.0 };
            gb += d;
            for j in 0..NN {
                gv[j] += d * ex.g[j];
            }
        }
        for j in 0..NF {
            p.w[j] -= lr * (gw[j] / n + l2 * (p.w[j] - init.w[j]));
        }
        for j in 0..NN {
            p.v[j] -= lr * (gv[j] / n + l2 * (p.v[j] - init.v[j]));
        }
        p.none_bias -= lr * gb / n;
    }
    p
}

/// Held-out gain of `fitted` over `prior`: mean per-example (prior loss − fitted loss),
/// with a bootstrap 95% interval. Returns (gain, lo, hi).
pub fn bootstrap_gain(test: &[Example], prior: &DecisionParams, fitted: &DecisionParams, resamples: usize) -> (f32, f32, f32) {
    use rand::{Rng, SeedableRng};
    if test.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let diffs: Vec<f32> = test
        .iter()
        .map(|ex| nll(std::slice::from_ref(ex), prior) - nll(std::slice::from_ref(ex), fitted))
        .collect();
    let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
    let mut rng = rand::rngs::StdRng::seed_from_u64(17);
    let mut means: Vec<f32> = (0..resamples)
        .map(|_| (0..diffs.len()).map(|_| diffs[rng.gen_range(0..diffs.len())]).sum::<f32>() / diffs.len() as f32)
        .collect();
    means.sort_by(f32::total_cmp);
    let at = |q: f32| means[((means.len() as f32 - 1.0) * q) as usize];
    (mean, at(0.025), at(0.975))
}

/// Mean negative log-likelihood of the gold option.
pub fn nll(examples: &[Example], p: &DecisionParams) -> f32 {
    let mut total = 0.0;
    for ex in examples {
        let (probs, pnone) = p.probabilities(&ex.feats, &ex.g);
        let pg = match ex.gold {
            Some(i) => probs[i],
            None => pnone,
        };
        total -= pg.max(1e-9).ln();
    }
    total / examples.len().max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_sum_to_one() {
        let p = DecisionParams::default();
        let feats = vec![[0.5; NF], [0.1; NF]];
        let (probs, none) = p.probabilities(&feats, &[1.0, 1.0, 0.0]);
        assert!((probs.iter().sum::<f32>() + none - 1.0).abs() < 1e-5);
    }

    #[test]
    fn fitting_reduces_loss_and_calibrates_conformal_set() {
        let mut ex = Vec::new();
        for i in 0..40 {
            let good = [0.6, 4.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0.2, 0.8, 0.5];
            let bad = [0.2, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.8, 0.0, 0.0];
            if i % 2 == 0 {
                ex.push(Example { feats: vec![bad, good], g: [4.0, 1.0, 1.0], gold: Some(1) });
            } else {
                ex.push(Example { feats: vec![bad, bad], g: [0.5, 0.1, 0.0], gold: None });
            }
        }
        let init = DecisionParams::default();
        let mut fitted = fit(&ex[..30], &init, 300, 0.1, 0.01);
        assert!(nll(&ex[..30], &fitted) < nll(&ex[..30], &init));
        fitted.conformal_q = calibrate_conformal(&ex[30..], &fitted, 0.10);
        assert!(fitted.conformal_q.is_some());

        // On a clear match, conformal set contains 1 candidate and excludes NONE.
        let (probs, pnone) = fitted.probabilities(&ex[0].feats, &ex[0].g);
        let mut sorted = probs;
        sorted.sort_by(|a, b| b.total_cmp(a));
        let (count, inc_none) = fitted.conformal_set(&sorted, pnone).unwrap();
        assert_eq!((count, inc_none), (1, false));

        // On a clear NONE turn, conformal set contains 0 candidates and includes NONE.
        let (probs, pnone) = fitted.probabilities(&ex[1].feats, &ex[1].g);
        let mut sorted = probs;
        sorted.sort_by(|a, b| b.total_cmp(a));
        let (count, inc_none) = fitted.conformal_set(&sorted, pnone).unwrap();
        assert_eq!((count, inc_none), (0, true));
    }

    #[test]
    fn legacy_12_weight_params_and_feats_upgrade_cleanly() {
        let legacy_json = r#"{"w":[3.0,0.6,1.5,1.2,0.6,0.8,-3.0,0.6,0.4,-0.2,1.0,-0.5],"none_bias":4.0,"v":[-0.35,-0.25,-0.8],"confident":0.8,"ambiguous_mass":0.6}"#;
        let p: DecisionParams = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(p.w[12], DEFAULT_MAXSIM_W);
        assert_eq!(p.w[13], DEFAULT_SPEAKER_W);
        let up = unpack_feats(&[1.0; 12]).unwrap();
        assert_eq!((up[0], up[12], up[13]), (1.0, 0.0, 0.0));
    }
}
