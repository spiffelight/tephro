//! Opt-in, process-local adaptive ranking. No text, traces or readout are persisted.
//! Candidate generation and the baseline NONE probability remain unchanged.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::embed::l2_normalize;

pub(crate) const WIDTH: usize = 32;
const TRACE_CAP: usize = 1024;
const HALF_LIFE_DAYS: f32 = 7.0;

/// Independent switches for the experimental ablations. Both default to false.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExperimentConfig {
    pub stigmergy: bool,
    pub reservoir: bool,
}

impl ExperimentConfig {
    pub(crate) fn enabled(self) -> bool {
        self.stigmergy || self.reservoir
    }
}

struct Trace {
    id: String,
    query: Vec<f32>,
    value: f32,
    at: DateTime<Utc>,
}

/// A fixed signed projection; deterministic across processes and platforms.
pub(crate) fn project(vector: &[f32]) -> [f32; WIDTH] {
    let mut out = [0.0; WIDTH];
    for (i, value) in vector.iter().enumerate() {
        let h = (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
        let h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        out[(h as usize) % WIDTH] += if h & (1 << 63) == 0 { *value } else { -*value };
    }
    l2_normalize(&mut out);
    out
}

/// Leaky echo-state reservoir: a signed ring with recurrent spectral radius 0.75.
/// The tanh update and leak make the recurrence contractive; only the readout learns.
pub(crate) fn advance(state: &mut [f32; WIDTH], vector: &[f32], role_weight: f32) {
    let input = project(vector);
    let old = *state;
    for i in 0..WIDTH {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        state[i] = 0.5 * old[i]
            + 0.5 * (role_weight * input[i] + sign * 0.75 * old[(i + WIDTH - 1) % WIDTH]).tanh();
    }
}

pub(crate) fn features(state: &[f32; WIDTH], passage: &[f32]) -> [f32; WIDTH] {
    let candidate = project(passage);
    std::array::from_fn(|i| state[i] * candidate[i])
}

#[derive(Default)]
pub(crate) struct AdaptiveRanker {
    traces: Vec<Trace>,
    readout: [f32; WIDTH],
    trained_at: Option<DateTime<Utc>>,
}

impl AdaptiveRanker {
    pub(crate) fn trace_score(&self, id: &str, query: &[f32], now: DateTime<Utc>) -> f32 {
        let signal: f32 = self
            .traces
            .iter()
            .filter(|t| t.id == id && t.at <= now)
            .map(|t| {
                let age = (now - t.at).num_seconds() as f32 / 86400.0;
                let similarity = query
                    .iter()
                    .zip(&t.query)
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    .clamp(0.0, 1.0);
                t.value * similarity.powi(4) * 2.0f32.powf(-age / HALF_LIFE_DAYS)
            })
            .sum();
        0.3 * signal.tanh()
    }

    pub(crate) fn reservoir_score(&self, features: &[f32; WIDTH], now: DateTime<Utc>) -> f32 {
        if self.trained_at.is_some_and(|at| at > now) {
            return 0.0;
        }
        self.readout
            .iter()
            .zip(features)
            .map(|(w, f)| w * f)
            .sum::<f32>()
            .clamp(-0.3, 0.3)
    }

    pub(crate) fn deposit(&mut self, id: &str, query: &[f32], value: f32, at: DateTime<Utc>) {
        if self.traces.len() == TRACE_CAP {
            self.traces.remove(0);
        }
        self.traces.push(Trace {
            id: id.into(),
            query: query.to_vec(),
            value,
            at,
        });
    }

    /// Normalized least-mean-squares readout update, with bounded weights.
    pub(crate) fn learn(&mut self, features: &[f32; WIDTH], target: f32, at: DateTime<Utc>) {
        self.trained_at = Some(self.trained_at.map_or(at, |old| old.max(at)));
        let prediction: f32 = self.readout.iter().zip(features).map(|(w, f)| w * f).sum();
        let norm = 0.01 + features.iter().map(|f| f * f).sum::<f32>();
        for (w, f) in self.readout.iter_mut().zip(features) {
            *w = (*w + 0.1 * (target - prediction) * f / norm).clamp(-4.0, 4.0);
        }
    }

    pub(crate) fn forget(&mut self, _id: &str) {
        // Queries can mention another memory, and aggregate weights have no inverse.
        // Reset all learning rather than retaining indirect influence from a deletion.
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Duration, TimeZone};

    #[test]
    fn traces_are_contextual_signed_and_decay() {
        let now = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();
        let mut r = AdaptiveRanker::default();
        r.deposit("a", &[1.0, 0.0], 1.0, now);
        let initial = r.trace_score("a", &[1.0, 0.0], now);
        assert!(initial > r.trace_score("a", &[1.0, 0.0], now + Duration::days(7)));
        assert_eq!(r.trace_score("a", &[0.0, 1.0], now), 0.0);
        assert_eq!(
            r.trace_score("a", &[1.0, 0.0], now - Duration::days(1)),
            0.0
        );
        r.deposit("b", &[1.0, 0.0], -1.0, now);
        assert!(r.trace_score("b", &[1.0, 0.0], now) < 0.0);
        for _ in 0..TRACE_CAP {
            r.deposit("c", &[1.0], 1.0, now);
        }
        assert_eq!(r.traces.len(), TRACE_CAP);
    }

    #[test]
    fn reservoir_remembers_order_fades_and_trains_only_the_readout() {
        let mut a = [0.0; WIDTH];
        let mut b = a;
        advance(&mut a, &[1.0, 0.0], 1.0);
        advance(&mut a, &[0.0, 1.0], 1.0);
        advance(&mut b, &[0.0, 1.0], 1.0);
        advance(&mut b, &[1.0, 0.0], 1.0);
        assert_ne!(a, b);
        let mut r = AdaptiveRanker::default();
        let f = features(&a, &[0.0, 1.0]);
        let now = Utc::now();
        assert_eq!(r.reservoir_score(&f, now), 0.0);
        for _ in 0..20 {
            r.learn(&f, 1.0, now);
        }
        assert!(r.reservoir_score(&f, now) > 0.0);
        assert_eq!(r.reservoir_score(&f, now - chrono::Duration::days(1)), 0.0);
        r.forget("anything");
        assert_eq!(r.reservoir_score(&f, now), 0.0);
        for _ in 0..100 {
            advance(&mut a, &[0.0, 0.0], 1.0);
        }
        assert!(a.iter().all(|x| x.abs() < 1e-5));
    }
}
