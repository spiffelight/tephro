//! Native Rust `Prism`: fixed-byte, self-contained bounded conversation memory.
//!
//! Stores dated conversation sessions inside a strict byte budget with zero external
//! dependencies, zero LLM calls, and deterministic JSON snapshot round-tripping.
//! Ideal for lightweight embedded Rust agents that want bounded, inspectable memory.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::text;

/// One stored dialogue turn inside a `Prism` session.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrismTurn {
    pub role: String,
    pub text: String,
}

/// One dated session inside `Prism`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrismSession {
    pub date: String,
    pub turns: Vec<PrismTurn>,
}

/// Fixed-byte bounded conversational memory snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Prism {
    max_bytes: usize,
    sessions: Vec<PrismSession>,
    bytes: usize,
}

impl Prism {
    /// Create a new `Prism` store bounded to `max_bytes` (default recommended: 64 KB–256 KB).
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1_024),
            sessions: Vec::new(),
            bytes: 0,
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    fn session_bytes(s: &PrismSession) -> usize {
        s.date.len()
            + 8
            + s.turns
                .iter()
                .map(|t| t.role.len() + t.text.len() + 4)
                .sum::<usize>()
    }

    /// Add one dated session of `(role, text)` turns, evicting oldest sessions if needed
    /// to stay strictly within `max_bytes`.
    pub fn add<S: Into<String>, R: Into<String>, T: Into<String>>(
        &mut self,
        date: S,
        turns: impl IntoIterator<Item = (R, T)>,
    ) {
        let session = PrismSession {
            date: date.into(),
            turns: turns
                .into_iter()
                .map(|(r, t)| PrismTurn {
                    role: r.into(),
                    text: t.into().trim().to_owned(),
                })
                .filter(|t| !t.text.is_empty())
                .collect(),
        };
        if session.turns.is_empty() {
            return;
        }
        let sz = Self::session_bytes(&session);
        self.sessions.push(session);
        self.bytes += sz;
        while self.bytes > self.max_bytes && self.sessions.len() > 1 {
            let dropped = self.sessions.remove(0);
            self.bytes = self.bytes.saturating_sub(Self::session_bytes(&dropped));
        }
    }

    /// Retrieve a chronologically ordered, dated evidence block for `question`
    /// optionally bounded by `as_of` (`YYYY-MM-DD`, inclusive) and `context_bytes`.
    pub fn context(&self, question: &str, as_of: Option<&str>, context_bytes: usize) -> String {
        let q_words: Vec<String> = text::words(question)
            .into_iter()
            .filter(|w| w.len() >= 2)
            .collect();
        let q_set: HashSet<&str> = q_words.iter().map(String::as_str).collect();

        // Filter by as_of (lexicographical ISO-8601 prefix comparison).
        let visible: Vec<(usize, &PrismSession)> = self
            .sessions
            .iter()
            .enumerate()
            .filter(|(_, s)| as_of.is_none_or(|cut| s.date.as_str() <= cut))
            .collect();
        if visible.is_empty() {
            return String::new();
        }

        // Compute document frequency across visible turns for crisp IDF scoring.
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_turns = 0usize;
        let mut turn_words: Vec<((usize, usize), HashSet<String>)> = Vec::new();
        for &(si, sess) in &visible {
            for (ti, t) in sess.turns.iter().enumerate() {
                total_turns += 1;
                let ws: HashSet<String> = text::words(&t.text).into_iter().filter(|w| w.len() >= 2).collect();
                for w in &ws {
                    if q_set.contains(w.as_str()) {
                        *df.entry(w.clone()).or_insert(0) += 1;
                    }
                }
                turn_words.push(((si, ti), ws));
            }
        }

        let n_f = (total_turns as f32) + 1.0;
        let mut scored: Vec<((usize, usize), f32)> = turn_words
            .into_iter()
            .map(|((si, ti), ws)| {
                let mut sc = 0.0f32;
                for &qw in &q_set {
                    if ws.contains(qw) {
                        let d = *df.get(qw).unwrap_or(&0) as f32;
                        sc += (n_f / (d + 0.5)).ln().max(0.1);
                    }
                }
                let role_boost = if self.sessions[si].turns[ti].role.eq_ignore_ascii_case("user") {
                    1.2
                } else {
                    1.0
                };
                let len_norm = 1.0 + (self.sessions[si].turns[ti].text.len() as f32 / 600.0);
                // Mild recency tie-breaker so latest updates surface cleanly.
                let recency = 1.0 + 0.05 * (si as f32 / self.sessions.len().max(1) as f32);
                ((si, ti), sc * role_boost * recency / len_norm)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

        let budget = context_bytes.max(512);
        let mut chosen: Vec<(usize, usize)> = Vec::new();
        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        let mut used = 0usize;

        let mut try_add = |key: (usize, usize)| -> bool {
            if !seen.insert(key) {
                return false;
            }
            let s = &self.sessions[key.0];
            let t = &s.turns[key.1];
            let sz = s.date.len() + t.role.len() + t.text.len() + 6;
            if used + sz <= budget {
                used += sz;
                chosen.push(key);
                true
            } else {
                false
            }
        };

        let mut added = 0usize;
        for &(key, sc) in &scored {
            if sc <= 0.0 && added > 0 {
                break;
            }
            if try_add(key) {
                added += 1;
            }
        }
        // Pull +/-1 adjacent turns for top-4 anchors when budget allows.
        for &(si, ti) in scored.iter().take(4).map(|(k, _)| k) {
            if ti > 0 {
                try_add((si, ti - 1));
            }
            if ti + 1 < self.sessions[si].turns.len() {
                try_add((si, ti + 1));
            }
        }
        // Fill any remaining context budget with most recent turns so state updates
        // (e.g. "I moved to Lisbon") are never dropped when headroom exists.
        for &(si, sess) in visible.iter().rev() {
            for ti in (0..sess.turns.len()).rev() {
                try_add((si, ti));
            }
        }

        // Chronological order so updates and elapsed time read naturally.
        chosen.sort_unstable();
        let mut out = String::with_capacity(used);
        for (si, ti) in chosen {
            let s = &self.sessions[si];
            let t = &s.turns[ti];
            out.push('[');
            out.push_str(&s.date);
            out.push_str("] ");
            out.push_str(&t.role);
            out.push_str(": ");
            out.push_str(&t.text);
            out.push('\n');
        }
        out
    }

    /// Serialize the entire bounded memory state to JSON.
    pub fn snapshot(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Restore a `Prism` instance from a JSON snapshot.
    pub fn from_snapshot(json: &str) -> Result<Self> {
        let mut p: Self = serde_json::from_str(json)?;
        p.bytes = p.sessions.iter().map(Self::session_bytes).sum();
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prism_respects_as_of_and_byte_bound() {
        let mut p = Prism::new(4_096);
        p.add("2025-01-01", [("user", "I live in Berlin.")]);
        p.add("2025-03-01", [("user", "I moved to Lisbon.")]);

        let feb = p.context("Where did I live?", Some("2025-02-01"), 2_000);
        assert!(feb.contains("Berlin") && !feb.contains("Lisbon"));

        let apr = p.context("Where did I live?", Some("2025-04-01"), 2_000);
        assert!(apr.contains("Berlin") && apr.contains("Lisbon"));
        assert!(apr.find("Berlin").unwrap() < apr.find("Lisbon").unwrap());

        let snap = p.snapshot().unwrap();
        let p2 = Prism::from_snapshot(&snap).unwrap();
        assert_eq!(p2.len(), 2);
        assert_eq!(p2.context("Where did I live?", Some("2025-02-01"), 2_000), feb);
    }

    #[test]
    fn prism_evicts_oldest_when_over_budget() {
        let mut p = Prism::new(1_024);
        for i in 0..30 {
            p.add(format!("2025-01-{:02}", (i % 28) + 1), [("user", format!("Session {i} {}", "x".repeat(80)))]);
        }
        assert!(p.bytes() <= 1_024);
        assert!(p.len() < 30);
    }
}
