//! Experimental turn selection over an already authorized, immutable snapshot.
//! The caller owns source spans, IDF statistics and the exact rendering cost.
//! A turn may appear only once. Prefer its own chunk rank over any boundary rank.
use std::collections::BTreeMap;

pub const MAX_TURNS: usize = 1024;
pub const MAX_BYTES: usize = 128 * 1024;

#[derive(Clone, Copy)]
pub struct Turn {
    pub session: usize,
    pub ordinal: usize,
    /// Zero-based chunk rank (seed rank for an adjacent boundary turn).
    pub rank: usize,
    pub boundary: bool,
    pub relevance: f64,
    pub bytes: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    Protected,
    Direct,
    Adjacent,
    Boundary,
}

/// Return input offsets in priority order. None requests the unchanged control
/// renderer when the work cap or protected-chunk cost cannot be satisfied.
pub fn select(turns: &[Turn], budget: usize) -> Option<Vec<(usize, Reason)>> {
    if turns.len() > MAX_TURNS {
        return None;
    }
    let mut positions = BTreeMap::new();
    let mut scanned = 0usize;
    for t in turns {
        scanned = scanned.checked_add(t.bytes)?;
        if scanned > MAX_BYTES
            || t.bytes == 0
            || !t.relevance.is_finite()
            || t.relevance < 0.
            || t.rank >= 48
            || positions
                .insert((t.session, t.ordinal), t.relevance)
                .is_some()
        {
            return None;
        }
    }
    let mut ranked = Vec::with_capacity(turns.len());
    for (i, t) in turns.iter().enumerate() {
        let neighbour = [t.ordinal.checked_sub(1), t.ordinal.checked_add(1)]
            .into_iter()
            .flatten()
            .filter_map(|n| positions.get(&(t.session, n)))
            .copied()
            .fold(0., f64::max);
        let adjacent = 0.55 * neighbour;
        let rank = t.rank + if t.boundary { 12 } else { 0 };
        let score = (1. + t.relevance.max(adjacent)) / (1. + rank as f64 / 10.);
        let reason = if t.boundary {
            Reason::Boundary
        } else if t.rank < 2 {
            Reason::Protected
        } else if adjacent > t.relevance {
            Reason::Adjacent
        } else {
            Reason::Direct
        };
        ranked.push((i, reason, score));
    }
    ranked.sort_by(|a, b| {
        let key = |i: usize| (turns[i].session, turns[i].ordinal);
        (b.1 == Reason::Protected)
            .cmp(&(a.1 == Reason::Protected))
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| key(a.0).cmp(&key(b.0)))
    });
    let mut selected = Vec::new();
    let mut remaining = budget;
    for (i, reason, _) in ranked {
        if turns[i].bytes <= remaining {
            selected.push((i, reason));
            remaining -= turns[i].bytes;
        } else if reason == Reason::Protected {
            return None;
        }
    }
    Some(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn protected_chunks_and_session_boundaries() {
        let turn = Turn {
            session: 0,
            ordinal: 1,
            rank: 0,
            boundary: false,
            relevance: 10.,
            bytes: 8,
        };
        let turns = [
            turn,
            Turn {
                session: 1,
                ordinal: 2,
                rank: 2,
                relevance: 0.,
                ..turn
            },
            Turn {
                ordinal: 2,
                rank: 4,
                relevance: 0.,
                ..turn
            },
        ];
        assert_eq!(
            select(&turns, 16),
            Some(vec![(0, Reason::Protected), (2, Reason::Adjacent)])
        );
        assert_eq!(select(&turns, 7), None);
        assert_eq!(select(&[turn, turn], 99), None);
        assert_eq!(
            select(
                &[Turn {
                    bytes: MAX_BYTES + 1,
                    ..turn
                }],
                usize::MAX
            ),
            None
        );
    }

    #[test]
    fn boundary_pays_rank_penalty() {
        let t = Turn {
            session: 0,
            ordinal: 0,
            rank: 0,
            boundary: true,
            relevance: 2.,
            bytes: 9,
        };
        assert_eq!(
            select(
                &[
                    t,
                    Turn {
                        ordinal: 4,
                        rank: 3,
                        boundary: false,
                        ..t
                    }
                ],
                9
            ),
            Some(vec![(1, Reason::Direct)])
        );
    }
}
