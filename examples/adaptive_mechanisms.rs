//! Controlled mechanism probes, not a language or answer-quality benchmark.
//! Synthetic unit vectors and tied baseline evidence isolate each added mechanism.
use chrono::{Duration, TimeZone, Utc};
use mneme::{
    Config, Embedder, ExperimentConfig, Feedback, Mneme, NewNote, QueryOpts, Recall, Turn,
};
use serde_json::json;

struct ProbeEmbedder;
impl Embedder for ProbeEmbedder {
    fn dim(&self) -> usize {
        4
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        if text.contains("memory-left") || text.contains("cue-left") {
            vec![1.0, 0.0, 0.0, 0.0]
        } else if text.contains("memory-right") || text.contains("cue-right") {
            vec![0.0, 1.0, 0.0, 0.0]
        } else if text.contains("red") {
            vec![0.5, 0.5, h, 0.0]
        } else if text.contains("blue") {
            vec![0.5, 0.5, 0.0, h]
        } else if text.contains("choose") {
            vec![h, h, 0.0, 0.0]
        } else {
            vec![0.0; 4]
        }
    }
}

fn setup(stigmergy: bool, reservoir: bool) -> (Mneme, [String; 2]) {
    let mut cfg = Config {
        experiment: ExperimentConfig {
            stigmergy,
            reservoir,
        },
        recent_max: 0,
        ..Default::default()
    };
    // Remove arbitrary rank-order and z-score tie breaking. All other defaults stay.
    for i in [1, 7, 8] {
        cfg.params.w[i] = 0.0;
    }
    let mut m = Mneme::new(Box::new(ProbeEmbedder), cfg);
    m.set_clock(|| Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap());
    let ids = ["memory-left", "memory-right"]
        .map(|body| m.remember(NewNote::new("Choice", body)).unwrap().id);
    (m, ids)
}

fn label(m: &mut Mneme, recall: &Recall, ids: &[String; 2], correct: usize) {
    m.feedback(
        &recall.turn_id,
        Feedback {
            used: vec![ids[correct].clone()],
            rejected: vec![ids[1 - correct].clone()],
            ..Default::default()
        },
    )
    .unwrap();
}

fn p(r: &Recall, id: &str) -> f32 {
    r.items.iter().find(|i| i.id == id).map_or(0.0, |i| i.p)
}

fn history(right_last: bool, delay: usize, suffix: &str) -> Vec<Turn> {
    let cues = if right_last {
        ["cue-left", "cue-right"]
    } else {
        ["cue-right", "cue-left"]
    };
    let mut turns: Vec<_> = cues.into_iter().map(Turn::user).collect();
    turns.extend((0..delay).map(|_| Turn::assistant("pause")));
    turns.push(Turn::user(suffix));
    turns
}

// Credit ties fractionally instead of claiming wins from hash-map/ULID tie ordering.
fn credit(r: &Recall, gold: &str) -> f32 {
    let best = r.items.iter().map(|i| i.p).fold(0.0f32, f32::max);
    let tied = r.items.iter().filter(|i| (i.p - best).abs() < 1e-7).count();
    if (p(r, gold) - best).abs() < 1e-7 {
        1.0 / tied.max(1) as f32
    } else {
        0.0
    }
}

pub fn evaluate() -> serde_json::Value {
    let mut rows = Vec::new();
    for (mode, stigmergy, reservoir) in [
        ("baseline", false, false),
        ("stigmergy", true, false),
        ("reservoir", false, true),
        ("both", true, true),
    ] {
        let opts = QueryOpts::default();
        let (mut m, ids) = setup(stigmergy, reservoir);
        // Same two memories, opposite explicit corrections for two query contexts.
        for _ in 0..8 {
            for (context, gold) in [("red", 0), ("blue", 1)] {
                let r = m.recall(&format!("choose {context} training"), &opts);
                label(&mut m, &r, &ids, gold);
            }
        }
        let contextual_credit: f32 = [("red", 0), ("blue", 1)]
            .iter()
            .map(|(context, gold)| {
                credit(
                    &m.recall(&format!("choose {context} heldout phrasing"), &opts),
                    &ids[*gold],
                ) / 2.0
            })
            .sum();
        let original = m.recall("choose red heldout phrasing", &opts);
        let initial_margin = p(&original, &ids[0]) - p(&original, &ids[1]);
        // Feedback reverses an existing trail; repeated old reads must not reinforce it.
        for _ in 0..24 {
            let r = m.recall("choose red correction", &opts);
            label(&mut m, &r, &ids, 1);
        }
        let corrected = m.recall("choose red heldout phrasing", &opts);
        let correction_credit = credit(&corrected, &ids[1]);
        let after_reads = (0..50)
            .map(|_| m.recall("choose red heldout phrasing", &opts))
            .last()
            .unwrap();
        let stable_reads = ids
            .iter()
            .all(|id| p(&after_reads, id) == p(&corrected, id));
        let later = QueryOpts {
            now: Some(Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap() + Duration::days(365)),
            ..Default::default()
        };
        let decayed = m.recall("choose red heldout phrasing", &later);
        let decay_gap = (p(&decayed, &ids[0]) - p(&decayed, &ids[1])).abs();
        let none_preserved = original.none_p == corrected.none_p;
        // A fresh model measures temporal state independently of stigmergy learning.
        let (mut temporal, tids) = setup(stigmergy, reservoir);
        for _ in 0..600 {
            for right_last in [false, true] {
                let r = temporal
                    .explain_resolve(&history(right_last, 5, "choose training"), &opts)
                    .recall;
                label(&mut temporal, &r, &tids, right_last as usize);
            }
        }
        let delay_scores: Vec<_> = [0, 5, 10, 20, 31, 40]
            .into_iter()
            .map(|delay| {
                let score: f32 = [false, true]
                    .into_iter()
                    .map(|right_last| {
                        let r = temporal
                            .explain_resolve(
                                &history(right_last, delay, "choose heldout phrasing"),
                                &opts,
                            )
                            .recall;
                        credit(&r, &tids[right_last as usize]) / 2.0
                    })
                    .sum();
                json!({"delay_turns": delay, "tie_aware_top1": score})
            })
            .collect();
        let first = temporal
            .explain_resolve(&history(false, 5, "choose heldout phrasing"), &opts)
            .recall;
        let second = temporal
            .explain_resolve(&history(true, 5, "choose heldout phrasing"), &opts)
            .recall;
        let order_margin_delta = (p(&first, &tids[0]) - p(&first, &tids[1]))
            - (p(&second, &tids[0]) - p(&second, &tids[1]));
        let outside_a = temporal
            .explain_resolve(&history(false, 40, "choose heldout phrasing"), &opts)
            .recall;
        let outside_b = temporal
            .explain_resolve(&history(true, 40, "choose heldout phrasing"), &opts)
            .recall;
        let outside_window_identical = tids.iter().all(|id| p(&outside_a, id) == p(&outside_b, id));
        rows.push(json!({"mode": mode, "contextual_feedback_top1": contextual_credit,
            "correction_top1": correction_credit, "initial_positive_margin": initial_margin,
            "unchanged_after_50_reads": stable_reads, "trace_gap_after_365_days": decay_gap,
            "none_preserved_during_correction": none_preserved, "same_bag_reversed_order_margin_delta": order_margin_delta,
            "outside_reservoir_window_identical": outside_window_identical,
            "reservoir_delay_sweep": delay_scores}));
    }
    json!({"protocol": "Controlled mechanism probe, not language accuracy. Unit-vector embedder; baseline cosine-z and inverse rank weights zeroed to create ties; tie-aware credit. Opposite cue order has the same bag of words and an identical suffix. Training delay is five, held-out phrasing maps to the same controlled query vector. Other delays measure window sensitivity, not generalization to natural language. Context/correction trials use standalone recall and therefore test stigmergy only.", "results": rows})
}

fn main() {
    println!("{}", serde_json::to_string_pretty(&evaluate()).unwrap());
}
