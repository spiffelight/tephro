use chrono::{TimeZone, Utc};
use mneme::{
    api, Config, Embedder, ExperimentConfig, Feedback, Filters, Mneme, NewNote, QueryOpts, Recall,
    Turn,
};
use serde_json::json;

// Equal baseline evidence for two memories, with distinct semantic directions.
struct FruitEmbedder;
impl Embedder for FruitEmbedder {
    fn dim(&self) -> usize {
        3
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        if text.contains("apple") {
            vec![0.8, 0.6, 0.0]
        } else if text.contains("orange") {
            vec![0.6, 0.8, 0.0]
        } else if text.contains("unrelated") {
            vec![0.0, 0.0, 1.0]
        } else {
            vec![
                std::f32::consts::FRAC_1_SQRT_2,
                std::f32::consts::FRAC_1_SQRT_2,
                0.0,
            ]
        }
    }
}

fn setup(config: ExperimentConfig) -> (Mneme, Vec<String>) {
    let mut m = Mneme::new(
        Box::new(FruitEmbedder),
        Config {
            experiment: config,
            recent_max: 0,
            ..Default::default()
        },
    );
    m.set_clock(|| Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap());
    let ids = ["apple", "orange"]
        .iter()
        .map(|fruit| {
            m.remember(NewNote::new(
                "Fruit choice",
                format!("fruit choice {fruit}"),
            ))
            .unwrap()
            .id
        })
        .collect();
    (m, ids)
}

fn probabilities(r: &Recall) -> Vec<(String, f32)> {
    let mut pairs: Vec<_> = r.items.iter().map(|i| (i.id.clone(), i.p)).collect();
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    pairs
}

fn history(fruit: &str) -> Vec<Turn> {
    let mut turns = vec![Turn::user(fruit)];
    turns.extend((0..5).map(|_| Turn::assistant("Let us think carefully")));
    turns.push(Turn::user("fruit choice"));
    turns
}

#[test]
fn switches_default_off_and_reading_does_not_reinforce() {
    let (mut m, ids) = setup(ExperimentConfig::default());
    let opts = QueryOpts::default();
    let baseline = m.recall("fruit choice", &opts);
    m.feedback(
        &baseline.turn_id,
        Feedback {
            used: vec![ids[0].clone()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        probabilities(&baseline),
        probabilities(&m.recall("fruit choice", &opts))
    );
    m.configure_experiment(ExperimentConfig {
        stigmergy: true,
        reservoir: true,
    });
    let cold = m.explain_resolve(&history("apple"), &opts).recall;
    assert_eq!(probabilities(&baseline), probabilities(&cold));
    for _ in 0..5 {
        assert_eq!(
            probabilities(&cold),
            probabilities(&m.explain_resolve(&history("apple"), &opts).recall)
        );
    }
}

#[test]
fn explicit_traces_change_ranking_preserve_none_and_respect_filters() {
    let (mut m, ids) = setup(ExperimentConfig {
        stigmergy: true,
        reservoir: false,
    });
    let opts = QueryOpts::default();
    let before = m.recall("fruit choice", &opts);
    m.feedback(
        &before.turn_id,
        Feedback {
            used: vec![ids[1].clone()],
            rejected: vec![ids[0].clone()],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        m.feedback(&before.turn_id, Feedback::default()).is_err(),
        "a label cannot be replayed"
    );
    let after = m.recall("fruit choice", &opts);
    let probability = |r: &Recall, id: &str| r.items.iter().find(|i| i.id == id).unwrap().p;
    assert!(probability(&after, &ids[1]) > probability(&before, &ids[1]));
    assert!(probability(&after, &ids[0]) < probability(&before, &ids[0]));
    assert_eq!(before.none_p, after.none_p);
    assert!((after.items.iter().map(|i| i.p).sum::<f32>() + after.none_p - 1.0).abs() < 1e-6);
    assert!(after
        .items
        .iter()
        .all(|i| i.why.iter().any(|w| w.starts_with("stigmergy:"))));
    let filtered = m.recall(
        "fruit choice",
        &QueryOpts {
            exclude: vec![ids[1].clone()],
            filters: Filters::default(),
            ..Default::default()
        },
    );
    assert!(filtered.items.iter().all(|i| i.id != ids[1]));
    let past = m.recall(
        "fruit choice",
        &QueryOpts {
            now: Some(Utc.with_ymd_and_hms(2025, 12, 31, 0, 0, 0).unwrap()),
            ..Default::default()
        },
    );
    assert!(past
        .items
        .iter()
        .all(|i| !i.why.iter().any(|w| w.starts_with("stigmergy:"))));
}

#[test]
fn reservoir_learns_from_longer_context_and_repeated_reads_are_identical() {
    let (mut m, ids) = setup(ExperimentConfig {
        stigmergy: false,
        reservoir: true,
    });
    let opts = QueryOpts::default();
    for _ in 0..30 {
        let r = m.explain_resolve(&history("apple"), &opts).recall;
        m.feedback(
            &r.turn_id,
            Feedback {
                used: vec![ids[0].clone()],
                rejected: vec![ids[1].clone()],
                ..Default::default()
            },
        )
        .unwrap();
    }
    let r = m.explain_resolve(&history("apple"), &opts).recall;
    assert_eq!(r.items[0].id, ids[0]);
    assert!(r
        .items
        .iter()
        .any(|i| i.why.iter().any(|w| w.starts_with("reservoir:"))));
    assert_eq!(
        probabilities(&r),
        probabilities(&m.explain_resolve(&history("apple"), &opts).recall)
    );
    let standalone = m.recall("fruit choice", &opts);
    assert!(standalone
        .items
        .iter()
        .all(|i| !i.why.iter().any(|w| w.starts_with("reservoir:"))));
}

#[test]
fn forgetting_resets_indirect_learning_and_invalidates_pending_training() {
    let (mut m, ids) = setup(ExperimentConfig {
        stigmergy: true,
        reservoir: true,
    });
    let opts = QueryOpts::default();
    let r = m.explain_resolve(&history("apple"), &opts).recall;
    m.feedback(
        &r.turn_id,
        Feedback {
            used: vec![ids[1].clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let pending = m.explain_resolve(&history("apple"), &opts).recall;
    let forgotten = m.forget(&ids[0]).unwrap();
    assert!(forgotten
        .purged_from
        .contains(&"experimental_state".to_string()));
    m.feedback(
        &pending.turn_id,
        Feedback {
            used: vec![ids[1].clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let r = m.explain_resolve(&history("apple"), &opts).recall;
    assert!(r.items.iter().all(|i| i.id != ids[0]
        && !i
            .why
            .iter()
            .any(|w| w.starts_with("stigmergy:") || w.starts_with("reservoir:"))));
}

#[test]
fn host_api_validates_switches_and_does_not_expose_them_as_model_tools() {
    let (mut m, _) = setup(ExperimentConfig::default());
    let r = api::call(
        &mut m,
        "configure_experiment",
        &json!({"stigmergy": true, "reservoir": true}),
    )
    .unwrap();
    assert_eq!(r["reservoir"], true);
    assert!(api::call(&mut m, "configure_experiment", &json!({"reservoir": "yes"})).is_err());
    assert!(api::call(&mut m, "configure_experiment", &json!({"resrvoir": true})).is_err());
    assert!(!api::tools().to_string().contains("configure_experiment"));
}

#[test]
fn full_context_uses_the_reservoir_and_exposes_its_feedback_turn() {
    let (mut m, ids) = setup(ExperimentConfig {
        stigmergy: false,
        reservoir: true,
    });
    let turns: Vec<_> = history("apple").iter().map(|t| {
        json!({"role": if t.role == mneme::Role::User { "user" } else { "assistant" }, "text": t.text})
    }).collect();
    let args = json!({"conv": "host", "turns": turns, "facts": 2, "chunks": 0});
    for _ in 0..10 {
        let context = api::call(&mut m, "context", &args).unwrap();
        api::call(
            &mut m,
            "feedback",
            &json!({"turn_id": context["fact_turn_id"], "used": [ids[0]], "rejected": [ids[1]]}),
        )
        .unwrap();
    }
    // A new conversation avoids the existing per-conversation rejection mask.
    let mut args = args;
    args["conv"] = json!("next-host");
    let context = api::call(&mut m, "context", &args).unwrap();
    assert!(context["items"].as_array().unwrap().iter().any(|i| i["why"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap().starts_with("reservoir:"))));
}

#[test]
fn correct_none_only_teaches_returned_items_and_restart_is_cold() {
    let (mut m, _) = setup(ExperimentConfig {
        stigmergy: true,
        reservoir: true,
    });
    let opts = QueryOpts {
        k: 1,
        ..Default::default()
    };
    let before = m.explain_resolve(&history("apple"), &opts).recall;
    let shown = before.items[0].id.clone();
    m.feedback(
        &before.turn_id,
        Feedback {
            correct_none: true,
            ..Default::default()
        },
    )
    .unwrap();
    let after = m.recall("fruit choice", &QueryOpts::default());
    for item in &after.items {
        assert_eq!(
            item.why.iter().any(|w| w.starts_with("stigmergy:")),
            item.id == shown
        );
    }
    m.configure_experiment(ExperimentConfig::default());
    assert!(m
        .recall("fruit choice", &opts)
        .items
        .iter()
        .all(|i| !i.why.iter().any(|w| w.starts_with("stigmergy:"))));
    let dir = tempfile::tempdir().unwrap();
    let cfg = Config {
        experiment: ExperimentConfig {
            stigmergy: true,
            reservoir: true,
        },
        ..Default::default()
    };
    let id;
    {
        let mut vault = Mneme::open(dir.path(), Box::new(FruitEmbedder), cfg.clone()).unwrap();
        id = vault
            .remember(NewNote::new("Fruit choice", "fruit choice apple"))
            .unwrap()
            .id;
        let r = vault.recall("fruit choice", &QueryOpts::default());
        vault
            .feedback(
                &r.turn_id,
                Feedback {
                    used: vec![id.clone()],
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let vault = Mneme::open(dir.path(), Box::new(FruitEmbedder), cfg).unwrap();
    assert!(vault
        .recall("fruit choice", &QueryOpts::default())
        .items
        .iter()
        .all(|i| !i.why.iter().any(|w| w.starts_with("stigmergy:"))));
}
