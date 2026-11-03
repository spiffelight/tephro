//! Offline ablation runner. Gold labels teach only on train; test is read-only.
use std::{collections::HashMap, path::PathBuf};

use anyhow::{bail, Result};
use chrono::{TimeZone, Utc};
use clap::Parser;
use mneme::{
    Config, Embedder, ExperimentConfig, Feedback, HashEmbedder, Mneme, NewNote, QueryOpts, Role,
    StaticEmbedder, Turn,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "eval/adaptive_fixture.json")]
    dataset: PathBuf,
    /// Optional local Model2Vec directory; otherwise use the lexical hashing embedder.
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long, default_value_t = 1)]
    train_passes: usize,
}

#[derive(Deserialize)]
struct Dataset {
    notes: Vec<Memory>,
    train: Vec<Case>,
    test: Vec<Case>,
}
#[derive(Deserialize)]
struct Memory {
    id: String,
    title: String,
    body: String,
}
#[derive(Deserialize)]
struct Case {
    turns: Vec<Message>,
    gold: Option<String>,
}
#[derive(Deserialize)]
struct Message {
    role: Role,
    text: String,
}
impl Case {
    fn turns(&self) -> Vec<Turn> {
        self.turns
            .iter()
            .map(|t| Turn {
                role: t.role,
                text: t.text.clone(),
            })
            .collect()
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let data: Dataset = serde_json::from_slice(&std::fs::read(&args.dataset)?)?;
    if data.test.is_empty() {
        bail!("test must not be empty");
    }
    let mut reports = Vec::new();
    let mut baseline_none = Vec::new();
    for (name, stigmergy, reservoir) in [
        ("baseline", false, false),
        ("stigmergy", true, false),
        ("reservoir", false, true),
        ("both", true, true),
    ] {
        let embedder: Box<dyn Embedder> = match &args.model {
            Some(path) => Box::new(StaticEmbedder::load(path)?),
            None => Box::new(HashEmbedder::new(256)),
        };
        let cfg = Config {
            experiment: ExperimentConfig {
                stigmergy,
                reservoir,
            },
            recent_max: 0,
            ..Default::default()
        };
        let mut m = Mneme::new(embedder, cfg);
        m.set_clock(|| Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap());
        let mut ids = HashMap::new();
        for n in &data.notes {
            if ids.contains_key(&n.id) {
                bail!("duplicate note id {}", n.id);
            }
            ids.insert(
                n.id.clone(),
                m.remember(NewNote::new(&n.title, &n.body))?.id,
            );
        }
        for case in data.train.iter().chain(&data.test) {
            if case.turns.is_empty() || case.gold.as_ref().is_some_and(|g| !ids.contains_key(g)) {
                bail!("every case needs turns and a gold id from notes (or null)");
            }
        }
        let opts = QueryOpts {
            k: data.notes.len().max(1),
            ..Default::default()
        };
        for _ in 0..args.train_passes {
            for case in &data.train {
                let r = m.explain_resolve(&case.turns(), &opts).recall;
                let correct = case.gold.as_ref().map(|g| ids[g].clone());
                let rejected = r
                    .items
                    .iter()
                    .filter(|i| Some(&i.id) != correct.as_ref())
                    .map(|i| i.id.clone())
                    .collect();
                m.feedback(
                    &r.turn_id,
                    Feedback {
                        correct_none: correct.is_none(),
                        correct,
                        rejected,
                        ..Default::default()
                    },
                )?;
            }
        }
        let mut hits = 0;
        let mut reciprocal_rank = 0.0;
        let mut answerable = 0;
        let mut none_cases = 0;
        let mut false_injections = 0;
        let mut latencies = Vec::new();
        let mut none_drift = 0.0f32;
        for (i, case) in data.test.iter().enumerate() {
            let t = std::time::Instant::now();
            let r = m.explain_resolve(&case.turns(), &opts).recall;
            latencies.push(t.elapsed().as_secs_f64() * 1e6);
            if name == "baseline" {
                baseline_none.push(r.none_p);
            }
            none_drift = none_drift.max((r.none_p - baseline_none[i]).abs());
            if let Some(gold) = &case.gold {
                answerable += 1;
                if let Some(rank) = r.items.iter().position(|i| i.id == ids[gold]) {
                    hits += (rank == 0) as usize;
                    reciprocal_rank += 1.0 / (rank + 1) as f64;
                }
            } else {
                none_cases += 1;
                false_injections += (!r.items.is_empty() && r.none_p < 0.5) as usize;
            }
        }
        latencies.sort_by(f64::total_cmp);
        reports.push(json!({"mode": name, "answerable": answerable, "top1": hits as f64 / answerable.max(1) as f64,
            "mrr": reciprocal_rank / answerable.max(1) as f64, "none_cases": none_cases, "false_injections": false_injections,
            "max_none_probability_drift": none_drift, "p50_us": latencies[latencies.len()/2],
            "p95_us": latencies[((latencies.len()-1) as f64 * 0.95).ceil() as usize]}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"dataset": args.dataset, "train_passes": args.train_passes,
        "embedder": args.model.map_or("hashing".to_string(), |p| p.display().to_string()), "results": reports})
        )?
    );
    Ok(())
}
