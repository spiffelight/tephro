"""Local LoCoMo evidence retrieval: cold and held-out-feedback four-way ablations.

No LLM, extraction, generated answers or judging. Uses the real Python package,
the same transcript ingestion for every mode, and a fixed query-hash split.
"""
import argparse
import collections
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import tempfile
import time

from mneme import Memory

ROOT = Path(__file__).resolve().parents[1]
MODES = {"baseline": (False, False), "stigmergy": (True, False),
         "reservoir": (False, True), "both": (True, True)}
AS_OF = "2026-01-01T00:00:00Z"


def sessions(conv):
    for n in sorted(int(m[1]) for k in conv if (m := re.fullmatch(r"session_(\d+)", k))):
        when = datetime.strptime(conv[f"session_{n}_date_time"], "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)
        yield n, when, conv[f"session_{n}"]


def ingest(sample, vault, model):
    """Map each evidence dialogue id to the transcript chunk that actually stores it."""
    conv, mapping = sample["conversation"], {}
    with Memory(vault, model=model, user_name=conv["speaker_a"],
                assistant_name=conv["speaker_b"], watch=False) as mem:
        for n, when, turns in sessions(conv):
            pending = []
            for i, turn in enumerate(turns):
                text = turn["text"]
                if turn.get("blip_caption"):
                    text += f" [shares a photo: {turn['blip_caption']}]"
                pending.append(turn["dia_id"])
                role = "user" if turn["speaker"] == conv["speaker_a"] else "assistant"
                written = mem.log(f"session-{n}", [{"role": role, "text": text,
                    "at": (when + timedelta(seconds=30 * i)).isoformat()}])
                if written:
                    assert len(written) == 1, "one log_turn must flush at most one chunk"
                    mapping.update(dict.fromkeys(pending, written[0]))
                    pending = []
            written = mem.flush()
            if pending:
                assert len(written) == 1, "every remaining dialogue id must have one chunk"
                mapping.update(dict.fromkeys(pending, written[0]))
    expected = {t["dia_id"] for _, _, ts in sessions(conv) for t in ts}
    assert set(mapping) == expected, "incomplete evidence-to-chunk mapping"
    return mapping


def question_key(sample_id, question):
    normalized = " ".join(question.lower().split())
    return hashlib.sha256((sample_id + "\0" + normalized).encode()).hexdigest()


def split_questions(questions, sample_id, seed, train_fraction):
    # Hashing keeps exact duplicate questions together and avoids order-dependent splits.
    groups = collections.defaultdict(list)
    for q in questions:
        groups[question_key(sample_id, q["question"])].append(q)
    keys = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest())
    cut = int(len(keys) * train_fraction)
    return ([q for k in keys[:cut] for q in groups[k]],
            [q for k in keys[cut:] for q in groups[k]])


def observe(mem, q, conv, k):
    return mem.call("context", mode="compact", conv=conv,
                    turns=[{"role": "user", "text": q["question"]}], chunks=k,
                    as_of=AS_OF)


def score(result, gold):
    ids = [item["id"] for item in result["items"]]
    ranks = [i + 1 for i, note in enumerate(ids) if note in gold]
    return {**{f"any@{k}": int(bool(gold.intersection(ids[:k]))) for k in (1, 5, 10)},
            **{f"all@{k}": int(gold.issubset(ids[:k])) for k in (1, 5, 10)},
            "mrr": 1 / min(ranks) if ranks else 0.0}


def aggregate(rows):
    fields = ["any@1", "any@5", "any@10", "all@1", "all@5", "all@10", "mrr"]
    latency = sorted(r["latency_us"] for r in rows)
    return {"questions": len(rows),
            **{f: sum(r[f] for r in rows) / max(1, len(rows)) for f in fields},
            "p50_us": latency[len(latency) // 2] if latency else None,
            "p95_us": latency[min(len(latency) - 1, int(len(latency) * .95))] if latency else None,
            "max_none_drift": max((r["none_drift"] for r in rows), default=0),
            "by_category": {str(cat): {"questions": len(sub),
                "any@10": sum(r["any@10"] for r in sub) / len(sub)}
                for cat in (1, 2, 3, 4) if (sub := [r for r in rows if r["category"] == cat])}}


def paired_cluster_interval(rows, baseline, metric, seed=7):
    base = {(r["sample_id"], r["key"]): r for r in baseline}
    clusters = collections.defaultdict(list)
    for r in rows:
        clusters[r["sample_id"]].append(r[metric] - base[(r["sample_id"], r["key"])][metric])
    keys, rng = sorted(clusters), random.Random(seed)
    means = []
    for _ in range(2000):
        selected = [rng.choice(keys) for _ in keys]
        values = [x for key in selected for x in clusters[key]]
        means.append(sum(values) / len(values))
    means.sort()
    values = [x for key in keys for x in clusters[key]]
    return {"gain": sum(values) / len(values), "cluster_bootstrap_95ci": [means[49], means[1949]]}


def run(data, model, workdir, seed=7, train_fraction=.3):
    rows = {phase: {mode: [] for mode in MODES} for phase in ("cold", "feedback_holdout")}
    coverage, training = [], []
    for sample in data:
        sid = sample["sample_id"]
        vault = workdir / sid
        mapping = ingest(sample, vault, model)
        eligible, skipped = [], collections.Counter()
        for qa_index, q in enumerate(sample["qa"]):
            if q.get("category") not in (1, 2, 3, 4):
                continue
            if not q.get("evidence"):
                skipped["empty_evidence"] += 1
            elif any(e not in mapping for e in q["evidence"]):
                skipped["unmapped_evidence"] += 1
            else:
                eligible.append({**q, "_qa_index": qa_index})
        train, test = split_questions(eligible, sid, seed, train_fraction)
        if not train or not test:
            raise ValueError(f"{sid} has an empty split")
        train_support = {mapping[e] for q in train for e in q["evidence"]}
        coverage.append({"sample_id": sid, "dialogue_turns": len(mapping), "chunks": len(set(mapping.values())),
            "eligible": len(eligible), "skipped": dict(skipped), "train": len(train), "test": len(test),
            "test_questions_sharing_training_chunks": sum(bool(train_support.intersection(mapping[e] for e in q["evidence"])) for q in test)})
        baseline_none = {}
        for phase in rows:
            for mode, (stigmergy, reservoir) in MODES.items():
                with Memory(vault, model=model, watch=False) as mem:
                    mem.configure_experiment(stigmergy=stigmergy, reservoir=reservoir)
                    feedback_count = 0
                    if phase == "feedback_holdout":
                        for i, q in enumerate(train):
                            gold = {mapping[e] for e in q["evidence"]}
                            r = observe(mem, q, f"train-{i}", 30)
                            used = [it["id"] for it in r["items"] if it["id"] in gold]
                            rejected = [it["id"] for it in r["items"] if it["id"] not in gold]
                            # used avoids invoking baseline alias learning via `correct`.
                            # A unique conversation prevents rejection/session carryover.
                            mem.feedback(r["turn_id"], used=used, rejected=rejected)
                            feedback_count += len(used)
                        training.append({"sample_id": sid, "mode": mode, "positive_returned_labels": feedback_count})
                    for i, q in enumerate(eligible if phase == "cold" else test):
                        gold = {mapping[e] for e in q["evidence"]}
                        started = time.perf_counter()
                        r = observe(mem, q, f"test-{i}", 10)
                        elapsed = (time.perf_counter() - started) * 1e6
                        key = f"{question_key(sid, q['question'])}:{q['_qa_index']}"
                        if mode == "baseline":
                            baseline_none[(phase, key)] = r["none_p"]
                        rows[phase][mode].append({"sample_id": sid, "key": key, "category": q["category"],
                            **score(r, gold), "latency_us": elapsed,
                            "none_drift": abs(r["none_p"] - baseline_none[(phase, key)])})
        print(f"{sid}: {len(eligible)} cold questions, {len(train)}/{len(test)} feedback train/test", flush=True)
    return {"protocol": "LoCoMo evidence retrieval; no answer generation or judge", "seed": seed,
        "train_fraction": train_fraction, "as_of": AS_OF, "training_retrieval_k": 30, "test_retrieval_k": 10,
        "split": "Normalized-question hash groups within each conversation. Shared evidence is allowed and reported; this measures within-vault personalization, not unseen-conversation transfer. QA has no chronological timestamps.",
        "input_history": "One question only in every mode: standard LoCoMo QA does not supply preceding dialogue turns. Temporal reservoir behavior is tested separately.",
        "feedback": "Oracle evidence labels on train only; returned gold chunks used, other returned chunks rejected. Annotations may omit alternative valid evidence. No correct field, alias fitting, refit, session carryover or test feedback.",
        "coverage": coverage, "training": training,
        "results": {phase: {mode: {**aggregate(rs), "paired_vs_baseline": {
            metric: paired_cluster_interval(rs, modes["baseline"], metric, seed) for metric in ("any@1", "any@10", "mrr")}}
            for mode, rs in modes.items()} for phase, modes in rows.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "datasets/locomo/locomo10.json")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--train-fraction", type=float, default=.3)
    p.add_argument("--conversations", type=int, default=10)
    p.add_argument("--build-profile", choices=("release", "development", "unspecified"), default="unspecified",
                   help="Record how the installed native extension was built; does not rebuild it")
    args = p.parse_args()
    if not 0 < args.train_fraction < 1 or args.conversations < 1:
        p.error("need 0 < train-fraction < 1 and at least one conversation")
    if not all((args.model / f).is_file() for f in ("config.json", "tokenizer.json", "model.safetensors")):
        p.error("model must be a real local static embedding model, not the hashing fallback")
    data = json.loads(args.data.read_text())[:args.conversations]
    with tempfile.TemporaryDirectory(prefix="mneme-locomo-") as tmp:
        report = run(data, args.model, Path(tmp), args.seed, args.train_fraction)
    report["provenance"] = {"dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "dataset_source": "https://github.com/snap-research/locomo", "model": args.model.name,
        "model_sha256": hashlib.sha256((args.model / "model.safetensors").read_bytes()).hexdigest(),
        "extension_build_profile": args.build_profile,
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if report["provenance"]["dataset_sha256"] == "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4":
        report["provenance"]["dataset_revision"] = "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({phase: {mode: {k: v for k, v in result.items() if k in ("questions", "any@1", "any@5", "any@10", "mrr", "max_none_drift")}
        for mode, result in modes.items()} for phase, modes in report["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
