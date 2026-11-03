"""Evaluator checks: evidence mapping, split integrity and multi-hop metrics."""
import importlib.util
from pathlib import Path

from mneme import Memory
ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("locomo_adaptive", ROOT / "eval/locomo_adaptive.py")
EVAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVAL)


def test_question_split_groups_duplicates_and_ignores_answer_labels():
    questions = [{"question": f"question {i}", "answer": "original"} for i in range(20)]
    questions.append({"question": "  QUESTION 3  ", "answer": "different"})
    train, test = EVAL.split_questions(questions, "sample", 7, .3)
    train_keys = {EVAL.question_key("sample", q["question"]) for q in train}
    test_keys = {EVAL.question_key("sample", q["question"]) for q in test}
    assert train_keys.isdisjoint(test_keys)
    assert len(train) + len(test) == len(questions)
    changed = [{**q, "answer": "held-out answer must not select a split"} for q in questions]
    changed_train, _ = EVAL.split_questions(changed, "sample", 7, .3)
    assert [q["question"] for q in train] == [q["question"] for q in changed_train]


def test_metrics_distinguish_one_supporting_chunk_from_all_support():
    result = {"items": [{"id": "wrong"}, {"id": "a"}, {"id": "other"}]}
    score = EVAL.score(result, {"a", "b"})
    assert score["any@1"] == 0
    assert score["any@5"] == 1
    assert score["all@10"] == 0
    assert score["mrr"] == .5


def test_bootstrap_pairs_question_rows_within_conversations():
    baseline = [{"sample_id": f"c{i}", "key": f"q{j}", "mrr": 0.0} for i in range(10) for j in range(2)]
    improved = [{**r, "mrr": 1.0} for r in reversed(baseline)]
    interval = EVAL.paired_cluster_interval(improved, baseline, "mrr")
    assert interval == {"gain": 1.0, "cluster_bootstrap_95ci": [1.0, 1.0]}


def test_ingestion_maps_each_turn_to_the_chunk_containing_its_text(tmp_path):
    model = tmp_path / "explicit-hashing-fallback"
    turns = [{"dia_id": f"D1:{i}", "speaker": "A" if i % 2 else "B",
              "text": f"MARKER_D1:{i} " + "conversation details " * 15} for i in range(1, 9)]
    sample = {"conversation": {"speaker_a": "A", "speaker_b": "B",
              "session_1_date_time": "1:00 pm on 01 January, 2023", "session_1": turns}}
    vault = tmp_path / "vault"
    mapping = EVAL.ingest(sample, vault, model)
    assert len(set(mapping.values())) > 1, "exercise automatic chunk flushes"
    with Memory(vault, model=model, watch=False) as mem:
        for turn in turns:
            note = mem.get(mapping[turn["dia_id"]])[0]
            assert f"MARKER_{turn['dia_id']}" in note["text"]


def test_full_runner_never_trains_on_heldout_questions(tmp_path, monkeypatch):
    feedback = []
    class SpyMemory:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def configure_experiment(self, **kwargs):
            pass
        def call(self, op, **kwargs):
            assert op == "context"
            return {"turn_id": kwargs["conv"], "items": [{"id": "a"}, {"id": "b"}], "none_p": .2}
        def feedback(self, turn_id, **kwargs):
            feedback.append((turn_id, kwargs))
    monkeypatch.setattr(EVAL, "Memory", SpyMemory)
    monkeypatch.setattr(EVAL, "ingest", lambda *args: {"D1:1": "a", "D1:2": "b"})
    questions = [{"question": f"question {i}", "category": 1, "evidence": [f"D1:{1+i%2}"]} for i in range(8)]
    # Exact same question with a different annotation must have its own metric row.
    questions.append({**questions[0], "evidence": ["D1:2"]})
    sample = {"sample_id": "fixture", "qa": questions}
    train, test = EVAL.split_questions(questions, "fixture", 7, .5)
    report = EVAL.run([sample], tmp_path / "model", tmp_path, train_fraction=.5)
    assert len(feedback) == len(train) * 4
    assert all(turn_id.startswith("train-") for turn_id, _ in feedback)
    assert all(set(kwargs) == {"used", "rejected"} for _, kwargs in feedback)
    assert report["results"]["feedback_holdout"]["baseline"]["questions"] == len(test)
    assert report["results"]["cold"]["baseline"]["paired_vs_baseline"]["mrr"]["gain"] == 0
