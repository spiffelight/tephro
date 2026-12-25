"""Small offline gates. No downloads, model process or private datasets."""
import contextlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import atomicchat
import benchmark as b
from bench_checks import TARGETS, check_funnel, fingerprint, summary, validate_panels
from tephro import ConversationReader


def test_archived_scores_and_tradeoff():
    result = b.archive_report()
    assert result["eligible"] and not result["default_safe"]
    assert result["conservative_net"] == 5
    assert result["warnings"] == ["supported accuracy regressed"]
    assert result["medians"]["tokens"] == [2036.5, 1327.5]
    assert result["paired_95_pp"] == pytest.approx([100 * 4 / 60, 100 * 16 / 60])


def test_fail_closed():
    check_funnel(dict(TARGETS, unknown_labels=2))
    with pytest.raises(ValueError, match="base_all"):
        check_funnel(dict(TARGETS, unknown_labels=2, base_all=1302))
    with pytest.raises(ValueError):
        validate_panels({("timeline", "screen"): []})
    with pytest.raises(ValueError):
        summary([], "screen")
    for field in ("tokens", "seconds"):
        rows = b.read(b.ARCHIVE)["rows"]
        for row in rows:
            row[field][1] = row[field][0] * 2
        assert not summary(rows, "archive")["eligible"]


def test_real_reader_selection_regression():
    rows = [(i, "2024-02-29", "Pat", "I ran a race.") for i in range(50)]
    rows += [(50, "2024-03-01", "Kim", "I bought a kayak yesterday.")]
    reader = ConversationReader(rows, timeline=True)
    ids, _, prompt = reader.prepare_person("When did Kim buy a kayak?", range(32, 51), person="Kim")
    assert ids == [32, 33, 34, 35, 36, 37, 50]
    assert "29 February 2024" in prompt
    ids, _, prompt = reader.prepare("When did Kim buy a kayak?", [0])
    assert ids == [0, 50]
    assert "29 February 2024" in prompt


def test_model_and_decode_cache_identity():
    case = dict(key="q", prompts=[([], "system", "question")] * 2)
    def key(model, temperature):
        plan = b.plan([case], "person", "screen", "data", "source",
                      dict(shards=model, temperature=temperature))
        return b.cache_key(dict(id=fingerprint(plan)), case, 0)
    assert len({key("A", 0), key("B", 0), key("A", 1)}) == 3


def test_resume_review_and_integrity(tmp_path):
    cases = [dict(key=str(i), pair=i // 2, kind="supported" if i % 2 else "swapped",
                  prompts=[[[0], "s", f"base{i}"], [[0], "s", f"new{i}"]],
                  prepare=[0.1, 0.1], question="q", reference="ref",
                  evidence=[[0, "2024-01-01", "A", "Fact"]], gold=[0])
             for i in range(10)]
    plan = b.plan(cases, "person", "screen", "data", "source", {})
    meta = dict(id=fingerprint(plan), snapshot=fingerprint(cases), plan=plan, salt="test")
    b.write(tmp_path / "manifest.json", meta)
    b.write(tmp_path / "cases.json", cases)
    calls = []
    @contextlib.contextmanager
    def manager(*args):
        def generate(system, user):
            if len(calls) == 3 and not failed:
                raise TimeoutError("simulated interruption")
            calls.append(user)
            return dict(text=user, elapsed=1, output=1, tokens=10, output_tps=5,
                        finish="length" if user == "new1" else "stop", rss=20, free_ram=50)
        yield generate

    failed = False
    with pytest.raises(TimeoutError):
        b.complete(tmp_path, meta, cases, None, manager)
    with pytest.raises(ValueError, match="Incomplete run"):
        b.template(tmp_path, meta, cases)
    failed = True
    b.complete(tmp_path, meta, cases, None, manager)
    b.complete(tmp_path, meta, cases, None, None)
    assert len(calls) == len(set(calls)) == 20
    b.template(tmp_path, meta, cases)
    path = tmp_path / "review.json"
    with pytest.raises(ValueError, match="Review every"):
        b.report(tmp_path)
    review = b.read(path)
    for row in review:
        row.update(correct=[text.startswith("new") for text in row["answers"]],
                   ambiguous=False, reason="Verified against fact")
    b.write(path, review)
    stats = b.report(tmp_path)
    assert stats["correct"] == [0, 10] and stats["capped"] == [0, 1]
    assert stats["changed_prompts"] == 10 and stats["changed_correct"] == [0, 10]
    assert stats["changed_median_seconds"] == [1.1, 1.1]
    review[0]["answers"].reverse()
    b.write(path, review)
    with pytest.raises(ValueError, match="edited"):
        b.report(tmp_path)
    answer = next((tmp_path / "answers").glob("*.json"))
    item = b.read(answer)
    item["answer"]["text"] = "modified"
    b.write(answer, item)
    with pytest.raises(ValueError, match="Corrupt"):
        b.complete(tmp_path, meta, cases, None, manager)
    b.write(tmp_path / "cases.json", [])
    with pytest.raises(ValueError, match="Cases missing"):
        b.frozen(tmp_path)


def test_occupied_port_is_untouched(monkeypatch, tmp_path):
    connection = SimpleNamespace(pid=123, laddr=SimpleNamespace(port=8080), status="LISTEN")
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(net_connections=lambda _: [connection]))
    with pytest.raises(RuntimeError, match="occupied"):
        with atomicchat.server(None, tmp_path, {}):
            pytest.fail("Port already occupied")


def test_launcher_exit_race():
    class Gone(Exception):
        pass
    def terminate():
        raise Gone
    atomicchat.stop(SimpleNamespace(is_running=lambda: True, terminate=terminate),
                    SimpleNamespace(NoSuchProcess=Gone))


def test_split_leakage_and_unpaired_inputs():
    panels = {}
    for mode in ("timeline", "person", "adaptive"):
        for stage, n in (("screen", 10), ("milestone", 40), ("archive", 60)):
            if mode != "person" and stage == "archive":
                continue
            rows = []
            for i in range(n):
                key = f"{mode} {stage} {i}"
                kind = "swapped" if mode != "timeline" and i % 2 else "supported"
                rows.append(dict(key=key, question=key, pair=i // 2, kind=kind))
            panels[mode, stage] = rows
    validate_panels(panels)
    panels["person", "milestone"][0]["question"] = "PERSON screen 0?"
    with pytest.raises(ValueError, match="Repeated"):
        validate_panels(panels)
    panels["person", "milestone"][0].update(question="new", kind="swapped")
    with pytest.raises(ValueError, match="Missing matched"):
        validate_panels(panels)


def test_milestone_requires_reviewed_screen(tmp_path, monkeypatch):
    args = SimpleNamespace(command="compare", stage="milestone", dataset=None, model=None,
                           mode="person", out=tmp_path, launcher=__file__)
    monkeypatch.setattr(b, "collect", lambda *a: ({"dataset": b.read(b.ARCHIVE)["dataset"]}, {}))
    monkeypatch.setattr(b, "identity", lambda *a: pytest.fail("Model accessed before screening"))
    with pytest.raises(ValueError, match="Complete the screen"):
        b.execute(args)
    assert not (tmp_path / "person/milestone").exists()


def test_adaptive_checks_both_speakers_and_retains_late_corrections():
    rows = [(0, "2024-01-01", "Ali", "I bought a boat."),
            (1, "2024-01-02", "Bo", "My boat is blue.")]
    rows.extend((i, "2024-01-03", "Ali", "Nice day.") for i in range(2, 31))
    rows.append((31, "2024-01-04", "Bo", "Correction, it is green."))
    reader = ConversationReader(rows)
    q = "What color is Bo's boat?"
    ids, system, prompt = reader.prepare_adaptive(q, iter([999, 1, 1, *range(32)]))
    assert ids == [0, *range(2, 20), 1, 31]
    assert "Both speakers" in system and "green" in prompt
    ids, system, prompt = reader.prepare_adaptive(q, [0, 2, 1])
    assert ids == [0, 2, 1] and "green" not in prompt
    assert reader.prepare_adaptive(q, []) == reader.prepare(q, [])


def test_adaptive_does_not_infer_ownership_from_questions():
    reader = ConversationReader([(1, "2024-01-01", "Ali", "My boat is blue."),
                                 (2, "2024-01-01", "Bo", "Is my boat new?")])
    ids, system, prompt = reader.prepare_adaptive("What color is Bo's boat?", [1, 2])
    assert ids == [1, 2] and "other speaker" in system and "Not enough information" in system
    assert "Ali: My boat" in prompt and "Bo: Is my" in prompt


def test_adaptive_preserves_general_and_timeline_paths():
    rows = [(1, "2024-01-01", "Ali", "I painted a boat."),
            (2, "2024-01-02", "Bo", "I like boats.")]
    reader = ConversationReader(rows, timeline=True)
    for q in ["When did Ali paint a boat?", "What would Ali do with a boat?",
              "What boat did Ali and Bo paint?", "How many boats does Ali have?",
              "Which boat did Alice paint?", "What city did Ali live in?"]:
        assert reader.prepare_adaptive(q, iter([1, 2])) == reader.prepare(q, [1, 2])
    q = "What boat did Ali paint?"
    for more in [[(3, "2024-01-03", "Cal", "My boat!")], [(3, "2024-01-03", "", "?")]]:
        reader = ConversationReader(rows + more)
        assert reader.prepare_adaptive(q, iter([1, 2])) == reader.prepare(q, [1, 2])
