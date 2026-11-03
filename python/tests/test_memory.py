import json
import os
from pathlib import Path

import pytest

from mneme import Memory, MnemeError

MODEL = Path(__file__).resolve().parents[2] / "models" / "potion-base-8M"


@pytest.fixture
def mem(tmp_path):
    m = Memory(tmp_path / "vault", model=MODEL if MODEL.exists() else None, user_name="Sam", assistant_name="Nova")
    yield m
    m.close()


def fake_llm(answer):
    calls = []

    def llm(prompt):
        calls.append(prompt)
        return answer

    llm.calls = calls
    return llm


def test_remember_then_context_finds_it(mem):
    r = mem.remember("Dog", "Sam's dog is a beagle called Pixel.", type="fact")
    ctx = mem.context("c1", [{"role": "user", "content": "Pixel chewed my shoe again"}])
    assert r["id"] in ctx.block
    assert ctx.items and ctx.items[0]["id"] == r["id"]


def test_experimental_feedback_and_switch_reset(mem):
    saved = mem.remember("Dog", "Sam's dog is a beagle called Pixel.", type="fact")
    assert mem.configure_experiment(stigmergy=True, reservoir=True)["ok"]
    ctx = mem.context("experiment", [("user", "Tell me about Pixel")])
    assert ctx.fact_turn_id
    mem.feedback(ctx.fact_turn_id, used=[saved["id"]])
    again = mem.context("other", [("user", "Tell me about Pixel")])
    assert any(tag.startswith("stigmergy:") for item in again.items for tag in item["why"])
    assert mem.configure_experiment()["reservoir"] is False


def test_reservoir_switch_controls_python_history_window(mem, monkeypatch):
    turns = [("user", f"message {i}") for i in range(40)]
    original = mem.call
    seen = []
    def capture(op, **args):
        if op == "context":
            seen.append(len(args["turns"]))
        return original(op, **args)
    monkeypatch.setattr(mem, "call", capture)
    mem.context("base", turns)
    mem.call("configure_experiment", reservoir=True)
    mem.context("enabled", turns)
    mem.configure_experiment()
    mem.context("disabled", turns)
    assert seen == [3, 32, 3]


def test_after_turn_logs_and_extracts(mem):
    llm = fake_llm(json.dumps({"memories": [{"title": "Sister", "body": "Sam's sister Anna lives in Oslo.", "type": "fact"}]}))
    out = mem.after_turn("c1", "My sister Anna lives in Oslo", "Oh nice, Oslo is lovely!", llm=llm)
    assert out["stored"][0]["result"]["relation"] == "new"
    assert "Anna lives in Oslo" in llm.calls[0]
    hits = mem.recall("where does Anna live")["items"]
    assert any("Oslo" in h["text"] for h in hits)


def test_bad_llm_answer_is_skipped(mem):
    out = mem.after_turn("c1", "hi", "hello", llm=fake_llm("I can't do JSON today"))
    assert out["stored"] == []


def test_tool_calls_round_trip(mem):
    tools = mem.tools()
    assert {t["function"]["name"] for t in tools} >= {"recall", "remember", "forget", "get", "feedback"}
    saved = json.loads(mem.handle_tool_call("remember", '{"title": "Tea", "body": "Sam drinks rooibos."}'))
    found = json.loads(mem.handle_tool_call("recall", {"query": "what tea"}, conv="c1"))
    assert found["items"][0]["id"] == saved["id"]
    assert "error" in json.loads(mem.handle_tool_call("forget", {"id": "no-such-id"}))


def test_chat_log_survives_reopen(tmp_path):
    vault = tmp_path / "v"
    model = MODEL if MODEL.exists() else None
    with Memory(vault, model=model, user_name="Sam") as m:
        m.log("c1", [("user", "We adopted a hedgehog named Spike today!"), ("assistant", "Spike! Tell me everything.")])
    with Memory(vault, model=model) as m:
        hits = m.recall("hedgehog Spike")["items"]
        assert hits and hits[0]["source"] == "transcript"
        assert "Sam: We adopted" in m.get(hits[0]["id"])[0]["text"]


def test_vault_opens_once(tmp_path):
    model = MODEL if MODEL.exists() else None
    with Memory(tmp_path / "v", model=model):
        with pytest.raises(RuntimeError):
            Memory(tmp_path / "v", model=model)


def test_closed_memory_refuses(tmp_path):
    m = Memory(tmp_path / "v", model=MODEL if MODEL.exists() else None)
    m.close()
    with pytest.raises(MnemeError):
        m.stats()


def test_context_leaves_out_the_live_conversation_transcript(mem):
    long = "We talked about the lighthouse at Hornby and the 212 steps. " * 20
    mem.log("old", [("user", long, "2026-01-01T10:00:00+00:00")])
    mem.flush()
    mem.log("live", [("user", long), ("assistant", "Yes, the lighthouse!")])
    mem.flush()
    ctx = mem.context("live", [{"role": "user", "content": "the lighthouse at Hornby"}])
    convs = [it["title"] for it in ctx.items]
    assert ctx.items, "the old conversation is found"
    assert all("2026-01-01" in t for t in convs), convs

