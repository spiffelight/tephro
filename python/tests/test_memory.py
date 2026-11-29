from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest

from tephro import Memory, TephroError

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
    with pytest.raises(TephroError):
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


def test_thread_safe_concurrent_access_and_compact(mem):
    def worker(i: int):
        r = mem.remember(f"Topic {i}", f"Worker {i} investigates quantum sensor {i}.", op_id=f"op-{i}")
        hits = mem.recall(f"quantum sensor {i}")["items"]
        ctx = mem.context(f"conv-{i}", [{"role": "user", "content": f"status of quantum sensor {i}"}])
        return r["id"], len(hits), len(ctx.block)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(24)))

    assert len(results) == 24
    assert all(nhits >= 1 and blen > 20 for _, nhits, blen in results)
    for rid, _, _ in results[:10]:
        mem.forget(rid)
    res = mem.compact()
    assert res["compacted"] is True
    assert res["stats"]["notes"] == 14


def test_config_overrides_stemming_and_static_colbert_abstention(tmp_path):
    model = MODEL if MODEL.exists() else None
    with Memory(tmp_path / "v", model=model, watch=False, config={"stem_bm25": True, "maxsim_weight": 2.0}) as m:
        art = m.remember("Art", "Melanie loves painting watercolors of mountain lakes and plays the clarinet.")
        m.remember("Groceries", "Bought oat milk, sourdough bread, and olive oil.")
        hits = m.recall("What musical instrument does Melanie play and what has she painted?")["items"]
        assert hits and hits[0]["id"] == art["id"]
        unrelated = m.recall("quantum chromodynamics lattice gauge theory")
        assert unrelated["status"] == "none"
        m.forget(art["id"])
        after = m.recall("Melanie clarinet watercolors")["items"]
        assert all(h["id"] != art["id"] for h in after)


@pytest.mark.skipif(not MODEL.exists(), reason="requires potion-base-8M static model")
def test_speaker_scoped_attribution_prefers_named_speaker_utterance(tmp_path):
    with Memory(tmp_path / "v", model=MODEL, user_name="Caroline", assistant_name="Melanie", watch=False) as m:
        # Chunk 1: Caroline painted a sunset; Melanie only compliments her.
        m.log(
            "s1",
            [
                ("user", "I just finished painting a bright sunset over the ocean today, Melanie!"),
                ("assistant", "Wow Caroline, that sounds awesome and so relaxing!"),
            ],
        )
        c1 = m.flush()[0]
        # Chunk 2: Melanie herself painted a horse and went running to de-stress.
        m.log(
            "s2",
            [
                ("user", "What have you been up to this weekend, Melanie?"),
                ("assistant", "I painted a wild horse on wooden canvas and went running to de-stress!"),
            ],
        )
        c2 = m.flush()[0]

        r_paint = m.recall("What has Melanie painted?", transcript=True)["items"]
        assert r_paint[0]["id"] == c2
        r_stress = m.recall("What does Melanie do to destress?", transcript=True)["items"]
        assert r_stress[0]["id"] == c2
        r_caroline = m.recall("What has Caroline painted?", transcript=True)["items"]
        assert r_caroline[0]["id"] == c1


def test_import_export_zip_and_dictionary_typo_guard(tmp_path):
    import zipfile

    export_zip = tmp_path / "chatgpt-export.zip"
    chatgpt_payload = [
        {
            "id": "conv-zip-1",
            "create_time": 1716000000.0,
            "current_node": "m2",
            "mapping": {
                "m1": {
                    "id": "m1",
                    "parent": None,
                    "message": {
                        "author": {"role": "user"},
                        "create_time": 1716000005.0,
                        "content": {"parts": ["Mirela taught me porcelain throwing on Tuesday."]},
                    },
                },
                "m2": {
                    "id": "m2",
                    "parent": "m1",
                    "message": {
                        "author": {"role": "assistant"},
                        "create_time": 1716000010.0,
                        "content": {"parts": ["Porcelain takes steady centering!"]},
                    },
                },
            },
        }
    ]
    with zipfile.ZipFile(export_zip, "w") as zf:
        zf.writestr("conversations.json", json.dumps(chatgpt_payload))

    model = MODEL if MODEL.exists() else None
    with Memory(tmp_path / "v", model=model, watch=False) as m:
        rep = m.import_export(export_zip)
        assert rep["conversations"] == 1 and rep["turns"] == 2
        rep_again = m.import_export(export_zip)
        assert rep_again["conversations"] == 0 and rep_again["skipped_existing"] == 1

        # Name typo (`Mirella` -> `mirela`) finds the imported chat, while real English words
        # absent from the vault (`quantum`, `parrot`) never false-match and abstain cleanly.
        hits = m.recall("What did Mirella teach on Tuesday?")["items"]
        assert hits and "porcelain" in hits[0]["text"]
        assert m.recall("quantum chromodynamics lattice")["status"] == "none"


def test_in_memory_ephemeral_store():
    model = MODEL if MODEL.exists() else None
    with Memory(":memory:", model=model) as m:
        assert m.vault is None
        m.remember("Favorite editor", "Uses Neovim with Lua config")
        ctx = m.context("c1", [{"role": "user", "content": "Which editor do I use?"}])
        assert "Neovim" in ctx.block
