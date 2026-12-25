from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest

from tephro import Context, DialogueTurn, Memory, TephroError, plan_question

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


@pytest.mark.parametrize("question,kind", [
    ("  HOW   MANY trips? ", "count"), ("How often does Sam swim?", "frequency"),
    ("How long did it take?", "duration"), ("When did Sam arrive?", "date"),
    ("Who helped?", "person"), ("Where did Nova go?", "location"),
    ("Why did Sam move?", "reason"), ("Which towns did Sam visit?", "list"),
    ("Did Sam travel?", "yes_no"), ("What is the status?", "fact"),
])
def test_cortex_plan(question, kind):
    plan = plan_question(question)
    assert plan.answer_type == kind
    assert plan.profile == ("memory" if kind == "fact" else "reasoning")
    marked = plan_question(question, dialogue=True)
    assert marked.profile == ("evidence" if kind in {"count", "frequency"} else "speaker")


def test_cortex_routes_without_altering_retrieval(mem):
    with pytest.raises(ValueError):
        plan_question("  ")
    question = "Which towns did Sam visit?"
    key = mem.remember("Sam", "I visited Uppsala.", about_turn="dialogue/trip/1")["id"]
    before = mem.call("stats")
    plan = plan_question(question, dialogue=True)
    assert plan.target == "towns" and mem.call("stats") == before
    assert key in mem.context("trip", [("user", question)], profile=plan.profile).excerpts


@pytest.mark.parametrize("phrase,window", [
    ("February 2024", ("2024-02-01", "2024-02-29")),
    ("29th February 2024", ("2024-02-29",) * 2),
    ("May 3rd, 2024", ("2024-05-03",) * 2),
    ("2024-11-02", ("2024-11-02",) * 2),
    ("2023-02-29", None), ("February 30, 2024", None),
    ("last March", None), ("2023", None), ("after June 2024", None),
    ("as of June 2024", None), ("March or April 2024", None),
    ("May 1–3, 2024", None), ("June 2023 and June 2024", None),
])
def test_cortex_calendar(phrase, window):
    assert plan_question(f"What happened {phrase}?").date_window == window


def test_cortex_soft_dates(mem):
    def save(thread, date, place):
        return mem.remember("Sam", f"Zanzibar trip to {place}.", created=date,
                            about_turn=f"dialogue/{thread}/1")["id"]

    jan = save("a", "2024-01-05", "Stone Town")
    mar = save("b", "2024-03-05", "Nungwi")
    future = save("c", "2025-03-05", "Paje")
    question = "Which Zanzibar trip did Sam take in January 2024?"
    msg = [("user", question)]
    opts = dict(trace=True, as_of="2024-12-01", features={"dialogue_usage": 0, "semantic_search": 0})
    ctx = mem.cortex_context("dated", iter(msg), **opts)
    assert ctx.trace["profile"] == "speaker"
    assert ctx.trace["date_window"] == ["2024-01-01", "2024-01-31"]
    assert ctx.excerpts == [jan, mar] and future not in ctx.excerpts
    assert "[2024-01-05] Sam: Zanzibar trip to Stone Town." in ctx.block
    assert mem.cortex_context("one", msg, chunks=1, **opts).excerpts == [jan]
    march = [("user", question.replace("January", "March"))]
    assert mem.cortex_context("other", march, **opts).excerpts == [mar, jan]
    missing = [("user", question.replace("January", "April"))]
    assert set(mem.cortex_context("missing", missing, **opts).excerpts) == {jan, mar}
    hidden = mem.call("context", conv="excluded", turns=[dict(role="user", text=question)],
                      profile="speaker", date_window=ctx.trace["date_window"], exclude=[jan], **opts)
    assert hidden["excerpts"] == [mar]
    for flag in ["temporal_reasoning", "reranking"]:
        opts["features"] = {"dialogue_usage": 0, "semantic_search": 0, flag: 0}
        off = mem.cortex_context(flag, msg, **opts)
        assert "date_window" not in off.trace
        assert off.excerpts == mem.context(flag + "-base", msg, profile="speaker", **opts).excerpts
        if flag == "temporal_reasoning":
            assert "[2024-" not in off.block


def test_cortex_source_dates_fit_whole_messages(mem):
    bodies = {}
    for i in range(35):
        body = f"Zanzibar trip {i} " + "å" * 150
        key = mem.remember("Sam", body, created="2024-01-05", about_turn=f"dialogue/trip/{i}",
                           slot=dict(subject="trip", attribute=str(i), value="memo"))["id"]
        bodies[key] = body
    ctx = mem.cortex_context("small", [("user", "When did Sam take the Zanzibar trip?")],
                             features={"compact_evidence": 1}, trace=True)
    assert ctx.trace["answer_type"] == "date" and "date_window" not in ctx.trace
    assert 0 < len(ctx.excerpts) < len(bodies) and len(ctx.block.encode()) <= 8500
    assert ctx.block.splitlines()[1:] == [f"[2024-01-05] Sam: {bodies[k]}" for k in ctx.excerpts]


@pytest.mark.parametrize("flag,question,distractor,answer", [
    ("geography", "Has Sam traveled to Portugal?", "Portugal travel", "I flew into Lisbon."),
    ("geography", "Does Sam live in Wisconsin?", "Wisconsin housing", "I moved to Green Bay."),
    ("geography", "Where did Sam live near Zurich?", "Zurich apartment", "I grew up in Switzerland."),
    ("concept_search", "Which sports does Sam play?", "Sports league", "I love playing tennis."),
    ("commonsense", "How often does Sam rehearse?", "Rehearse orchestra", "Twice a week."),
])
def test_cortex_indirect_evidence(mem, flag, question, distractor, answer):
    def save(i, body, date="2024-01-01"):
        return mem.remember("Sam", body, created=date, about_turn=f"dialogue/{i}/1",
                            slot=dict(subject="test", attribute=str(i), value="memo"))["id"]

    for i in range(75):
        save(i, f"{distractor} announcement number {i}")
    key = save(80, answer)
    future = save(81, answer + " More later.", "2026-01-01")
    flags = dict(dialogue_usage=0, semantic_search=0, concept_search=0, geography=0,
                 implicit_links=0, commonsense=0, multi_hop=0, expand_evidence=0)
    args = dict(as_of="2024-12-01", chunks=50)
    msg = [("user", question)]
    plain = mem.cortex_context("plain", msg, features=flags, **args)
    flags[flag] = 1
    result = mem.cortex_context("clue", msg, features=flags, **args)
    assert key not in plain.excerpts and key in result.excerpts
    assert future not in result.excerpts
    assert plain.excerpts[:10] == result.excerpts[:10]
    assert len(result.excerpts) == 50 and len(result.block.encode()) <= 12000
    profile = plan_question(question, dialogue=True).profile
    hidden = mem.call("context", conv="hidden", turns=[dict(role="user", text=question)],
                      profile=profile, features=flags, exclude=[key], **args)
    assert {key, future}.isdisjoint(hidden["excerpts"])


def test_cortex_implicit_links_require_visible_unambiguous_turns(mem):
    def save(thread, pos, who, body, label):
        return mem.remember(who, body, about_turn=f"dialogue/{thread}/{pos}",
                            slot=dict(subject="test", attribute=str(label), value="memo"))["id"]

    for i in range(80):
        detail = "marimba" if i < 11 else "music"
        save(i, 1, "Sam", f"Concert celebration {detail} number {i}", i)
    anchor = save("trip", 1, "Nova", "I played the marimba for the folks at the neighborhood fundraiser last week.", 90)
    answer = save("trip", 2, "Sam", "I enjoyed it.", 91)
    flags = dict(semantic_search=0, dialogue_usage=0, multi_hop=0, expand_evidence=0,
                 concept_search=0, geography=0, commonsense=0, implicit_links=1)
    def lookup(**kwargs):
        return mem.call("context", conv="test", profile="speaker", chunks=50, features=flags,
                        turns=[dict(role="user", text="How was marimba concert celebration music?")],
                        **kwargs)["excerpts"]
    flags["implicit_links"] = 0
    assert answer not in lookup()
    flags["implicit_links"] = 1
    assert answer in lookup()
    assert answer not in lookup(exclude=[anchor])
    save("trip", 2, "Sam", "It was wonderful.", 92)
    flags["implicit_links"] = 0
    base = lookup()
    flags["implicit_links"] = 1
    assert answer not in base and answer not in lookup()


def test_cortex_entity_scope(mem):
    def save(who, i, body):
        return mem.remember(who, body, created="2024-06-02", about_turn=f"dialogue/trip/{i}",
                            slot=dict(subject="test", attribute=str(i), value="memo"))["id"]

    alias = save("Nova", 1, "You can call me Star.")
    save("Nova", 2, "I rode the train to Porto.")
    save("Sam", 3, "Hey No, how was the ride?")
    flags = dict(dialogue_usage=0, semantic_search=0)
    msg = [("user", "Where did Star travel?")]

    def lookup(question, **extra):
        return mem.cortex_context("test", question, trace=True, features=dict(flags, **extra)).trace

    assert lookup(msg)["speaker"] == "Nova"
    assert "speaker" not in lookup(msg, entity_resolution=0)
    for limits in [dict(exclude=[alias]), dict(as_of="2024-01-01"), dict(context_since="2024-06-01")]:
        result = mem.call("context", conv="hidden", turns=[dict(role="user", text=msg[0][1])],
                          profile="speaker", trace=True, features=dict(flags, entity_resolution=1), **limits)
        assert "speaker" not in result["trace"]
    save("Sam", 4, "My nickname is Star!")
    assert "speaker" not in lookup(msg)
    assert "speaker" not in lookup([("user", "What did Sam and Nova do?")])
    directed = lookup([("user", "What did Nova recommend to Sam?")])
    assert directed["speaker"] == "Nova" and directed["directed"]


def test_cortex_join_sources(mem):
    def save(i, body, created="2024-03-20"):
        return mem.remember("Sam", body, created=created, about_turn=f"dialogue/{i}/1",
                            slot=dict(subject="test", attribute=str(i), value="memo"))["id"]

    for i in range(30):
        save(i, f"Spring activity calendar for the club number {i}")
    relative = save(30, "Yesterday I rode the ferry.", "2024-03-21")
    unrelated = save(31, "Yesterday I bought flowers.", "2024-05-01")
    greeting = save(32, "Hey Nov, I arrived safely.")
    flags = dict(dialogue_usage=0, semantic_search=0)
    question = [("user", "What spring activity did Sam do on March 20, 2024?")]
    ctx = mem.cortex_context("date", question, features=flags, chunks=4)
    assert relative in ctx.excerpts and unrelated not in ctx.excerpts
    assert "[2024-03-21] Sam: Yesterday" in ctx.block
    for flag in ["temporal_reasoning", "fact_join"]:
        off = mem.cortex_context(flag, question, features=dict(flags, **{flag: 0}), chunks=4)
        assert relative not in off.excerpts
    query = [("user", "What nickname does Sam use for Nova in the activity calendar?")]
    nick = mem.cortex_context("greeting", query, features=flags, chunks=4)
    assert greeting in nick.excerpts


def test_cortex_diversity_keeps_distinct_sources(mem):
    body = "The community garden needs six new planters."
    ids = []
    for i, (name, thread) in enumerate([("Sam", "a"), ("Sam", "a"), ("Sam", "b"), ("Nova", "a")]):
        ids.append(mem.remember(name, body, created="2024-04-04", about_turn=f"dialogue/{thread}/{i}",
                                slot=dict(subject="test", attribute=str(i), value="memo"))["id"])
    query = [("user", "What does Sam need for the community garden?")]
    flags = dict(dialogue_usage=0, semantic_search=0)
    result = mem.cortex_context("diverse", query, features=flags)
    plain = mem.cortex_context("plain", query, features=dict(flags, evidence_diversity=0))
    assert set(plain.excerpts) == set(ids)
    assert len(result.excerpts) == 3 and set(ids[2:]) <= set(result.excerpts)


def test_cortex_topic_expansion(mem):
    verbs = ["love", "hate", "practice", "avoid", "teach"]
    genres = ["jazz", "classical", "rock", "folk", "country", "pop", "guitar"]
    events = ["concerts", "festivals", "lessons", "theater", "music", "shows"]
    days = ["Monday", "Tuesday", "Wednesday", "Friday"]
    for i in range(110):
        body = (f"I {verbs[i % 5]} {genres[i % 7]} {events[i % 6]} "
                f"on {days[i % 4]} in the city {i}.")
        mem.remember("Sam", body, about_turn=f"dialogue/{i}/1",
                     slot=dict(subject="test", attribute=str(i), value="memo"))
    flags = dict(dialogue_usage=0, expand_evidence=1)
    query = [("user", "Which weekend plans did Sam have for music?")]
    wide = mem.cortex_context("wide", query, features=flags, trace=True)
    old = mem.cortex_context("old", query, features=dict(flags, semantic_inference=0))
    assert old.excerpts[:50] == wide.excerpts[:50]
    backend = mem.call("stats", trace=True)["embedder"]
    assert 0 <= wide.trace["semantic_added"] <= 8
    if backend.startswith("hash-"):
        assert wide.trace["semantic_added"] == 0
    elif MODEL.exists():
        assert wide.trace["semantic_added"] > 0
    for options in [dict(semantic_search=0), dict(expand_evidence=0)]:
        off = mem.cortex_context("off", query, features={**flags, **options}, trace=True)
        assert off.trace["semantic_added"] == 0


@pytest.mark.parametrize("kind", ["coverage", "corroboration", "duplicate"])
def test_cortex_conversation_ranking(mem, kind):
    bodies = {}

    def save(thread, position, body, who="Pat"):
        key = mem.remember(who, body, created="2025-01-01",
                           about_turn=f"dialogue/{thread}/{position}",
                           slot=dict(subject="turn", attribute=f"{thread}/{position}", value="message"))["id"]
        bodies[key] = f"{who}: {body}"
        return key

    direct = save("a", 1, "Indigo oboe, indigo oboe.")
    report = "The community planned an indigo oboe recital this season."
    lead = save("b", 1, report)
    other = save("b", 20, {
        "coverage": "The organizers reserved the museum for the piano on Saturday.",
        "corroboration": "I personally love indigo oboe performances on a rainy summer night.",
        "duplicate": report,
    }[kind], "Lee")
    for i in range(60):
        save(f"x{i}", 1, f"Transit announcement number {i}")
    question = "Indigo oboe museum?" if kind == "coverage" else "Indigo oboe?"

    def lookup(rank, consensus, exclude=()):
        flags = dict(semantic_search=0, dialogue_usage=0, evidence_diversity=0,
                     conversation_rank=rank, evidence_consensus=consensus)
        result = mem.call("context", conv="test", turns=[dict(role="user", text=question)],
                          profile="speaker", chunks=10, features=flags, exclude=list(exclude))
        ids = result["excerpts"]
        assert result["block"].splitlines()[1:] == [bodies[k] for k in ids]
        return ids

    original = lookup(0, 0)
    ranked = lookup(1, 1)
    assert sorted(original) == sorted(ranked)
    assert ranked == lookup(1, 1)
    assert lookup(1, 1, [other])[0] == direct
    if kind == "duplicate":
        assert ranked == original and original[0] == direct
    elif kind == "corroboration":
        assert original[0] == lookup(1, 0)[0] == direct
        assert ranked[0] == lookup(0, 1)[0] == lead
    else:
        assert ranked[0] == lookup(1, 0)[0] == lead


def test_compile_thread_keeps_source_order_and_visibility():
    ctx = Context("unchanged", "t", "ok", 0, excerpts=["a", "b", "c"])
    turns = {
        "a": DialogueTurn("a", 1, "Lee", "Any news?"),
        "b": DialogueTurn("b", 2, "Pat", "At the observatory."),
        "c": DialogueTurn("b", 1, "Lee", "Where is the telescope?"),
        "hidden": DialogueTurn("c", 1, "Pat", "Telescope at the observatory."),
    }
    ev = ctx.compile_evidence("Where is the telescope?", turns,
                              choices=["observatory", "park"], single_thread=True)
    assert ev.ids == ("c", "b")
    assert ev.text == "Lee: Where is the telescope?\nPat: At the observatory."
    assert ctx.block == "unchanged" and ctx.excerpts == ["a", "b", "c"]
    with pytest.raises(KeyError):
        ctx.compile_evidence("Where?", {})
    with pytest.raises(ValueError):
        ctx.compile_evidence("Where?", turns, limit=0)


def test_compile_links_reply_and_resolves_calendar():
    from datetime import date

    ctx = Context("", "t", "ok", 0, excerpts=["a", "b", "c", "d"])
    turns = {
        "a": DialogueTurn("x", 4, "Sam", "When did you travel?"),
        "b": DialogueTurn("y", 5, "Kim", "I was out."),
        "c": DialogueTurn("x", 5, "Pat", "Yesterday, two weeks after the storm.", date(2024, 3, 1)),
        "d": DialogueTurn("z", 1, "Pat", "Last month and 2 weeks ago.", date(2024, 1, 1)),
    }
    ev = ctx.compile_evidence("When did Pat travel?", turns, limit=2)
    assert ev.ids == ("a", "c")
    assert "Yesterday (29 February 2024)" in ev.text
    full = ctx.compile_evidence("When did Pat travel?", turns)
    assert "Last month (December 2023) and 2 weeks ago (18 December 2023)" in full.text
    assert "February" not in ctx.compile_evidence("Who went?", turns).text


def test_compile_empty_and_duplicate_turns():
    ctx = Context("", "t", "ok", 0)
    assert ctx.compile_evidence("What?", {}).ids == ()
    ctx.excerpts = ["a", "b", "c"]
    turns = {k: DialogueTurn("x", i, name, "Yes.") for i, (k, name) in
             enumerate(zip(ctx.excerpts, ["Sam", "Sam", "Pat"]))}
    assert ctx.compile_evidence("What?", turns).ids == ("a", "c")


def test_graph_reply_requires_visible_matching_question():
    from datetime import date

    sources = {
        "q": DialogueTurn("a", 1, "Lee", "When did Sam arrive?"),
        "r": DialogueTurn("a", 2, "Sam", "Yesterday.", date(2024, 3, 1)),
        "x": DialogueTurn("b", 2, "Sam", "Tomorrow.", date(2024, 3, 1)),
    }
    question = "When did Sam arrive?"
    ctx = Context("", "t", "ok", 0, excerpts=["r", "q", "x"])
    ev = ctx.compile_evidence(question, sources)
    answer = ev.resolve(question, sources)
    assert answer.text == "29 February 2024" and answer.ids == ("q", "r")
    choices = ("Yesterday.", "Tomorrow.")
    assert ev.resolve(question, sources, choices=choices).text == "Yesterday."
    assert ev.resolve("When did Sam leave?", sources, choices=choices) is None
    ctx.excerpts.remove("q")
    assert ctx.compile_evidence(question, sources).resolve(question, sources) is None


def test_graph_temporal_comparison_and_ambiguity():
    from datetime import date

    sources = {
        "a": DialogueTurn("a", 1, "Sam", "I visited Berlin last Friday.", date(2024, 3, 4)),
        "b": DialogueTurn("b", 1, "Sam", "I visited Berlin two days ago.", date(2024, 3, 10)),
    }
    ctx = Context("", "t", "ok", 0, excerpts=["b", "a"])
    q = "When did Sam visit Berlin?"
    ev = ctx.compile_evidence(q, sources)
    assert ev.resolve(q, sources) is None
    first = ev.resolve("When did Sam first visit Berlin?", sources)
    assert first.text == "1 March 2024" and set(first.ids) == set(sources)
    assert ev.resolve("When did Sam last visit Berlin?", sources).text == "8 March 2024"
    assert ev.resolve("How many weeks between Berlin visits?", sources).text == "1"
    assert ev.resolve("How many days between Berlin visits?", sources).text == "7"


@pytest.mark.parametrize("question,body,expected", [
    ("How often does Sam swim?", "I swim twice a week.", "twice a week"),
    ("How long did Sam swim?", "I swim for three hours.", "three hours"),
    ("Where did Sam swim?", "I swim in Lake Erie.", "Lake Erie"),
    ("Where did Sam swim?", "I did not swim in Lake Erie.", None),
    ("When did Sam swim?", "I swim next Monday.", "6 January 2025"),
    ("When did Sam swim?", "I went for a swim two months ago.", "November 2024"),
    ("When did Sam swim?", "I went for a swim yesterday and today.", None),
    ("When did Sam swim?", "I went for a swim. I read yesterday.", None),
    ("When did Sam swim?", "I went for a swim on May 1, 2024.", "1 May 2024"),
])
def test_graph_extraction(question, body, expected):
    from datetime import date

    sources = {"a": DialogueTurn("a", 1, "Sam", body, date(2025, 1, 1))}
    ctx = Context("", "t", "ok", 0, excerpts=["a"])
    answer = ctx.compile_evidence(question, sources).resolve(question, sources)
    assert (answer.text if answer else None) == expected


def test_adaptive_roles_preserve_direction_and_source():
    turns = {
        "a": DialogueTurn("trip", 1, "Sam", "I invited Rosa in Paris because she helped."),
        "b": DialogueTurn("trip", 2, "Rosa", "I met Lee in Rome."),
        "hidden": DialogueTurn("trip", 3, "Lee", "I invited Rosa."),
    }
    ctx = Context("", "t", "ok", 0, excerpts=["a", "b"])
    for q, expected in [("Who invited Rosa?", "Sam"), ("Who did Sam invite?", "Rosa"),
                        ("Why did Sam invite Rosa?", "she helped")]:
        ev = ctx.compile_evidence(q, turns, adaptive=True)
        assert ev.roles[0].location == "Paris"
        ans = ev.resolve(q, turns)
        assert (ans.text, ans.ids, ans.method) == (expected, ("a",), "role")
    assert ev.resolve("Who did Rosa invite?", turns) is None
    assert ctx.compile_evidence("Who invited Rosa?", turns).roles == ()


def test_adaptive_fusion_counts_independent_reports_and_abstains():
    turns = {
        "a": DialogueTurn("one", 1, "Sam", "I invited Rosa."),
        "b": DialogueTurn("one", 2, "Sam", "I invited Rosa on Friday."),
        "c": DialogueTurn("two", 1, "Sam", "I did not invite Rosa."),
    }
    q = "Who did Sam invite?"
    ctx = Context("", "t", "ok", 0, excerpts=["a"])
    first = ctx.compile_evidence(q, turns, adaptive=True)
    ctx.excerpts.append("b")
    repeated = ctx.compile_evidence(q, turns, adaptive=True)
    assert first.confidence == repeated.confidence
    ctx.excerpts.append("c")
    conflict = ctx.compile_evidence(q, turns, adaptive=True)
    assert conflict.disputed and conflict.confidence < first.confidence
    assert conflict.resolve(q, turns) is None


def test_adaptive_reasoning_respects_limits_and_leading_evidence():
    turns = {str(i): DialogueTurn(str(i), 1, "Sam", f"Concert number {i}.") for i in range(12)}
    ctx = Context("", "t", "ok", 0, excerpts=list(turns))
    easy = ctx.compile_evidence("Concert?", turns, adaptive=True, limit=8)
    q = "How many concerts were there?"
    hard = ctx.compile_evidence(q, turns, adaptive=True, limit=8)
    assert len(easy.ids) == 5 and not easy.reconsidered
    assert len(hard.ids) == 8 and hard.reconsidered
    assert hard.ids[:5] == ctx.compile_evidence(q, turns).ids
    assert len(ctx.compile_evidence(q, turns, adaptive=True, limit=2).ids) == 2


def test_adaptive_thread_uses_only_visible_followups():
    turns = {str(i): DialogueTurn(str(i), 1, "Sam", "Other.") for i in range(12)}
    turns["0"] = DialogueTurn("a", 1, "Sam", "Museum.")
    turns["1"] = DialogueTurn("b", 1, "Sam", "Concert.")
    turns["more"] = DialogueTurn("b", 2, "Sam", "With orange lights.")
    ctx = Context("", "t", "ok", 0, excerpts=list(turns)[:12])
    q = "Orange museum concert?"
    first = ctx.compile_evidence(q, turns, single_thread=True, adaptive=True)
    assert first.ids == ("0",) and first.reconsidered
    ctx.excerpts.append("more")
    chosen = ctx.compile_evidence(q, turns, single_thread=True, adaptive=True)
    assert chosen.ids[0] == "1"
    assert ctx.compile_evidence(q, turns, single_thread=True).ids == ("0",)


def test_adaptive_keeps_small_fact_packet():
    turns = {str(i): DialogueTurn(str(i), 1, "Sam", f"Concert {i}.") for i in range(9)}
    ctx = Context("", "t", "ok", 0, excerpts=list(turns))
    ev = ctx.compile_evidence("What special outfit did Sam wear to the outdoor concert?", turns, adaptive=True, limit=8)
    assert ev.confidence < .61 and not ev.reconsidered and len(ev.ids) == 5


def test_adaptive_denial_stays_with_its_sentence():
    turns = {"a": DialogueTurn("one", 1, "Sam", "I invited Rosa."),
             "b": DialogueTurn("two", 1, "Sam", "I invited Rosa. I did not call Pat.")}
    ctx = Context("", "t", "ok", 0, excerpts=list(turns))
    ev = ctx.compile_evidence("Who did Sam invite?", turns, adaptive=True)
    assert not ev.disputed
    assert ev.resolve("Who did Sam invite?", turns).text == "Rosa"


def test_synapse_visibility_replacement_and_deletion():
    from datetime import date
    from tephro import Synapse

    index = Synapse()
    first = DialogueTurn("a", 1, "Sam", "I invited Rosa in Paris yesterday.", date(2024, 3, 1))
    index.ingest("a", first)
    index.ingest("other", first)
    assert index.anchors("a") == (("yesterday", date(2024, 2, 29), "day"),)
    assert not index.lookup(visible=[], action="invite")
    hits = index.lookup(visible=["a"], actor="sam", recipient="Rosa", action="invited", location="Paris")
    assert len(hits) == 1 and hits[0].source == "a"
    index.ingest("a", DialogueTurn("a", 1, "Sam", "I did not call Pat."))
    assert not index.lookup(visible=["a"], actor="Sam", action="invite")
    assert not index.lookup(visible=["a"], action="call")
    assert index.lookup(visible=["a"], action="call", denied=True)[0].recipient == "Pat"
    assert index.anchors("a") == ()
    index.discard("a")
    index.discard("a")
    assert not index.lookup(visible=["a"], action="call", denied=True)
    with pytest.raises(KeyError):
        index.anchors("a")
    assert list(index) == ["other"]


def test_synapse_distinguishes_actions_and_never_joins_unrelated_fields():
    from tephro import Synapse

    index = Synapse()
    index.ingest("a", DialogueTurn("trip", 1, "Sam", "I met Pat in Oslo. I invited Lee in Rome."))
    assert not index.lookup(visible=index, action="meet", location="Rome")
    assert not index.lookup(visible=index, recipient="Lee", location="Oslo")
    assert len(index.lookup(visible=index, actor="Sam", limit=1)) == 1
    index.discard("a")
    assert not index.lookup(visible=["a"], actor="Sam")
    with pytest.raises(ValueError):
        index.lookup(visible=[])
    with pytest.raises(TypeError):
        index.lookup(actor="Sam")


def test_synapse_anchors_follow_render_limit_and_mapping_visibility():
    from datetime import date
    from tephro import Synapse

    index = Synapse()
    text = "I invited Rosa yesterday. Today today today tomorrow."
    index.ingest("a", DialogueTurn("trip", 1, "Sam", text, date.min))
    # The first date overflows. The compiler considers four matches in total.
    assert [a[0] for a in index.anchors("a")] == ["Today", "today", "today"]
    assert index.lookup(visible=index.keys(), action="invite") == index.lookup(
        visible=iter(["a"]), action="invite")
    assert not index.lookup(visible={"b": True}, action="invite")


def test_synapse_preserves_compiler_output():
    from datetime import date
    from tephro import Synapse

    index = Synapse()
    turns = {"a": DialogueTurn("trip", 1, "Sam", "I visited Berlin yesterday.", date(2024, 3, 1)),
             "b": DialogueTurn("trip", 2, "Rosa", "I met Lee in Oslo.")}
    for k, t in turns.items():
        index.ingest(k, t)
    ctx = Context("", "t", "ok", 0, excerpts=["a", "b"])
    for single in (True, False):
        for q in ["When did Sam visit Berlin?", "Who did Rosa meet?"]:
            expected = ctx.compile_evidence(q, turns, adaptive=True, single_thread=single)
            actual = ctx.compile_evidence(q, index, adaptive=True, single_thread=single)
            assert actual == expected
            assert actual.resolve(q, index) == expected.resolve(q, turns)


def test_selector_learns_from_supporting_ids_and_respects_visibility():
    from tephro import Synapse, EvidenceSelector

    archive = Synapse()
    for key, who, text in [("a", "Sam", "I enjoy skating."), ("b", "Jo", "I paint."),
                           ("secret", "Sam", "I prefer skating on ice.")]:
        archive.ingest(key, DialogueTurn(key, 1, who, text))
    examples = [("Who enjoys skating?", archive, ["b", "a"], ["a"]),
                ("Who paints?", archive, ["a", "b"], ["b"])]
    model = EvidenceSelector.fit(examples, epochs=20)
    assert model == EvidenceSelector.fit(examples, epochs=20)
    assert model.rank("Who enjoys skating?", archive, ["b", "a"]) == ("a", "b")
    assert model.rank("Who paints?", archive, ["a", "b"]) == ("b", "a")
    ctx = Context("", "t", "ok", 0, excerpts=["b", "a"])
    q = "Who enjoys skating?"
    before = ctx.compile_evidence(q, archive, limit=1)
    learned = ctx.compile_evidence(q, archive, selector=model, limit=1)
    assert learned.ids == ("a",) and not learned.trimmed_ids
    assert "secret" not in learned.ids and "ice" not in learned.text
    assert ctx.compile_evidence(q, archive, limit=1) == before
    assert ctx.excerpts == ["b", "a"]
    assert EvidenceSelector(list(model.weights)) == model


def test_selector_guards_and_candidate_bounds():
    from tephro import Synapse, EvidenceSelector

    idx = Synapse()
    for i in range(13):
        idx.ingest(str(i), DialogueTurn("t", i, "Sam", str(i)))
    model = EvidenceSelector((0.,) * 12)
    assert model.rank("q", idx, iter(idx)) == tuple(idx)[:12]
    assert model.rank("q", idx, ["3", "3", "2"]) == ("3", "2")
    assert not model.rank("q", idx, [])
    with pytest.raises(ValueError):
        EvidenceSelector((0.,))
    with pytest.raises(ValueError):
        EvidenceSelector((float("nan"),) * 12)
    with pytest.raises(ValueError):
        EvidenceSelector.fit([("q", idx, idx.keys(), ["12"])])
    ctx = Context("", "t", "ok", 0, excerpts=list(idx))
    with pytest.raises(ValueError):
        ctx.compile_evidence("q", idx, limit=13, selector=model)
    with pytest.raises(ValueError):
        ctx.compile_evidence("q", dict(idx), selector=model)
    with pytest.raises(ValueError):
        ctx.compile_evidence("q", idx, single_thread=True, selector=model)


def test_selector_replacement_and_cached_denial_cleanup():
    from tephro import Synapse, EvidenceSelector

    idx = Synapse()
    idx.ingest("a", DialogueTurn("t", 1, "Sam", "I never painted. Why?"))
    idx.ingest("b", DialogueTurn("t", 2, "Sam", "I painted."))
    ctx = Context("", "t", "ok", 0, excerpts=["a", "b"])
    for text in ("I never painted. Why?", "I painted.", "I never painted."):
        idx.ingest("a", DialogueTurn("t", 1, "Sam", text))
        q = "When did Sam paint?"
        assert ctx.compile_evidence(q, idx, adaptive=True) == ctx.compile_evidence(q, dict(idx), adaptive=True)
    idx.discard("a")
    assert "a" not in idx._features and "a" not in idx._clauses
    with pytest.raises(KeyError):
        EvidenceSelector((0.,) * 12).rank("paint", idx, ["a"])


def test_synapse_chronology_and_visibility():
    from datetime import date
    from tephro import Synapse

    idx = Synapse()
    first, last = date(2024, 3, 1), date(2024, 4, 1)
    idx.ingest("b", DialogueTurn("t", 2, "Sam", "I moved to Oslo yesterday. I sold my bike.", last))
    idx.ingest("a", DialogueTurn("t", 1, "Sam", "I live in Lund. I bought a bike yesterday.", first))
    idx.ingest("u", DialogueTurn("t", 3, "Sam", "I do not own a bike."))
    history = idx.history("SAM", visible=iter(idx), relation="owns", value="Bike")
    assert [(f.source, f.change) for f in history] == [
        ("a", "started"), ("b", "ended"), ("u", "denied")]
    assert (history[0].reported, history[0].effective, history[0].precision) == (
        first, date(2024, 2, 29), "day")
    assert idx.history("Sam", visible=idx, relation="owns", as_of=first) == history[:1]
    assert idx.history("Sam", visible={"b"}, relation="owns") == history[1:2]
    assert idx.history("Sam", visible=[]) == ()
    with pytest.raises(TypeError):
        idx.history("Sam")
    assert [f.value for f in idx.history("Sam", visible=idx, relation="residence")] == ["Lund", "Oslo"]
    idx.ingest("b", DialogueTurn("t", 2, "Lee", "I work at Acme.", last))
    assert idx.history("Lee", visible=idx)[0].relation == "employer"
    assert not idx.history("Sam", visible={"b"})
    idx.discard("b")
    assert not idx.history("Lee", visible={"b"})


def test_synapse_relationships_preserve_direction_and_uncertainty():
    from tephro import Synapse

    idx = Synapse()
    idx.ingest("a", DialogueTurn("t", 1, "Sam", "My sister is Ana. Lee is my partner. I married Lee."))
    idx.ingest("b", DialogueTurn("t", 2, "Sam", "I divorced Lee. Lee is no longer my partner."))
    idx.ingest("c", DialogueTurn("t", 3, "Sam", "My friend called. I might own a car. I bought a car for Pat."))
    idx.ingest("d", DialogueTurn("t", 4, "Sam", "Ana's father is Dan. I have a car accident."))
    assert [f.value for f in idx.history("Ana", visible=idx)] == ["Dan"]
    assert not idx.history("Lee", visible=idx)
    assert [f.change for f in idx.history("Sam", visible=idx, relation="partner")] == ["reported", "ended"]
    assert [f.change for f in idx.history("Sam", visible=idx, relation="marriage")] == ["started", "ended"]
    assert [(f.value, f.change) for f in idx.history("Sam", visible=idx, relation="friend")] == [("", "mentioned")]
    assert not idx.history("Sam", visible=idx, relation="owns")
    assert idx.history("Sam", visible=idx, relation="sister")[0].value == "Ana"


def test_synapse_event_dates_do_not_reorder_reports():
    from datetime import date
    from tephro import Synapse

    idx = Synapse()
    idx.ingest("a", DialogueTurn("t", 1, "Sam", "I moved to Paris on 2022-01-19.", date(2024, 1, 1)))
    idx.ingest("b", DialogueTurn("t", 2, "Sam", "I lived in Rome on 2021-12-01.", date(2024, 2, 1)))
    idx.ingest("c", DialogueTurn("t", 3, "Sam", "I moved to Oslo on 2023-02-29."))
    assert [f.effective for f in idx.history("Sam", visible=idx)] == [
        date(2022, 1, 19), date(2021, 12, 1)]


def test_synapse_mixed_reports_keep_clause_order():
    from tephro import Synapse

    idx = Synapse()
    idx.ingest("a", DialogueTurn("t", 1, "Sam", "I bought a bike. My friend arrived. I sold my bike."))
    assert [f.change for f in idx.history("Sam", visible=idx)] == ["started", "mentioned", "ended"]


def test_synapse_trimming_is_reversible_and_reader_only():
    from tephro import Synapse

    idx = Synapse()
    idx.ingest("a", DialogueTurn("t", 1, "Sam", "The concert was fantastic. How are you?"))
    ctx = Context("", "t", "ok", 0, excerpts=["a"])
    q = "Where was the concert?"
    plain = ctx.compile_evidence(q, idx)
    short = ctx.compile_evidence(q, idx, compress=True)
    assert plain.text == short.full_text == "Sam: The concert was fantastic. How are you?"
    assert short.text == "Sam: The concert was fantastic."
    assert short.ids == short.trimmed_ids == ("a",)
    assert plain.resolve(q, idx) == short.resolve(q, idx)
    assert ctx.compile_evidence(q, dict(idx), compress=True) == plain
    assert ctx.compile_evidence(q, idx, compress=True, choices=["concert"]) == plain
    assert ctx.compile_evidence("Who said concert?", idx, compress=True) == plain
    idx.ingest("b", DialogueTurn("t", 2, "Pat", "Fine!"))
    ctx.excerpts.append("b")
    assert not ctx.compile_evidence(q, idx, compress=True).trimmed_ids


@pytest.mark.parametrize("text", [
    "The concert was great. Actually, wrong venue.",
    "The concert was good. Never again.",
    "The concert was great. Yesterday was special.",
    "The concert was great. Tickets cost 50.",
    "The concert was great. Pat loved it.",
    "The concert was great. Pat performed.",
    "The concert was great. Saturday sold out.",
    "The concert was great. I own a bike.",
    "The concert was great. My sister is Rosa.",
    "The concert was great. What concert was best?",
])
def test_synapse_trimming_protects_context(text):
    from tephro import Synapse

    idx = Synapse()
    idx.ingest("a", DialogueTurn("t", 1, "Sam", text))
    ctx = Context("", "t", "ok", 0, excerpts=["a"])
    q = "Where was the concert?"
    assert ctx.compile_evidence(q, idx, compress=True) == ctx.compile_evidence(q, idx)


def test_cortex_exchange_order(mem):
    def save(i, body, title="Sam", position=None):
        return mem.remember(title, body, about_turn=position or f"dialogue/{i}/1",
                            slot=dict(subject="test", attribute=str(i), value="memo"))["id"]

    for i in range(90):
        detail = "I traveled" if i == 0 else "our schedule?" if i == 1 else "local places"
        save(i, f"Zanzibar itinerary {detail} {i}")
    save(90, "Zanzibar itinerary expedition?", "Nova", "dialogue/s/1")
    reply = save(91, "I rode bikes.", "Sam", "dialogue/s/2")
    for i in range(10):
        save(i + 100, f"Zanzibar itinerary travel {i} sapphire{i}orchid")

    def search(reports, exchanges):
        return mem.cortex_context("lookup", [("user", "Which Zanzibar itinerary expedition did Sam plan?")],
                                  chunks=50, features=dict(semantic_search=0, dialogue_usage=0,
                                                           conversation_rank=0, evidence_consensus=0,
                                                           evidence_rerank=reports, discourse=exchanges)).excerpts

    base = search(0, 0)
    for result in [search(1, 0), search(0, 1), search(1, 1)]:
        assert result[0] == base[0] and set(result) == set(base)
        assert result.index(reply) < base.index(reply)


def test_cortex_associations_and_limits(mem):
    def save(i, body):
        return mem.remember("Sam", body, about_turn=f"dialogue/{i}/1",
                            slot=dict(subject="test", attribute=str(i), value="memo"))["id"]

    for i in range(100):
        save(i, f"Zanzibar itinerary local places {i}")
    targets = set()
    for i in range(10):
        rare = " ".join(w + chr(97 + i) for w in ["sapphire", "orchid", "lantern", "nebula"])
        save(i + 100, "Zanzibar itinerary expedition " + rare)
        targets.add(save(i + 200, "Secret " + rare))

    msg = [("user", "What are the Zanzibar itinerary expedition plans for Sam?")]
    flags = dict(semantic_search=0, dialogue_usage=0)
    wide = mem.cortex_context("wide", msg, features=flags, trace=True)
    plain = mem.cortex_context("plain", msg, features=dict(flags, associative=0))
    fixed = mem.cortex_context("fixed", msg, features=dict(flags, expand_evidence=0))
    small = mem.cortex_context("small", msg, features=flags, chunks=7)
    assert len(set(wide.excerpts)) == len(wide.excerpts) == wide.trace["evidence_limit"] == 96
    assert len(wide.block.encode()) <= 12000
    assert wide.excerpts[:50] == fixed.excerpts == plain.excerpts[:50]
    assert small.excerpts == fixed.excerpts[:7]
    assert targets & (set(wide.excerpts) - set(plain.excerpts))
    hidden = mem.call("context", conv="hidden", turns=[dict(role="user", text=msg[0][1])],
                      profile="speaker", exclude=list(targets),
                      features=dict(flags, multi_hop=1, associative=1, expand_evidence=1))
    assert targets.isdisjoint(hidden["excerpts"])


def test_cortex_bridges_visible_turns_only(mem):
    def save(i, body, date="2024-01-01", marked=True):
        return mem.remember("Sam", body, about_turn=f"dialogue/{i}/1" if marked else None,
                            created=date, slot=dict(subject="test", attribute=str(i), value="memo"))["id"]

    save(0, "Zanzibar expedition itinerary sapphire nebula orchid lantern")
    for i in range(1, 65):
        save(i, f"Zanzibar travel record {i}")
    target = save(65, "Sapphire nebula orchid lantern rendezvous at midnight.")
    future = save(66, "Sapphire nebula orchid lantern tomorrow.", "2026-01-01")
    unmarked = save(67, "Sapphire nebula orchid lantern notebook.", marked=False)
    excluded = save(68, "Sapphire nebula orchid lantern private.")
    third = save(69, "Rendezvous midnight address.")
    query = "What was Sam's Zanzibar expedition itinerary?"
    messages = [("user", query)]
    flags = {"semantic_search": 0, "dialogue_usage": 0}
    flags["expand_evidence"] = 0
    opts = dict(trace=True, as_of="2024-12-01")
    base = mem.context("base", messages, profile="speaker", features=flags, **opts)
    off = mem.cortex_context("disabled", messages, features=dict(flags, multi_hop=0), **opts)
    assert base.excerpts == off.excerpts and target not in base.excerpts
    result = mem.cortex_context("enabled", messages, features=flags, **opts)
    assert result.excerpts[:45] == base.excerpts[:45] and len(result.excerpts) == 50
    assert target in result.excerpts and excluded in result.excerpts
    assert result.trace["bridge_count"] == 2 and "multi_hop" not in flags
    assert {future, unmarked, third}.isdisjoint(result.excerpts)
    hidden = mem.call("context", conv="hidden", turns=[dict(role="user", text=query)],
                      profile="speaker", features=dict(flags, multi_hop=1), exclude=[excluded], **opts)
    assert hidden["trace"]["bridge_count"] == 1
    assert target in hidden["excerpts"] and excluded not in hidden["excerpts"]
    small = mem.cortex_context("small", messages, features=flags, chunks=10, **opts)
    assert small.excerpts == base.excerpts[:10] and small.trace["bridge_count"] == 0
    ambiguous = mem.cortex_context("both", [("user", "Sam and Nova Zanzibar expedition?")],
                                   features=flags, **opts)
    assert ambiguous.trace["bridge_count"] == 0


def test_cortex_input_validation(mem):
    for turns in [[], [("assistant", "Hello")]]:
        with pytest.raises(ValueError):
            mem.cortex_context("invalid", turns)
    with pytest.raises(TephroError, match="date_window"):
        mem.context("bad", [("user", "What happened?")], profile="speaker",
                    date_window=("2024-01-02", "2024-01-01"))


def test_completed_writes_precede_new_context(mem):
    for i in range(12):
        key = mem.remember(f"Topic {i}", f"Trip destination {i}", about_turn=f"dialogue/trip/{i}")["id"]
        block = mem.context(f"new-{i}", [("user", "Trip destination")], profile="evidence")
        assert key in block.excerpts


def test_speaker_evidence(mem):
    def store(ref, who, body, date="2024-01-01"):
        return mem.remember(who, body, about_turn=f"dialogue/{ref}", created=date)["id"]

    key = store("trip/1", "Nova", "Zanzibar")
    reply = store("trip/2", "Sam", "Tuesday morning.")
    future = store("trip/3", "Sam", "Later reply", "2024-05-01")
    other = store("else/2", "Sam", "Unrelated reply")
    def ask(query, **kwargs):
        return mem.call("context", conv="probe", turns=[dict(role="user", text=query)], trace=True,
                        profile="speaker", features={"dialogue_usage": 0, "semantic_search": 0}, **kwargs)

    for query in ["Sam’s Zanzibar", "Zanzibar SAM", "Sam's Zanzibar Sam"]:
        result = ask(query)
        assert result["trace"]["speaker"] == "Sam"
        assert set(result["excerpts"]) == {key, reply, future}
        assert other not in result["excerpts"]
        assert ask(query, chunks=1)["excerpts"] == result["excerpts"][:1]
    for query in ["Zanzibar", "Sam", "Sam and Nova Zanzibar", "Samson Zanzibar"]:
        assert "speaker" not in ask(query)["trace"]
    assert ask("Sam Zanzibar", as_of="2024-03-01", exclude=[reply])["excerpts"] == [key]
    assert ask("Sam Zanzibar", exclude=[key])["excerpts"] == []
    mem.forget(reply)
    assert reply not in ask("Sam Zanzibar")["excerpts"]


def test_native_dialogue_ranker():
    model = dict(version=1, bias=0, trees=[[[0, 0.5, 1, 2, 0], [0, 0, 0, 0, -1], [0, 0, 0, 0, 1]]])
    with pytest.raises(Exception, match="invalid dialogue node"):
        Memory(model=MODEL if MODEL.exists() else None, config={"dialogue_ranker": dict(model, trees=[[[0, 0, 0, 1, 0]]])})
    with Memory(model=MODEL if MODEL.exists() else None, config={"dialogue_ranker": dict(model, lower=[1]*4)}) as m:
        for i in range(90):
            m.remember(f"Speaker {i}", f"Banana record {i}", about_turn=f"dialogue/x/{i}")
        def run(**flags):
            return m.context("test", [("user", "banana")], trace=True, profile="evidence",
                             features=dict(dialogue_usage=0, **flags))
        base = run()
        ranked = run(learned_rank=True)
        assert ranked.excerpts[0] == base.excerpts[1]
        assert ranked.trace["rank_scores"][0] > ranked.trace["rank_scores"][-1]
        small = run(learned_rank=True, sufficiency=True)
        assert small.trace["stopped"] and small.excerpts == ranked.excerpts[:10]
        with pytest.raises(TephroError, match="requires"):
            run(sufficiency=True)


def test_evidence_expands_only_visible_turns(mem):
    def store(ref, body, date="2024-01-01"):
        return mem.remember("Sam", body, about_turn="dialogue/" + ref, created=date)["id"]

    key = store("trip/2", "zanzibar")
    reply = store("trip/3", "Tomorrow morning.")
    future = store("trip/4", "A later update", "2024-04-01")
    other = store("elsewhere/1", "Different conversation")
    first = store("trip/1", "Earlier reply")
    def ask(conv, **kwargs):
        return mem.call("context", conv=conv, turns=[dict(role="user", text="zanzibar")],
                        profile="evidence", features={"semantic_search": 0}, **kwargs)

    preview = dict(profile="evidence", features={"dialogue_usage": 0})
    for _ in range(2):
        assert key in mem.context("preview", [("user", "zanzibar")], **preview).excerpts
    assert set(ask("now")["excerpts"]) == {key, reply, future, first}
    assert ask("now")["excerpts"] == []
    assert ask("limited", chunks=1)["excerpts"] == [key]
    assert ask("empty", chunks=0)["excerpts"] == []
    assert set(ask("past", as_of="2024-02-01", exclude=[first])["excerpts"]) == {key, reply}
    assert set(ask("live", context_since="2024-02-01")["excerpts"]) == {key, reply, first}
    assert ask("excluded", exclude=[key])["excerpts"] == []
    with pytest.raises(TephroError, match="unsupported evidence"):
        ask("filtered", about="other")
    duplicate = store("trip/3", "Conflicting position")
    assert set(ask("ambiguous")["excerpts"]) == {key, future, first}
    mem.forget(duplicate)
    mem.forget(first)
    assert set(ask("deleted")["excerpts"]) == {key, reply, future}
    assert other not in ask("separate")["excerpts"]


def test_dialogue_ranking_and_context(mem):
    def turn(ref, speaker, body):
        return mem.remember(speaker, body, about_turn="dialogue/" + ref)["id"]

    ask = turn("a/1", "Nova", "Which garden did you visit?")
    reply = turn("a/2", "Sam", "The botanical garden in Zürich.")
    other = turn("b/3", "Nova", "The garden in Basel is open.")
    q = "Which garden did Sam visit?"
    def recall(**kwargs):
        return mem.recall(q, profile="dialogue", k=10, **kwargs)
    result = recall()
    by_id = {it["id"]: it for it in result["items"]}
    assert "dialogue:speaker" in by_id[reply]["why"]
    assert "dialogue:nearby" in by_id[reply]["why"]
    assert "dialogue:nearby" not in by_id[other]["why"]
    off = recall(features={"dialogue": 0})
    assert result["none_p"] == pytest.approx(off["none_p"])
    assert sum(i["p"] for i in by_id.values()) == pytest.approx(sum(i["p"] for i in off["items"]))
    for filtered in (off, recall(features={"reranking": False}), recall(exclude=[ask])):
        assert all("dialogue:nearby" not in i["why"] for i in filtered["items"])
    mem.forget(ask)
    turn("b/4", "Sam", "garden " + "猫" * 4100)
    ctx = mem.context("probe", [("user", q)], profile="dialogue", chunks=5, trace=True)
    assert set(ctx.excerpts) == {reply, other}
    assert ctx.trace and not ctx.items and len(ctx.block.encode()) <= 12000
    assert "Sam: The botanical garden in Zürich." in ctx.block
    assert "猫" not in ctx.block and "Which garden" not in ctx.block


def test_profiles_and_feature_precedence():
    config = {"profile": "instant", "features": {"typo_tolerance": 0}}
    with Memory(model=MODEL if MODEL.exists() else None, config=config) as m:
        key = m.remember("Banana", "Green banana smoothie.")["id"]
        assert m.recall("banana")["items"][0]["id"] == key
        assert not m.recall("banana", exclude=[key])["items"]
        assert not m.recall("unrelated")["items"]
        for profile in ("search", "documents", "balanced", "memory", "reasoning", "auto"):
            assert m.recall("banana", profile=profile)["items"][0]["id"] == key
        assert m.recall("unrelated", features={"semantic_search": 1, "keyword_search": 0})["items"]
        assert not m.recall("unrelated")["items"]
        for flags in [{"typo_tolerance": 2}, {"unknown": True}, {"reranking": "false"}, {"keyword_search": 0}]:
            with pytest.raises(TephroError):
                m.recall("banana", features=flags)
        with pytest.raises(TephroError, match="unknown profile"):
            m.recall("banana", profile="typo")
        with pytest.raises(TephroError, match="features"):
            m.recall("banana", features=[])
    with pytest.raises(RuntimeError, match="unknown profile"):
        Memory(model=MODEL if MODEL.exists() else None, profile="turbo")


def test_profile_context_routes_and_overrides(mem):
    for day in (1, 3):
        mem.log("travel", [("user", "I took a trip to Paris.", f"2024-01-0{day}")])
        mem.flush()
    q = "How many trips did Sam take?"
    def ask(**kw):
        return mem.context("probe", [("user", q)], **kw)
    for profile in ("auto", "reasoning"):
        ctx = ask(profile=profile)
        assert "2024-01-01 2024-01-03" in ctx.block
        assert "Give the total first" in ctx.answer_prompt(q)
        simple = ask(profile=profile, features={"answer_reasoning": False, "aggregation": 0})
        assert "Give the total first" not in simple.answer_prompt(q)
        assert "2024-01-01 2024-01-03" not in simple.block
        assert len(ask(profile=profile, mode="lean", chunks=1).excerpts) == 1
    with Memory(model=MODEL if MODEL.exists() else None, profile="reasoning", features={"answer_reasoning": 0}) as m:
        assert not m.context("a", [("user", q)]).answer_reasoning
        assert m.context("a", [("user", q)], features={"answer_reasoning": True}).answer_reasoning


def test_remember_then_context_finds_it(mem):
    r = mem.remember("Dog", "Sam's dog is a beagle called Pixel.", type="fact")
    ctx = mem.context("c1", [{"role": "user", "content": "Pixel chewed my shoe again"}])
    assert r["id"] in ctx.block
    assert ctx.items and ctx.items[0]["id"] == r["id"]


def test_lean_keeps_full_bodies_and_source_time(mem):
    at = "2024-06-02T10:11:12Z"
    mem.log("history", [("user", "A fox 🦊 ate berries.", at), ("assistant", "Which berries?", at)])
    key, = mem.flush()
    def ask(mode):
        return mem.context("probe", [("user", "fox")], mode=mode, as_of="2024-07-01")
    compact = ask("compact")
    lean = ask("lean")
    assert compact.excerpts == lean.excerpts == [key]
    assert "Chat 2024-06-02" in compact.block and "[2024-06-02 10:11]" in lean.block
    assert mem.get(key)[0]["text"].partition("\n\n")[2].strip() in lean.block
    assert lean.block.count("ate berries") == 1
    mem.call("forget", id=key)
    assert "berries" not in ask("lean").block


def test_explicit_depth_limit():
    with Memory(None, model=MODEL if MODEL.exists() else None,
                config={"max_candidates": 4, "maxsim_depth": 6}) as m:
        for i in range(10):
            m.log(str(i), [("user", f"Fox number {i} enjoys berries.", "2024-01-01")])
            m.flush()
        ctx = m.context("probe", [("user", "fox berries")], mode="lean", trace=True)
        assert len(ctx.excerpts) == len(ctx.trace["ranked"]) == 4
        assert m.call("stats", trace=True)["maxsim_depth"] == 6


def test_adaptive_only_projects_eligible_ranked_bodies(mem):
    for i in range(12):
        mem.log(str(i), [("user", f"Fox {i} enjoys berries.", "2024-01-01")])
        mem.flush()
    mem.log("later", [("user", "Future fox", "2025-02-01")])
    future, = mem.flush()
    def ask(chunks):
        return mem.context("probe", [("user", "fox berries")], mode="adaptive",
                           chunks=chunks, trace=True, as_of="2024-03-01")
    ctx = ask(4)
    ranked = [r["id"] for r in ctx.trace["ranked"]]
    assert 0 < len(ctx.excerpts) <= 4 and ctx.excerpts == ranked[:len(ctx.excerpts)]
    assert [item["id"] for item in ctx.items] == ctx.excerpts
    lite = mem.context("probe", [("user", "fox berries")], mode="adaptive_lite",
                       chunks=4, trace=True, as_of="2024-03-01")
    assert lite.block == ctx.block and lite.excerpts == ctx.excerpts and not lite.items
    assert not ask(0).excerpts
    assert future not in ranked and "Future fox" not in ctx.block
    forgotten = ctx.excerpts[0]
    mem.call("forget", id=forgotten)
    assert forgotten not in ask(100).excerpts


def test_focused_returns_ranked_sources_and_renders_best_last(mem):
    for i in range(10):
        mem.log(str(i), [("user", f"Fox and berries number {i}.", "2024-01-01")])
        mem.flush()
    mem.log("future", [("user", "Future berries", "2025-01-01")])
    mem.flush()

    def ask(cap):
        return mem.context("probe", [("user", "Fox and berries")], mode="focused",
                           chunks=cap, trace=True, as_of="2024-02-01")

    ctx = ask(7)
    assert not ctx.items and ctx.excerpts
    assert ctx.excerpts == [it["id"] for it in ctx.trace["ranked"]][:len(ctx.excerpts)]
    assert len(ctx.excerpts) <= 7 and "Future berries" not in ctx.block
    bodies = [mem.get(key)[0]["text"].partition("\n\n")[2].strip() for key in ctx.excerpts]
    assert ctx.block.rstrip().endswith(bodies[0])
    assert all(ctx.block.count(body) == 1 for body in bodies)
    assert not ask(0).excerpts
    mem.call("forget", id=ctx.excerpts[0])
    assert bodies[0] not in ask(100).block


def test_answer_prompt_infers_target_without_changing_evidence():
    ctx = Context("[2024-03-01 09:00] Pat: I arrived yesterday.", "test", "ok", 0)
    for q, expected in [
        ("In what country did Pat land?", "Required answer type: country."),
        ("What kind of dance would Pat like?", "Required answer type: dance."),
        ("Which towns did Pat visit?", "Collect all distinct towns"),
        ("How many times did Pat travel?", "same instance adds zero"),
        ("Would Pat return?", "indirect evidence"),
        ("When did Pat arrive?", "2024-03-01 (Fri) -> 2024-02-29"),
    ]:
        prompt = ctx.answer_prompt(q)
        assert expected in prompt and prompt.count(ctx.block) == 1
        assert "insufficient" in prompt and "estimate" not in prompt
    assert "estimate" in ctx.answer_prompt("Who arrived?", allow_guess=True)
    assert "Required answer type" not in ctx.answer_prompt("What did Pat write for Jo?")
    assert "Collect all distinct foods" in ctx.answer_prompt("What are some foods that Pat likes?")
    ctx.block = "[2023-02-29] invalid\n[0001-01-01] earliest\n[2025-01-01] valid"
    assert "2024-12-31" in ctx.answer_prompt("When was that?")


def test_aggregate_distinct_dates_and_eligible_sources(mem):
    keys = []
    for day, body in [(3, "Two trips to Rome."), (1, "First trip to Paris."),
                      (1, "A trip to Paris again."), (9, "Future trip.")]:
        mem.log("travel", [("user", body, f"2024-01-{day:02d}")])
        keys.extend(mem.flush())

    def ask(cap):
        return mem.context("probe", [("user", "How many trips did Sam take?")],
                           mode="aggregate", trace=True, chunks=cap, as_of="2024-01-05")

    ctx = ask(10)
    assert not ctx.items and ctx.excerpts == [it["id"] for it in ctx.trace["ranked"]][:3]
    assert "2024-01-01 2024-01-03" in ctx.block
    for query, expected in [("How many trips did Sam take?", "aggregate"),
                            ("Where did Sam go?", "adaptive_lite")]:
        def render(mode):
            return mem.context("probe", [("user", query)], mode=mode, chunks=10, as_of="2024-01-05")
        auto, baseline = render("aggregate_auto"), render(expected)
        assert auto.block == baseline.block and auto.excerpts == baseline.excerpts
    assert ctx.block.index("Paris") < ctx.block.index("Rome")
    assert "Future" not in ctx.block and "2024-01-09" not in ctx.block
    assert len(ask(1).excerpts) == 1 and not ask(0).excerpts
    mem.call("forget", id=keys[0])
    assert "Mentions of trip" not in ask(10).block and "Rome" not in ask(10).block


def test_optional_trace_uses_exact_utf8_turns_and_respects_forget(mem):
    at = "2024-01-02T03:04:05Z"
    turns = [{"role": "user", "text": "räv 🦊\n\nNova: still the same message", "at": at},
             {"role": "assistant", "text": "hello", "at": at}]
    assert mem.call("log", conv="source", turns=turns) == {"written": []}
    result = mem.call("flush", trace=True)
    key, = result["written"]
    body = mem.get(key)[0]["text"].split("\n\n", 1)[1].encode()
    assert [body[t["start"]:t["end"]].decode() for t in result["spans"]] == [
        "Sam: " + turns[0]["text"], "Nova: hello"]
    def context(trace, date):
        return mem.context("probe", [("user", "räv")], mode="compact", trace=trace, as_of=date)
    before = context(True, "2024-01-01")
    assert not before.excerpts and not before.trace["ranked"]
    plain = context(False, "2024-02-01")
    traced = context(True, "2024-02-01")
    assert plain.trace is None and plain.block == traced.block
    assert traced.excerpts == [key] and traced.trace["ranked"][0]["id"] == key
    mem.call("forget", id=key)
    after = context(True, "2024-02-01")
    assert not after.excerpts and not after.trace["ranked"]


def test_offline_diagnostics_fail_closed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "eval"))
    from locomo_replay import coverage, paired, summarize

    with pytest.raises(ValueError, match="empty evidence"):
        coverage([], [], [])
    with pytest.raises(ValueError, match="incomplete replay"):
        summarize([], 1)
    sample = dict(sample="conv", index=1, category=1, bytes=20, tokens=4,
                  block="abc", control="abc", visible_all=True, fallback=None)
    with pytest.raises(ValueError, match="exceeded"):
        paired([sample], [dict(sample, tokens=5)])
    with pytest.raises(ValueError, match="compact changed"):
        paired([sample], [dict(sample, control="xyz")])
    assert paired([sample], [dict(sample, visible_all=False)])["losses"] == 1
    result = coverage(["a", "b", "c"], ["a", "b"], ["a"])
    assert result["dropped"] == ["b"] and result["absent_from_pool"] == ["c"]


def test_pack_matches_reference_scores():
    from tephro import _tephro
    import random
    rng = random.Random(7)
    for _ in range(50):
        turns = [(i//10, i, i//3, i%10 == 9, rng.uniform(0, 9), rng.randint(8, 90))
                 for i in range(30)]
        def priority(i):
            session, pos, rank, edge, score, _ = turns[i]
            for other, j, _, _, relevance, _ in turns:
                if session == other and abs(pos-j) == 1:
                    score = max(score, 0.55 * relevance)
            return (edge or rank >= 2, -(1 + score)/(1 + (rank + 12*edge)/10), pos)
        remaining = 650
        expected = []
        for i in sorted(range(len(turns)), key=priority):
            if turns[i][-1] <= remaining:
                remaining -= turns[i][-1]
                expected.append(i)
        assert [i for i, _ in _tephro._pack(turns, 650)] == expected


def test_group_dates_only_on_contiguous_turns(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "eval"))
    from locomo_replay import TurnPool

    class Tokens:
        def encode(self, text, **kwargs):
            self.ids = text.split()
            return self

    ids = list("abcde")
    spans = {d: dict(session=int(d >= "d"), at="2024-01-0" + ("2" if d == "e" else "1")) for d in ids}
    lines = {d: f"Sam: {d}" for d in ids}
    source = (spans, {"note": ids}, {}, lines)
    pool = TurnPool(source, dict(speaker_a="Sam", speaker_b="Nova"), Tokens(), True)
    assert "".join(pool.render(ids)).count("[2024-01-01]") == 2
    assert "".join(pool.render(["a", "c"])).count("[2024-01-01]") == 2
    assert "".join(pool.render(["d", "e"])).count("[2024-01-02]") == 1
    ranked = [(0,"Direct"), (2,"Direct"), (1,"Direct")]
    assert pool.grouped_picks(ranked, ids, 2 * pool.cost["a"]) == ranked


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


def test_reader_attaches_calendar_hints_to_reporting_turn():
    from tephro import reader_prompt

    lines = ("[2024-03-01] Sam: Yesterday I bought a ticket.\n"
             "[2024-03-08] Jo: Last Friday I used mine.\n"
             "[2024-03-10] Jo: Last month was busy.\n"
             "[2024-02-31] Sam: Yesterday was sunny.\n"
             "[0001-01-01] Jo: Yesterday was cold.")
    system, prompt = reader_prompt("When did Sam buy a ticket?", lines)
    assert "event itself" in system
    assert "Yesterday (29 February 2024)" in prompt
    assert "Last Friday (1 March 2024)" in prompt
    assert "Last month (February 2024)" in prompt
    assert "[2024-02-31] Sam: Yesterday was sunny." in prompt
    assert "[0001-01-01] Jo: Yesterday was cold." in prompt
    assert lines in reader_prompt("Who bought a ticket?", lines)[1]


def test_reader_collects_only_for_list_or_count():
    from tephro import reader_limit, reader_prompt

    for question in ("How many books did Sam read?", "Which cities has Jo visited?"):
        assert reader_limit(question) == 50
        assert "distinct events" in reader_prompt(question, "", wide=True)[0]
        assert "distinct events" not in reader_prompt(question, "")[0]
    assert reader_limit("Which cities has Jo visited in 2024?") == 32
    assert reader_limit("Who bought the ticket?") == 32


def test_conversation_reader_scope_dates_and_order():
    from tephro import ConversationReader

    rows = [("a", "2024-02-28", "Lee", "Before"),
            ("b", "2024-02-29", "Pat", "Did you finish?"),
            ("c", "2024-02-29", "Lee", "I did."),
            ("d", "2024-03-01", "Pat", "Unrelated")]
    reader = ConversationReader(rows)
    q = "What did Lee say on 29 February 2024?"
    ids, system, user = reader.prepare(q, ["c", "c", "unknown", "a"])
    assert ids == ["a", "b", "c"]
    assert "2024-02-29" in system and "Unrelated" not in user
    assert reader.prepare(q, ["unknown"])[0] == []
    assert reader.prepare("What happened in February 2024?", ["c"])[0] == ["c"]
    assert reader.prepare("What happened between 2024-02-28 and 2024-02-29?", ["c"])[0] == ["c"]
    with pytest.raises(ValueError):
        ConversationReader(rows + rows)
    with pytest.raises(ValueError):
        ConversationReader(reversed(rows))


def test_conversation_reader_bounds_and_duration():
    from tephro import ConversationReader, reader_prompt

    rows = [(i, "2024-01-01", "Lee", f"{i} hours") for i in range(100)]
    reader = ConversationReader(rows + [(100, "2024-02-01", "Lee", "Two days")])
    ids, _, user = reader.prepare("How long did it take?", [99])
    assert len(ids) == 13 and 99 in ids and "Two days" not in user
    assert len(reader.prepare("What happened on 2024-01-01?", [99])[0]) == 17
    ids, system, user = reader.prepare("Who worked?", [1, 0])
    assert ids == [0, 1]
    assert (system, user) == reader_prompt("Who worked?", "[2024-01-01] Lee: 0 hours\n[2024-01-01] Lee: 1 hours", wide=True)


def test_conversation_retry_only_after_abstention():
    from tephro import ConversationReader

    reader = ConversationReader([(0, "2024-03-01", "Pat", "Name?"),
                                 (1, "2024-03-01", "Lee", "Sam"),
                                 (2, "2024-03-02", "Lee", "Different day")])
    q = "Which name?"
    assert reader.retry(q, [0], "Sam") is None
    assert reader.retry(q, [0, 1], "Not enough information") is None
    assert reader.retry(q, [0], "Not enough information.")[0] == [0, 1]


def test_synapse_time_windows_keep_visible_conflicts_after_edits():
    from datetime import date
    from tephro import Synapse

    idx = Synapse()
    first, second = date(2024, 2, 28), date(2024, 2, 29)
    for key, pos, city, day in [
            ("new", 5, "Lund", date.max), ("u", 4, "Paris", None),
            ("b", 3, "Oslo", second), ("a", 2, "Milan", second),
            ("old", 1, "Rome", first)]:
        idx.ingest(key, DialogueTurn("t", pos, "Sam", f"I moved to {city}.", day))

    def cities(visible=idx, **kwargs):
        return [f.value for f in idx.history("SAM", visible=visible, relation="Residence", **kwargs)]

    assert cities() == ["Rome", "Milan", "Oslo", "Lund", "Paris"]
    assert cities(since=second, as_of=second) == ["Milan", "Oslo"]
    assert cities(latest_day=True) == ["Lund"]
    assert cities(latest_day=True, value="rome") == ["Rome"]
    assert cities(iter(["old", "a", "b", "u"]), latest_day=True) == ["Milan", "Oslo"]
    assert cities({"u"}, latest_day=True) == []
    assert cities({"old", "b"}, as_of=first, latest_day=True) == ["Rome"]
    assert cities(since=date.max) == ["Lund"]
    with pytest.raises(ValueError):
        cities(since=second, as_of=first)
    idx.ingest("b", DialogueTurn("t", 3, "Pat", "I moved to Bern.", first))
    idx.discard("a")
    assert cities(as_of=second, latest_day=True) == ["Rome"]
    assert idx.history("Pat", visible=idx, latest_day=True)[0].value == "Bern"


def test_synapse_timeline_preserves_multiple_clauses_and_curly_apostrophes():
    from datetime import date
    from tephro import Synapse

    idx = Synapse()
    idx.ingest("a", DialogueTurn("t", 0, "Lee", "Ana’s sister is Joy. I bought a car. I sold my car.", date.min))
    assert [f.value for f in idx.history("Ana", visible=idx)] == ["Joy"]
    assert [f.change for f in idx.history("Lee", visible=idx, latest_day=True)] == ["started", "ended"]
    idx.discard("a")
    assert not idx.history("Ana", visible={"a"})
    assert not idx.history("Lee", visible={"a"}, relation="owns")
    assert not idx._timelines


def test_timeline_focus_stays_inside_visible_rows():
    from tephro import ConversationReader

    rows = [("a", "2024-02-28", "Lee", "I bought a kayak yesterday."),
            ("b", "2024-03-01", "Sam", "I bought the kayak yesterday."),
            ("c", "2024-03-02", "Lee", "Hello")]
    question = "When did Sam buy a kayak?"
    plain = ConversationReader(rows)
    reader = ConversationReader(rows, timeline=True)
    assert plain.resolve_date(question) is None
    assert plain.prepare(question, ["c"])[0] == ["c"]
    assert reader.prepare(question, ["missing"])[0] == []
    ids, _, prompt = reader.prepare(question, ["missing", "c", "c"])
    assert ids == ["b", "c"]
    assert "yesterday (29 February 2024)" in prompt and "Lee: I bought" not in prompt
    answer = reader.resolve_date(question)
    assert (answer.text, answer.ids) == ("29 February 2024", ("b",))
    assert reader.resolve_date("When did Max buy the kayak?") is None
    assert reader.resolve_date("When did Sam buy the red kayak?") is None
    assert ConversationReader(rows[2:], timeline=True).resolve_date(question) is None
    assert plain.prepare("What did Sam buy?", ["b"]) == reader.prepare("What did Sam buy?", ["b"])
    with pytest.raises(ValueError):
        ConversationReader(rows[::-1], timeline=True)
    with pytest.raises(ValueError):
        ConversationReader([("a", "2023-02-29", "Sam", "Hello")], timeline=True)


@pytest.mark.parametrize("text", [
    "I bought a kayak today.", "I never bought the kayak.",
    "Maybe I bought a kayak.", "I bought a kayak again yesterday.",
    "I bought a kayak before yesterday.", "I bought a kayak tomorrow.",
    "I bought a kayak on February 30, 2024.", "Correction, I rented the kayak.",
    "Actually, it was two days ago.", "I didn't buy the kayak.",
    "I bought a kayak yesterday and it was a mistake.",
    "I bought a kayak yesterday. No, I didn't.", "x" * 520 + " I bought a kayak today.",
    "I bought a kayak yesterday and it was today.",
])
def test_timeline_disputes(text):
    from tephro import ConversationReader

    reader = ConversationReader([("a", "2024-03-01", "Sam", "I bought the kayak yesterday."),
                                 ("b", "2024-03-01", "Sam", text)], timeline=True)
    assert reader.resolve_date("When did Sam buy a kayak?") is None


def test_timeline_calendar_precision():
    from tephro import ConversationReader

    for offset, date_text in [("last year", "2023"), ("last month", "December 2023"),
                              ("on 2023-12-25", "25 December 2023"),
                              ("on December 25, 2023", "25 December 2023")]:
        rows = [(i, "2024-01-02", "Sam", f"I visited Oslo {offset}.") for i in range(2)]
        answer = ConversationReader(rows, timeline=True).resolve_date("When did Sam visit Oslo?")
        assert answer.text == date_text and answer.ids == (0, 1)
    for text in ["I visited Oslo tomorrow.", "I visited Oslo on 2025-01-01.",
                 "I visited Oslo yesterday. Actually, no.", "I visited Oslo yesterday?",
                 'She said "I visited Oslo yesterday."', "I visited Oslo last summer."]:
        reader = ConversationReader([(1, "2024-01-02", "Sam", text)], timeline=True)
        assert reader.resolve_date("When did Sam visit Oslo?") is None


def test_person_reader_preserves_source_order_and_visibility():
    from tephro import ConversationReader

    rows = [("a", "2024-02-28", "Lee", "I visited Madrid."),
            ("b", "2024-03-01", "Kim", "I visited Oslo yesterday."),
            ("c", "2024-03-02", "Lee", "I visited Paris."),
            ("d", "2024-03-03", "Kim", "I took a train."),
            ("e", "2024-03-04", "Kim", "I moved to London.")]
    q = "Where did Kim visit?"
    reader = ConversationReader(rows)
    ids, system, prompt = reader.prepare_person(q, iter(["d", "b", "b", "c", "a", "hidden"]),
                                                 person="Kim")
    assert ids == ["a", "c", "b", "d"] and "London" not in prompt
    assert "yesterday (29 February 2024)" in prompt
    assert prompt.index("Madrid") < prompt.index("Paris") < prompt.index("Oslo")
    assert "Not enough information" in system
    assert reader.prepare_person(q, ["hidden"], person="Kim")[0] == []
    restricted = ConversationReader(rows[:1])
    ids, _, prompt = restricted.prepare_person(q, ["b", "a"], person="Kim")
    assert ids == ["a"] and "Oslo" not in prompt
    for person in ["", "K", "Kim\n", "Lee"]:
        with pytest.raises(ValueError):
            reader.prepare_person(q, ["a"], person=person)


def test_person_reader_bounded_rank_selection():
    from tephro import ConversationReader

    rows = [(i, "2024-02-28", "Kim" if i % 2 else "Lee", f"Message {i}") for i in range(60)]
    reader = ConversationReader(rows)
    ids, _, prompt = reader.prepare_person("What was Kim's message?", reversed(range(60)), person="kim")
    assert ids == list(range(48, 60, 2)) + list(range(33, 60, 2))
    assert prompt.count("Message ") == 20
    assert reader.prepare("What was Kim's message?", range(60))[0] == list(range(32))


def test_reasoning_reader_uses_only_ranked_sources_and_shared_guide():
    from tephro import ConversationReader
    reader = ConversationReader([
        ("a", "2024-02-28", "Lee", "I called."),
        ("b", "2024-02-29", "Pat", "Hidden event."),
        ("c", "2024-03-01", "Lee", "I left yesterday."),
    ], timeline=True)
    q = "When did Lee leave?"
    ids, system, prompt = reader.prepare_reasoning(q, iter(["c", "x", "c", "a", "b"]), limit=2)
    assert ids == ["a", "c"] and "Hidden" not in prompt
    assert "29 February 2024" in prompt and "Calendar lookup" in prompt
    assert prompt.index("Lee: I called.") < prompt.index("Lee: I left")
    assert "insufficient" in prompt and "Do not use tools" in system
    assert "estimate" not in reader.prepare_reasoning(q, ["unknown"], allow_guess=True)[2]
    q = "How many calls did Lee make?"
    _, _, prompt = reader.prepare_reasoning(q, ["a"], allow_guess=True)
    assert prompt == Context("[2024-02-28] Lee: I called.", "", "", 0).answer_prompt(q, allow_guess=True)


def test_reasoning_reader_bounded_complete_messages():
    from tephro import ConversationReader
    text = "one " * 200 + "end."
    reader = ConversationReader([(i, "2024-01-01", "Pat", text) for i in range(130)])
    ids, _, prompt = reader.prepare_reasoning("What did Pat say?", reversed(range(130)))
    assert ids == list(range(2, 130)) and prompt.count(text) == 128
    for bad in (0, 129, True, 2.5):
        with pytest.raises(ValueError):
            reader.prepare_reasoning("Who?", [], limit=bad)
    with pytest.raises(TypeError):
        reader.prepare_reasoning("Who?", [], allow_guess="false")


def test_prepare_compact_and_max_bytes(mem):
    from datetime import date, timedelta
    from tephro import ConversationReader
    base = date(2024, 1, 1)
    rows = [(f"m{i}", (base + timedelta(days=i)).isoformat(), "Pat", f"Message {i}: " + ("detail " * 35)) for i in range(40)]
    reader = ConversationReader(rows)
    ids, sys_p, usr_p = reader.prepare_compact("What did Pat mention?", [r[0] for r in rows], max_tokens=1400)
    assert 1 <= len(ids) < 32
    assert (len(sys_p) + len(usr_p)) // 4 <= 1500
    assert ids == sorted(ids, key=lambda k: int(k[1:]))
    with pytest.raises(ValueError):
        reader.prepare_compact("Who?", [], max_tokens=64)

    for i in range(80):
        mem.remember("Sam", f"Note {i} about hiking and camping in trail {i} " + ("details " * 25),
                     about_turn=f"dialogue/s{i}/1", slot=dict(subject="t", attribute=str(i), value="v"))
    default_ctx = mem.cortex_context("c1", [("user", "Where did Sam go hiking?")], features=dict(dialogue_usage=0))
    deep_ctx = mem.cortex_context("c2", [("user", "Where did Sam go hiking?")], max_bytes=24000, features=dict(dialogue_usage=0))
    assert len(default_ctx.block.encode()) <= 12000
    assert len(deep_ctx.block.encode()) <= 24000
    assert len(deep_ctx.excerpts) > len(default_ctx.excerpts)

