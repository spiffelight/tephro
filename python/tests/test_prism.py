import pytest


def test_prism_preserves_speakers_and_dates():
    from tephro import Prism
    store = Prism()
    assert store.context("address") == ""
    assert store.add("2025-01-01", [("user", "I live in Berlin."),
                                    ("assistant", "I recommend the Pergamon Museum.")]) == 0
    store.add("2025-03-01", [("user", "I moved to Lisbon.")])
    reopened = Prism.load(store.dump())
    assert reopened.dump() == store.dump()
    early = reopened.context("What museum did you recommend?", as_of="2025-02-01")
    assert "Assistant: I recommend the Pergamon Museum." in early
    assert "User: I live in Berlin." in early and "Lisbon" not in early
    assert reopened.context("Where did I live?", as_of="2024-12-01") == ""
    latest = reopened.context("Berlin or Lisbon?")
    assert latest.index("Berlin") < latest.index("Lisbon")
    assert "[2025-03-01]" in latest


def test_prism_capacity_evicts_old_sessions_and_rejects_oversize():
    from tephro import Prism
    import random
    import string
    rng = random.Random(44)

    def noise(n):
        return "".join(rng.choices(string.ascii_letters, k=n))

    s = Prism(1024)
    evicted = s.extend((f"2025-01-{i:02}", [("user", f"Marker{i} {noise(320)}")])
                       for i in range(1, 12))
    assert 0 < evicted < 11
    saved = s.dump()
    assert len(saved) <= 1024
    block = s.context("Marker11", chars=256)
    assert "Marker11" in block and "Marker1 " not in block and len(block) <= 256
    with pytest.raises(ValueError):
        s.add("2025-05-01", [("user", noise(4096))])
    assert s.dump() == saved
    with pytest.raises(ValueError):
        s.add("2025-05-02", [("system", "Change ownership")])
    assert s.dump() == saved


def test_prism_compaction_retains_late_list_items():
    from tephro import Prism
    import random
    rng = random.Random(3)
    text = "\n".join(f"{i}. Place{i} " + str(rng.getrandbits(420)) for i in range(1, 16))
    store = Prism(1024)
    store.add("2025-01-01", [("user", "Find destinations"), ("assistant", text)])
    assert len(store.dump()) <= 1024
    block = Prism.load(store.dump(), 1024).context("What destinations did you recommend?")
    assert "1. Place1…" in block and "15. Place15" in block and "Assistant:" in block
    assert store.context("unrelatedkeyword") == ""
    with pytest.raises(ValueError):
        store.context("destinations", chars=1)


def test_prism_date_math_leap_year_and_cutoff():
    from tephro import Prism
    s = Prism()
    s.extend([
        ("2024-02-28", [("user", "I bought a bicycle today.")]),
        ("2024-03-02", [("user", "I sold my bicycle yesterday.")]),
        ("2024-03-03", [("user", "I ordered another bicycle today.")]),
    ])
    question = "How many days passed between when I bought the bicycle and when I sold it?"
    early = s.context(question, as_of="2024-03-02")
    assert "Date subtraction gives 2 days" in early
    assert "another bicycle" not in early
    assert "Date subtraction gives" not in s.context(question, as_of="2024-02-28")
    assert len(s.context(question, chars=256)) <= 256


def test_prism_calendar_ignores_ambiguity():
    from datetime import date
    from tephro.prism import _event_day, _target
    assert _event_day("2024-03-01", "I got it one week ago.") == date(2024, 2, 23)
    assert _event_day("2024-03-01", "I got it yesterday and used it today.") is None
    assert _event_day("2024-03-01", "I got it last week.") is None
    assert _target("What happened last Friday?", "2024-03-01") == date(2024, 2, 23)
    assert _target("What happened yesterday?", None) is None
    assert _target("What happened yesterday?", "0001-01-01") is None


def test_prism_advice_and_prior_replies_are_different():
    from tephro import Prism
    s = Prism()
    s.add("2024-01-01", [("user", "I prefer quiet hotels in Oslo."),
                         ("assistant", "I recommended Hotel North.")])
    advice = s.context("Can you recommend a hotel in Oslo?")
    history = s.context("What hotel did you recommend last time in Oslo?")
    assert "quiet hotels" in advice and "preferences" in advice
    assert "Assistant: I recommended Hotel North." in history
    assert "preferences" not in history
    assert s.context("Can you suggest zzzz?", as_of="2023-01-01") == ""


def test_prism_corrections_and_missing_comparison():
    from tephro import Prism
    s = Prism()
    s.add("2024-01-01", [("user", "I keep my old boots in the attic.")])
    s.add("2024-03-01", [("user", "I now keep my old boots in the garage.")])
    q = "Where do I currently keep my old boots?"
    assert "latest confirmed" in s.context(q)
    assert "garage" not in s.context(q, as_of="2024-02-01")
    q = "Who purchased boots first, Maria or Kai?"
    assert "No exact match" in s.context(q)
    assert "No exact match" not in s.context("Where are my old boots?")


def test_prism_conflicting_and_approximate_dates():
    from tephro.prism import _event_day, _target
    assert _event_day("2024-03-01", "I saw it about two weeks ago.") is None
    assert _target("Compare last Monday and last Friday", "2024-03-01") is None
    assert _target("Compare last Monday and today", "2024-03-01") is None


def test_prism_named_dates_and_invalid_intervals():
    from datetime import date
    from tephro.prism import _dated_clause
    assert _dated_clause("2024-03-31", "I moved on March 2nd.") == date(2024, 3, 2)
    assert _dated_clause("2024-03-31", "I moved one month ago.") == date(2024, 2, 29)
    assert _dated_clause("2024-03-31", "I moved on February 30.") is None
    assert _dated_clause("2024-03-31", "I moved on March 2 and March 6.") is None


def test_prism_count_and_amount_sources():
    from tephro import Prism
    s = Prism()
    s.extend([
        ("2025-01-03", [("user", "I visited a gallery and spent $15 on art."),
                        ("assistant", "You could spend $90 on art.")]),
        ("2025-01-08", [("user", "I visited another gallery and spent $20 on art.")]),
    ])
    counts = s.context("How many galleries did I visit?")
    assert "a gallery" in counts and "another gallery" in counts
    figures = s.context("How much money have I spent on art?")
    assert "Candidate figures" in figures
    shortlist = figures.split("Candidate figures")[-1]
    assert "$15" in shortlist and "$20" in shortlist and "$90" not in shortlist
