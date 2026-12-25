"""Offline LoCoMo diagnostics. No provider, persistent vault, or stored conversation text."""

import json
import math
import os
import platform
import random
import re
import subprocess
import time
from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import locomo as LC
from locomo_ladder import sample_questions
from tephro import MODEL_FILES, Memory, _tephro

AS_OF = "2026-12-13T00:00:00Z"


def digest(data):
    return sha256(data).hexdigest()


def cpu_name():
    if os.name == "nt":
        import winreg

        try:
            path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown"


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def ingest(mem, sample):
    """Match log+flush events to source turns in order, never by parsing a speaker prefix."""
    conv = sample["conversation"]
    spans, by_note = {}, defaultdict(list)
    for n, when, turns in LC.session_dates(conv):
        messages = [
            {
                "role": "user" if t["speaker"] == conv["speaker_a"] else "assistant",
                "content": LC.turn_text(t),
                "at": (when + timedelta(seconds=30 * i)).isoformat(),
            }
            for i, t in enumerate(turns)
        ]
        logged = mem.call("log", conv=f"s{n}", turns=messages, trace=True)
        flushed = mem.call("flush", trace=True)
        written = logged["spans"] + flushed["spans"]
        source = [(t, m) for t, m in zip(turns, messages) if m["content"].strip()]
        if len(written) != len(source):
            raise ValueError(f"unmatched turns in session {n}")
        for (t, m), span in zip(source, written):
            dia = t["dia_id"]
            if dia in spans or m["role"] != span["role"]:
                raise ValueError(f"ambiguous turn {dia}")
            spans[dia] = dict(span, session=n)
            by_note[span["id"]].append(dia)
    notes = {item["id"]: item["text"] for item in mem.get(list(by_note))}
    lines = {}
    for key, ids in by_note.items():
        body = notes[key].split("\n\n", 1)[1].encode()
        for dia in ids:
            span = spans[dia]
            lines[dia] = body[span["start"] : span["end"]].decode()
        if "\n\n".join(lines[d] for d in ids).encode() != body:
            raise ValueError("logged byte spans did not reconstruct note body")
    return spans, by_note, notes, lines


def flat(text):
    return " ".join(text.split())


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


class TurnPool:
    """Ephemeral index for one fully authorized, transcript-only replay.

    All input is from a fresh in-memory vault, before the fixed as-of time.
    No edits, deletes, live conversation, or cross-vault expansion are allowed.
    """

    def __init__(self, source, conv, tokenizer, group_dates):
        self.spans, self.chunks, _, lines = source
        self.order = list(lines)
        self.pos = {d: i for i, d in enumerate(self.order)}
        self.speakers = words(conv["speaker_a"]) | words(conv["speaker_b"])
        self.terms = {d: words(line) - self.speakers for d, line in lines.items()}
        self.group_dates = group_dates
        self.lines = lines
        self.prefix = {d: f"[{self.spans[d]['at'][:10]}] " for d in lines}
        self.rendered = {d: self.prefix[d] + line + "\n" for d, line in lines.items()}
        self.cost = {d: len(line.encode()) for d, line in self.rendered.items()}
        self.tokens = {
            d: len(tokenizer.encode(line, add_special_tokens=False).ids) for d, line in self.rendered.items()
        }
        self.prefix_tokens = {
            p: len(tokenizer.encode(p, add_special_tokens=False).ids) for p in set(self.prefix.values())
        }
        df = Counter()
        for ids in self.chunks.values():
            df.update(set().union(*(self.terms[d] for d in ids)))
        self.idf = {w: math.log((len(self.chunks) + 1) / (n + 0.5)) for w, n in df.items()}
        if any(s["at"] >= AS_OF for s in self.spans.values()):
            raise ValueError("packing requires the entire conversation before as-of")

    def adjacent(self, a, b):
        return (
            a is not None
            and self.pos[a] + 1 == self.pos[b]
            and self.spans[a]["session"] == self.spans[b]["session"]
            and self.prefix[a] == self.prefix[b]
        )

    def render(self, selected):
        previous = None
        for d in selected:
            if self.group_dates and self.adjacent(previous, d):
                yield self.lines[d] + "\n"
            else:
                yield self.rendered[d]
            previous = d

    def grouped_picks(self, ranked, ids, budget):
        # A new turn can join the group on either side or bridge two
        # groups. Each new adjacency removes exactly one date prefix.
        used = set()
        picks = []
        for i, why in ranked or []:
            d = ids[i]
            pos = self.pos[d]
            left = pos - 1 in used and self.adjacent(self.order[pos - 1], d)
            right = pos + 1 in used and self.adjacent(d, self.order[pos + 1])
            saved = int(left) + int(right)
            size = self.cost[d] - saved * len(self.prefix[d].encode())
            if size <= budget:
                used.add(pos)
                picks.append((i, why))
                budget -= size
            elif why == "Protected":
                return None
        return picks

    def pack(self, question, ctx, control, tokenizer):
        header, marker, _ = ctx.block.partition("## From earlier conversations\n")
        if not marker:
            raise ValueError("missing compact header")
        header += marker
        budget = len(ctx.block.encode()) - len(header.encode())
        ranked = ctx.trace["ranked"][:30]
        pool = {d: (rank, False) for rank, c in enumerate(ranked) for d in self.chunks[c["id"]]}
        for rank, c in enumerate(ranked):
            ids = self.chunks[c["id"]]
            for i in (self.pos[ids[0]] - 1, self.pos[ids[-1]] + 1):
                if 0 <= i < len(self.order):
                    d = self.order[i]
                    if self.spans[d]["session"] == self.spans[ids[0]]["session"]:
                        pool.setdefault(d, (rank, True))
        if len(pool) > 1024 or sum(self.cost[d] for d in pool) > 128 * 1024:
            return ctx.block, control, {"fallback": "work cap"}
        query = words(question) - self.speakers
        turns = [
            (
                self.spans[d]["session"],
                self.pos[d],
                rank,
                edge,
                math.fsum(self.idf[w] for w in self.terms[d] & query),
                self.cost[d],
            )
            for d, (rank, edge) in pool.items()
        ]
        ids = list(pool)
        token_cap = len(tokenizer.encode(ctx.block).ids)
        header_tokens = len(tokenizer.encode(header).ids)
        picks = _tephro._pack(turns, 128 * 1024 if self.group_dates else budget)
        # The local WordPiece tokenizer separates on whitespace. Still verify
        # the complete block below in case tokenization crosses line boundaries.
        if self.group_dates:
            picks = self.grouped_picks(picks, ids, budget)
        while picks:
            selected = sorted((ids[i] for i, _ in picks), key=self.pos.get)
            estimate = header_tokens + sum(self.tokens[d] for d in selected)
            if self.group_dates:
                estimate -= sum(
                    self.prefix_tokens[self.prefix[d]]
                    for j, d in enumerate(selected)
                    if j and self.adjacent(selected[j - 1], d)
                )
            if estimate > token_cap and picks[-1][1] != "Protected":
                picks.pop()
                continue
            block = header + "".join(self.render(selected))
            if (
                len(block.encode()) <= len(ctx.block.encode())
                and len(tokenizer.encode(block).ids) <= token_cap
            ):
                return (
                    block,
                    selected,
                    {
                        "reasons": {ids[i]: why for i, why in picks},
                        "control_tokens": token_cap,
                        "control_bytes": len(ctx.block.encode()),
                        "expanded_pool": ids,
                    },
                )
            if picks[-1][1] == "Protected":
                break
            picks.pop()
        return ctx.block, control, {"fallback": "protected chunk budget"}


LEAN_MODES = {"lean", "adaptive", "adaptive_lite", "focused", "aggregate", "aggregate_auto"}


def visible_turns(ctx, mode, by_note, notes, lines):
    if mode != "shortlist":
        for key in ctx.excerpts:
            expected = notes[key].partition("\n\n")[2] if mode in LEAN_MODES else notes[key]
            if not expected.strip() or expected.strip() not in ctx.block:
                raise ValueError("excerpt was not rendered in full")
        return [d for key in ctx.excerpts for d in by_note[key]]
    # Shortlist uses the best passage, which may start inside a chunk.
    # Require the complete speaker-prefixed turn in the actual snippet.
    visible = []
    injection = ctx.block.partition("\nTephro is confident about this one:\n")[2]
    for item in ctx.items:
        key = item["id"]
        passage = flat(item["text"])
        snippet = passage[:240]
        if snippet not in ctx.block:
            raise ValueError("shortlist format changed")
        if injection and passage[:300] in injection:
            snippet = passage[:300]
        body = flat(notes[key].split("\n\n", 1)[1])
        for dia in by_note[key]:
            turn = flat(lines[dia])
            if turn in snippet and body.count(turn) == 1:
                visible.append(dia)
    return visible


def measure(mem, mode, q, i, chat, source, selector, tokenizer, controls, lean_chunks):
    spans, by_note, notes, lines = source
    if mode == "full_chat":
        return chat, list(spans), list(spans), {"ranked": [], "context_us": None}
    if mode == "packed":
        ctx, elapsed = controls.pop(i)
    else:
        start = time.perf_counter_ns()
        ctx = mem.context(
            f"q{i}_{mode}",
            [("user", q["question"])],
            k=10,
            mode=mode,
            as_of=AS_OF,
            chunks=lean_chunks if mode in LEAN_MODES else 10,
            trace=True,
        )
        elapsed = (time.perf_counter_ns() - start) // 1000
        if selector and mode == "compact":
            controls[i] = ctx, elapsed
    if not ctx.trace or not ctx.trace["ranked"]:
        raise ValueError("no ranked candidates, check native build and model")
    trace = dict(
        ctx.trace,
        context_us=elapsed,
        seeds=ctx.excerpts if mode in LEAN_MODES - {"lean", "adaptive"} else [it["id"] for it in ctx.items],
        excerpts=ctx.excerpts,
        none_p=ctx.none_p,
    )
    pool = [d for c in trace["ranked"] for d in by_note[c["id"]]]
    visible = visible_turns(ctx, mode, by_note, notes, lines)
    if mode == "packed":
        pack_start = time.perf_counter_ns()
        block, visible, extra = selector.pack(q["question"], ctx, visible, tokenizer)
        trace["pack_us"] = (time.perf_counter_ns() - pack_start) // 1000
        trace["context_us"] += trace["pack_us"]
        trace["control_excerpts"] = trace.pop("excerpts")
        trace["control_sha256"] = digest(ctx.block.encode())
        return block, pool, visible, {**trace, **extra}
    return ctx.block, pool, visible, trace


def coverage(labels, pool, visible):
    gold = set(labels)
    if not gold:
        raise ValueError("empty evidence")
    covered = gold.intersection(visible)
    missing = gold - covered
    return {
        "pool_all": gold.issubset(pool),
        "pool_any": bool(gold.intersection(pool)),
        "visible_all": not missing,
        "visible_any": bool(covered),
        "covered": sorted(covered),
        "missing": sorted(missing),
        "absent_from_pool": sorted(missing.difference(pool)),
        "dropped": sorted(missing.intersection(pool)),
    }


def summarize(rows, expected):
    if not expected or len(rows) != expected:
        raise ValueError(f"incomplete replay: {len(rows)} of {expected}")
    times = sorted(r["context_us"] for r in rows if r["context_us"] is not None)
    if times and len(times) != expected:
        raise ValueError("incomplete timing data")
    return dict(
        n=len(rows),
        **{k: sum(row[k] for row in rows) for k in ("pool_all", "pool_any", "visible_all", "visible_any")},
        mean_bytes=round(sum(r["bytes"] for r in rows) / len(rows)),
        mean_local_tokens=round(sum(r["tokens"] for r in rows) / len(rows))
        if rows[0]["tokens"] is not None
        else None,
        context_us_p50_p95_p99=[times[(len(times) * p - 1) // 100] for p in (50, 95, 99)] if times else None,
    )


def replay(args, build_chat):
    if (
        args.qa < 0
        or len(set(args.modes)) != len(args.modes)
        or not set(args.modes) <= {"full", "compact", "shortlist", "full_chat", "packed"} | LEAN_MODES
        or args.scan_k < 1
        or not 1 <= args.lean_chunks <= args.max_candidates
        or args.maxsim_depth < 0
    ):
        raise ValueError("invalid sample size or modes")
    if args.group_dates and "packed" not in args.modes:
        raise ValueError("--group-dates requires packed")
    if "packed" in args.modes and ("compact" not in args.modes or not args.count_tokens):
        raise ValueError("packed replay requires compact and --count-tokens")
    tokenizer = tokenizer_version = None
    if args.count_tokens:
        import tokenizers

        tokenizer_version = tokenizers.__version__
        tokenizer = tokenizers.Tokenizer.from_file(str(LC.MODEL / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
    raw = (LC.ROOT / "datasets/locomo/locomo10.json").read_bytes()
    data = json.loads(raw)
    all_q, sampled = sample_questions(data, args.qa)
    pairs = sampled if args.qa else all_q
    if not pairs:
        raise ValueError("empty sample")
    if len({s["sample_id"] for s in data}) != len(data):
        raise ValueError("duplicate sample IDs")
    indices = {id(q): i for s in data for i, q in enumerate(s["qa"])}

    def command(*cmd):
        return subprocess.check_output(cmd, cwd=LC.ROOT, text=True).strip()

    run = {
        "schema": 1,
        "git": command("git", "rev-parse", "HEAD"),
        "dirty": bool(command("git", "status", "--porcelain")),
        "dataset": digest(raw),
        "binary": digest(Path(_tephro.__file__).read_bytes()),
        "model": {f: digest((LC.MODEL / f).read_bytes()) for f in MODEL_FILES},
        "rustc": command("rustc", "-Vv"),
        "rustflags": os.getenv("RUSTFLAGS", ""),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "as_of": AS_OF,
        "seed": 7,
        "modes": args.modes,
        "group_dates": args.group_dates,
        "lean_chunks": args.lean_chunks,
        "scan_k": args.scan_k,
        "max_candidates": args.max_candidates,
        "maxsim_depth": args.maxsim_depth,
        "qa": args.qa,
        "k": 10,
        "extraction_calls": 0,
        "reader_calls": 0,
        "judge_calls": 0,
        "cache": False,
        "token_counter": "local embedding tokenizer" if tokenizer else None,
        "tokenizers_version": tokenizer_version,
        "skipped": ["reader", "judge", "extraction", "tool rounds", "gold-only QA"]
        + ([] if tokenizer else ["local token count"]),
    }
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "manifest.json", run)
    questions = [
        {
            "sample": s["sample_id"],
            "index": indices[id(q)],
            "category": q["category"],
            "evidence": q["evidence"],
        }
        for s, q in pairs
    ]
    write_json(out / "questions.json", questions)
    stats, ledger, rows, sources = {}, [], defaultdict(list), {}
    with (out / "replay.jsonl").open("x", encoding="utf-8") as f:
        for s in data:
            sid, conv = s["sample_id"], s["conversation"]
            selected = [(i, q) for i, (sample, q) in enumerate(pairs) if sample is s]
            if not selected:
                continue
            start = time.perf_counter()
            with Memory(
                None,
                model=LC.MODEL,
                watch=False,
                user_name=conv["speaker_a"],
                assistant_name=conv["speaker_b"],
                config={
                    "max_candidates": args.max_candidates,
                    "maxsim_depth": args.maxsim_depth,
                    "scan_k": args.scan_k,
                },
            ) as mem:
                source = ingest(mem, s)
                stats[sid] = dict(mem.call("stats", trace=True), ingest_s=time.perf_counter() - start)
                if stats[sid]["embedder"].startswith("hash-"):
                    raise ValueError("model failed to load")
                chat = build_chat(s) if "full_chat" in args.modes else None
                chat_tokens = len(tokenizer.encode(chat).ids) if tokenizer and chat else None
                spans = source[0]
                sources[sid] = spans
                selector = (
                    TurnPool(source, conv, tokenizer, args.group_dates) if "packed" in args.modes else None
                )
                # resolve() updates session history. Run shortlist last, so no
                # previous shortlist injection can bias another policy.
                controls = {}
                modes = sorted(args.modes, key=lambda mode: {"packed": 1, "shortlist": 2}.get(mode, 0))
                for mode in modes:
                    for i, q in selected:
                        meta = questions[i]
                        gold = set(meta["evidence"])
                        labels = gold.intersection(spans)
                        if labels != gold and mode == modes[0]:
                            ledger.append(
                                dict(
                                    **meta,
                                    unresolved=sorted(gold - labels),
                                    status="partial" if labels else "excluded",
                                )
                            )
                        if not labels:
                            continue
                        block, pool, visible, trace = measure(
                            mem, mode, q, i, chat, source, selector, tokenizer, controls, args.lean_chunks
                        )
                        cov = coverage(labels, pool, visible)
                        tokens = (
                            chat_tokens
                            if mode == "full_chat"
                            else (len(tokenizer.encode(block).ids) if tokenizer else None)
                        )
                        row = dict(
                            **meta,
                            **cov,
                            **trace,
                            mode=mode,
                            partial=labels != gold,
                            bytes=len(block.encode()),
                            context_sha256=digest(block.encode()),
                            tokens=tokens,
                            selected_turns=visible,
                        )
                        f.write(json.dumps(row, separators=(",", ":")) + "\n")
                        rows[mode].append(
                            dict(
                                **cov,
                                context_us=trace["context_us"],
                                bytes=row["bytes"],
                                sample=sid,
                                index=meta["index"],
                                tokens=tokens,
                                fallback=trace.get("fallback"),
                                block=row["context_sha256"],
                                control=trace.get("control_sha256"),
                                partial=labels != gold,
                                category=q["category"],
                            )
                        )
    write_json(out / "spans.json", sources)
    write_json(out / "ingest.json", stats)
    write_json(out / "ledger.json", {"version": 1, "issues": ledger})
    issues = Counter(r["status"] for r in ledger)
    n = len(pairs) - issues["excluded"]
    summary = {"sample": len(pairs), "issues": dict(issues), "skipped": run["skipped"], "modes": {}}
    for mode in args.modes:
        arm = rows[mode]
        summary["modes"][mode] = dict(
            **summarize(arm, n),
            fully_mapped=summarize([r for r in arm if not r["partial"]], n - issues["partial"]),
            by_category={
                str(c): summarize(group, len(group))
                for c in range(1, 5)
                if (group := [r for r in arm if r["category"] == c])
            },
        )
    if "packed" in rows:
        summary["paired_vs_compact"] = paired(rows["compact"], rows["packed"])
    write_json(out / "summary.json", summary)
    print(json.dumps(summary))


def paired(control, candidate):
    changes = defaultdict(list)
    categories = defaultdict(list)
    if not control or len(control) != len(candidate):
        raise ValueError("missing pairs")
    for a, b in zip(control, candidate):
        if any(a[k] != b[k] for k in ("sample", "index", "category")):
            raise ValueError("unmatched question")
        if a["block"] != b["control"]:
            raise ValueError(f"compact changed during replay at {a['sample']} / {a['index']}")
        if b["bytes"] > a["bytes"] or b["tokens"] > a["tokens"]:
            raise ValueError("candidate exceeded control budget")
        delta = int(b["visible_all"]) - int(a["visible_all"])
        changes[a["sample"]].append(delta)
        categories[a["category"]].append(delta)
    clusters = [(sum(v), len(v)) for v in changes.values()]
    rng = random.Random(7)
    samples = []
    for _ in range(5000):
        diffs, sizes = zip(*rng.choices(clusters, k=len(clusters)))
        samples.append(sum(diffs) / sum(sizes))
    samples.sort()

    def counts(values):
        return {"n": len(values), "wins": values.count(1), "losses": values.count(-1), "net": sum(values)}

    return dict(
        **counts([d for group in changes.values() for d in group]),
        fallbacks=dict(Counter(r["fallback"] for r in candidate if r["fallback"])),
        cluster_ci95=[samples[125], samples[4874]],
        conversations={k: counts(v) for k, v in changes.items()},
        categories={k: counts(v) for k, v in categories.items()},
    )


def timeline_replay(dataset, model, on_pair=None, *, on_person=None, on_case=None):
    """Replay the full offline reader funnel. Callbacks receive timeline or speaker prompt pairs."""
    from tephro import ConversationReader

    raw = Path(dataset).read_bytes()
    data = json.loads(raw)
    questions, previous = sample_questions(data, 300)
    if len(questions) != 1536 or len(previous) != 300:
        raise ValueError("Expected the complete LoCoMo-10 benchmark")

    def normalize(q):
        return " ".join(re.sub(r"[^\w]+", " ", q["question"].casefold()).split())

    seen = {normalize(q) for _, q in previous}
    counts = Counter(normalize(q) for _, q in questions)
    groups = defaultdict(list)
    for i, (sample, q) in enumerate(questions):
        name = sample["sample_id"]
        key = normalize(q)
        if key.startswith("when did ") and key not in seen and counts[key] == 1:
            seed = ("synapse-timeline-01", name, key)
            groups[name].append((digest(json.dumps(seed, ensure_ascii=False).encode()), i))
    panel = [i for name in sorted(groups) for _, i in sorted(groups[name])[:4]]
    if len(groups) != 10 or len(panel) != 40:
        raise ValueError("Incomplete panel")
    seen.update(normalize(questions[i][1]) for i in panel)
    # Keep both published panels fixed. New trials use previously unused cases.
    fresh = sorted((key, i) for group in groups.values() for key, i in group if i not in panel)
    timing = {i: ("screen" if j < 10 else "milestone") for j, (_, i) in enumerate(fresh[:50])}
    def speaker_pairs(sample):
        conv = sample["conversation"]
        names = [conv["speaker_a"], conv["speaker_b"]]
        positive = {normalize(q): q for q in sample["qa"] if q["category"] == 4}
        matched = []
        for item in sample["qa"]:
            if item["category"] != 5 or not item.get("evidence"):
                continue
            text = normalize(item)
            for a, b in (names, names[::-1]):
                if text.split().count(a.lower()) != 1 or b.lower() in text.split():
                    continue
                target = re.sub(r"\b" + re.escape(a.lower()) + r"\b", b.lower(), text)
                partner = positive.get(target)
                if (not partner or partner.get("evidence") != item["evidence"]
                        or target in seen or text in seen):
                    continue
                seed = ["verified-actor-v1", sample["sample_id"], target]
                matched.append((digest(json.dumps(seed, ensure_ascii=False).encode()),
                                partner["question"], item["question"], b, a))
        return sorted(matched)

    # Freeze disjoint panels before any retrieval. Give each conversation
    # one pair per round until exhausted, reserving the first 20 for testing.
    scheduled = defaultdict(list)
    if on_case or on_person:
        reserved = seen | {normalize(questions[i][1]) for i in timing}
        extra = []
        for sample in data:
            sid = sample["sample_id"]
            matched = speaker_pairs(sample)
            if len(matched) < 3:
                raise ValueError("Insufficient independent speaker pairs")
            for j, entry in enumerate(matched[:6 if on_case else 3]):
                if j == 3 and sid not in sorted(groups)[:5]:
                    continue
                stage = "archive" if j < 3 else "screen" if j == 3 else "milestone"
                scheduled[sid].append(("person", stage, entry))
                reserved.update(normalize({"question": t}) for t in entry[1:3])
            if on_case:
                extra.extend((i, sid, e) for i, e in enumerate(matched[6:]))
        count = 0
        for _, sid, entry in sorted(extra):
            texts = {normalize({"question": t}) for t in entry[1:3]}
            if len(texts) != 2 or reserved.intersection(texts):
                continue
            reserved.update(texts)
            scheduled[sid].append(("adaptive", "milestone" if count < 20 else "screen", entry))
            count += 1
            if count == 25:
                break
        if on_case and count != 25:
            raise ValueError("Insufficient unused speaker pairs")
    person_pairs = {}
    totals = Counter()
    pairs = {}
    direct = []
    for sample in data:
        conv = sample["conversation"]
        rows = []
        lookup = {}
        with Memory(model=Path(model), user_name=conv["speaker_a"],
                    assistant_name=conv["speaker_b"]) as memory:
            for session, stamp, turns in LC.session_dates(conv):
                for pos, turn in enumerate(turns, 1):
                    key, speaker, text = turn["dia_id"], turn["speaker"], LC.turn_text(turn)
                    item = memory.remember(speaker, text, created=stamp.isoformat(),
                                           about_turn=f"dialogue/{session}/{pos}",
                                           slot={"subject": "turn", "attribute": key, "value": "message"})
                    rows.append((key, stamp.date().isoformat(), speaker, text))
                    lookup[item["id"]] = key
            if len(rows) != len(lookup) or str(memory.call("stats", trace=True).get("embedder")).startswith("hash-"):
                raise ValueError("Invalid ingestion or fallback embedder")
            totals["turns"] += len(rows)
            base = ConversationReader(rows)
            timeline = ConversationReader(rows, timeline=True)
            valid = set(lookup.values())
            for i, (owner, item) in enumerate(questions):
                if owner is not sample:
                    continue
                q = item["question"]
                start = time.perf_counter()
                ctx = memory.cortex_context(str(i), [("user", q)], features={"dialogue_usage": False})
                hits = [lookup[k] for k in ctx.excerpts]
                search = time.perf_counter() - start
                labels = {f"D{int(a)}:{int(b)}" for w in item["evidence"]
                          for a, b in re.findall(r"D:?(\d+):(\d+)", w)}
                gold = labels & valid
                totals["unknown_labels"] += len(labels - valid)
                if not hits or not gold:
                    raise ValueError(f"Empty retrieval or evidence at {i}")
                start = time.perf_counter()
                a = base.prepare(q, hits)
                mid = time.perf_counter()
                b = timeline.prepare(q, hits)
                end = time.perf_counter()
                routed = base.prepare_adaptive(q, hits)
                totals["routed"] += routed != a
                if routed != a and not set(routed[0]) <= set(a[0]):
                    raise ValueError("Adaptive reader expanded the source set")
                if on_case and i in timing:
                    on_case("timeline", timing[i], sample["sample_id"], q, str(item["answer"]),
                            "supported", str(i), gold, rows, (a, b), (search + mid - start, search + end - mid))
                if not set(a[0]) <= set(b[0]) <= valid or len(b[0]) > len(a[0]) + 4:
                    raise ValueError(f"Source invariant failed at {i}")
                for label, pool in (("top10", hits[:10]), ("top50", hits[:50]),
                                    ("full", hits), ("base", a[0]), ("timeline", b[0]), ("adaptive", routed[0])):
                    totals[label + "_any"] += bool(gold.intersection(pool))
                    totals[label + "_all"] += gold.issubset(pool)
                totals["questions"] += 1
                totals["changed"] += a != b
                totals["added"] += len(b[0]) - len(a[0])
                answer = timeline.resolve_date(q)
                if answer:
                    if not answer.ids or not set(answer.ids) <= valid:
                        raise ValueError(f"Unattributed date at {i}")
                    direct.append((i, answer.ids, answer.text.casefold() == str(item["answer"]).casefold()))
                if i in panel:
                    pairs[i] = (a, b)
            if on_person is not None or on_case is not None:
                positive = {normalize(q): q for q in sample["qa"] if q["category"] == 4}
                for mode, stage, (pair, yes, no, person, other) in scheduled[sample["sample_id"]]:
                    fact = positive[normalize({"question": yes})]
                    gold = {f"D{int(a)}:{int(b)}" for w in fact["evidence"]
                            for a, b in re.findall(r"D:?(\d+):(\d+)", w)} & valid
                    if not gold:
                        raise ValueError(f"No valid evidence for {pair}")
                    for text, actor in ((yes, person), (no, other)):
                        key = digest(json.dumps([sample["sample_id"], text], ensure_ascii=False).encode())
                        start = time.perf_counter()
                        ctx = memory.cortex_context(key, [("user", text)], features={"dialogue_usage": False})
                        hits = [lookup[k] for k in ctx.excerpts]
                        search = time.perf_counter() - start
                        start = time.perf_counter()
                        normal = base.prepare(text, hits)
                        mid = time.perf_counter()
                        checked = (base.prepare_person(text, hits, person=actor) if mode == "person"
                                   else base.prepare_adaptive(text, hits))
                        if not hits or (checked != normal and (
                                not set(checked[0]) <= set(hits) or len(checked[0]) > (20 if mode == "person" else 32))):
                            raise ValueError("Invalid speaker evidence")
                        end = time.perf_counter()
                        if stage == "archive":
                            person_pairs[key] = (normal, checked)
                        if on_case:
                            on_case(mode, stage, sample["sample_id"], text,
                                    str(fact["answer"]) if text == yes else "Not enough information",
                                    "supported" if text == yes else "swapped", pair, gold, rows,
                                    (normal, checked), (search + mid - start, search + end - mid))
    if totals["questions"] != 1536 or totals["turns"] != 5882 or len(pairs) != 40:
        raise ValueError("Incomplete replay")
    if on_person is not None:
        if len(person_pairs) != 60:
            raise ValueError("Incomplete speaker replay")
        for key in sorted(person_pairs):
            on_person(key, *person_pairs[key])
    if on_pair is not None:
        for i in panel:
            on_pair(i, *pairs[i])
    return dict(dataset=digest(raw), counts=dict(totals), direct=direct, panel=panel,
                callbacks=len(panel) if on_pair is not None else 0, person_callbacks=len(person_pairs) if on_person else 0)
