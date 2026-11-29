"""Retrieval-quality ladder on LoCoMo: each step adds one idea on top of the previous.

  s0  baseline: top 10 transcript chunks
  s1  + neighbours: each retrieved chunk brings the chunk before and after it (same session)
  s2  + dates: relative dates ("yesterday", "last week") resolved when the turn is stored
  s3  + facts: a fixed mix of top 5 extracted facts and top 10 chunks (with neighbours)
  s4  + rerank: a cross-encoder re-orders the top 30 chunks / 15 facts before the cut

Same 300 questions, reader and judge as eval/locomo.py, so the steps are comparable with
each other and with eval/mem0_locomo.py. Reuses the vaults of a previous locomo.py run
(--base) and builds the dated vaults it needs under --out.

    python eval/locomo_ladder.py --base <locomo.py out dir> --out <dir> --steps s0 s1 s2 s3 s4
"""
import argparse, collections, json, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import live_deepseek as L
import locomo as LC
from tephro import Memory

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "potion-base-8M"

# ---------- step 2: resolve relative dates against the session date ----------
NUM = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "a few": 3, "couple of": 2, "a couple of": 2}
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _d(x):
    return x.strftime("%-d %B %Y") if sys.platform != "win32" else x.strftime("%#d %B %Y")


def annotate(text, when):
    """Append the absolute date after relative date phrases: "yesterday" -> "yesterday (7 May 2023)"."""
    d = when.date()

    def put(m, value):
        return f"{m.group(0)} ({value})"

    rules = [
        (r"\b(yesterday|last night)\b", lambda m: put(m, _d(d - timedelta(days=1)))),
        (r"\b(today|tonight|this morning|this afternoon|this evening)\b", lambda m: put(m, _d(d))),
        (r"\btomorrow\b", lambda m: put(m, _d(d + timedelta(days=1)))),
        (r"\b(\d+|a|one|two|three|four|five|six|seven|a few|a couple of|couple of) days? ago\b",
         lambda m: put(m, _d(d - timedelta(days=int(m.group(1)) if m.group(1).isdigit() else NUM[m.group(1).lower()])))),
        (r"\b(\d+|a|one|two|three|a few|a couple of|couple of) weeks? ago\b",
         lambda m: put(m, "week of " + _d(d - timedelta(weeks=int(m.group(1)) if m.group(1).isdigit() else NUM[m.group(1).lower()])))),
        (r"\blast week\b", lambda m: put(m, "week of " + _d(d - timedelta(days=7)))),
        (r"\bnext week\b", lambda m: put(m, "week of " + _d(d + timedelta(days=7)))),
        (r"\blast weekend\b", lambda m: put(m, "weekend of " + _d(d - timedelta(days=(d.weekday() - 5) % 7 or 7)))),
        (r"\b(last|this past) (" + "|".join(DAYS) + r")\b", lambda m: put(m, _d(d - timedelta(days=(d.weekday() - DAYS.index(m.group(2).lower())) % 7 or 7)))),
        (r"\blast month\b", lambda m: put(m, (d.replace(day=1) - timedelta(days=1)).strftime("%B %Y"))),
        (r"\bthis month\b", lambda m: put(m, d.strftime("%B %Y"))),
        (r"\blast year\b", lambda m: put(m, str(d.year - 1))),
        (r"\bthis year\b", lambda m: put(m, str(d.year))),
        (r"\bnext month\b", lambda m: put(m, (d.replace(day=28) + timedelta(days=4)).strftime("%B %Y"))),
    ]
    for pat, fn in rules:
        text = re.sub(pat, fn, text, flags=re.I)
    return text


# ---------- helpers ----------
def sample_questions(data, n):
    qs = [(s, q) for s in data for q in s["qa"] if q.get("category") in (1, 2, 3, 4) and q.get("evidence")]
    rng = random.Random(7)
    by_cat = collections.defaultdict(list)
    for s, q in qs:
        by_cat[q["category"]].append((s, q))
    out = []
    for c, items in sorted(by_cat.items()):
        rng.shuffle(items)
        out += items[: round(n * len(items) / len(qs))]
    return qs, out


def chunk_order(dia2note):
    """Transcript chunks in conversation order, and each chunk's session number."""
    order, sess = [], {}
    for dia, cid in dia2note.items():
        if cid not in sess:
            order.append(cid)
            sess[cid] = dia.split(":")[0]
    return order, sess


def neighbours(ids, order, sess, k=1):
    pos = {c: i for i, c in enumerate(order)}
    out = []
    for c in ids:
        if c not in pos:
            out.append(c)
            continue
        i = pos[c]
        for j in range(i - k, i + k + 1):
            if 0 <= j < len(order) and sess[order[j]] == sess[c] and order[j] not in out:
                out.append(order[j])
    return out


_RERANK = None


def rerank(query, items, texts, keep):
    global _RERANK
    if _RERANK is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        _RERANK = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")
    if not items:
        return items, 0.0
    t = time.perf_counter()
    scores = list(_RERANK.rerank(query, [texts[i["id"]][:1500] for i in items]))
    ms = (time.perf_counter() - t) * 1000
    ranked = [it for _, it in sorted(zip(scores, items), key=lambda x: -x[0])]
    return ranked[:keep], ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path, help="out dir of a previous eval/locomo.py run (its vaults are reused)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", nargs="+", default=["s0", "s1", "s2", "s3", "s4"])
    ap.add_argument("--qa", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-flash")
    args = ap.parse_args()
    key = L.load_key(None, ROOT / ".secrets" / "deepseek.key")
    data = json.load(open(ROOT / "datasets" / "locomo" / "locomo10.json", encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    qs, sample = sample_questions(data, args.qa)

    # Vaults: s0/s1 reuse the plain logs; s2 needs dated logs; s3/s4 need dated logs + facts.
    def vault(sid, kind):
        if kind == "logs":
            return args.base / "vaults" / f"{sid}-logs"
        return args.out / "vaults" / f"{sid}-{kind}"

    need = {k for st in args.steps for k in ({"s2": ["dated"], "s3": ["dated", "dated-x"], "s4": ["dated", "dated-x"]}.get(st, []))}

    def build(job):
        s, kind = job
        v = vault(s["sample_id"], kind)
        cache = v / "ingest.json"
        if cache.exists():
            return job, json.loads(cache.read_text())
        r = LC.ingest(s, v, key, args.model, kind == "dated-x", annotate=annotate)
        cache.write_text(json.dumps(r))
        return job, r

    with ThreadPoolExecutor(args.workers) as ex:
        built = {(s["sample_id"], k): r for (s, k), r in ex.map(build, [(s, k) for s in data for k in sorted(need)])}
    ing = {(s["sample_id"], "logs"): json.loads((vault(s["sample_id"], "logs") / "ingest.json").read_text()) for s in data}
    ing.update(built)

    report = {}
    for step in args.steps:
        # Chunks always come from a transcript-only vault: in one shared search, short dense
        # facts fill the whole candidate pool and crowd the chunks out. Facts come from the
        # vault that also holds the extracted facts.
        kind = {"s0": "logs", "s1": "logs", "s2": "dated", "s3": "dated", "s4": "dated"}[step]
        fact_kind = "dated-x" if step in ("s3", "s4") else None
        ctxs, ev_hit, ev_n, rr_ms = [], 0, 0, []
        by_sid = collections.defaultdict(list)
        for i, (s, q) in enumerate(sample):
            by_sid[s["sample_id"]].append(i)
        ctxs = [None] * len(sample)
        for sid, idxs in by_sid.items():
            d2n = ing[(sid, kind)]["dia2note"]
            order, sess = chunk_order(d2n)
            fmem = Memory(vault(sid, fact_kind), model=MODEL, watch=False) if fact_kind else None
            with Memory(vault(sid, kind), model=MODEL, watch=False) as mem:
                texts = LC.note_texts(mem)  # transcript chunks, with date prefix
                for i in idxs:
                    q = sample[i][1]
                    chunks = [it for it in mem.recall(q["question"], k=30)["items"] if it.get("source") == "transcript"]
                    facts = [it for it in fmem.recall(q["question"], k=30)["items"] if it.get("source") != "transcript"] if fmem else []
                    if step == "s4":
                        chunks, ms1 = rerank(q["question"], chunks[:30], texts, 10)
                        ftexts = {f["id"]: f["text"] for f in facts}
                        facts, ms2 = rerank(q["question"], facts[:15], ftexts, 5)
                        rr_ms.append(ms1 + ms2)
                    else:
                        chunks = chunks[:10]
                        facts = facts[:5]
                    ids = [c["id"] for c in chunks]
                    if step != "s0":
                        ids = neighbours(ids, order, sess)
                    gold = {d2n.get(e) for e in q["evidence"] if d2n.get(e)}
                    if gold:
                        ev_n += 1
                        ev_hit += bool(gold & set(ids))
                    parts = []
                    if step in ("s3", "s4") and facts:
                        got = {g["id"]: g["text"] for g in fmem.get([f["id"] for f in facts])}
                        parts.append("Saved facts:\n" + "\n".join(LC.fmt_item(f, got.get(f["id"]) or "") for f in facts))
                    parts.append("Conversation excerpts:\n" + "\n\n".join(texts.get(c, "") for c in ids))
                    ctxs[i] = "\n\n".join(parts)
            if fmem:
                fmem.close()

        def answer_and_judge(i):
            s, q = sample[i]
            conv = s["conversation"]
            prompt = LC.ANSWER.format(a=conv["speaker_a"], b=conv["speaker_b"], ctx=ctxs[i], q=q["question"])
            msg, usage, _ = L.chat(key, args.model, [{"role": "user", "content": prompt}], max_tokens=120)
            gen = (msg.get("content") or "").strip()
            jm, _, _ = L.chat(key, args.model, [{"role": "user", "content": LC.JUDGE.format(q=q["question"], gold=q["answer"], gen=gen)}], json_mode=True, max_tokens=50)
            try:
                ok = json.loads(jm["content"])["label"].upper() == "CORRECT"
            except Exception:
                ok = False
            return {"i": i, "cat": q["category"], "ok": ok, "tokens": usage.get("prompt_tokens", 0), "gen": gen}

        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(answer_and_judge, range(len(sample))))
        (args.out / f"{step}-qa.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res), encoding="utf-8")
        rr_ms.sort()
        report[step] = {
            "accuracy": round(sum(r["ok"] for r in res) / len(res), 3),
            "by_category": {c: round(sum(r["ok"] for r in res if r["cat"] == c) / max(1, sum(r["cat"] == c for r in res)), 3) for c in (1, 2, 3, 4)},
            "evidence_in_context": round(ev_hit / max(1, ev_n), 3),
            "avg_prompt_tokens": round(sum(r["tokens"] for r in res) / len(res)),
            **({"rerank_ms_p50": round(rr_ms[len(rr_ms) // 2], 1)} if rr_ms else {}),
        }
        print(step, json.dumps(report[step]), flush=True)
        (args.out / "ladder.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
