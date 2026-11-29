"""LoCoMo benchmark (Maharana et al., 2024): long multi-session chats with QA.

Ingests each conversation through the Python package exactly as a companion app would
(`Memory.log` turn by turn with the session dates; optionally `Memory.extract` after each
session), then measures:

1. Retrieval, all category 1-4 questions, no LLM: are the turns the answer comes from
   (LoCoMo's evidence ids) inside the top-k retrieved memories? Tephro vs a BM25 baseline
   over the same transcript chunks.
2. Answer accuracy on a stratified sample: DeepSeek answers from (a) Tephro transcript
   memory, (b) Tephro transcript + extracted facts, (c) BM25 chunks, (d) the full
   conversation (upper bound); a separate DeepSeek call judges each answer against the
   gold answer (CORRECT / WRONG), as in the usual LLM-as-judge LoCoMo setup.

    python eval/locomo.py --out <dir> [--qa 300] [--k 10] [--workers 8]

Data: datasets/locomo/locomo10.json (github.com/snap-research/locomo).
"""
import argparse, json, math, random, re, sys, time, collections
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import live_deepseek as L  # DeepSeek client and key loading
from tephro import Memory

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "potion-base-8M"


def session_dates(conv):
    out = []
    for k in conv:
        m = re.fullmatch(r"session_(\d+)", k)
        if m:
            when = datetime.strptime(conv[f"session_{m.group(1)}_date_time"], "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)
            out.append((int(m.group(1)), when, conv[k]))
    return sorted(out)


def turn_text(t):
    s = t["text"]
    if t.get("blip_caption"):
        s += f" [shares a photo: {t['blip_caption']}]"
    return s


def ingest(sample, vault, key, model, extract, annotate=None):
    """Log every turn; returns {dia_id: chunk note id} and timings. `annotate(text, date)`
    may rewrite each turn's text before it is stored (e.g. resolving relative dates)."""
    conv = sample["conversation"]
    a, b = conv["speaker_a"], conv["speaker_b"]
    dia2note, t_log, n_ext = {}, 0.0, 0
    llm = (lambda p: L.chat(key, model, [{"role": "user", "content": p}], json_mode=True, max_tokens=2500)[0]["content"]) if extract else None
    with Memory(vault, model=MODEL, user_name=a, assistant_name=b, watch=False) as mem:
        for n, when, turns in session_dates(conv):
            pending, msgs = [], []
            for i, t in enumerate(turns):
                role = "user" if t["speaker"] == a else "assistant"
                at = (when + timedelta(seconds=30 * i)).isoformat()
                text = annotate(turn_text(t), when) if annotate else turn_text(t)
                msgs.append({"role": role, "content": text, "at": at})
                pending.append(t["dia_id"])
                t0 = time.perf_counter()
                written = mem.log(f"s{n}", [msgs[-1]])
                t_log += time.perf_counter() - t0
                for w in written:
                    dia2note.update({d: w for d in pending})
                    pending = []
            for w in mem.flush():
                dia2note.update({d: w for d in pending})
                pending = []
            if extract:
                # Both people matter in LoCoMo: extract once from each side.
                mem.user_name, mem.assistant_name = a, b
                n_ext += len(mem.extract(msgs, llm, max=8, as_of=when.isoformat()))
                swapped = [{**m, "role": "assistant" if m["role"] == "user" else "user"} for m in msgs]
                mem.user_name, mem.assistant_name = b, a
                n_ext += len(mem.extract(swapped, llm, max=8, as_of=when.isoformat()))
                mem.user_name, mem.assistant_name = a, b
    return {"dia2note": dia2note, "log_ms_per_turn": 1000 * t_log / max(1, len(dia2note)), "extracted": n_ext}


class BM25:
    def __init__(self, docs):
        self.ids = list(docs)
        self.toks = [re.findall(r"\w+", docs[i].lower()) for i in self.ids]
        self.df = collections.Counter(w for t in self.toks for w in set(t))
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        self.tf = [collections.Counter(t) for t in self.toks]

    def search(self, q, k):
        n = len(self.ids)
        qs = re.findall(r"\w+", q.lower())
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in qs:
                if w in tf:
                    idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    s += idf * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * len(self.toks[i]) / self.avg))
            scores.append(s)
        return [self.ids[i] for i in sorted(range(n), key=lambda i: -scores[i])[:k]]


def note_texts(mem):
    """All transcript chunks of a vault: {id: text} (read from the Markdown files)."""
    out = {}
    for p in (mem.vault / "chat").glob("*.md"):
        t = p.read_text(encoding="utf-8")
        m = re.search(r"^id: ['\"]?([^'\"\n]+)", t, re.M)
        c = re.search(r"^created: ['\"]?(\d{4}-\d{2}-\d{2})", t, re.M)
        # Same date prefix as the Tephro contexts, so the comparison is fair on time questions.
        out[m.group(1).strip()] = f"[{c.group(1) if c else ''}] " + re.sub(r"^---.*?---\n", "", t, flags=re.S)
    return out


def fmt_item(it, text):
    when = (it.get("valid_from") or it.get("created") or "")[:10]
    return f"[{when}] {text.strip()}"


ANSWER = """You are answering a question about past conversations between {a} and {b}, using retrieved memories.
Each memory starts with the date it is from; relative dates inside it ("yesterday", "last week") are relative to that date.
Answer in a few words (a short phrase, name or date). If the memories do not contain the answer, give your best guess.

Memories:
{ctx}

Question: {q}
Answer:"""

JUDGE = """Label the generated answer CORRECT or WRONG against the gold answer for the question.
Be generous: it is CORRECT if it refers to the same thing, even if phrased differently or longer; a date is CORRECT
if it is the same day/month/year as the gold (or the same period for relative answers). Otherwise WRONG.

Question: {q}
Gold answer: {gold}
Generated answer: {gen}

Answer with JSON: {{"label": "CORRECT" or "WRONG"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "datasets" / "locomo" / "locomo10.json"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--qa", type=int, default=300)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--modes", nargs="+", help="answer modes to run (default: all)")
    ap.add_argument("--convs", type=int, default=10, help="use the first N conversations (smoke tests)")
    args = ap.parse_args()
    key = L.load_key(None, ROOT / ".secrets" / "deepseek.key")
    data = json.load(open(args.data, encoding="utf-8"))[: args.convs]
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Ingest (logs only, and logs + extraction) into fresh vaults.
    t0 = time.perf_counter()
    jobs = [(s, "logs") for s in data] + ([] if args.no_extract else [(s, "extract") for s in data])
    def do(job):
        s, mode = job
        v = args.out / "vaults" / f"{s['sample_id']}-{mode}"
        cache = v / "ingest.json"
        if cache.exists():
            return job, json.loads(cache.read_text())
        r = ingest(s, v, key, args.model, mode == "extract")
        cache.write_text(json.dumps(r))
        return job, r
    with ThreadPoolExecutor(args.workers) as ex:
        ingested = {(s["sample_id"], mode): r for (s, mode), r in ex.map(do, jobs)}
    print(f"ingested {len(jobs)} vaults in {time.perf_counter() - t0:.0f} s; log {sum(r['log_ms_per_turn'] for (_, m), r in ingested.items() if m == 'logs') / len(data):.2f} ms/turn;"
          f" extracted {sum(r['extracted'] for r in ingested.values())} facts")

    # 2. Retrieval on all category 1-4 questions.
    qs = [(s, q) for s in data for q in s["qa"] if q.get("category") in (1, 2, 3, 4) and q.get("evidence")]
    ret = collections.defaultdict(lambda: collections.Counter())
    lat = []
    retrieved = {}
    for s in data:
        sid = s["sample_id"]
        d2n = ingested[(sid, "logs")]["dia2note"]
        with Memory(args.out / "vaults" / f"{sid}-logs", model=MODEL, watch=False) as mem:
            texts = note_texts(mem)
            bm = BM25(texts)
            ext = None
            for q in [q for s2, q in qs if s2 is s]:
                gold = {d2n.get(e) for e in q["evidence"] if d2n.get(e)}
                t = time.perf_counter()
                items = mem.recall(q["question"], k=args.k)["items"]
                lat.append((time.perf_counter() - t) * 1000)
                mn = [it["id"] for it in items]
                b = bm.search(q["question"], args.k)
                retrieved[(sid, q["question"])] = {"tephro": items, "bm25": b, "texts": None}
                for name, ids in (("tephro", mn), ("bm25", b)):
                    for k in (1, 5, args.k):
                        ret[name][f"all@{k}"] += gold <= set(ids[:k]) and bool(gold)
                        ret[name][f"any@{k}"] += bool(gold & set(ids[:k]))
                    ret[name]["n"] += 1
    lat.sort()
    summary = {"retrieval": {n: {m: round(c[m] / c["n"], 3) for m in c if m != "n"} | {"n": c["n"]} for n, c in ret.items()},
               "recall_ms_p50_p95": [round(lat[len(lat) // 2], 2), round(lat[int(len(lat) * 0.95)], 2)],
               "chunks_per_conv": round(sum(len(set(r["dia2note"].values())) for (_, m), r in ingested.items() if m == "logs") / len(data), 1)}
    print(json.dumps(summary, indent=1))

    # 3. Answer accuracy on a stratified sample.
    rng = random.Random(7)
    by_cat = collections.defaultdict(list)
    for s, q in qs:
        by_cat[q["category"]].append((s, q))
    sample = []
    for c, items in sorted(by_cat.items()):
        rng.shuffle(items)
        sample += items[: round(args.qa * len(items) / len(qs))]
    modes = args.modes or ["tephro", "bm25", "full"] + ([] if args.no_extract else ["tephro+extract"])

    def contexts(s, q):
        sid, conv = s["sample_id"], s["conversation"]
        out = {}
        with Memory(args.out / "vaults" / f"{sid}-logs", model=MODEL, watch=False) as mem:
            texts = note_texts(mem)
            items = mem.recall(q["question"], k=args.k)["items"]
            got = {g["id"]: g["text"] for g in mem.get([i["id"] for i in items])}
            out["tephro"] = "\n\n".join(fmt_item(i, got.get(i["id"]) or "") for i in items)
            bm = BM25(texts).search(q["question"], args.k)
            out["bm25"] = "\n\n".join(texts[i] for i in bm)
        if "tephro+extract" in modes:
            with Memory(args.out / "vaults" / f"{sid}-extract", model=MODEL, watch=False) as mem:
                items = mem.recall(q["question"], k=args.k)["items"]
                got = {g["id"]: g["text"] for g in mem.get([i["id"] for i in items])}
                out["tephro+extract"] = "\n\n".join(fmt_item(i, got.get(i["id"]) or "") for i in items)
        out["full"] = "\n\n".join(f"[{when.date()}]\n" + "\n".join(f"{t['speaker']}: {turn_text(t)}" for t in turns)
                                  for _, when, turns in session_dates(conv))
        return out

    # Vaults are opened one process-wide at a time; build contexts sequentially.
    ctxs = [contexts(s, q) for s, q in sample]

    def answer_and_judge(i_mode):
        i, mode = i_mode
        s, q = sample[i]
        conv = s["conversation"]
        prompt = ANSWER.format(a=conv["speaker_a"], b=conv["speaker_b"], ctx=ctxs[i][mode], q=q["question"])
        msg, usage, _ = L.chat(key, args.model, [{"role": "user", "content": prompt}], max_tokens=120)
        gen = (msg.get("content") or "").strip()
        jm, _, _ = L.chat(key, args.model, [{"role": "user", "content": JUDGE.format(q=q["question"], gold=q["answer"], gen=gen)}], json_mode=True, max_tokens=50)
        try:
            ok = json.loads(jm["content"])["label"].upper() == "CORRECT"
        except Exception:
            ok = False
        return {"i": i, "mode": mode, "cat": q["category"], "q": q["question"], "gold": str(q["answer"]), "gen": gen, "ok": ok,
                "ctx_tokens": usage.get("prompt_tokens", 0)}

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(answer_and_judge, [(i, m) for i in range(len(sample)) for m in modes]))
    (args.out / "qa.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res), encoding="utf-8")
    acc = {}
    for m in modes:
        rs = [r for r in res if r["mode"] == m]
        acc[m] = {"overall": round(sum(r["ok"] for r in rs) / len(rs), 3),
                  "by_category": {c: round(sum(r["ok"] for r in rs if r["cat"] == c) / max(1, sum(r["cat"] == c for r in rs)), 3) for c in (1, 2, 3, 4)},
                  "avg_prompt_tokens": round(sum(r["ctx_tokens"] for r in rs) / len(rs))}
    summary["qa"] = {"n": len(sample), "accuracy": acc}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["qa"], indent=1))


if __name__ == "__main__":
    main()
