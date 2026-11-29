"""Head-to-head on LoCoMo: Mem0 (open source) under exactly Tephro's setup.

Same 300 sampled questions, same reader prompt, same DeepSeek model as reader and judge
as `eval/locomo.py`; only the memory system differs. Mem0 is set up the way its own
LoCoMo evaluation does it: one memory per speaker, messages added two at a time with the
session date, and both speakers' memories searched for each question. Its LLM is the
same DeepSeek model; its embedder is a local BAAI/bge-small-en-v1.5 (fastembed, ONNX),
which is stronger than Tephro's default potion-base-8M.

    python eval/mem0_locomo.py --out <dir> [--qa 300] [--k 10] [--workers 10]
"""
import argparse, json, os, random, sys, time, collections, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("MEM0_TELEMETRY", "False")
sys.path.insert(0, str(Path(__file__).parent))
import live_deepseek as L
import locomo as LC

ROOT = Path(__file__).resolve().parents[1]


def mem0_for(path, key, model):
    from mem0 import Memory
    return Memory.from_config({
        "llm": {"provider": "deepseek", "config": {"model": model, "api_key": key, "temperature": 0.1, "max_tokens": 2000}},
        "embedder": {"provider": "fastembed", "config": {"model": "BAAI/bge-small-en-v1.5"}},
        "vector_store": {"provider": "qdrant", "config": {"path": str(path), "collection_name": "locomo", "embedding_model_dims": 384, "on_disk": True}},
        "history_db_path": str(path / "history.db"),
    })


def ingest(sample, out, key, model):
    """Add every session for both speakers; returns timing."""
    sid = sample["sample_id"]
    done = out / "vaults" / f"{sid}-mem0.done"
    if done.exists():
        return json.loads(done.read_text())
    conv = sample["conversation"]
    a, b = conv["speaker_a"], conv["speaker_b"]
    m = mem0_for(out / "vaults" / f"{sid}-mem0", key, model)
    t0, adds, errors = time.perf_counter(), 0, 0
    for n, when, turns in LC.session_dates(conv):
        stamp = when.strftime("%Y-%m-%d %H:%M")
        for me, other in ((a, b), (b, a)):
            # The session date goes into the text: Mem0's extraction doesn't read metadata,
            # and without it "last week" is resolved against today's date.
            msgs = [{"role": "user" if t["speaker"] == me else "assistant", "content": f"[{stamp}] {t['speaker']}: {LC.turn_text(t)}"} for t in turns]
            for i in range(0, len(msgs), 2):
                try:
                    m.add(msgs[i:i + 2], user_id=f"{me}-{sid}", metadata={"timestamp": stamp})
                    adds += 1
                except Exception as e:  # count and continue, as a host app would
                    errors += 1
    r = {"ingest_s": round(time.perf_counter() - t0), "adds": adds, "errors": errors}
    done.write_text(json.dumps(r))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--qa", type=int, default=300)
    ap.add_argument("--k", type=int, default=10, help="memories per speaker")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--convs", type=int, default=10)
    args = ap.parse_args()
    key = L.load_key(None, ROOT / ".secrets" / "deepseek.key")
    data = json.load(open(ROOT / "datasets" / "locomo" / "locomo10.json", encoding="utf-8"))[: args.convs]
    (args.out / "vaults").mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(args.workers) as ex:
        ing = dict(zip([s["sample_id"] for s in data], ex.map(lambda s: ingest(s, args.out, key, args.model), data)))
    print("ingested:", json.dumps(ing))

    # The exact question sample of eval/locomo.py.
    qs = [(s, q) for s in data for q in s["qa"] if q.get("category") in (1, 2, 3, 4) and q.get("evidence")]
    rng = random.Random(7)
    by_cat = collections.defaultdict(list)
    for s, q in qs:
        by_cat[q["category"]].append((s, q))
    sample = []
    for c, items in sorted(by_cat.items()):
        rng.shuffle(items)
        sample += items[: round(args.qa * len(items) / len(qs))]

    # Search (sequential per conversation store; Qdrant local allows one client per path).
    stores, lat, ctxs = {}, [], []
    for s, q in sample:
        sid, conv = s["sample_id"], s["conversation"]
        if sid not in stores:
            stores[sid] = mem0_for(args.out / "vaults" / f"{sid}-mem0", key, args.model)
        m = stores[sid]
        lines = []
        t = time.perf_counter()
        for spk in (conv["speaker_a"], conv["speaker_b"]):
            res = m.search(q["question"], filters={"user_id": f"{spk}-{sid}"}, limit=args.k)
            for r in (res.get("results", res) if isinstance(res, dict) else res):
                stamp = (r.get("metadata") or {}).get("timestamp", "")
                lines.append(f"[{stamp[:10]}] {spk}: {r['memory']}")
        lat.append((time.perf_counter() - t) * 1000)
        ctxs.append("\n".join(lines))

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
        return {"i": i, "cat": q["category"], "q": q["question"], "gold": str(q["answer"]), "gen": gen, "ok": ok, "ctx_tokens": usage.get("prompt_tokens", 0)}

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(answer_and_judge, range(len(sample))))
    (args.out / "mem0-qa.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res), encoding="utf-8")
    lat.sort()
    summary = {
        "n": len(res),
        "accuracy": round(sum(r["ok"] for r in res) / len(res), 3),
        "by_category": {c: round(sum(r["ok"] for r in res if r["cat"] == c) / max(1, sum(r["cat"] == c for r in res)), 3) for c in (1, 2, 3, 4)},
        "avg_prompt_tokens": round(sum(r["ctx_tokens"] for r in res) / len(res)),
        "search_ms_p50_p95": [round(lat[len(lat) // 2], 1), round(lat[int(len(lat) * 0.95)], 1)],
        "ingest": ing,
    }
    (args.out / "mem0-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
