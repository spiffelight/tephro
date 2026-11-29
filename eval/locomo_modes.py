"""LoCoMo through the real package: `Memory.context` in `full` (default) and `compact` mode.

Ingests every conversation with `Memory.log` (the package resolves relative dates itself)
and `Memory.extract` (DeepSeek picks facts, per speaker, per session), then answers the same
300 questions as eval/locomo.py with whatever block `context()` returns, judged the same way.

    python eval/locomo_modes.py --out <dir> [--modes full compact] [--workers 8]
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import live_deepseek as L
import locomo as LC
from locomo_ladder import sample_questions
from tephro import Memory

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "potion-base-8M"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--modes", nargs="+", default=["full", "compact"])
    ap.add_argument("--qa", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-flash")
    args = ap.parse_args()
    key = L.load_key(None, ROOT / ".secrets" / "deepseek.key")
    data = json.load(open(ROOT / "datasets" / "locomo" / "locomo10.json", encoding="utf-8"))
    (args.out / "vaults").mkdir(parents=True, exist_ok=True)

    def build(s):
        v = args.out / "vaults" / s["sample_id"]
        cache = v / "ingest.json"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(LC.ingest(s, v, key, args.model, True)))
        return s["sample_id"]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(build, data))
    print(f"ingested in {time.perf_counter() - t0:.0f} s", flush=True)

    _, sample = sample_questions(data, args.qa)
    report = {}
    for mode in args.modes:
        ctxs, lat = [None] * len(sample), []
        by_sid = {}
        for i, (s, _) in enumerate(sample):
            by_sid.setdefault(s["sample_id"], []).append(i)
        for sid, idxs in by_sid.items():
            with Memory(args.out / "vaults" / sid, model=MODEL, watch=False) as mem:
                for i in idxs:
                    q = sample[i][1]
                    t = time.perf_counter()
                    c = mem.context(f"q{i}", [{"role": "user", "content": q["question"]}], mode=mode, k=10)
                    lat.append((time.perf_counter() - t) * 1000)
                    ctxs[i] = c.block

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
            return {"i": i, "cat": q["category"], "ok": ok, "tokens": usage.get("prompt_tokens", 0)}

        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(answer_and_judge, range(len(sample))))
        lat.sort()
        report[mode] = {
            "accuracy": round(sum(r["ok"] for r in res) / len(res), 3),
            "by_category": {c: round(sum(r["ok"] for r in res if r["cat"] == c) / max(1, sum(r["cat"] == c for r in res)), 3) for c in (1, 2, 3, 4)},
            "avg_prompt_tokens": round(sum(r["tokens"] for r in res) / len(res)),
            "context_ms_p50_p95": [round(lat[len(lat) // 2], 2), round(lat[int(len(lat) * .95)], 2)],
        }
        print(mode, json.dumps(report[mode]), flush=True)
        (args.out / "modes.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
