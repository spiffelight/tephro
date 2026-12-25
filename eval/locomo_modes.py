"""LoCoMo through the real package: `Memory.context` in `full` (default), `compact`,
`shortlist` (with `get`/`recall` tool-calling), and `full_chat` baseline.

Ingests every conversation with `Memory.log` (the package resolves relative dates itself)
and `Memory.extract` (LLM picks facts, per speaker, per session), then answers the same
300 questions as eval/locomo.py with whatever block `context()` returns, judged the same way.

    python eval/locomo_modes.py --out <dir> [--modes full compact shortlist full_chat] [--workers 16]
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


def build_full_chat_ctx(sample_obj):
    conv = sample_obj["conversation"]
    blocks = []
    for _, when, turns in LC.session_dates(conv):
        d = when.strftime("%Y-%m-%d")
        lines = [f"[{d}] {t['speaker']}: {LC.turn_text(t)}" for t in turns]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def summarize(res, lat=None):
    out = {
        "accuracy": round(sum(r["ok"] for r in res) / len(res), 3),
        "by_category": {
            str(c): round(sum(r["ok"] for r in res if r["cat"] == c) / max(1, sum(r["cat"] == c for r in res)), 3)
            for c in (1, 2, 3, 4)
        },
        "avg_prompt_tokens": round(sum(r["tokens"] for r in res) / len(res)),
    }
    if lat:
        sl = sorted(lat)
        out["context_ms_p50_p95"] = [round(sl[len(sl) // 2], 2), round(sl[int(len(sl) * 0.95)], 2)]
    return out


def reasoning_prompts(data, sample):
    """Prepare a single reader request per question from transcript-only memory."""
    from locomo_replay import AS_OF, ingest

    for s in data:
        conv = s["conversation"]
        with Memory(None, model=MODEL, watch=False, config={"max_candidates": 128, "scan_k": 256},
                    user_name=conv["speaker_a"], assistant_name=conv["speaker_b"]) as mem:
            ingest(mem, s)
            for i, (source, q) in enumerate(sample):
                if source is not s:
                    continue
                start = time.perf_counter()
                ctx = mem.context(f"q{i}_reasoning", [("user", q["question"])], k=10,
                                  mode="aggregate_auto", chunks=128, as_of=AS_OF)
                prompt = ctx.answer_prompt(q["question"], allow_guess=True)
                yield i, prompt, ctx.block, (time.perf_counter() - start) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--modes", nargs="+", default=["full", "compact", "shortlist"])
    ap.add_argument("--qa", type=int, default=300)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--replay", action="store_true", help="offline transcript-only retrieval, no API key or provider calls")
    ap.add_argument("--count-tokens", action="store_true", help="count local model tokens during replay (requires tokenizers)")
    ap.add_argument("--group-dates", action="store_true", help="share a date across consecutive packed turns")
    ap.add_argument("--lean-chunks", type=int, default=10, help="maximum excerpts for lean, adaptive, adaptive_lite, aggregate, aggregate_auto or focused")
    ap.add_argument("--scan-k", type=int, default=96, help="offline passage scan depth")
    ap.add_argument("--max-candidates", type=int, default=48, help="offline replay candidate cap")
    ap.add_argument("--maxsim-depth", type=int, default=0, help="offline reranking cap, 0 for stock")
    args = ap.parse_args()
    if "reasoning" in args.modes and (args.replay or args.modes != ["reasoning"]):
        ap.error("run reasoning alone for live QA, or replay aggregate_auto for its retrieval")
    if args.replay:
        from locomo_replay import replay
        replay(args, build_full_chat_ctx)
        return
    if (args.count_tokens or args.group_dates or args.qa <= 0 or "packed" in args.modes
            or args.lean_chunks != 10 or args.max_candidates != 48 or args.maxsim_depth or args.scan_k != 96):
        ap.error("offline benchmark options require --replay")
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
    if args.modes != ["reasoning"]:
        with ThreadPoolExecutor(min(10, args.workers)) as ex:
            list(ex.map(build, data))
        print(f"ingested in {time.perf_counter() - t0:.0f} s", flush=True)

    _, sample = sample_questions(data, args.qa)
    by_sid = {}
    for i, (s, _) in enumerate(sample):
        by_sid.setdefault(s["sample_id"], []).append(i)

    full_chat_by_sid = {s["sample_id"]: build_full_chat_ctx(s) for s in data} if "full_chat" in args.modes else {}
    report = {}

    for mode in args.modes:
        if mode == "reasoning":
            ctxs, lat = [None] * len(sample), []
            for i, prompt, _, elapsed in reasoning_prompts(data, sample):
                ctxs[i] = prompt
                lat.append(elapsed)
            if not ctxs or not all(ctxs):
                raise ValueError("incomplete reasoning prompts")
        elif mode == "full_chat":
            ctxs = [full_chat_by_sid[sample[i][0]["sample_id"]] for i in range(len(sample))]
            lat = [0.0] * len(sample)
        else:
            ctxs, lat = [None] * len(sample), []
            for sid, idxs in by_sid.items():
                with Memory(args.out / "vaults" / sid, model=MODEL, watch=False) as mem:
                    for i in idxs:
                        q = sample[i][1]
                        t = time.perf_counter()
                        c = mem.context(f"q{i}_{mode}", [{"role": "user", "content": q["question"]}], mode=mode, k=10)
                        lat.append((time.perf_counter() - t) * 1000)
                        ctxs[i] = c.block

        if mode == "shortlist":
            mems = {s["sample_id"]: Memory(args.out / "vaults" / s["sample_id"], model=MODEL, watch=False) for s in data}
            try:
                ro_tools = [t for t in next(iter(mems.values())).tools() if t["function"]["name"] in ("get", "recall")]

                def answer_and_judge(i):
                    s, q = sample[i]
                    conv = s["conversation"]
                    mem = mems[s["sample_id"]]
                    sys_prompt = (
                        f"You are answering a question about past conversations between {conv['speaker_a']} and {conv['speaker_b']}.\n"
                        f"Below is a shortlist of candidate memory snippets with IDs. Call `get` with relevant IDs (or `recall` with a targeted query) "
                        f"to read full memories before answering in a few words (short phrase, name, or date).\n\n{ctxs[i]}"
                    )
                    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q["question"]}]
                    tot_toks, gen = 0, ""
                    for step in range(3):
                        msg, usage, _ = L.chat(key, args.model, msgs, tools=ro_tools if step < 2 else None, max_tokens=160)
                        tot_toks += usage.get("prompt_tokens", 0)
                        tcalls = msg.get("tool_calls") or []
                        if not tcalls:
                            gen = (msg.get("content") or "").strip()
                            break
                        msgs.append(msg)
                        for tc in tcalls:
                            fn = tc["function"]["name"]
                            fargs = json.loads(tc["function"]["arguments"] or "{}")
                            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": mem.handle_tool_call(fn, fargs, conv=f"q{i}")})
                    jm, _, _ = L.chat(key, args.model, [{"role": "user", "content": LC.JUDGE.format(q=q["question"], gold=q["answer"], gen=gen)}], json_mode=True, max_tokens=50)
                    try:
                        ok = json.loads(jm["content"])["label"].upper() == "CORRECT"
                    except Exception:
                        ok = False
                    return {"i": i, "cat": q["category"], "ok": ok, "tokens": tot_toks}

                with ThreadPoolExecutor(args.workers) as ex:
                    res = list(ex.map(answer_and_judge, range(len(sample))))
            finally:
                for m in mems.values():
                    m.close()
        else:
            def answer_and_judge(i):
                s, q = sample[i]
                conv = s["conversation"]
                prompt = ctxs[i] if mode == "reasoning" else LC.ANSWER.format(
                    a=conv["speaker_a"], b=conv["speaker_b"], ctx=ctxs[i], q=q["question"])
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

        report[mode] = summarize(res, lat)
        print(mode, json.dumps(report[mode]), flush=True)
        (args.out / "modes.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
