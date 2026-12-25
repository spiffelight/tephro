"""LongMemEval benchmark (Wu et al., ICLR 2025 — xiaowu0162/LongMemEval).

Evaluates Tephro across all 500 questions of `LongMemEval_S` (~48 sessions / ~115k tokens per
history; ~23,867 sessions and ~57M tokens total) with **0 LLM calls during ingestion**:

1. Pure CPU Ingestion & Session Retrieval (all answerable questions, 0 LLM calls):
   Session Recall@1, Recall@5, Recall@10, total CPU indexing time across all 500 histories,
   and p50/p95 query latency.
2. End-to-End QA Accuracy (all 500 questions across all 6 official categories + abstention),
   graded using the verbatim task-specific judge prompts from `xiaowu0162/LongMemEval`'s
   `src/evaluation/evaluate_qa.py`.

    python eval/longmemeval.py --out eval/results [--modes full shortlist] [--workers 16]
"""
import argparse, collections, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import live_deepseek as L
from tephro import Memory

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "potion-base-8M"
DEFAULT_DATA = ROOT / "datasets" / "longmemeval" / "longmemeval_s_cleaned.json"

DATE_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})")


def parse_lme_date(s: str) -> str:
    m = DATE_RE.search(s or "")
    if not m:
        return "2023-01-01T00:00:00Z"
    y, mo, d, h, mi = map(int, m.groups())
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc).isoformat()


# Verbatim official judge prompts from xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py
def get_anscheck_prompt(task: str, question: str, answer: str, response: str, abstention: bool = False) -> str:
    if not abstention:
        if task in ("single-session-user", "single-session-assistant", "multi-session"):
            template = (
                "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
                "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the "
                "correct answer or contains all the intermediate steps to get the correct answer, you should also "
                "answer yes. If the response only contains a subset of the information required by the answer, "
                "answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        elif task == "temporal-reasoning":
            template = (
                "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
                "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the "
                "correct answer or contains all the intermediate steps to get the correct answer, you should also "
                "answer yes. If the response only contains a subset of the information required by the answer, "
                "answer no. In addition, do not penalize off-by-one errors for the number of days. If the question "
                "asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., "
                "predicting 19 days when the answer is 18), the model's response is still correct. \n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        elif task == "knowledge-update":
            template = (
                "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
                "response contains the correct answer. Otherwise, answer no. If the response contains some previous "
                "information along with an updated answer, the response should be considered as correct as long as "
                "the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\n"
                "Model Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        elif task == "single-session-preference":
            template = (
                "I will give you a question, a rubric for desired personalized response, and a response from a model. "
                "Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model "
                "does not need to reflect all the points in the rubric. The response is correct as long as it recalls "
                "and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\n"
                "Model Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        else:
            raise NotImplementedError(f"Unknown task: {task}")
    else:
        template = (
            "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes "
            "if the model correctly identifies the question as unanswerable. The model could say that the information "
            "is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\n"
            "Explanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? "
            "Answer yes or no only."
        )
        return template.format(question, answer, response)


READER_PROMPT = """You are a helpful personal AI assistant answering the user's question using retrieved excerpts from past chat sessions.
Current date: {q_date}

Guidelines:
- Each memory excerpt includes the date of the session it came from.
- If the user's facts, plans, or preferences changed across sessions, use the most recent session's information.
- For time/duration questions ("how many days ago", "which happened first"), calculate carefully from the session dates and Current date.
- If the retrieved excerpts do not contain the requested information (or only mention something similar but not what is asked), clearly state that the user has not mentioned that information rather than guessing.

Retrieved past chat excerpts:
{ctx}

User question: {q}
Answer concisely and directly:"""


def build_in_memory(item):
    """Ingest one 48-session haystack into an in-memory Tephro instance (0 LLM calls, 0 disk I/O)."""
    t0 = time.perf_counter()
    mem = Memory(None, model=MODEL, user_name="User", assistant_name="Assistant")
    note2sid = {}
    n_turns = 0
    for sid, sdate, turns in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]):
        base_dt = datetime.fromisoformat(parse_lme_date(sdate).replace("Z", "+00:00"))
        msgs = []
        for ti, turn in enumerate(turns):
            role = "user" if turn.get("role") == "user" else "assistant"
            content = (turn.get("content") or "").strip()
            if not content:
                continue
            at = (base_dt + timedelta(seconds=20 * ti)).isoformat()
            msgs.append({"role": role, "content": content, "at": at})
            n_turns += 1
        if msgs:
            for nid in mem.log(sid, msgs):
                note2sid[nid] = sid
            for nid in mem.flush():
                note2sid[nid] = sid
    ingest_ms = (time.perf_counter() - t0) * 1000.0
    return mem, note2sid, ingest_ms, n_turns


def prism_offline(data, output):
    """Measure serialized memory and evidence assembly without a remote model."""
    import statistics
    from tephro import Prism

    if len(data) != 500 or len({x["question_id"] for x in data}) != 500:
        raise ValueError("Prism replay requires 500 distinct histories")
    records = []
    for item in data:
        if len(item["haystack_dates"]) != len(item["haystack_sessions"]):
            raise ValueError("missing session date")
        start = time.perf_counter()
        store = Prism()
        evictions = store.extend(
            (parse_lme_date(stamp)[:10], [(t["role"], t["content"]) for t in turns])
            for stamp, turns in zip(item["haystack_dates"], item["haystack_sessions"])
        )
        payload = store.dump()
        built = time.perf_counter()
        if len(payload) > store.capacity:
            raise RuntimeError("snapshot capacity exceeded")
        restored = Prism.load(payload)
        at = parse_lme_date(item["question_date"])[:10]
        start_query = time.perf_counter()
        block = restored.context(item["question"], as_of=at)
        elapsed = time.perf_counter() - start_query
        if len(block) > 6100:
            raise RuntimeError("context limit exceeded")
        records.append(dict(id=item["question_id"], size=len(payload), evictions=evictions,
                            ingest_ms=(built-start)*1000, query_ms=elapsed*1000,
                            characters=len(block), empty=not block))
    summary = dict(histories=len(records), skipped=0, max_bytes=max(x["size"] for x in records),
                   median_query_ms=statistics.median(x["query_ms"] for x in records),
                   empty=sum(x["empty"] for x in records),
                   evictions=sum(x["evictions"] for x in records))
    output.mkdir(parents=True, exist_ok=True)
    (output / "prism-offline.json").write_text(
        json.dumps(dict(summary=summary, records=records), indent=2), encoding="utf-8")
    print(summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", default=["full", "shortlist"])
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--judge-model", default=None, help="defaults to --model")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--prism-offline", action="store_true", help="500 histories, no API or answer calls")
    args = ap.parse_args()
    if args.prism_offline:
        if args.limit != 500:
            ap.error("--prism-offline requires all 500 histories")
        return prism_offline(json.loads(args.data.read_text(encoding="utf-8")), args.out)

    judge_model = args.judge_model or args.model
    key = L.load_key(None, ROOT / ".secrets" / "deepseek.key")
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.data.read_text(encoding="utf-8"))[: args.limit]

    # 1. Build all 500 in-memory vaults & measure pure CPU retrieval + prepare contexts
    print(f"Indexing & retrieving across {len(data)} LongMemEval histories on CPU...", flush=True)
    t_all = time.perf_counter()

    prepared = [None] * len(data)
    def prep_one(idx):
        item = data[idx]
        mem, note2sid, ingest_ms, n_turns = build_in_memory(item)
        q_iso = parse_lme_date(item["question_date"])
        t_r = time.perf_counter()
        rec = mem.recall(item["question"], k=10, as_of=q_iso)
        recall_ms = (time.perf_counter() - t_r) * 1000.0

        # Map ranked note IDs to unique session IDs in rank order
        ranked_sids = []
        for it in rec["items"]:
            s = note2sid.get(it["id"])
            if s and s not in ranked_sids:
                ranked_sids.append(s)

        ctxs, ctx_ms = {}, {}
        for m in ("full", "shortlist"):
            if m in args.modes:
                tc = time.perf_counter()
                c = mem.context("q", [{"role": "user", "content": item["question"], "at": q_iso}], mode=m, k=10)
                ctx_ms[m] = (time.perf_counter() - tc) * 1000.0
                ctxs[m] = c.block

        mem.close()

        return {
            "ingest_ms": ingest_ms,
            "n_turns": n_turns,
            "n_sessions": len(item["haystack_sessions"]),
            "recall_ms": recall_ms,
            "ranked_sids": ranked_sids,
            "ctxs": ctxs,
            "ctx_ms": ctx_ms,
        }

    with ThreadPoolExecutor(min(8, args.workers)) as ex:
        prepared = list(ex.map(prep_one, range(len(data))))

    cpu_wall_s = time.perf_counter() - t_all
    ans_items = [(i, d) for i, d in enumerate(data) if "_abs" not in str(d["question_id"]) and d.get("answer_session_ids")]
    r1 = sum(any(s in set(d["answer_session_ids"]) for s in prepared[i]["ranked_sids"][:1]) for i, d in ans_items) / len(ans_items)
    r5 = sum(any(s in set(d["answer_session_ids"]) for s in prepared[i]["ranked_sids"][:5]) for i, d in ans_items) / len(ans_items)
    r10 = sum(any(s in set(d["answer_session_ids"]) for s in prepared[i]["ranked_sids"][:10]) for i, d in ans_items) / len(ans_items)
    rec_lats = sorted(p["recall_ms"] for p in prepared)
    ing_lats = sorted(p["ingest_ms"] for p in prepared)

    retrieval_summary = {
        "n_histories": len(data),
        "total_sessions": sum(p["n_sessions"] for p in prepared),
        "total_turns": sum(p["n_turns"] for p in prepared),
        "cpu_wall_seconds": round(cpu_wall_s, 2),
        "ingest_ms_per_history_p50": round(ing_lats[len(ing_lats) // 2], 1),
        "recall_ms_p50_p95": [round(rec_lats[len(rec_lats) // 2], 2), round(rec_lats[int(len(rec_lats) * 0.95)], 2)],
        "session_any@1": round(r1, 3),
        "session_any@5": round(r5, 3),
        "session_any@10": round(r10, 3),
    }
    print("RETRIEVAL:", json.dumps(retrieval_summary), flush=True)

    # 2. End-to-End QA + Official Judge
    summary = {"model": args.model, "judge_model": judge_model, "retrieval": retrieval_summary, "modes": {}}

    for mode in args.modes:
        t_m = time.perf_counter()
        if mode == "shortlist":
            tmp_mem = Memory(None, model=MODEL)
            ro_tools = [t for t in tmp_mem.tools() if t["function"]["name"] in ("get", "recall")]
            tmp_mem.close()
        else:
            ro_tools = None

        def run_qa(idx):
            item = data[idx]
            p = prepared[idx]
            is_abs = "_abs" in str(item["question_id"])
            q_date = item["question_date"]
            q_text = item["question"]

            if mode == "shortlist":
                mem, _, _, _ = build_in_memory(item)
                try:
                    q_iso = parse_lme_date(q_date)
                    sl_block = mem.context("q", [{"role": "user", "content": q_text, "at": q_iso}], mode="shortlist", k=10).block
                    sys_prompt = (
                        f"You are a personal AI assistant answering the user's question from past chat sessions.\n"
                        f"Current date: {q_date}\n"
                        f"Below is a shortlist of candidate memory snippets with IDs. Call `get` with relevant IDs (or `recall` "
                        f"with a targeted query) to read full session chunks before answering.\n"
                        f"- If user facts/preferences changed over time, use the most recent session date.\n"
                        f"- For date/duration questions, calculate carefully relative to Current date ({q_date}).\n"
                        f"- If the past sessions do NOT contain the requested information, state clearly that it was never mentioned.\n\n"
                        f"{sl_block}"
                    )
                    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q_text}]
                    tot_toks, gen = 0, ""
                    for step in range(3):
                        msg, usage, _ = L.chat(key, args.model, msgs, tools=ro_tools if step < 2 else None, max_tokens=220)
                        tot_toks += usage.get("prompt_tokens", 0)
                        tcalls = msg.get("tool_calls") or []
                        if not tcalls:
                            gen = (msg.get("content") or "").strip()
                            break
                        msgs.append(msg)
                        for tc in tcalls:
                            fn = tc["function"]["name"]
                            try:
                                fargs = json.loads(tc["function"]["arguments"] or "{}")
                            except Exception:
                                fargs = {}
                            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": mem.handle_tool_call(fn, fargs, conv="q")})
                finally:
                    mem.close()
            else:
                prompt = READER_PROMPT.format(q_date=q_date, ctx=p["ctxs"][mode], q=q_text)
                msg, usage, _ = L.chat(key, args.model, [{"role": "user", "content": prompt}], max_tokens=220)
                gen = (msg.get("content") or "").strip()
                tot_toks = usage.get("prompt_tokens", 0)

            j_prompt = get_anscheck_prompt(item["question_type"], q_text, str(item["answer"]), gen, abstention=is_abs)
            j_msg, _, _ = L.chat(key, judge_model, [{"role": "user", "content": j_prompt}], max_tokens=16)
            j_txt = (j_msg.get("content") or "").strip().lower()
            ok = j_txt.startswith("yes") or ("yes" in j_txt.split()[:2] and "no" not in j_txt.split()[:2])
            return {
                "qid": item["question_id"],
                "qtype": item["question_type"],
                "abstention": is_abs,
                "ok": ok,
                "tokens": tot_toks,
            }

        with ThreadPoolExecutor(args.workers) as ex:
            rows = list(ex.map(run_qa, range(len(data))))

        by_type = {}
        for qt in sorted(set(r["qtype"] for r in rows)):
            sub = [r for r in rows if r["qtype"] == qt and not r["abstention"]]
            if sub:
                by_type[qt] = round(sum(r["ok"] for r in sub) / len(sub), 3)
        abs_rows = [r for r in rows if r["abstention"]]
        non_abs = [r for r in rows if not r["abstention"]]
        c_lats = sorted(p["ctx_ms"][mode] for p in prepared)

        # LongMemEval reports both overall accuracy (all 500) and task-averaged accuracy across the 5 core abilities
        summary["modes"][mode] = {
            "overall_accuracy": round(sum(r["ok"] for r in rows) / len(rows), 3),
            "answerable_accuracy": round(sum(r["ok"] for r in non_abs) / max(1, len(non_abs)), 3),
            "abstention_accuracy": round(sum(r["ok"] for r in abs_rows) / max(1, len(abs_rows)), 3),
            "by_question_type": by_type,
            "task_macro_avg": round(sum(by_type.values()) / max(1, len(by_type)), 3),
            "avg_prompt_tokens": round(sum(r["tokens"] for r in rows) / len(rows)),
            "context_ms_p50_p95": [round(c_lats[len(c_lats) // 2], 2), round(c_lats[int(len(c_lats) * 0.95)], 2)],
            "eval_wall_seconds": round(time.perf_counter() - t_m, 1),
        }
        print(f"MODE {mode}:", json.dumps(summary["modes"][mode]), flush=True)

    out_file = args.out / "longmemeval_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", out_file)


if __name__ == "__main__":
    main()
