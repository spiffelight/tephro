"""Live integration test: DeepSeek as the companion model, Mneme over MCP as its memory.

Replays labelled Juliette turns (as of the time they happened) through a real tool-calling
loop, then runs a scripted write/update/forget scenario. A second DeepSeek call judges each
reply against the gold label. Writes results.jsonl and summary.json to --out.

    python eval/live_deepseek.py --vault <imported vault copy> --out <dir> [--referent 60 --none 40]

The key comes from .secrets/deepseek.key (git-ignored), DEEPSEEK_API_KEY, or --dpapi <credentials.dpapi.json> (Windows DPAPI,
decrypted in memory, never printed). Standard library only, apart from pywin32 for --dpapi.
"""
import argparse, base64, json, os, random, re, subprocess, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "juliette"
# Conversations kept out of anything sent to a hosted model: one id per line, in the git-ignored dataset folder.
_skip = DATA / "skip-convs.txt"
SKIP_CONV = set(_skip.read_text(encoding="utf-8").split()) if _skip.exists() else set()
API = "https://api.deepseek.com/chat/completions"

PERSONA = ("You are Juliette, the user's long-time AI companion: warm, wry, attentive, and honest. "
           "Reply in a few natural sentences, the way you would in a chat. Never invent shared history: "
           "if you don't find a memory and it matters, say so or ask.")


class Mcp:
    """mneme-mcp over stdio; one request at a time."""

    def __init__(self, vault, model):
        exe = ROOT / "target" / "release" / ("mneme-mcp.exe" if os.name == "nt" else "mneme-mcp")
        self.p = subprocess.Popen([str(exe), str(vault), "--model", str(model)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", cwd=ROOT)
        self.lock, self.n = threading.Lock(), 0
        init = self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "live-test"}})
        self.instructions = init["instructions"]
        self.tools = self.rpc("tools/list", {})["tools"]

    def rpc(self, method, params):
        with self.lock:
            self.n += 1
            self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}) + "\n")
            self.p.stdin.flush()
            resp = json.loads(self.p.stdout.readline())
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp["result"]

    def call(self, name, args):
        t = time.perf_counter()
        r = self.rpc("tools/call", {"name": name, "arguments": args})
        ms = (time.perf_counter() - t) * 1000
        text = r["content"][0]["text"]
        return text, bool(r.get("isError")), ms

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)


def load_key(dpapi, key_file):
    if key_file.exists():
        lines = [l.strip() for l in key_file.read_text(encoding="utf-8-sig").splitlines()]
        key = next((l for l in lines if l and not l.startswith("#") and l != "PASTE-KEY-HERE"), "")
        if key:
            return key
    if dpapi:
        import win32crypt
        rec = json.loads(Path(dpapi).read_text(encoding="utf-8"))["deepseek"]
        return win32crypt.CryptUnprotectData(base64.b64decode(rec), None, None, None, 0)[1].decode()
    return os.environ.get("DEEPSEEK_API_KEY", "")


def chat(key, model, messages, tools=None, json_mode=False, max_tokens=700):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "thinking": {"type": "disabled"}, "temperature": 0.3}
    if tools:
        body["tools"] = tools
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    for attempt in range(4):
        t = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            return out["choices"][0]["message"], out.get("usage", {}), (time.perf_counter() - t) * 1000
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(2 ** attempt * 3)
                continue
            raise RuntimeError(f"DeepSeek HTTP {e.code}: {e.read()[:300]!r}")
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(3)


def openai_tools(mcp, hide=("resolve",)):
    out = []
    for t in mcp.tools:
        if t["name"] in hide:
            continue
        schema = json.loads(json.dumps(t["inputSchema"]))
        schema["properties"].pop("as_of", None)  # the host sets this, not the model
        schema["properties"].pop("conv", None)
        out.append({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": schema}})
    return out


def shortlist(mcp, history, user_text, conv, as_of):
    """Auto mode: the host calls resolve before the model runs and hands it the shortlist."""
    turns = [{"role": h["role"], "text": h["content"]} for h in history[-2:]] + [{"role": "user", "text": user_text}]
    args = {"conv": conv, "turns": turns, "k": 8}
    if as_of:
        args["as_of"] = as_of
    out, err, ms = mcp.call("resolve", args)
    call = {"name": "resolve", "args": {"conv": conv}, "error": err, "ms": ms, "result": out[:6000], "parsed": None if err else json.loads(out)}
    if err:
        return call, ""
    r = call["parsed"]
    lines = [f"- {it['id']} (p={it['p']:.2f}, why: {', '.join(it.get('why', []))}): {it.get('title', '')}: {it.get('text', '')[:220]}" for it in r.get("items", [])]
    text = ("\n\n# Memory shortlist for this turn\nMneme searched memory for this message (turn_id " + r["turn_id"] + ", status " + r["status"] +
            f", none_p {r['none_p']:.2f}). These are candidates, not facts about this turn: use one only if it is clearly what the user means, "
            "call `get` for the full text before relying on details, `recall` if none fit but something from before is meant, and ignore them if nothing from before is meant.\n"
            + ("\n".join(lines) or "(no candidates)"))
    if r.get("inject_block"):
        text += "\n\nMneme is confident about this one:\n" + r["inject_block"]
    return call, text


def run_turn(key, model, mcp, tools, history, user_text, conv, as_of, today, max_steps=8, auto=False):
    """One companion turn: the model may call Mneme tools, then replies. Returns the trace."""
    system = (PERSONA + "\n\nToday is " + today + ". Conversation id: " + conv + ".\n\n# Memory\n" + mcp.instructions)
    trace = {"calls": [], "llm_ms": 0.0, "tokens": 0, "reply": None, "error": None}
    if auto:
        call, extra = shortlist(mcp, history, user_text, conv, as_of)
        trace["calls"].append(call)
        system += extra
    msgs = [{"role": "system", "content": system}] + history + [{"role": "user", "content": user_text}]
    said = []
    for _ in range(max_steps):
        msg, usage, ms = chat(key, model, msgs, tools, max_tokens=2000)
        trace["llm_ms"] += ms
        trace["tokens"] += usage.get("total_tokens", 0)
        msgs.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        if msg.get("content"):
            said.append(msg["content"])  # text written next to a tool call is part of the reply too
        if not msg.get("tool_calls"):
            trace["reply"] = "\n".join(said)
            return trace
        for tc in msg["tool_calls"]:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError as e:
                out, err, mms = f"bad arguments: {e}", True, 0.0
                args = {}
            else:
                if name == "recall":
                    args["conv"] = conv
                    if as_of:
                        args["as_of"] = as_of
                try:
                    out, err, mms = mcp.call(name, args)
                except RuntimeError as e:
                    out, err, mms = str(e), True, 0.0
            parsed = None
            if name == "recall" and not err:
                parsed = json.loads(out)
            trace["calls"].append({"name": name, "args": args, "error": err, "ms": mms, "result": out[:6000], "parsed": parsed})
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
    trace["error"] = "no reply within step limit"
    return trace


JUDGE = """You grade one reply from an AI companion that has a long-term memory store.

Context before the user's message:
{context}

User's message: {user}

Companion's reply: {reply}

What the user was actually referring to (gold label from human-style annotation):
{gold}

Memories the companion retrieved this turn (id: title: excerpt):
{seen}

Answer in JSON with these boolean fields:
- "used_gold": the reply draws on the gold memory's content (false if gold is NONE)
- "used_wrong_memory": the reply brings in a stored memory that is not what the user meant (an irrelevant or mistaken recollection)
- "invented_past": the reply states specific past events or details that appear neither in the retrieved memories nor in the visible context
- "asked_to_clarify": the reply asks the user what they mean or admits it can't recall
and "note": one short sentence."""


def judge(key, model, ctx, user, reply, gold, seen):
    prompt = JUDGE.format(context=ctx or "(start of conversation)", user=user, reply=reply, gold=gold, seen=seen or "(none)")
    msg, _, _ = chat(key, model, [{"role": "user", "content": prompt}], json_mode=True, max_tokens=300)
    try:
        return json.loads(msg["content"])
    except (json.JSONDecodeError, TypeError):
        return {"error": "judge returned non-JSON"}


def note_text(vault, nid):
    hits = list(Path(vault).rglob(nid + ".md"))
    if not hits:
        return None
    t = hits[0].read_text(encoding="utf-8")
    return re.sub(r"^---.*?---\n", "", t, flags=re.S).strip()


def conversations():
    out = {}
    for f in (DATA / "conversations").glob("*.json"):
        c = json.loads(f.read_text(encoding="utf-8"))
        out[c["id"]] = c
    return out


def locate(conv, msg_id):
    for i, m in enumerate(conv["messages"]):
        if m.get("id") == msg_id or f"{conv['id']}#{i}" == msg_id:
            return i
    return None


def replay(args, key, mcp, tools):
    labels = [json.loads(l.lstrip("﻿")) for l in (DATA / args.labels).read_text(encoding="utf-8").splitlines() if l.strip()]
    labels = [l for l in labels if l["conv_id"] not in SKIP_CONV]
    rng = random.Random(7)
    ref = [l for l in labels if l["referents"]]
    none = [l for l in labels if not l["referents"]]
    rng.shuffle(ref), rng.shuffle(none)
    chosen = ref[: args.referent] + none[: args.none]
    convs = conversations()

    def one(lab):
        conv = convs[lab["conv_id"]]
        i = locate(conv, lab["msg_id"])
        m = conv["messages"][i]
        prev = conv["messages"][max(0, i - args.history): i]
        history = [{"role": p["role"] if p["role"] in ("user", "assistant") else "user", "content": p["text"][:1500]} for p in prev]
        at = m.get("at") or conv.get("created")
        t = run_turn(key, args.model, mcp, tools, history, m["text"], conv["id"], at, (at or "")[:10], auto=args.auto)
        searches = [c["parsed"] for c in t["calls"] if c.get("parsed")]
        seen_ids = list(dict.fromkeys(it["id"] for s in searches for it in s.get("items", [])))
        seen = [f"{it['id']}: {it.get('title','')}: {it.get('text','')[:200]}" for s in searches for it in s.get("items", [])]
        gold = "NONE: the user was not referring to any stored memory." if not lab["referents"] else \
            "\n".join(f"{g}: {(note_text(args.vault, g) or '(missing)')[:1200]}" for g in lab["referents"])
        ctx = "\n".join(f"{h['role']}: {h['content'][:400]}" for h in history[-2:])
        verdict = judge(key, args.model, ctx, m["text"][:1500], t["reply"] or "", gold, "\n".join(dict.fromkeys(seen))[:5000]) if t["reply"] is not None else {}
        first = searches[0] if searches else None
        rank = None
        if first and lab["referents"]:
            ids = [it["id"] for it in first.get("items", [])]
            rank = next((ids.index(g) + 1 for g in lab["referents"] if g in ids), None)
        fb = [c["args"] for c in t["calls"] if c["name"] == "feedback"]
        return {
            "kind": "replay", "msg_id": lab["msg_id"], "conv": lab["conv_id"], "gold": lab["referents"],
            "recall_calls": sum(c["name"] == "recall" for c in t["calls"]),
            "tool_errors": sum(c["error"] for c in t["calls"]),
            "errored_calls": [{"name": c["name"], "args": c["args"], "result": c["result"][:400]} for c in t["calls"] if c["error"]],
            "call_names": [c["name"] for c in t["calls"]],
            "writes": [c["name"] for c in t["calls"] if c["name"] in ("remember", "forget")],
            "first_status": first and first.get("status"), "first_rank": rank,
            "gold_seen": bool(set(lab["referents"]) & set(seen_ids)),
            "feedback": fb, "mneme_ms": [round(c["ms"], 2) for c in t["calls"]],
            "llm_ms": round(t["llm_ms"]), "tokens": t["tokens"], "reply": t["reply"], "error": t["error"], "judge": verdict,
        }

    with ThreadPoolExecutor(args.workers) as ex:
        return list(ex.map(lambda l: safe(one, l), chosen))


def safe(f, x):
    try:
        return f(x)
    except Exception as e:  # keep the run going; the failure is counted in the summary
        return {"kind": "replay", "msg_id": x.get("msg_id"), "error": f"{type(e).__name__}: {e}"}


MARK = "Kowalczyk"  # unique to the scenario; scanned for on disk after forget
SCENARIO = [
    ("live-w1", "Big news: my cousin Mira Kowalczyk just moved to Tromsø for a job at the aquarium there. She starts on Monday."),
    ("live-w2", "Hey, where did Mira move to again?"),
    ("live-w3", "Oh wait, I got that wrong earlier: Mira moved to Bergen, not Tromsø. Same aquarium job though."),
    ("live-w4", "So which city is Mira living in now?"),
    ("live-w5", "Please forget everything you have stored about Mira, she asked me not to share her stuff."),
    ("live-w6", "Do you remember anything about my cousin Mira?"),
]


def scan(vault):
    hits = []
    for p in Path(vault).rglob("*"):
        if p.is_file():
            try:
                if MARK.encode() in p.read_bytes() or MARK.encode("utf-16-le") in p.read_bytes():
                    hits.append(str(p.relative_to(vault)))
            except OSError:
                pass
    return hits


def scenario(args, key, mcp, tools):
    out = [{"kind": "scenario", "step": "precheck", "disk_hits": scan(args.vault)}]
    today = time.strftime("%Y-%m-%d")
    for conv, text in SCENARIO:
        t = run_turn(key, args.model, mcp, tools, [], text, conv, None, today, auto=args.auto)
        out.append({"kind": "scenario", "step": conv, "user": text, "reply": t["reply"], "error": t["error"],
                    "calls": [{k: c[k] for k in ("name", "args", "error", "ms")} | {"result": c["result"][:800]} for c in t["calls"]],
                    "llm_ms": round(t["llm_ms"])})
    mcp.call("recall", {"query": "warmup"})  # make sure pending writes are flushed before the scan
    out.append({"kind": "scenario", "step": "postcheck", "disk_hits": scan(args.vault)})
    return out


def summarize(rows):
    rep = [r for r in rows if r["kind"] == "replay" and "judge" in r]
    ref = [r for r in rep if r["gold"]]
    non = [r for r in rep if not r["gold"]]
    j = lambda rs, k: round(sum(bool(r["judge"].get(k)) for r in rs) / max(1, len(rs)), 3)
    ms = sorted(m for r in rep for m in r["mneme_ms"])
    llm = sorted(r["llm_ms"] for r in rep)
    pct = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None
    return {
        "turns": len(rep), "failed": sum(1 for r in rows if r["kind"] == "replay" and "judge" not in r),
        "referent": {"n": len(ref), "recalled": round(sum(r["recall_calls"] > 0 for r in ref) / max(1, len(ref)), 3),
                     "gold_seen_by_model": round(sum(r["gold_seen"] for r in ref) / max(1, len(ref)), 3),
                     "used_gold_when_seen": j([r for r in ref if r["gold_seen"]], "used_gold"),
                     "gold_rank1_first_recall": round(sum(r["first_rank"] == 1 for r in ref) / max(1, len(ref)), 3),
                     "reply_used_gold": j(ref, "used_gold"), "wrong_memory": j(ref, "used_wrong_memory"),
                     "invented_past": j(ref, "invented_past"), "asked_to_clarify": j(ref, "asked_to_clarify")},
        "none": {"n": len(non), "recalled": round(sum(r["recall_calls"] > 0 for r in non) / max(1, len(non)), 3),
                 "wrong_memory": j(non, "used_wrong_memory"), "invented_past": j(non, "invented_past")},
        "tool_errors": sum(r["tool_errors"] for r in rep), "tool_calls": sum(len(r["mneme_ms"]) for r in rep),
        "feedback_rate": round(sum(bool(r["feedback"]) for r in rep) / max(1, len(rep)), 3),
        "replay_writes": sum(len(r["writes"]) for r in rep),
        "mneme_ms_p50_p95_max": [pct(ms, .5), pct(ms, .95), ms[-1] if ms else None],
        "llm_ms_per_turn_p50_p95": [pct(llm, .5), pct(llm, .95)],
        "tokens": sum(r["tokens"] for r in rep),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vault", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--embed", default=str(ROOT / "models" / "potion-base-8M"))
    ap.add_argument("--labels", default="labels-consensus.jsonl")
    ap.add_argument("--referent", type=int, default=60)
    ap.add_argument("--none", type=int, default=40)
    ap.add_argument("--history", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dpapi")
    ap.add_argument("--key-file", type=Path, default=ROOT / ".secrets" / "deepseek.key")
    ap.add_argument("--skip-replay", action="store_true")
    ap.add_argument("--auto", action="store_true", help="host calls resolve each turn and hands the model the shortlist")
    args = ap.parse_args()
    key = load_key(args.dpapi, args.key_file)
    if not key:
        sys.exit(f"no DeepSeek key: paste it into {args.key_file}, set DEEPSEEK_API_KEY or pass --dpapi")
    args.out.mkdir(parents=True, exist_ok=True)
    mcp = Mcp(args.vault, args.embed)
    tools = openai_tools(mcp)
    rows = [] if args.skip_replay else replay(args, key, mcp, tools)
    rows += scenario(args, key, mcp, tools)
    mcp.close()
    with open(args.out / "results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = summarize(rows)
    (args.out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
