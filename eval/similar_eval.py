"""Does `remember`'s `similar` list catch corrections and updates, and how noisy is it?

DeepSeek writes N sets of {fact, correction, update, unrelated} in the voice of notes a
companion would save. Each is written into a copy of the vault through mneme-mcp (Juliette's
notes stay as background). We record the score and rank of the original fact in `similar`,
and every flag on the unrelated notes, then report recall and noise per threshold. The
server's own threshold must be at or below the lowest one reported.

    python eval/similar_eval.py --vault <imported vault copy> --out <dir> [--n 40]
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import live_deepseek as L

GEN = """Write {n} test cases for a memory system used by an AI companion. Each case is about the
user's life (people, places, plans, preferences, pets, work, health, hobbies; vary them widely).
For each, write four memory notes the way a companion would save them (a short title and a
one-to-three sentence body, third person, "the user ..."):
- "fact": something the user told the companion
- "correction": the user later says a detail in the fact was wrong; the note states the
  corrected version (vary how much text it shares with the fact: some reuse most wording,
  some are terse, some mention the old value, some don't)
- "update": the fact changed over time (it was true, now something new is true)
- "unrelated": a different fact about the user, on another topic
Return JSON: {{"cases": [{{"fact": {{"title": "", "body": ""}}, "correction": {{...}}, "update": {{...}}, "unrelated": {{...}}}}]}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vault", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.6, 0.7, 0.75, 0.8, 0.85, 0.9])
    args = ap.parse_args()
    key = L.load_key(None, L.ROOT / ".secrets" / "deepseek.key")
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "cases.json"
    if cache.exists():
        cases = json.loads(cache.read_text(encoding="utf-8"))
    else:
        cases = []
        while len(cases) < args.n:
            msg, _, _ = L.chat(key, args.model, [{"role": "user", "content": GEN.format(n=min(20, args.n - len(cases)))}], json_mode=True, max_tokens=8000)
            cases += json.loads(msg["content"])["cases"]
        cases = cases[: args.n]
        cache.write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")

    mcp = L.Mcp(args.vault, L.ROOT / "models" / "potion-base-8M")
    ours = set()

    def rem(note):
        out, err, ms = mcp.call("remember", {"title": note["title"], "body": note["body"]})
        if err:
            raise RuntimeError(out)
        r = json.loads(out)
        ours.add(r["id"])
        return r, ms

    rows, lat = [], []
    for c in cases:
        f, _ = rem(c["fact"])
        row = {"fact": c["fact"]["title"]}
        for kind in ("correction", "update", "unrelated"):
            r, ms = rem(c[kind])
            lat.append(ms)
            hit = next(((i + 1, s["score"]) for i, s in enumerate(r["similar"]) if s["id"] == f["id"]), None)
            if f["id"] in r["related"]:
                hit = (0, 1.0)  # near-duplicate: listed in related instead
            row[kind] = {"rank": hit and hit[0], "score": hit and hit[1], "relation": r["relation"],
                         "flags": [(s["score"], s["id"] in ours) for s in r["similar"]],
                         "flag_ids": [s["id"] for s in r["similar"]], "text": c[kind]["title"] + "\n" + c[kind]["body"]}
        row["fact_id"], row["fact_text"] = f["id"], c["fact"]["title"] + "\n" + c["fact"]["body"]
        rows.append(row)
    mcp.close()
    (args.out / "similar.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    n = len(rows)
    print(f"{n} cases; remember p50 {sorted(lat)[len(lat) // 2]:.2f} ms")
    print("threshold | correction caught | update caught | unrelated note flags the fact | unrelated note flags anything")
    for t in args.thresholds:
        caught = lambda k: sum(r[k]["score"] is not None and r[k]["score"] >= t for r in rows) / n
        wrong = sum(r["unrelated"]["score"] is not None and r["unrelated"]["score"] >= t for r in rows) / n
        noisy = sum(any(s >= t for s, _ in r["unrelated"]["flags"]) for r in rows) / n
        print(f"  {t:.2f}    | {caught('correction'):.2f}              | {caught('update'):.2f}          | {wrong:.2f}                          | {noisy:.2f}")
    miss = [(r["fact"], r["correction"]["score"]) for r in rows if not (r["correction"]["score"] and r["correction"]["score"] >= 0.8)]
    print("corrections missed at 0.8:", miss[:10])


if __name__ == "__main__":
    main()
