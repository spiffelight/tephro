"""Obsidian mode on a real vault: does reading Obsidian syntax find notes better?

Copies the Obsidian Help vault (datasets/obsidian-help/en) twice into --out: once as a
plain Markdown folder and once with a `.obsidian/` folder (Obsidian mode). DeepSeek
writes one casual question per sampled note, answered by that note; both copies are
searched and the gold note's rank is compared.

    python eval/obsidian_eval.py --out <dir> [--n 80]
"""
import argparse, json, random, re, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import live_deepseek as L
from tephro import Memory

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets" / "obsidian-help" / "en"
MODEL = ROOT / "models" / "potion-base-8M"

ASK = """Here is a help page from a note-taking app. Write ONE question a user might type to a chat
assistant, in casual everyday words, that this page answers. Do not copy the page title or its
distinctive phrases word for word; describe the need the way a user would.

Page title: {title}
Page:
{body}

Answer with JSON: {{"question": "..."}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--model", default="deepseek-flash")
    args = ap.parse_args()
    key = L.load_key(None, ROOT / ".secrets" / "deepseek.key")
    args.out.mkdir(parents=True, exist_ok=True)
    notes = sorted(p for p in SRC.rglob("*.md") if p.is_file())
    rng = random.Random(7)
    sample = rng.sample(notes, min(args.n, len(notes)))
    cache = args.out / "questions.json"
    qs = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    for p in sample:
        rel = p.relative_to(SRC).as_posix()
        if rel in qs:
            continue
        body = re.sub(r"^---.*?---\n", "", p.read_text(encoding="utf-8"), flags=re.S)[:3500]
        msg, _, _ = L.chat(key, args.model, [{"role": "user", "content": ASK.format(title=p.stem, body=body)}], json_mode=True, max_tokens=200)
        qs[rel] = json.loads(msg["content"])["question"]
    cache.write_text(json.dumps(qs, indent=1, ensure_ascii=False), encoding="utf-8")

    results = {}
    for mode in ("plain", "obsidian"):
        v = args.out / f"vault-{mode}"
        if v.exists():
            shutil.rmtree(v)
        shutil.copytree(SRC, v)
        if mode == "obsidian":
            (v / ".obsidian").mkdir()
        t0 = time.perf_counter()
        with Memory(v, model=MODEL, watch=False) as mem:
            open_ms = (time.perf_counter() - t0) * 1000
            ranks, lat, linked, attached = [], [], 0, 0
            for rel, q in qs.items():
                t = time.perf_counter()
                items = mem.recall(q, k=10)["items"]
                lat.append((time.perf_counter() - t) * 1000)
                gold = Path(rel).stem
                titles = [it["title"] for it in items]
                # A note's title is its first `# heading` or its file name.
                hit = next((i + 1 for i, it in enumerate(items) if it["title"] == gold or gold.lower() in it["title"].lower()), None)
                ranks.append(hit)
                if items:
                    linked += bool(items[0].get("links"))
                    attached += bool(items[0].get("attachments"))
            n = len(ranks)
            lat.sort()
            results[mode] = {
                "R@1": round(sum(r == 1 for r in ranks) / n, 3),
                "R@5": round(sum(r is not None and r <= 5 for r in ranks) / n, 3),
                "R@10": round(sum(r is not None for r in ranks) / n, 3),
                "MRR": round(sum(1 / r for r in ranks if r) / n, 3),
                "search_ms_p50": round(lat[n // 2], 2),
                "open_ms_first": round(open_ms),
                "top_has_links": round(linked / n, 2),
                "top_has_attachments": round(attached / n, 2),
            }
    (args.out / "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps({"questions": len(qs), **results}, indent=1))
    print("example:", next(iter(qs.items())))


if __name__ == "__main__":
    main()
