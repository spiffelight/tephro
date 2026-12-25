"""Local Synapse experiments. Only compare and resume may start a model."""
import argparse
import json
import os
from pathlib import Path
import secrets
from statistics import median
import subprocess
import sys
import tempfile

from atomicchat import identity, file_digest, server
from bench_checks import (check_answer, check_funnel, fingerprint, require, summary,
                          validate_panels)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(__file__).with_name("person_archive.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp.name, path)


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def collect(dataset, model):
    os.environ["TEPHRO_OFFLINE"] = "1"
    from locomo_replay import timeline_replay

    panels = {(mode, stage): [] for mode in ("timeline", "person", "adaptive")
              for stage in ("screen", "milestone", "archive")}

    def add(mode, stage, sid, q, reference, kind, pair, gold, rows, prompts, times):
        keep = set(gold).union(*(p[0] for p in prompts))
        evidence = [row for row in rows if row[0] in keep]
        key = fingerprint([sid, q])
        panels[mode, stage].append(dict(key=key, sid=sid, question=q, reference=reference,
                                        kind=kind, pair=pair, gold=sorted(gold), evidence=evidence,
                                        prompts=prompts, prepare=times))

    result = timeline_replay(dataset, model, on_case=add)
    check_funnel(result["counts"])
    validate_panels(panels)
    for rows in panels.values():
        rows.sort(key=lambda x: x["key"])
    return result, panels


def archive_report():
    ledger = read(ARCHIVE)
    rows = ledger["rows"]
    require(len({r["key"] for r in rows}) == 60 and
            len({(r["pair"], r["kind"]) for r in rows}) == 60 and
            len({r["pair"] for r in rows}) == 30, "Invalid archive pairs")
    require(all(len(r[k]) == 2 and all(len(h) == 64 for h in r[k]) for r in rows
                for k in ("answers", "prompts")), "Incomplete archive fingerprints")
    report = summary(rows, "archive")
    require(report["correct"] == [45, 55] and report["wins"] == 12 and report["losses"] == 2,
            "Historical scoring drift")
    require(report["strata_base_candidate_total"] == {"supported": [28, 26, 30], "swapped": [17, 29, 30]},
            "Historical supported/swapped drift")
    return dict(report, timing=ledger["timing"], model=ledger["model"])


def audit_archive(result, panels):
    ledger = read(ARCHIVE)
    require(result["dataset"] == ledger["dataset"], "Dataset fingerprint changed")
    rows = panels["person", "archive"]
    archive_report()
    for case, old in zip(rows, ledger["rows"]):
        require(case["key"] == old["key"] and case["kind"] == old["kind"],
                "Historical panel drift")
        require([fingerprint(p) for p in case["prompts"]] == old["prompts"],
                f"Historical prompt or attribution changed at {case['key']}")


def revision(model):
    import tephro

    pkg = Path(tephro.__file__)
    names = [pkg, Path(tephro._tephro.__file__), Path(__file__)]
    names.extend(ROOT / "eval" / name for name in (
        "locomo.py", "locomo_ladder.py", "locomo_replay.py", "bench_checks.py", "atomicchat.py"))
    names.extend(model / name for name in tephro.MODEL_FILES)
    require(pkg.read_text(encoding="utf-8") == (ROOT / "python/pysrc/tephro/__init__.py").read_text(
        encoding="utf-8"), "Rebuild the Synapse Python binding before benchmarking")
    return dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                files={p.name: file_digest(p) for p in names})


def plan(items, mode, stage, data, source, model):
    # Preprocessing times are observations, never cache keys.
    records = [{k: v for k, v in row.items() if k != "prepare"} for row in items]
    return dict(version=1, mode=mode, stage=stage, dataset=data, source=source,
                model=model, panels=fingerprint(records), compression=False)


def frozen(run):
    meta = read(run / "manifest.json")
    rows = read(run / "cases.json")
    require(rows and fingerprint(rows) == meta["snapshot"], "Cases missing or modified")
    require(fingerprint(meta["plan"]) == meta["id"], "Manifest changed")
    p = meta["plan"]
    require(p == plan(rows, p["mode"], p["stage"], p["dataset"], p["source"], p["model"]),
            "Panel no longer matches the original run")
    return meta, rows


def cache_key(meta, case, arm):
    return fingerprint([meta["id"], case["key"], arm, case["prompts"][arm]])


def cached(run, key):
    path = run / "answers" / (key + ".json")
    if not path.exists():
        return None
    record = read(path)
    require(record["key"] == key and fingerprint(record["answer"]) == record["digest"],
            "Corrupt answer checkpoint")
    check_answer(record["answer"])
    return record["answer"]


def complete(run, meta, cases, launcher, manager=server):
    tasks = []
    for i, case in enumerate(cases):
        for arm in (i % 2, 1 - i % 2):
            key = cache_key(meta, case, arm)
            if cached(run, key) is None:
                tasks.append((key, case["prompts"][arm]))
    print(f"{len(tasks)} remaining requests, {2 * len(cases) - len(tasks)} verified cache hits", flush=True)
    if not tasks:
        return
    with manager(launcher, run, meta["plan"]["model"]) as generate:
        for i, (key, (_, system, user)) in enumerate(tasks, 1):
            answer = generate(system, user)
            check_answer(answer)
            write(run / "answers" / (key + ".json"),
                  dict(key=key, answer=answer, digest=fingerprint(answer)))
            if i == 1 or i % 5 == 0 or i == len(tasks) or answer["finish"] == "length":
                print(f"{i}/{len(tasks)} {answer['elapsed']:.2f}s "
                      f"tokens={answer['tokens']}/{answer['output']} {answer['finish']} "
                      f"output_tps={answer['output_tps']} rss_MB={answer['rss']//1000000} "
                      f"available_MB={answer['free_ram']//1000000}", flush=True)


def review_rows(run, meta, cases):
    for case in cases:
        answers = [cached(run, cache_key(meta, case, arm)) for arm in range(2)]
        require(all(answers), "Incomplete run. Use resume before review.")
        flip = int(fingerprint([meta["salt"], case["key"]]), 16) % 2
        order = [flip, 1 - flip]
        shown = dict(key=case["key"], question=case["question"], reference=case["reference"],
                     evidence=case["evidence"], answers=[answers[i]["text"] for i in order],
                     source_ids=[case["prompts"][i][0] for i in order])
        yield case, answers, order, shown


def template(run, meta, cases):
    path = run / "review.json"
    if not path.exists():
        write(path, [dict(shown, correct=[None, None], ambiguous=None, reason="")
                     for _, _, _, shown in review_rows(run, meta, cases)])
    print("Review both answers against the sources in", path)


def report(run):
    meta, cases = frozen(run)
    review = read(run / "review.json")
    require(len(review) == len(cases), "Incomplete review")
    rows = []
    for verdict, (case, answers, order, shown) in zip(review, review_rows(run, meta, cases)):
        require(all(verdict[k] == v for k, v in shown.items()), "Review inputs were edited or reordered")
        ok = verdict["correct"]
        require(len(ok) == 2 and all(type(v) is bool for v in ok), "Review every answer")
        require(ok[0] == ok[1] or verdict["reason"].strip(), "Explain each changed verdict")
        require(shown["answers"][0] != shown["answers"][1] or ok[0] == ok[1],
                "Identical answers have conflicting scores")
        rows.append(dict(key=case["key"], pair=case["pair"], kind=case["kind"],
                         correct=[ok[i] for i in order], ambiguous=verdict["ambiguous"],
                         tokens=[x["tokens"] for x in answers],
                         seconds=[x["elapsed"] + t for x, t in zip(answers, case["prepare"])],
                         capped=[x["finish"] == "length" for x in answers],
                         complete=[set(case["gold"]) <= set(p[0]) for p in case["prompts"]]))
    stats = summary(rows, meta["plan"]["stage"])
    changed = [r for case, r in zip(cases, rows) if case["prompts"][0] != case["prompts"][1]]
    stats["changed_prompts"] = len(changed)
    if len(changed) != len(rows):
        stats["warnings"].append("Identical prompts can benefit from prefix caching")
    if changed:
        stats["changed_median_seconds"] = [median(r["seconds"][i] for r in changed) for i in range(2)]
        stats["changed_correct"] = [sum(r["correct"][i] for r in changed) for i in range(2)]
    for name in ("capped", "complete"):
        stats[name] = [sum(r[name][k] for r in rows) for k in (0, 1)]
    if any(stats["capped"]):
        stats["warnings"].append("Capped answers retained")
    if stats["complete"][1] < stats["complete"][0]:
        stats["warnings"].append("Evidence coverage fell")
        stats["default_safe"] = False
    write(run / "report.json", dict(run=meta["id"], stats=stats, rows=rows))
    return stats


def execute(args):
    if args.command == "report" and args.archive:
        stats = archive_report()
        emit(stats)
        return 2 if args.require_default and not stats["default_safe"] else 0
    root = args.out.resolve() / args.mode
    run = root / args.stage
    if args.command == "report":
        stats = report(run)
        emit(stats)
        return 0 if stats["default_safe" if args.require_default else "eligible"] else 2
    result, panels = collect(args.dataset, args.model)
    require(result["dataset"] == read(ARCHIVE)["dataset"], "Expected the frozen LoCoMo-10 dataset")
    if args.command == "offline":
        audit_archive(result, panels)
        counts = result["counts"]
        warnings = [f"{counts['unknown_labels']} unknown evidence labels"]
        for metric in ("any", "all"):
            loss = counts["base_" + metric] - counts["adaptive_" + metric]
            if loss > 0:
                warnings.append(f"Adaptive reader lost {metric} evidence coverage on {loss} questions")
        emit(dict(counts=result["counts"], direct=result["direct"], archive="60 prompt pairs matched",
                  panels={f"{m}/{s}": len(v) for (m, s), v in panels.items() if v},
                  warnings=warnings,
                  skipped=["local model generation"]))
        return
    require(args.launcher, "Set ATOMICCHAT_LAUNCHER or pass --launcher")
    launcher = Path(args.launcher).resolve(strict=True)
    if args.command == "compare" and run.exists():
        raise ValueError(f"{run} already exists. Use resume or a new --out.")
    if args.stage == "milestone" and not (root / "screen/review.json").is_file():
        raise ValueError("Complete the screen and review it before a milestone.")
    weights = identity(launcher)
    source = revision(args.model)
    def make(stage):
        return plan(panels[args.mode, stage], args.mode, stage, result["dataset"], source, weights)

    if args.stage == "milestone":
        screen = root / "screen"
        require(frozen(screen)[0]["id"] == fingerprint(make("screen")), "Screen build or configuration changed")
        require(report(screen)["eligible"], "Development screen failed")
    current = make(args.stage)
    if args.command == "compare":
        run.mkdir(parents=True, exist_ok=False)
        cases = panels[args.mode, args.stage]
        write(run / "cases.json", cases)
        write(run / "manifest.json", dict(plan=current, id=fingerprint(current),
                                          snapshot=fingerprint(cases), salt=secrets.token_hex(16)))
    meta, cases = frozen(run)
    require(meta["id"] == fingerprint(current), "Run changed. Select a fresh --out directory.")
    lock = run / "active.pid"
    with lock.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        complete(run, meta, cases, launcher)
        template(run, meta, cases)
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["offline", "compare", "resume", "report"])
    parser.add_argument("--mode", choices=["person", "timeline", "adaptive"], default="person")
    parser.add_argument("--stage", choices=["screen", "milestone"], default="screen")
    parser.add_argument("--out", type=Path, default=ROOT / ".benchmarks")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/locomo/locomo10.json")
    parser.add_argument("--model", type=Path, default=ROOT / "models/potion-base-8M")
    parser.add_argument("--launcher", default=os.environ.get("ATOMICCHAT_LAUNCHER"))
    parser.add_argument("--require-default", action="store_true", help="Reject subgroup or coverage losses")
    parser.add_argument("--archive", action="store_true", help="Report saved person-panel decisions")
    args = parser.parse_args()
    if args.require_default and args.command != "report":
        parser.error("--require-default applies to report")
    if args.archive and (args.command != "report" or args.mode != "person"):
        parser.error("--archive requires report --mode person")
    try:
        return execute(args)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")


if __name__ == "__main__":
    sys.exit(main())

