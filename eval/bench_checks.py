"""Pure, offline integrity and regression checks shared by CI and local runs."""
import hashlib
import json
import math
import random
import re
from collections import Counter
from statistics import median

SIZES = {"screen": 10, "milestone": 40, "archive": 60}
TARGETS = {"questions": 1536, "turns": 5882, "top10_any": 1324, "top10_all": 1122,
           "top50_any": 1497, "top50_all": 1352, "full_any": 1507, "full_all": 1373,
           "base_any": 1466, "base_all": 1303, "timeline_any": 1466, "timeline_all": 1303}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_funnel(counts):
    for name, floor in TARGETS.items():
        value = counts[name]
        require(type(value) is int and value >= floor, f"{name} fell below {floor}: {value}")
        if name in ("questions", "turns"):
            require(value == floor, "Benchmark size changed")
    for group in ("top10", "top50", "full", "base", "timeline"):
        require(counts[group + "_all"] <= counts[group + "_any"] <= counts["questions"],
                "Impossible coverage counts")
    require(0 <= counts["unknown_labels"] <= 2, "Unexpected unknown labels")


def validate_panels(panels):
    seen = set()
    texts = set()
    for mode in ("timeline", "person", "adaptive"):
        for stage in SIZES:
            if stage == "archive" and mode != "person":
                continue
            rows = panels[mode, stage]
            require(len(rows) == SIZES[stage], f"Incomplete {mode} {stage} panel")
            groups = Counter()
            for item in rows:
                key = item["key"]
                require(key not in seen, "Duplicate or overlapping question")
                seen.add(key)
                normalized = " ".join(re.findall(r"\w+", item["question"].casefold()))
                require(normalized and normalized not in texts, "Repeated normalized question")
                texts.add(normalized)
                groups[item["pair"], item["kind"]] += 1
            if mode in ("person", "adaptive"):
                pairs = {p for p, _ in groups}
                require(len(pairs) * 2 == len(rows) and all(
                    groups[p, "supported"] == groups[p, "swapped"] == 1 for p in pairs),
                    "Missing matched speaker question")


def check_answer(answer):
    require(isinstance(answer["text"], str) and answer["text"].strip(), "Empty answer")
    require(answer["finish"] in ("stop", "length"), "Unexpected finish reason")
    require(type(answer["tokens"]) is int and answer["tokens"] > 0, "Invalid prompt size")
    require(math.isfinite(answer["elapsed"]) and answer["elapsed"] > 0, "Invalid elapsed time")


def summary(rows, stage):
    """Report each stratum separately. Resample whole matched pairs together."""
    require(len(rows) == SIZES[stage] == len({r["key"] for r in rows}), "Missing or duplicate results")
    strata = {}
    groups = Counter()
    wins = losses = clear = 0
    for row in rows:
        a, b = row["correct"]
        require(all(type(x) is bool for x in (a, b, row["ambiguous"])), "Unreviewed answer")
        require(row["kind"] in ("supported", "swapped"), "Unknown question type")
        bucket = strata.setdefault(row["kind"], [0, 0, 0])
        bucket[0] += a
        bucket[1] += b
        bucket[2] += 1
        groups[row["pair"]] += b - a
        wins += b > a
        losses += a > b
        clear += (b > a and not row["ambiguous"]) - (a > b)
        for field in ("tokens", "seconds"):
            require(len(row[field]) == 2 and all(math.isfinite(x) and x > 0 for x in row[field]),
                    "Invalid measurement")
    n = len(rows)
    rng = random.Random(44)
    values = list(groups.values())
    samples = sorted(100 * sum(rng.choices(values, k=len(values))) / n for _ in range(20000))
    medians = {field: [median(r[field][i] for r in rows) for i in range(2)]
               for field in ("tokens", "seconds")}
    warnings = [f"{name} accuracy regressed" for name, (a, b, _) in strata.items() if b < a]
    gate = []
    if any(v[1] > v[0] for v in medians.values()):
        gate.append("Median cost increased")
    if stage == "screen":
        if wins < losses:
            gate.append("Screen accuracy fell")
    elif wins - losses < .05 * n or clear < 3:
        gate.append("Requires +5 points and three clear net corrections")
    return dict(correct=[sum(r["correct"][i] for r in rows) for i in range(2)],
                total=n, wins=wins, losses=losses, conservative_net=clear,
                delta_pp=100 * (wins - losses) / n, paired_95_pp=[samples[499], samples[19499]],
                strata_base_candidate_total=strata, medians=medians,
                warnings=warnings, failed=gate, eligible=not gate,
                default_safe=not gate and not warnings)

