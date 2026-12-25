"""Bounded conversation memory. Keep one Prism per access scope."""
import json
import math
import re
import zlib
from collections import Counter
from datetime import date, timedelta

_STOP = set("""a about after again all am an and any are as at back be been before
being can chat conversation could did do does for from get had has have help how
i if in into is it its last like me mentioned more my of on or our please previous
recall remember remind said session some tell that the their there these this time
to told was we were what when where which who with would you your""".split())
_REPLY = re.compile(
    r"\byou (?:had |once |previously )?(?:gave|said|told|shared|listed|wrote|"
    r"recommended|suggested|provided|mention\w*|explain\w*|showed|created|sent)|"
    r"\b(?:previous (?:chat|conversation)|we (?:discussed|talked)|your (?:list|"
    r"answer|reply|advice|suggestion\w*|recommendation\w*)|remind me of the name)\b", re.I)
_LINE = re.compile(r"(?m)^\s*(?:[-*•] |\d+[.)] |#)|\*\*[^*\n]+\*\*")


def _short(text, limit):
    if len(text) <= limit:
        return text
    # Retain named entries throughout long lists, then fill with leading prose.
    pieces = [s.strip() for s in text.splitlines() if s.strip()]
    chosen = {}
    marked = {i for i, line in enumerate(pieces) if _LINE.search(line)}
    for i in sorted(range(len(pieces)), key=lambda i: (i not in marked, i)):
        if limit < 12:
            break
        part = pieces[i]
        size = min(limit, max(40, limit // max(1, len(marked)))) if i in marked else limit
        marked.discard(i)
        if len(part) > size:
            part = part[:size - 1].rsplit(" ", 1)[0] + "…"
        chosen[i] = part
        limit -= len(part) + 1
    return "\n".join(chosen[i] for i in sorted(chosen))


def _encode(rows):
    return zlib.compress(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode(), 4)


def _trim(rows, fraction):
    return [[day, [[u, _short(a, max(48, int(len(a) * fraction)))] for u, a in pairs]]
            for day, pairs in rows]


_SUGGEST = re.compile(
    r"\b(?:(?:can|could|would) you (?:please )?(?:suggest|recommend|advise)|"
    r"any (?:\w+ ){0,2}(?:ideas|suggestions|recommendations|advice|tips)|"
    r"what (?:should I|do you think)|do you think|could there be a reason)\b", re.I)
_DURATION = re.compile(r"\b(?:how (?:many (?:days|weeks|months|years)|long)|days between)\b", re.I)
_ORDER = re.compile(r"\b(?:first|earliest|latest|chronological|order of|last (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", re.I)
_NUMBER = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
_NUMBER.update({"a": 1, "an": 1})
_OFFSET = re.compile(r"\b(today|yesterday|tomorrow|(?:(\d{1,3}|" + "|".join(_NUMBER) + r") (day|week)s? (ago|from now)))\b", re.I)
_GENERIC = set("first last days weeks months years long ago before since between passed take many day happened event order events did when during started new think know looking".split())


def _event_day(day, text):
    """Only unambiguous relative day/week offsets. A posting date alone isn't an event."""
    if re.search(r"\b(?:about|around|roughly|nearly|over|under|almost|approximately|more than|less than) (?:\d+|\w+) (?:days?|weeks?) ago\b", text, re.I):
        return None
    offsets = set()
    for m in _OFFSET.finditer(text.lower()):
        if not m[2]:
            delta = {"today": 0, "yesterday": -1, "tomorrow": 1}[m[1]]
        else:
            count = _NUMBER.get(m[2], 0) if not m[2].isdigit() else int(m[2])
            delta = count * (7 if m[3] == "week" else 1) * (-1 if m[4] == "ago" else 1)
        offsets.add(delta)
    if len(offsets) != 1:
        return None
    try:
        return date.fromisoformat(day) + timedelta(days=offsets.pop())
    except OverflowError:
        return None


_WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_LAST = re.compile(r"\blast (" + "|".join(_WEEKDAYS) + r")\b", re.I)


def _target(question, as_of):
    """Anchor a lookup like 'what happened last Tuesday?' to the caller's date."""
    if not as_of or _DURATION.search(question):
        return None
    weekdays = _LAST.findall(question)
    if weekdays:
        if len(weekdays) != 1 or _OFFSET.search(question):
            return None
        anchor = date.fromisoformat(as_of)
        distance = (anchor.weekday() - _WEEKDAYS.index(weekdays[0].lower())) % 7 or 7
        return anchor - timedelta(days=distance) if distance < anchor.toordinal() else None
    if _MONTH_AGO.search(question) and not _OFFSET.search(question):
        return _dated_clause(as_of, question)
    return _event_day(as_of, question)


def _updates(question, docs, candidates, weights):
    """Show comparable reports in date order when more than one matches strongly."""
    topics = {t for t in weights if len(t) > 2 and t not in _GENERIC}
    if not topics or re.search(r"\b(?:previous|earlier|originally|prior|first|before|order)\b", question, re.I):
        return ""
    reports = {}
    for _, i, j, role, text in candidates:
        if role:
            continue
        hits = docs[i][2][j][0] & topics
        if not hits:
            continue
        for line in re.split(r"(?<=[.!?])\s+", text):
            if line.endswith("?"):
                continue
            lowered = line.lower()
            terms = [t for t in sorted(hits) if t in lowered]
            if len(terms) < min(2, len(topics)):
                continue
            score = sum(weights[t] for t in terms)
            day = docs[i][0]
            if day not in reports or score > reports[day][0]:
                reports[day] = (score, line)
    if len(reports) < 2:
        return ""
    peak = max(s for s, _ in reports.values())
    days = sorted(d for d, (s, _) in reports.items() if s >= peak * .55)
    if len(days) < 2:
        return ""
    return ("Compare these reports. For a changing fact use the latest confirmed value for the same subject.\n" +
            "\n".join(f"{d}: {_short(reports[d][1], 230)}" for d in days[-2:]))


def _timeline(question, docs, candidates, weights, as_of):
    """Rank event reports by topic coverage and avoid counting repeated references twice."""
    duration = _DURATION.search(question)
    if not duration and not _ORDER.search(question):
        return ""
    topic = {t for t in weights if t not in _GENERIC and len(t) >= 3}
    reports = []
    for _, i, j, role, text in candidates:
        if role or not docs[i][2][j][0].intersection(topic):
            continue
        day = docs[i][0]
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if sentence.endswith("?"):
                continue
            lowered = sentence.lower()
            hits = {t for t in topic if t in lowered}
            if not hits:
                continue
            when = _event_day(day, sentence)
            if when is None:
                continue
            reports.append((sum(weights[t] for t in sorted(hits)), when, sentence, hits))
    if not reports:
        return ""
    reports.sort(key=lambda x: -x[0])
    selected = [reports[0]]
    covered = set(reports[0][3])
    for entry in reports[1:]:
        if entry[3] - covered:
            selected.append(entry)
            covered.update(entry[3])
        if len(selected) == 3:
            break
    if duration and len(selected) == 2 and selected[0][1] == selected[1][1]:
        return ""
    if len(selected) < 2:
        if not (duration and "ago" in question.lower() and as_of and not re.search(r"\b(?:when|between|before|and)\b", question, re.I)):
            return ""
        end = date.fromisoformat(as_of)
        if end <= selected[0][1]:
            return ""
        selected.append((0, end, "Question date", set()))
    selected.sort(key=lambda x: x[1])
    lines = ["Possible event dates from user reports (check wording):"]
    for _, when, sentence, _ in selected:
        lines.append(f"{when}: {_short(sentence, 145)}")
    if duration and len(selected) == 2:
        days = (selected[1][1] - selected[0][1]).days
        lines.append(f"Elapsed: {days} days ({days / 7:.2f} weeks).")
    return "\n".join(lines)


_MONTHS = "january february march april may june july august september october november december".split()
_NAMED_DAY = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b", re.I)
_NUMERIC_DAY = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{4}))?(?![\d/])")
_PERIOD = re.compile(r"\b(?:for|over the past)\s+(\d{1,3}|" + "|".join(_NUMBER) +
                     r") (days?|weeks?|months?|years?)\b", re.I)
_MONTH_AGO = re.compile(r"\b(\d{1,2}|" + "|".join(_NUMBER) + r") months? ago\b", re.I)


def _shift_month(day, months):
    from calendar import monthrange
    year, m = divmod(day.year * 12 + day.month - 1 - months, 12)
    return date(year, m + 1, min(day.day, monthrange(year, m + 1)[1]))


def _dated_clause(stamp, clause):
    """Return a possible date and mark derived dates for review against the source."""
    day = date.fromisoformat(stamp)
    dates = set()
    offset = _event_day(stamp, clause)
    if offset is not None:
        dates.add(offset)
    try:
        for pattern in (_NAMED_DAY, _NUMERIC_DAY):
            for m in pattern.finditer(clause):
                month = int(m[1]) if m[1].isdigit() else _MONTHS.index(m[1].lower()) + 1
                dates.add(date(int(m[3] or day.year), month, int(m[2])))
        for m in _MONTH_AGO.finditer(clause.lower()):
            number = int(m[1]) if m[1].isdigit() else _NUMBER[m[1]]
            dates.add(_shift_month(day, number))
        if re.search(r"\b(?:been|since|now)\b", clause, re.I):
            for m in _PERIOD.finditer(clause.lower()):
                number = int(m[1]) if m[1].isdigit() else _NUMBER[m[1]]
                unit = m[2].rstrip("s")
                if unit in ("day", "week"):
                    dates.add(day - timedelta(days=number * (7 if unit == "week" else 1)))
                else:
                    dates.add(_shift_month(day, number * (12 if unit == "year" else 1)))
    except (ValueError, OverflowError):
        return None
    if not dates and re.search(r"\bjust (?:got|had|received|returned|came|bought|ordered|started|"
                               r"finished|downloaded|cancel\w+|participated|completed|attended)\b", clause, re.I):
        return day
    return next(iter(dates)) if len(dates) == 1 else None


def _interval(question, docs, candidates, weights, as_of):
    q = question.lower()
    duration = _DURATION.search(q)
    if not duration and not _ORDER.search(q):
        return ""
    topic = {t for t in weights if len(t) >= 3 and t not in _GENERIC}
    found = []
    for _, i, j, role, text in candidates:
        if role or not docs[i][2][j][0].intersection(topic):
            continue
        for line in re.split(r"(?<=[.!?])\s+", text):
            if line.endswith("?"):
                continue
            low = line.lower()
            overlap = {t for t in topic if t in low}
            if not overlap:
                continue
            stamp = docs[i][0]
            day = _dated_clause(stamp, line)
            if day is not None:
                found.append((sum(weights[t] for t in sorted(overlap)), day, line, overlap))
    if not found:
        return ""
    found.sort(key=lambda x: -x[0])
    start = found[0]
    since = re.search(r"\b(?:ago|passed since|have I been)\b", question, re.I)
    if as_of and duration and since and not re.search(r"\b(?:when|between|before|until)\b", q):
        end = (0, date.fromisoformat(as_of), "Question date", set())
    else:
        pairs = [x for x in found[1:] if x[1] != start[1]]
        if not pairs:
            return ""
        end = max(pairs, key=lambda x: x[0] + sum(weights[t] for t in sorted(x[3] - start[3])))
    early, late = sorted([start, end], key=lambda x: x[1])
    days = (late[1] - early[1]).days
    if not days:
        return ""
    lines = ["Candidate chronology. Verify event dates. Relative dates and missing years are approximate."]
    for _, day, line, _ in [early, late]:
        lines.append(f"{day}: {_short(line, 185)}")
    if duration:
        lines.append(f"Difference: {days} days, about {round(days/7)} weeks or {round(days/30.44)} months.")
    return "\n".join(lines)


_MEASURE = re.compile(
    r"\b(?:how much|total|altogether|combined|average|percentage|difference|increase|"
    r"how many (?:hours|points|miles|pounds|kilometers|dollars)|years older)\b", re.I)
_AMOUNT = re.compile(
    r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?(?:[- ]?(?:%(?!\w)|(?:miles?|pounds?|hours?|"
    r"minutes?|years?|points?|courses?|followers?|dollars?|kilometers?|km|lbs?|kg)\b))?", re.I)


def _figures(question, docs, candidates, weights):
    """Offer the reader a compact shortlist of quantities and their original context."""
    if not _MEASURE.search(question):
        return ""
    units = re.search(r"\b(?:distance|miles?|hours?|weight|pounds?|followers?|points?|courses?|years? older)\b", question, re.I)
    money = not units and re.search(r"\b(?:how much|spent|cost|money|price|expenses?|earned|save|paid|purchase)\b", question, re.I)
    topic = {t.rstrip("s") for t in weights if len(t) >= 4 and t not in _GENERIC}
    found = []
    for rank, i, j, role, text in candidates:
        if role:
            continue
        if money and "$" not in text:
            continue
        for match in _AMOUNT.finditer(text):
            val = match[0]
            if money and "$" not in val:
                continue
            if re.fullmatch(r"(?:19|20)\d\d", val):
                continue
            lo, hi = match.span()
            excerpt = text[max(0, lo-115):hi+48]
            low = excerpt.lower()
            strength = sum(t in low for t in topic)
            if not strength and not (units and len(val) > 5):
                continue
            found.append((rank * (1 + strength), i, j, lo, excerpt, val))
    if len(found) < 2:
        return ""
    seen = set()
    lines = []
    for _, i, j, lo, excerpt, val in sorted(found, reverse=True):
        if (i, j, val) in seen:
            continue
        seen.add((i, j, val))
        lines.append(f"[{docs[i][0]}] …{excerpt}…")
        if len(lines) == 5:
            break
    if len(lines) < 2:
        return ""
    return ("Candidate figures from the user. Match amounts to the requested items. "
            "Check units, duplicates and dates before calculating.\n" + "\n".join(lines))


def _guidance(question, docs, candidates, weights, df, target, reply, chars, as_of):
    """Offer evidence-dependent reading cues. Never use a reference or a task label."""
    recommend = _SUGGEST.search(question)
    hint = "" if reply or chars < 1500 else _timeline(question, docs, candidates, weights, as_of)
    if not hint and not reply and chars >= 1500:
        hint = _interval(question, docs, candidates, weights, as_of)
    if target and not reply and not re.search(r"\bhow (?:many|much)\b", question, re.I):
        hint = f"Requested date: {target}. Look for events on that date. Check dates inside each report."
    elif recommend and not reply and re.search(r"\b(?:recommend|suggest)\b", question, re.I):
        hint = (
            "Use the history to personalize a new recommendation. Identify relevant tastes, interests, "
            "equipment or constraints, then give three specific options and explain their connection "
            "to those preferences. Do not claim a new suggestion was previously discussed."
        )
    elif recommend and not reply:
        hint = (
            "The user wants advice, not a quotation. Identify relevant prior tastes, interests, "
            "equipment or constraints, then recommend specific options that fit. Explain the link "
            "to those preferences. Do not claim a new suggestion was previously discussed."
        )
    elif not hint and not reply and not _DURATION.search(question):
        if re.search(r"\b(?:how many|total|altogether|combined)\b", question, re.I):
            if not re.search(r"\b(?:new|times|current|currently|now|taken|added|first|total)\b", question, re.I):
                hint = (
                    "List each distinct matching fact from the user across dates, then calculate the "
                    "answer. Count each event once. Ignore hypothetical items and assistant suggestions."
                )
        elif re.search(r"\b(?:current\w*|recent\w*|latest|now|new|last|best|updated?|changed?|after|amount)\b", question, re.I):
            hint = _updates(question, docs, candidates, weights)
    if not reply and not recommend and re.search(r"\b(?:or|versus|vs|between|compared)\b", question, re.I):
        absent = [t for t in re.findall(r"\b[A-Z][a-z]{2,}\b", question)
                  if t.lower() in weights and not df[t.lower()]]
        if absent:
            hint = ("No exact match in the retained history for " + ", ".join(absent[:3]) +
                    ". Report insufficient evidence if the comparison needs both sides.")
    if not reply and not recommend and not _DURATION.search(question) and "No exact match" not in hint:
        hint = _figures(question, docs, candidates, weights) or hint
    if hint.startswith(("Candidate chronology", "Possible event dates")):
        m = re.search(r"(?:Elapsed|Difference): (\d+) days", hint.rsplit("\n", 1)[-1])
        if m:
            days = int(m[1])
            quantity = f"{days} days"
            if "weeks" in question.lower():
                quantity += f" (approximately {round(days / 7)} weeks)"
            elif "months" in question.lower():
                quantity += f" (approximately {round(days / 30.44)} months)"
            hint = hint.rsplit("\n", 1)[0] + f"\nDate subtraction gives {quantity}. If the two events match, give that duration directly."
    return hint


class Prism:
    """Single-writer memory. The byte limit covers the entire serialized snapshot."""

    def __init__(self, capacity=128 * 1024):
        if not isinstance(capacity, int) or capacity < 1024:
            raise ValueError("capacity must be at least 1024 bytes")
        self.capacity = capacity
        self._data = _encode([])

    def dump(self):
        return self._data

    @classmethod
    def load(cls, data, capacity=128 * 1024):
        """Restore a trusted local snapshot with the same or a larger capacity."""
        store = cls(capacity)
        if not isinstance(data, bytes) or len(data) > capacity:
            raise ValueError("invalid or oversized snapshot")
        rows = json.loads(zlib.decompress(data))
        if not isinstance(rows, list):
            raise ValueError("invalid sessions")
        for day, pairs in rows:
            date.fromisoformat(day)
            if not all(isinstance(u, str) and isinstance(a, str) for u, a in pairs):
                raise ValueError("invalid messages")
        store._data = data
        return store

    def add(self, day, messages):
        """Append one ISO-dated session of (role, text) pairs."""
        return self.extend([(day, messages)])

    def extend(self, sessions):
        """Add a batch atomically. Return the number of oldest sessions evicted."""
        rows = json.loads(zlib.decompress(self._data))
        for day, messages in sessions:
            day = date.fromisoformat(day).isoformat()
            pairs = []
            for role, text in messages:
                if role not in ("user", "assistant") or not isinstance(text, str):
                    raise ValueError("expected user or assistant text")
                if not text.strip():
                    continue
                if role == "user":
                    pairs.append([text.strip(), ""])
                elif pairs and not pairs[-1][1]:
                    pairs[-1][1] = text.strip()
                else:
                    pairs.append(["", text.strip()])
            if pairs:
                rows.append([day, pairs])
        rows.sort(key=lambda row: row[0])
        data = _encode(rows)
        if len(data) > self.capacity:
            for fraction in (0.62, 0.53, 0.4, 0.25, 0.1):
                compact = _trim(rows, fraction)
                data = _encode(compact)
                if len(data) <= self.capacity:
                    break
            rows = compact
        # Find a fitting suffix without evicting on a failed write.
        start = 0
        if len(data) > self.capacity:
            lo, hi = 1, len(rows)
            while lo < hi:
                mid = (lo + hi) // 2
                if len(_encode(rows[mid:])) <= self.capacity:
                    hi = mid
                else:
                    lo = mid + 1
            if lo == len(rows):
                raise ValueError("newest session exceeds capacity")
            start = lo
            data = _encode(rows[start:])
        self._data = data
        return start

    def context(self, question, *, as_of=None, chars=6100):
        """Return quoted evidence, grouped by date. The limit counts Unicode characters."""
        if not isinstance(chars, int) or chars < 256:
            raise ValueError("chars must be at least 256")
        cutoff = date.fromisoformat(as_of).isoformat() if as_of else "9999-12-31"
        rows = [row for row in json.loads(zlib.decompress(self._data)) if row[0] <= cutoff]
        if not rows or not question.strip():
            return ""
        terms = list(dict.fromkeys(t for t in re.findall(r"\w+", question.lower())
                                    if t not in _STOP and len(t) > 1))[:48]
        # Short questions often use a category name rather than the reported value.
        if len(terms) <= 4:
            for word, related in (("occupation", ("career", "worked", "job", "role")),
                                  ("live", ("lives", "living", "moved")),
                                  ("work", ("job", "employer"))):
                if word in terms:
                    terms.extend(t for t in related if t not in terms)
        if not terms:
            terms = re.findall(r"\w+", question.lower())[:12]
        if not terms:
            return ""
        reply = bool(_REPLY.search(question) or re.search(
            r"\bdid you (?:previously )?(?:recommend|suggest|tell|say|advise|list|name)\b|"
            r"\b(?:our (?:earlier|last)|you (?:advised|outlined|described|used|said)|"
            r"follow up|last time|you and I|you (?:previously )?helped)\b", question, re.I))
        if (not reply and not _DURATION.search(question) and
                re.search(r"\bhow many\b.*\b(?:did|attended|visited|participated|went|took|completed)\b", question, re.I)):
            # Match both singular reports and plural question terms.
            focus = []
            for t in terms:
                if t in {"different", "times", "recently", "during", "past", "few", "total",
                         "types", "kinds", "currently", "year", "months", "month", "last"}:
                    continue
                if len(t) > 4 and t.endswith("ies"):
                    t = t[:-3]
                elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
                    t = t[:-1]
                focus.append(t)
            terms = list(dict.fromkeys(focus)) or terms
        advice = not reply and re.search(r"\b(?:recommend|suggest)\b", question, re.I) and _SUGGEST.search(question)
        if advice:
            generic = {"advice", "would", "should", "could", "upcoming", "current",
                       "interesting", "suggest", "recommend", "recommendations", "suggestions",
                       "tips", "thinking", "some", "something", "trying", "think", "recent"}
            narrowed = [t for t in terms if t not in generic]
            if narrowed:
                terms = narrowed
        # Query-local document frequency avoids a second persistent index.
        docs, df = [], Counter()
        for day, pairs in rows:
            matches = []
            seen = set()
            for user, assistant in pairs:
                # Search terms contain word characters only. Strip the clipping
                # marker before lowercasing to keep ASCII excerpts on the fast path.
                u, a = user.lower(), assistant.removesuffix("…").lower()
                um = {t for t in terms if t in u}
                am = {t for t in terms if t in a}
                if um:
                    seen.update(um)
                if am:
                    seen.update(am)
                matches.append((um, am))
            if seen:
                df.update(seen)
            docs.append((day, pairs, matches, seen))
        weights = {t: math.log(1 + (len(rows) + 1) / (1 + df[t])) for t in terms}

        def score(words):
            if len(words) == 1:
                return weights[next(iter(words))] * (1 + 0.14)
            return sum(weights[t] for t in sorted(words)) * (1 + 0.14 * len(words))

        target = _target(question, as_of)
        candidates = []
        for i, (day, pairs, matches, seen) in enumerate(docs):
            if target is None and not seen:
                continue
            us = [score(u) if u else 0 for u, a in matches]
            answers = [score(a) if a else 0 for u, a in matches]
            joint = max(x + (1 if reply else 0.35) * y for x, y in zip(us, answers))
            anchored = target is not None and day == target.isoformat()
            if not joint and not anchored:
                continue
            combined = score(seen)
            for j, (user, assistant) in enumerate(pairs):
                relevance = us[j] + answers[j] * (1.1 if reply else 0.18)
                proximity = max(us[j-1:j+2] if j else us[:2])
                rank = relevance + 0.38 * joint + 0.28 * proximity + 0.22 * combined
                if anchored:
                    rank += 2 * sum(weights.values())
                if advice and re.search(
                    r"\b(?:love|prefer\w*|favorite|favourite|enjoy\w*|always|usually|allergic|"
                    r"interested|avoid|never|hate|really like|especially|my own|recently bought)\b",
                    user, re.I):
                    rank *= 1.65
                if user:
                    candidates.append((rank, i, j, 0, user))
                if assistant and (reply or answers[j] > 0):
                    strength = rank * (1.28 if reply else 0.18)
                    candidates.append((strength, i, j, 1, assistant))
        chosen, used = {}, set()
        hint = _guidance(question, docs, candidates, weights, df, target, reply, chars, as_of)
        if len(hint) > chars // 2 or not candidates:
            hint = ""
        left = chars - (len(hint) + 1 if hint else 0)
        if hint and not reply:
            left -= min(320, left // 10)
            if hint.startswith("Requested date:") and any(d[0] == target.isoformat() for d in docs):
                left = min(left, 2350)
            elif hint.startswith(("Candidate chronology", "Possible event dates")):
                if re.search(r"\b(?:between|since|ago|before|after|when|until|first|last|order|long)\b", question, re.I):
                    left = min(left, 2600)

        if reply and re.search(r"\bfollow[ -]?up\b", question, re.I):
            # Keep request/response pairs together. Disconnected replies often
            # describe another object mentioned in the same conversation.
            strength = {}
            for rank, i, j, role, text in candidates:
                strength[i, j] = max(rank, strength.get((i, j), 0))
            candidates = [(strength[i, j], i, j, role, text)
                          for _, i, j, role, text in candidates]
        for _, i, j, role, text in sorted(candidates, reverse=True):
            if left < 40:
                break
            key = (docs[i][0], role, text)
            if key in used:
                continue
            prefix = "Assistant: " if role else "User: "
            available = left - len(prefix) - 1 - (13 if i not in chosen else 0)
            if len(text) > available and available < 120:
                continue
            excerpt = _short(text, min(available, 1600 if reply else 800))
            if not excerpt:
                continue
            used.add(key)
            chosen.setdefault(i, []).append((j, role, prefix + excerpt))
            left -= len(prefix) + len(excerpt) + 1 + (13 if len(chosen[i]) == 1 else 0)
        lines = []
        for i in sorted(chosen):
            lines.append("[" + docs[i][0] + "]")
            lines.extend(line for _, _, line in sorted(chosen[i]))
        if hint:
            lines.append(hint)
        return "\n".join(lines)
