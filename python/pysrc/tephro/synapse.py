"""Structured subject/relation history index (Synapse) and evidence selection."""
from __future__ import annotations

from collections import Counter
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import islice
from operator import mul
import re
from typing import Any, Callable, Iterable, Mapping, Optional

from .reader import (
    GroundedAnswer,
    QueryPlan,
    _DURATION,
    _EXPLICIT_DATE,
    _FILLER,
    _MONTH_NAMES,
    _NUMBERS,
    _OFFSET,
    _REQUEST,
    _STAMP,
    _TIME_QUESTION,
    _TOKEN,
    _UNCERTAIN,
    _WEEKDAYS,
    _anchor_line,
    _answer_guide,
    _calendar,
    _clues,
    _date_window,
    _format_prompt,
    _shift,
    _stamp,
    _terms,
    plan_question,
    reader_limit,
    reader_prompt,
)

@dataclass(frozen=True)
class DialogueTurn:
    """Original message metadata keyed by the ID returned by remember()."""

    thread: str
    position: int
    speaker: str
    text: str
    day: Optional[date] = None


@dataclass(frozen=True)
class EventRole:
    """An English clause with its original source, including explicit denials."""

    source: str
    actor: str
    action: str
    recipient: Optional[str]
    location: Optional[str]
    reason: Optional[str]
    denied: bool


_DENIAL = re.compile(r"\b(?:not|never)\b|n['’]t\b", re.I)
_VERBS = {
    "gave": "give", "sent": "send", "told": "tell", "showed": "show",
    "invited": "invite", "helped": "help", "called": "call", "asked": "ask",
    "met": "meet", "visited": "visit", "joined": "join", "went": "go",
    "moved": "move", "bought": "buy", "took": "take", "started": "start",
    "attended": "attend", "traveled": "travel", "travelled": "travel",
}
_ACTION = re.compile(
    r"(?:^|[.!;]\s+)(I|[A-Z][a-z]+)\s+(?:(did not|didn't|didn’t|never)\s+)?("
    + "|".join(sorted(set(_VERBS) | set(_VERBS.values()))) + r")\b([^.!?;]*)(?=[.!;]|$)")
_NAME = r"([A-Z][a-z]+(?: [A-Z][a-z]+){0,2})\b"
_PLACE = re.compile(r"\b(?:at|in|to) " + _NAME)
_PERSON = re.compile(r"^ " + _NAME)
_INDIRECT = re.compile(r"\b(?:to|for) " + _NAME)


def _roles(key, turn):
    for m in _ACTION.finditer(turn.text, 0, min(len(turn.text), 512)):
        if m.end() == 512 and len(turn.text) > 512:
            continue
        actor, denial, verb, rest = m.groups()
        action = _VERBS.get(verb, verb)
        actor = turn.speaker if actor == "I" else actor
        body, _, reason = rest.partition(" because ")
        recipient = None
        if action in ("give", "send", "tell", "show", "buy"):
            recipient = _INDIRECT.search(body) or _PERSON.match(body)
        elif action in ("invite", "help", "call", "ask", "meet"):
            recipient = _PERSON.match(body)
        location = _PLACE.search(body)
        if location and recipient and location.span(1) == recipient.span(1):
            location = None
        yield EventRole(key, actor, action, recipient[1] if recipient else None,
                        location[1] if location else None, reason or None, bool(denial))


def _role_answer(q, roles):
    # Restrict extraction to a single explicit argument, with matching
    # direction. A name elsewhere in the sentence is insufficient.
    votes = {}
    for r in roles:
        actor = r.actor.casefold()
        target = r.recipient.casefold() if r.recipient else ""
        past = next((v for v, base in _VERBS.items() if base == r.action), r.action)
        if target and q == f"who {past} {target}":
            answer = r.actor
        elif target and q == f"who did {actor} {r.action}":
            answer = r.recipient
        elif q == f"why did {actor} {r.action}" + (f" {target}" if target else ""):
            answer = r.reason
        else:
            continue
        if r.denied or not answer:
            return None
        votes.setdefault(answer, []).append(r.source)
    if len(votes) == 1:
        text, ids = next(iter(votes.items()))
        return GroundedAnswer(text, tuple(dict.fromkeys(ids)), "role")
    return None


# Keep the entire turn when shortening could change a date, polarity,
# attribution or event. Never use shortened text for local extraction.
_PROTECTED = re.compile(
    r"\b(?:no|nor|except|instead|actually|correction|sorry|but|however|only|"
    r"anymore|previously|formerly|rather|now|changed|mistake|wrong|because|"
    r"before|after|then|also|too|first|last|next|since|later|soon|tomorrow|will|used to|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|both|another|other)\b"
    r'|[\d"“”\n;]', re.I)


def _trim_turn(text, query_words):
    # Keep whole sentences, including the first statement for context.
    if len(text) > 2048 or _UNCERTAIN.search(text) or _PROTECTED.search(text) or _OFFSET.search(text):
        return text
    parts = re.split(r"(?<=[.!?]) +", text)
    if len(parts) < 2 or not query_words.intersection(_clues(parts[0])):
        return text
    # Only trim a suffix. Preserve named references, numbers, temporal
    # clues, replies and possible links to the original statement.
    last = len(parts)
    while last > 1:
        tail = parts[last - 1]
        if (not tail.endswith((".", "!", "?"))
                or not re.match(r"^(?:Thanks|Thank you|Take care|How are you|Wow|Great|Really glad|"
                                r"Felt so good|You're|You’re|Sounds|Cool|Nice|Happy to help)\b", tail)
                or re.search(r"\b[A-Z]", tail[1:])
                or query_words & _clues(tail) or _DURATION.search(tail)
                or re.search(r"\b(?:this|that|there|it|he|she|they|them|these|those|his|her|their|our|its|we)\b", tail, re.I)):
            break
        last -= 1
    return text if last == len(parts) else " ".join(parts[:last])


@dataclass(frozen=True)
class Evidence:
    """IDs in reader order and evidence text with optional calendar hints."""

    ids: tuple
    text: str
    confidence: Optional[float] = None
    disputed: bool = False
    roles: tuple = ()
    reconsidered: bool = False
    original_text: Optional[str] = None
    trimmed_ids: tuple = ()

    @property
    def full_text(self) -> str:
        """Reader input before optional trimming, including calendar hints."""
        return self.original_text if self.original_text is not None else self.text

    def resolve(self, question: str, sources: Mapping[str, DialogueTurn], *,
                choices: Iterable[str] = ()) -> Optional[GroundedAnswer]:
        """Try local extraction before calling a reader. None requests fallback."""
        q = question[:512].strip().casefold()
        if not self.ids or len(question) > 512 or self.disputed or _UNCERTAIN.search(q):
            return None
        options = tuple(choices)
        if self.roles and not options and q.startswith(("who ", "why ")):
            return _role_answer(q.rstrip("?"), self.roles)
        if not q.startswith(
            ("where ", "when ", "how many ", "how much ", "how long ", "how often ", "what time ",
             "what year ", "what month ")
        ):
            return None
        # With choices, only an explicitly repeated question can be answered locally.
        if options and not any("?" in sources[k].text and
                               sources[k].text.strip().casefold().rstrip("?") == q.rstrip("?")
                               for k in self.ids):
            return None
        graph = _EventGraph(self.ids, sources)
        return _direct_choice(q, options, graph) if options else _extract(q, graph)


def _dated(turn, anchors=None):
    def anchor(m):
        when = _shift(turn.day, m)
        if when and anchors is not None:
            anchors.append((m[0], *when))
        return f"{m[0]} ({_stamp(*when)})" if when else m[0]

    return _OFFSET.sub(anchor, turn.text, count=4) if turn.day else turn.text


@dataclass(frozen=True)
class MemoryFact:
    """One explicit report. A change or denial never erases earlier reports."""

    source: str
    subject: str
    relation: str
    value: str
    change: str
    reported: Optional[date]
    clause: str
    effective: Optional[date] = None
    precision: Optional[str] = None


_RELATIVE = r"(?:mother|father|mom|dad|son|daughter|brother|sister|friend|best friend|wife|husband|partner|spouse|girlfriend|boyfriend|cousin|aunt|uncle|grandmother|grandfather|colleague|roommate|dog|cat|puppy|kitten|pet|children|kids)"
_PROPER = r"[A-Z][\w'-]*(?: [A-Z][\w'-]*){0,3}"
_KIN = re.compile(r"(?:My|(" + _PROPER + r")['’]s) (" + _RELATIVE +
                  r") (is not|is|was|is no longer|is named) (" + _PROPER + r")")
_KIN_REVERSE = re.compile(r"(" + _PROPER + r") (is not|is|was|is no longer) my (" + _RELATIVE + r")")
_PREDICATES = {
    "residence": ("live in", "lives in", "moved to", "lived in", "left my home in"),
    "employer": ("work at", "works at", "work for", "works for", "started working at",
                 "worked at", "quit my job at", "stopped working at"),
    "owns": ("own", "owns", "bought", "sold", "gave away", "used to own"),
    "marriage": ("married", "divorced", "am married to", "is married to"),
}
_PREDICATE = {v: k for k, values in _PREDICATES.items() for v in values}
_STATEMENT = re.compile(r"(I|" + _PROPER + r") (no longer |do not |does not |don't |doesn't |now |currently |never )?("
                        + "|".join(map(re.escape, _PREDICATE)) + r") (.+)")
_OBJECT = re.compile(r"(?:(?:my|a|an|the) )?([\w'-]+(?: [\w'-]+){0,3})")
_END = {"sold", "gave away", "divorced", "left my home in", "quit my job at",
        "stopped working at", "is no longer", "no longer"}
_PAST = {"was", "worked at", "lived in", "used to own"}
_TIME_SUFFIX = re.compile(r" (?:" + _OFFSET.pattern + r")$", re.I)


_MENTION = re.compile(r"\b[Mm]y (" + _RELATIVE + r")\b(?: (?:named |called )?(" + _PROPER + r"))?")
_PURCHASE = re.compile(r"^(?:Guess what - )?I (?:just |recently )?(bought|sold|adopted|got|have) (?:a|an|my) ([\w'-]+(?: [\w'-]+){0,3})")
_ITEM = re.compile(r"(?:\w+ ){0,2}(?:dog|cat|puppy|kitten|car|bike|bicycle|guitar|camera|painting|book|laptop|computer|phone|house|apartment|place|boat|piano|watch|ring|detector|truck|motorcycle|dress|shirt|necklace|bracelet|violin|instrument|tent|kayak|console|skateboard|surfboard|scooter|tablet|backpack|jacket|suit|album|figurine|picture|photo)\b")


def _mentions(key, turn, sentence):
    # A possessive mention is a weaker signal than a named assertion.
    # Do not silently convert it into a current relationship.
    clause = sentence[0].strip()
    if not ("my " in clause or "My " in clause or _PURCHASE.match(clause)):
        return
    if (len(clause) > 256 or clause.endswith("?") or _UNCERTAIN.search(clause)
            or re.search(r'["“”]|\b(?:wish|want|hope|pretend|dream|imagine|either|or)\b', clause, re.I)):
        return
    text = clause.rstrip(".!;")
    bare = _ISO_END.sub("", _TIME_SUFFIX.sub("", text))
    if _KIN.fullmatch(bare) or _KIN_REVERSE.fullmatch(bare):
        return
    for mention in _MENTION.finditer(text):
        yield MemoryFact(key, turn.speaker, mention[1], (mention[2] or "").removesuffix("'s"),
                         "mentioned", turn.day, clause)
    buy = _PURCHASE.match(text)
    if buy and not re.search(r"\b(?:for|from|to|back|borrowed|rented|instead)\b", text, re.I):
        item = _ITEM.match(buy[2])
        rest = text[buy.start(2) + item.end():].strip() if item else ""
        if rest and not (_OFFSET.fullmatch(rest) or rest.startswith(("and ", "because ", "with ", "in ", "named ", "called "))):
            return
        if item and (buy[1] in {"got", "have", "adopted"} or not _STATEMENT.fullmatch(text)
                     or " and " in text or " because " in text):
            offset = _OFFSET.search(text)
            stamp = _shift(turn.day, offset) if offset and turn.day and offset.end() == len(text) and " and " not in text else None
            change = {"sold": "ended", "have": "reported"}.get(buy[1], "started")
            yield MemoryFact(key, turn.speaker, "owns", item[0], change, turn.day,
                             clause, *(stamp or (None, None)))


# Cheap rejection before running the collection of full clause parsers.
# Derive the cue set from the grammar so a new predicate cannot be missed.
_FACT_CUES = tuple(" " + word + " " for word in _PREDICATE) + (
    "my ", "My ", "'s ", "’s ", " got ", " have ", " adopted ")
_ISO_END = re.compile(r" on (\d{4}-\d{2}-\d{2})$")


def _facts(key, turn):
    for sentence in re.finditer(r"[^.!?;]+(?:[.!?;]|$)", turn.text):
        clause = sentence[0].strip()
        if (len(clause) > 257 or clause.endswith("?")
                or not any(cue in clause for cue in _FACT_CUES)):
            continue
        yield from _mentions(key, turn, sentence)
        clause = clause.rstrip(".!;")
        if len(clause) > 256 or re.search(r"\b(?:if|maybe|might|unless|would|could|and|or|but|because|until|except)\b", clause, re.I):
            continue
        suffix = _TIME_SUFFIX.search(clause)
        stamp = _shift(turn.day, suffix) if suffix and turn.day else None
        text = clause[:suffix.start()] if suffix else clause
        absolute = _ISO_END.search(text)
        if absolute:
            if suffix:
                continue
            try:
                stamp = (date.fromisoformat(absolute[1]), "day")
            except ValueError:
                continue
            text = text[:absolute.start()]
        forward = _KIN.fullmatch(text)
        reverse = _KIN_REVERSE.fullmatch(text)
        modifier = ""
        if forward:
            subject, relation, verb, value = forward.groups()
            subject = subject or turn.speaker
        elif reverse:
            value, verb, relation = reverse.groups()
            subject = turn.speaker
        else:
            report = _STATEMENT.fullmatch(text)
            if not report:
                continue
            subject, modifier, verb, value = report.groups()
            modifier = (modifier or "").strip()
            if subject != "I" and (" my " in " " + verb + " " or value.startswith("my ")):
                continue
            subject = turn.speaker if subject == "I" else subject
            relation = _PREDICATE[verb]
            if relation == "owns":
                item = _OBJECT.fullmatch(value)
                if not item or re.search(r"\b(?:for|from|to|on|at|in|with|by|of|since|last|next|today|tomorrow|yesterday|not|never|no|borrowed|rented)\b", value, re.I):
                    continue
                value = item[1]
            elif not re.fullmatch(_PROPER, value):
                continue
        if subject in {"He", "She", "We", "They", "You", "It", "Who"}:
            continue
        if modifier in {"never", "do not", "does not", "don't", "doesn't"} or verb == "is not":
            change = "denied"
        elif modifier in _END or verb in _END:
            change = "ended"
        elif verb in _PAST:
            change = "past"
        elif verb in {"bought", "moved to", "married", "started working at"}:
            change = "started"
        else:
            change = "reported"
        yield MemoryFact(key, subject, relation, value, change, turn.day, clause,
                         *(stamp or (None, None)))


def _timeline_entries(key, turn, facts):
    # Undated reports sort after date.max and never enter a dated window.
    stamp = turn.day.toordinal() if turn.day else date.max.toordinal() + 1
    for n, fact in enumerate(facts):
        subject = fact.subject.casefold()
        item = (stamp, turn.thread, turn.position, key, n)
        yield (subject, None), item
        yield (subject, fact.relation), item


class Synapse(Mapping[str, DialogueTurn]):
    """Optional in-memory index over one caller-owned dialogue archive.

    Ingest only committed turns. Supply the currently authorized IDs to
    lookup and mirror edits and deletions. Synchronize concurrent writes
    externally. Like a plain source mapping, this is not an access boundary.
    """

    def __init__(self):
        self._turns = {}
        self._roles = {}
        self._dates = {}
        self._anchors = {}
        self._postings = {}
        self._facts = {}
        self._timelines = {}
        self._features = {}
        self._clauses = {}

    def __getitem__(self, key):
        return self._turns[key]

    def __iter__(self):
        return iter(self._turns)

    def __len__(self):
        return len(self._turns)

    @staticmethod
    def _keys(role):
        yield ("action", role.action)
        yield ("actor", role.actor.casefold())
        if role.recipient:
            yield ("recipient", role.recipient.casefold())
        if role.location:
            yield ("location", role.location.casefold())

    def ingest(self, key: str, turn: DialogueTurn) -> None:
        """Insert or replace a source and its derived records."""
        if not isinstance(key, str) or not key or not isinstance(turn, DialogueTurn):
            raise ValueError("expected a nonempty source ID and a DialogueTurn")
        facts = tuple(_facts(key, turn))
        roles = tuple(_roles(key, turn))
        anchors = []
        rendered = _dated(turn, anchors)
        text = turn.text[:512]
        features = (tuple(_terms(text)), "?" in text, bool(re.search(r"\b(?:I|my|we|our)\b", text, re.I)),
                    bool(anchors or re.search(r"\d", text)), len(text) / 512)
        self.discard(key)
        self._turns[key] = turn
        self._features[key] = features
        if "?" in text or _DENIAL.search(text):
            self._clauses[key] = tuple((neg, tuple(words)) for neg, words in _clause_terms(text))
        if facts:
            self._facts[key] = facts
            from bisect import insort
            for field, item in _timeline_entries(key, turn, facts):
                timeline = self._timelines.setdefault(field, [])
                if not timeline or timeline[-1] < item:
                    timeline.append(item)
                else:
                    insort(timeline, item)
        if rendered != turn.text:
            self._dates[key] = rendered
            self._anchors[key] = tuple(anchors)
        if roles:
            self._roles[key] = roles
            for role in roles:
                for field in self._keys(role):
                    self._postings.setdefault(field, set()).add(key)

    def discard(self, key: str) -> None:
        """Remove the source, calendar hints and every posting for the ID."""
        facts = self._facts.pop(key, ())
        if facts:
            from bisect import bisect_left
            for field, item in _timeline_entries(key, self._turns[key], facts):
                timeline = self._timelines[field]
                timeline.pop(bisect_left(timeline, item))
                if not timeline:
                    del self._timelines[field]
        for role in self._roles.pop(key, ()):
            for field in self._keys(role):
                entries = self._postings.get(field)
                if entries is not None:
                    entries.discard(key)
                    if not entries:
                        del self._postings[field]
        self._dates.pop(key, None)
        self._anchors.pop(key, None)
        self._features.pop(key, None)
        self._clauses.pop(key, None)
        self._turns.pop(key, None)

    def history(self, subject: str, *, visible: Iterable[str],
                relation: Optional[str] = None, value: Optional[str] = None,
                as_of: Optional[date] = None, since: Optional[date] = None,
                latest_day: bool = False) -> tuple:
        """Visible reports, oldest first by message date. Date bounds are inclusive.

        Undated reports sort last and are excluded by either bound or latest_day.
        latest_day returns every matching report on the newest visible date,
        including disagreements. Reports alone do not establish current truth.
        """
        from bisect import bisect_left
        if since and as_of and since > as_of:
            raise ValueError("since must not be later than as_of")
        field = subject.casefold(), relation.casefold() if relation is not None else None
        timeline = self._timelines.get(field)
        if not timeline:
            return ()
        lo = bisect_left(timeline, (since.toordinal(),)) if since else 0
        hi = len(timeline)
        if since or as_of or latest_day:
            hi = bisect_left(timeline, ((as_of or date.max).toordinal() + 1,), lo)
        if lo == hi:
            return ()
        allowed = visible if isinstance(visible, (AbstractSet, Mapping)) else set(visible)
        target = value.casefold() if value is not None else None
        rows = []
        newest = None
        indexes = range(hi - 1, lo - 1, -1) if latest_day else range(lo, hi)
        for i in indexes:
            stamp, _, _, key, n = timeline[i]
            if newest is not None and stamp != newest:
                break
            if key not in allowed:
                continue
            fact = self._facts[key][n]
            if target is not None and target != fact.value.casefold():
                continue
            rows.append(fact)
            if latest_day:
                newest = stamp
        if latest_day:
            rows.reverse()
        return tuple(rows)

    def lookup(self, *, visible: Iterable[str], actor: Optional[str] = None,
               action: Optional[str] = None, recipient: Optional[str] = None,
               location: Optional[str] = None, denied: bool = False,
               limit: int = 10) -> tuple:
        """Find matching clauses, newest source days first. No visibility default."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if action is not None:
            action = _VERBS.get(action.casefold(), action.casefold())
        fields = {"actor": actor, "action": action, "recipient": recipient, "location": location}
        filters = {(k, v.casefold()) for k, v in fields.items() if v is not None}
        if not filters:
            raise ValueError("specify an actor, action, recipient or location")
        postings = [self._postings.get(f, set()) for f in filters]
        postings.sort(key=len)
        eligible = postings[0].intersection(*postings[1:])
        if not eligible:
            return ()
        if isinstance(visible, (AbstractSet, Mapping)):
            eligible = {key for key in eligible if key in visible}
        else:
            eligible.intersection_update(visible)

        def order(key):
            t = self._turns[key]
            return (-(t.day or date.min).toordinal(), t.thread, -t.position, key)

        hits = []
        for key in sorted(eligible, key=order):
            # Two clauses in one message must never supply each other's fields.
            for role in self._roles[key]:
                if role.denied == denied and filters.issubset(self._keys(role)):
                    hits.append(role)
                    if len(hits) == limit:
                        return tuple(hits)
        return tuple(hits)

    def anchors(self, key: str) -> tuple:
        """Relative phrases with their calendar anchors and precision."""
        if key not in self._turns:
            raise KeyError(key)
        return self._anchors.get(key, ())

    def _dated_text(self, key):
        return self._dates.get(key, self._turns[key].text)


def _source_roles(sources, key, turn):
    if isinstance(sources, Synapse):
        return sources._roles.get(key, ())
    return _roles(key, turn)


@dataclass(frozen=True)
class EvidenceSelector:
    """Small pairwise ranker. Fit on separate labeled conversations.

    Examples are (question, Synapse, ranked visible IDs, supporting IDs).
    Only numeric weights survive training. Keep evaluation archives separate.
    """

    weights: tuple

    def __post_init__(self):
        from math import isfinite
        if len(self.weights) != 12 or not all(isfinite(x) for x in self.weights):
            raise ValueError("expected 12 finite coefficients")
        object.__setattr__(self, "weights", tuple(self.weights))

    @staticmethod
    def _features(question, index, keys):
        terms = _terms(question)
        actors = set(_TOKEN.findall(question[:512].casefold()))
        names = {index[k].speaker.casefold() for k in keys}
        terms -= names
        target = actors & names
        matches = [terms.intersection(index._features[k][0]) for k in keys]
        counts = Counter(w for hit in matches for w in hit)
        time_query = bool(actors & {"when", "year", "date", "month", "long"})
        previous = {}
        for i, key in enumerate(keys):
            turn = index[key]
            _, asks, first, dated, length = index._features[key]
            hits = matches[i]
            prior = previous.get((turn.thread, turn.position - 1))
            same = turn.speaker.casefold() in target
            yield (1 / (1 + i), 1 / (3 + i) * 3, i / len(keys), same, asks,
                   first, length, len(hits) / max(1, len(terms)),
                   sum(1 / counts[w] for w in sorted(hits)), same and first,
                   time_query and dated, bool(prior and prior[0] and prior[1] != turn.speaker))
            previous[turn.thread, turn.position] = (asks, turn.speaker)

    @classmethod
    def fit(cls, examples, *, epochs=6):
        """Deterministic pairwise logistic updates with bounded examples per query."""
        from math import exp, sqrt
        if not isinstance(epochs, int) or not 1 <= epochs <= 50:
            raise ValueError("epochs must be between 1 and 50")
        pairs = []
        for question, index, visible, gold in examples:
            if not isinstance(index, Synapse):
                raise TypeError("training requires a Synapse source index")
            keys = tuple(dict.fromkeys(islice(visible, 12)))
            labels = set(gold)
            rows = list(cls._features(question, index, keys))
            for k, pos in zip(keys, rows):
                if k in labels:
                    for other, neg in zip(keys, rows):
                        if other not in labels:
                            pairs.append(tuple(a - b for a, b in zip(pos, neg)))
        if not pairs:
            raise ValueError("need visible positive and negative evidence")
        weights = [0.] * 12
        for epoch in range(epochs):
            rate = .08 / sqrt(epoch + 1)
            for diff in pairs:
                margin = sum(w * v for w, v in zip(weights, diff))
                gradient = 1 / (1 + exp(min(50., margin)))
                for j, v in enumerate(diff):
                    weights[j] += rate * (gradient * v - .001 * weights[j])
        return cls(tuple(weights))

    def rank(self, question, index, visible):
        """Return at most 12 visible IDs, with stable input order on ties."""
        if not isinstance(index, Synapse):
            raise TypeError("ranking requires a Synapse source index")
        keys = tuple(dict.fromkeys(islice(visible, 12)))
        scores = [sum(map(mul, self.weights, row))
                  for row in self._features(question, index, keys)]
        return tuple(keys[i] for i in sorted(range(len(keys)), key=scores.__getitem__, reverse=True))


class _EventGraph:
    """Packet-local inverted edges between entities, reports and replies."""

    def __init__(self, keys, sources):
        self.events = {}
        self.links = {}
        self.replies = {}
        positions = {}
        for key in keys:
            t = sources[key]
            self.events[key] = t
            positions[t.thread, t.position] = key
            words = sources._features[key][0] if isinstance(sources, Synapse) else _terms(t.text)
            for term in set(words) | {t.speaker.casefold()}:
                self.links.setdefault(term, set()).add(key)
        for key, t in self.events.items():
            parent = positions.get((t.thread, t.position - 1))
            if parent and self.events[parent].speaker != t.speaker and "?" in self.events[parent].text:
                self.replies[key] = parent

    def reports(self, question):
        names = {t.speaker.casefold() for t in self.events.values()}
        asked = set(_TOKEN.findall(question.casefold())) & names
        ignored = {"first", "last", "most", "recent", "long", "often", "many",
                   "day", "week", "year", "month", "between"}
        clues = _terms(question) - {w for name in names for w in _terms(name)} - ignored
        overlap = Counter(k for w in clues for k in self.links.get(w, ()))
        if not clues:
            return
        for key, t in self.events.items():
            if asked and t.speaker.casefold() not in asked:
                continue
            if len(t.text) > 512 or _UNCERTAIN.search(t.text) or "?" in t.text:
                continue
            parent = self.replies.get(key)
            refs = (key,)
            if not overlap[key] and parent and overlap[parent]:
                if _UNCERTAIN.search(self.events[parent].text):
                    continue
                refs = (parent, key)
            if sum(overlap[k] for k in refs) >= (1 if "between" in question else min(2, len(clues))):
                # A later sentence can describe a different event. Only
                # carry a time or location from the matching statement.
                for clause in re.split(r"(?<=[.!?])\s+", t.text):
                    if len(refs) == 1 and not clues.intersection(_terms(clause)):
                        continue
                    yield clause, t.day, refs
                    if len(refs) > 1:
                        break


def _direct_choice(question, choices, graph):
    # A mere mention can be a distractor. Require a direct reply to
    # the same question and reject ambiguous or conflicting replies.
    prompt = _TOKEN.findall(question.casefold())
    options = [_TOKEN.findall(x.casefold()) for x in choices]
    found = {}
    for key, parent in graph.replies.items():
        if _TOKEN.findall(graph.events[parent].text.casefold()) != prompt:
            continue
        reply = graph.events[key].text
        words = _TOKEN.findall(reply.casefold())
        if _UNCERTAIN.search(reply) or "?" in reply or options.count(words) != 1 or not words:
            return None
        found[options.index(words)] = (parent, key)
    if len(found) == 1:
        i, ids = next(iter(found.items()))
        return GroundedAnswer(choices[i], ids, "quoted reply")
    return None


def _extract(question, graph):
    dates = {}
    spans = {}
    for text, day, refs in graph.reports(question):
        if question.startswith(("when ", "what year ", "what month ", "how many days ", "how many weeks ")):
            anchors = list(_OFFSET.finditer(text))
            explicit = list(_EXPLICIT_DATE.finditer(text.casefold()))
            if len(anchors) + len(explicit) > 1:
                return None
            if anchors and day:
                value = _shift(day, anchors[0])
                if value:
                    dates[value] = refs
            elif explicit:
                window = _date_window(explicit[0][0])
                if window:
                    precision = "day" if window[0] == window[1] else "month"
                    dates[date.fromisoformat(window[0]), precision] = refs
        elif question.startswith("how often "):
            for m in re.finditer(r"\b(?:(?:once|twice|\d+ times) (?:a|per)|every(?: other)?) "
                                 r"(?:day|week|month|year)\b", text, re.I):
                spans[m[0]] = refs
        elif question.startswith("how long "):
            for m in _DURATION.finditer(text):
                spans[m[1]] = refs
        elif question.startswith("where "):
            for m in re.finditer(r"\b(?:in|at|to|from) ([A-Z][a-z]+(?: [A-Z][a-z]+){0,3})\b", text):
                if m[1].casefold() not in _MONTH_NAMES + _WEEKDAYS and m[1].casefold() not in question:
                    spans[m[1]] = refs
    if len(spans) == 1:
        text, ids = next(iter(spans.items()))
        return GroundedAnswer(text, ids, "span")
    if not dates:
        return None
    if question.startswith("how many "):
        if (len(dates) != 2 or "between" not in question or any(p != "day" for _, p in dates)
                or len(set(dates.values())) != 2):
            return None
        a, b = sorted(dates)
        days = (b[0] - a[0]).days
        if question.startswith("how many weeks"):
            if days % 7:
                return None
            days //= 7
        return GroundedAnswer(str(days), dates[a] + dates[b], "elapsed")
    if len(dates) == 1:
        key = next(iter(dates))
    elif all(p == "day" for _, p in dates) and re.search(
            r"\b(first|last(?! (?:week|month|year))|most recent)\b", question):
        key = min(dates) if "first" in question else max(dates)
        compared = tuple(dict.fromkeys(k for refs in dates.values() for k in refs))
        dates[key] = compared
    else:
        return None
    day, precision = key
    if question.startswith("what year "):
        precision = "year"
    elif question.startswith("what month "):
        if precision == "year":
            return None
        precision = "month"
    return GroundedAnswer(_stamp(day, precision), dates[key], "calendar")


def _clause_terms(text):
    for clause in re.split(r"(?<=[.!?;])\s+", text):
        if "?" not in clause:
            yield bool(_DENIAL.search(clause)), _terms(clause)


def _adaptive_packet(question, keys, turns, selected, maximum, plan, sources):
    # A Beta(1,1) prior per clue. Count each speaker/thread only once
    # per polarity. This measures lexical support, not answer correctness.
    names = {t.speaker.casefold() for t in turns}
    words = set(_TOKEN.findall(question[:512].casefold()))
    actors = words & names
    clues = _terms(question) - {w for name in names for w in _terms(name)}
    support = {w: (set(), set()) for w in sorted(clues)}
    matches = {}

    def matching(i):
        if i not in matches:
            terms = sources._features[keys[i]][0] if isinstance(sources, Synapse) else _terms(turns[i].text)
            matches[i] = clues.intersection(terms)
        return matches[i]
    seen = set()
    roles = []

    def observe(i):
        t = turns[i]
        seen.add((t.speaker, t.text.strip()))
        roles.extend(_source_roles(sources, keys[i], t))
        if actors and t.speaker.casefold() not in actors:
            return
        text = t.text[:512]
        source = (t.thread, t.speaker)
        if "?" not in text and not _DENIAL.search(text):
            for w in matching(i):
                support[w][0].add(source)
            return
        # A question or denial in the following sentence does not
        # change the polarity of an earlier report.
        clauses = sources._clauses[keys[i]] if isinstance(sources, Synapse) else _clause_terms(text)
        for negative, words in clauses:
            for w in clues.intersection(words):
                support[w][negative].add(source)

    for i in selected:
        observe(i)
    confidence = sum((1 + len(yes)) / (2 + len(yes) + len(no))
                     for yes, no in support.values()) / max(1, len(clues))
    disputed = any(yes and no for yes, no in support.values())
    broad = plan.answer_type in ("list", "count", "frequency", "duration") or bool(
        words & {"both", "between", "different", "before", "after", "likely"})
    # Extra context can distract from a direct fact. Keep its first
    # packet intact, even when the query vocabulary is sparse.
    expand = plan.answer_type != "fact" and (broad or disputed or confidence < .61)
    if len(selected) < maximum and expand:
        missing = {w for w, (yes, no) in support.items() if not yes or no}
        adjacent = {(turns[i].thread, turns[i].position + 1) for i in selected if "?" in turns[i].text}
        ranked = []
        for i, t in enumerate(turns):
            if i in selected or (t.speaker, t.text.strip()) in seen:
                continue
            hits = matching(i)
            reply = (t.thread, t.position) in adjacent
            if not (hits or reply):
                continue
            score = (len(hits) + len(hits & missing) + 2 * reply
                     + (t.speaker.casefold() in actors) + 4 / (i + 1))
            ranked.append((-score, i))
        for _, i in sorted(ranked):
            t = turns[i]
            if (t.speaker, t.text.strip()) not in seen:
                selected.append(i)
                observe(i)
                if len(selected) == maximum:
                    break
        disputed = any(yes and no for yes, no in support.values())
    return confidence, disputed, tuple(roles)


def _thread_choice(scores, coverage, query, extra, sources):
    """Use additional visible messages only for close competitors."""
    from math import exp
    best = sorted(scores, key=scores.get, reverse=True)[:2]
    lead = best[0]
    if len(best) == 1:
        return lead, 1.0, False
    margin = scores[lead] - scores[best[1]]
    probability = 1 / (1 + exp(-margin))
    if probability >= .8:
        return lead, probability, False
    # Each new clue contributes at most once to the log weight, even
    # when multiple replies repeat it. Never introduce a new thread.
    missing = {g: query - coverage[g] for g in scores if scores[lead] - scores[g] < 1.4}
    for key in extra:
        t = sources[key]
        terms = missing.get(t.thread)
        if terms:
            new = terms.intersection(_TOKEN.findall(t.text[:512].casefold()))
            scores[t.thread] += len(new)
            terms.difference_update(new)
    return max(scores, key=scores.get), probability, True


