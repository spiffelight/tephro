# Tephro Synapse

Tephro Synapse is a local prototype for apps that track changes over
time. It builds on Tephro Cortex and indexes events as messages arrive.
If someone buys a bike and later sells it, you can inspect both reports
and their dates. The app controls who can see the original messages.

## Memory search compared

**Tephro Cortex found a source for 98.11% of questions in 0.918 ms at the median.**
At the same 50-result cutoff it found evidence for 215 more questions than Tephro.
Choose Tephro for the fastest simple lookups.

Tephro versions come first, sorted by evidence found. The [ten other systems](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/benchmark_results/locomo.md) follow in order of answer accuracy. These are separate tests.

| System | Evidence %<br>Any / all | Hit %<br>Top 10 / 50 | Search (ms)<br>Median / p95 | Answers % | Prompt tokens | RAM / disk<br>or stated cost | Best use or search setup |
|---|---:|---:|---:|---:|---:|---:|---|
| [Tephro Cortex](https://github.com/spiffelight/tephro/tree/codex/tephro-cortex) | **98.11**<br>89.39 | 86.20<br>97.46 | 0.918<br>1.338 | 51.04² | 397 | 52.6 MiB<br>34.3 MiB | Connect dates and speakers across chats. CPU reranking. |
| Tephro Synapse | **98.11**<br>89.39 | 86.20<br>97.46 | 0.925<br>1.364 | 51.04² | 397 | 53.9 MiB<br>34.3 MiB | Track changes over time. Cortex search plus a local history index. Prototype. |
| [Tephro Lab](https://github.com/spiffelight/tephro/tree/codex/tephro-lab) | 94.60<br>85.16 | 83.79<br>94.60 | 0.770<br>1.179 | 91.00¹ | 14,827 | 52.4 MiB<br>34.2 MiB | Large collections. Prioritizes the named speaker in this test. |
| [Tephro](https://github.com/spiffelight/tephro/tree/main) | 83.46<br>70.38 | 73.50<br>83.46 | **0.665**<br>**0.972** | 88.00¹ | 5,066 | 47.1 MiB<br>33.7 MiB | Quick notes and chats. Local keyword and vector search. |
| [AI-Memory-Book](https://github.com/Afloat16/AI-Memory-Book/blob/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/locomo/PIPELINE.md) | 98.83³<br>95.45³ | NR | NR | 92.14 | 11,060 | 48,905 B<br>peak input | CPU and SQLite. Speaker matching, then a separate AI reader. |
| [Counterparts](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-runs-2026-12) | Sessions<br>98.11<br>91.47 | Sessions<br>97.27<br>98.11 | 211.2<br>223.2 | 90.97 | 3,868 | [~30 MB model](https://counterparts.ai/guides/local-ai-memory/) | [Claude writes memories](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/counterparts.md). Test copies the store before search. |
| [cachly](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-locomo-results-20261030) | 89.26<br>78.26 | 59.24<br>81.71⁴ | 1,470.2<br>4,662.4 | 90.71 | 6,673 | [2.27 GB†](https://huggingface.co/BAAI/bge-m3/tree/main) | [Valkey and BGE-M3](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/cachly.md). Requests remote AI reranking of 25 hits. |
| [MemOS](https://arxiv.org/pdf/2507.03724v4#page=27) | NR | NR | 440.5 mean<br>528.4 p90 | 90.65 | 2,539 | [Cloud API](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/env_examples/.env.memos)<br>Server NR | Cloud search API at 10 queries/s. Separate LoCoMo test. |
| [ThreadAtlas](https://github.com/jhffmn82/threadatlas/blob/main/omnimemeval/baseline/locomo/results/locomo/threadatlas-base-full/exp_report.md) | 88.09<br>75.33 | 69.79<br>88.02⁴ | 498.8<br>574.2 | 88.90 | 6,213 | [133 MB†](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/main) | [AI extracts facts at write time](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/threadatlas.md). CPU search follows two graph links. |
| [Maasv](https://github.com/maasv-ai/omnimemeval-results/blob/main/locomo-20261031-r2/results/maasv-maasv_v0448_locomo_r2/exp_report.md) | 91.47<br>79.56 | 49.41<br>91.47⁴ | 237.0<br>401.8 | 87.73 | 1,551 | 11,902 B<br>peak context | [One self-hosted search](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/maasv.md). No language model in the memory service. |
| [CPersona](https://github.com/Cloto-dev/CPersona/blob/master/benchmarks/measurements/results-omnimemeval-2_6_11.md) | NR | NR | 72.7<br>83.8 | 84.03 | 4,441 | [2.27 GB†](https://huggingface.co/BAAI/bge-m3/tree/main) | [Pro mode](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/cpersona.md). Hybrid search calls a local embedding server. |
| [Cognee](https://www.cognee.ai/ai-memory-retrieval-latency-at-scale) | NR | NR | ~10<br>NR | 83.48 | 32,532 | [2 × 4 GB RAM<br>10× data on SSD](https://www.cognee.ai/self-hosted-ai-memory-layer)‡ | Keyword search, 15 results. Sizing excludes the database server. |
| [EverOS](https://github.com/EverMind-AI/EverOS/blob/main/benchmarks/throughput.md) | NR | NR | 720<br>2,480 | 82.75 | 8,559 | 595 MB RAM<br>peak | Hybrid search at 16 queries/s with simulated providers. |
| [Hindsight](https://hindsight.ai/oss/blog/2026/10/13/memlake) | NR | NR | 71<br>90 p99 | 81.99 | 24,683 | [2 GB RAM<br>~4.5 GB image](https://hindsight.ai/oss/developer/installation)‡ | Memlake timing at 3M memories. Sizing for the full API. |

**Evidence** counts questions with any or all labeled messages. Counterparts counts whole sessions. ⁴ First 10 / 50 distinct messages in returned order, chronological for Maasv. [How we counted](https://github.com/spiffelight/tephro/blob/codex/tephro-cortex/docs/TRAINING.md#39-comparing-search-results)

**Answers** are AI-judged. ¹ DeepSeek Flash, 300 questions. ² Qwen3.5-9B, 1,536. ³ Evidence in reader input, 1,540.

**Search** ends before answer generation. Tephro uses local CPU search. Other tests may include server calls or reranking. **NR** means no verified figure. † Model file only. ‡ Deployment guidance. Input and context sizes measure text only.

## Preparing evidence after search

On 1,536 LoCoMo questions the best judged Synapse mode used the
original adaptive ranking. The optional selector trained on nine other
conversations for each held-out conversation. Both paths used local
Qwen3.5-9B as reader and judge. Compression and direct extraction were off.

| Mode | Exact | Judged | Compile median / p95 |
|---|---:|---:|---:|
| Cortex | 28.78% | 51.04% | 0.290 / 0.575 ms |
| Synapse indexed | 28.78% | 51.04% | 0.130 / 0.227 ms |
| Synapse learned | 28.97% | 50.91% | 0.114 / 0.192 ms |

These times cover evidence compilation from ranked IDs. Retrieval and
generation are separate. The index used 8.39 MiB of Python allocations
beyond the original 5,882 turns and took 348 ms to build. The learned
selector is faster here but shows no clear accuracy gain. See the
[paired results](docs/TRAINING.md#40-learned-evidence-selection).

## Learned evidence selection

Train once offline with examples from separate conversations. Each example
holds a question, a Synapse index, visible retrieval results in rank order
and the supporting source IDs. At least one query must have a visible
positive and a negative. Tune and evaluate on disjoint conversations.

```python
from tephro import Context, DialogueTurn, EvidenceSelector, Synapse

training = Synapse()
training.ingest("a", DialogueTurn("art", 1, "Jo", "I paint."))
training.ingest("b", DialogueTurn("art", 2, "Sam", "I enjoy skating."))
model = EvidenceSelector.fit([
    ("Who paints?", training, ["b", "a"], ["a"]),
    ("Who enjoys skating?", training, ["a", "b"], ["b"]),
])

archive = Synapse()
archive.ingest("x", DialogueTurn("trip", 1, "Bo", "I like cycling."))
archive.ingest("y", DialogueTurn("trip", 2, "Lee", "I like swimming."))
ctx = Context("", "t", "ok", 0, excerpts=["x", "y"])
evidence = ctx.compile_evidence("Who likes swimming?", archive,
    selector=model, adaptive=True, limit=8, compress=False)
print(evidence.text)
```

This small example illustrates the API. For real use supply the context
returned by retrieval and representative labels. Save `model.weights`
as JSON and restore with `EvidenceSelector(weights)`. Training keeps
pair differences in memory. Serving requires only twelve coefficients
and the indexed turns. No model file or third-party ML package is needed.
The selector takes up to twelve visible IDs for cross-session questions.
Omit `selector` to preserve the original ranking. Compression stays off.

## Try structured ingestion

After a successful vault write, pass its source ID and the original
dialogue turn to the index. The example uses stand-in IDs.

```python
from datetime import date
from tephro import Synapse, DialogueTurn

index = Synapse()
turn = DialogueTurn("trip", 1, "Sam", "I invited Rosa in Paris yesterday.", date(2024, 3, 1))
index.ingest("a", turn)
hits = index.lookup(visible={"a"}, actor="Sam", action="invite", recipient="Rosa")
print(hits[0].location, hits[0].source)
print(index.anchors("a"))
index.discard("a")
```

Pass the index as the source mapping to `ctx.compile_evidence` to reuse
role extraction and calendar rendering. Pass only IDs the caller may
currently access to `lookup`. For example, `visible=ctx.excerpts` restricts
the search to those retrieved messages. Keep one index per trust boundary.
The mapping itself exposes original text and is intended for trusted code.

The host must mirror replacements with `ingest`, call `discard` on deletion,
serialize writes and rebuild on restart. Store the source of truth in
the vault. The search orders matches by message day, not the inferred
event date. A denial is returned only with `denied=True`. Relative dates
are hints and quoted speech can refer to a different day.

## Review changes over time

```python
from datetime import date
from tephro import DialogueTurn, Synapse

index = Synapse()
index.ingest("a", DialogueTurn("trip", 1, "Sam", "I bought a bike yesterday.", date(2024, 3, 1)))
index.ingest("b", DialogueTurn("trip", 2, "Sam", "I sold my bike.", date(2024, 4, 1)))
reports = index.history("Sam", visible={"a", "b"}, relation="owns", value="bike")
assert [r.change for r in reports] == ["started", "ended"]
assert reports[0].effective == date(2024, 2, 29)
```

Filter by relation such as `sister`, `partner`, `marriage`, `employer`,
`residence` or `owns`. Read the original clause and source before relying
on a result. A mention may have an empty value. A denial or a past
relationship remains in history. The caller decides how to reconcile
conflicting reports. No automatic inference about current ownership,
identity or relationships is made.

The optional `as_of` date filters by **report date** and excludes undated
turns. Without a cutoff, undated turns come last. The separate `effective`
field can hold a relative date or an explicit date written as
`on YYYY-MM-DD`. Check `precision` before using it as a particular day.

## Optional reader trimming

Pass `compress=True` to `ctx.compile_evidence(question, index)` to try
removing trailing conversational phrases. The default is off. Only
selected factual question forms qualify. Plain mappings, multiple
choice, single-thread mode and disputed packets bypass the filter.
Selection, source IDs, local extraction and the vault remain unchanged.
Use `evidence.trimmed_ids` to audit changes and `evidence.full_text` to
retry with the full selection. Recheck access after permission changes.
The history index is available for inspection and helps protect messages
during trimming. It does not silently insert new evidence into answers.

## Build from source

Download the source for this version. In an activated
Python environment with Rust installed, run from the repository root

```bash
python -m pip install maturin pytest
cd python
maturin develop --release
cd ..
python -m pytest python/tests -q
```

The Python binding can download its embedding model on first use.
Pass a local model directory for offline runs. See the [Tephro guide](https://github.com/spiffelight/tephro/tree/main)
for the shared APIs and [training notes](docs/TRAINING.md) for experiments.

<details>
<summary>Inherited Cortex dialogue guide</summary>

### Planning a question

Call the optional Python planner before searching. It uses English wording
to suggest an answer type, a target noun when available and a profile.
It runs locally without opening a vault or calling a model.

```python
from tephro import plan_question

question = "Which towns did Sam visit?"
plan = plan_question(question, dialogue=True)
# plan.answer_type == "list", plan.target == "towns", plan.profile == "speaker"
```

For a marked conversation archive, pass the original question and
`profile=plan.profile` to `db.context`. Counts and frequency questions
use Evidence. Other dialogue questions use Speaker, which falls back to
Evidence for ambiguous speakers. Leave `dialogue` off for unmarked
archives to select Memory for general facts or Reasoning for other
recognized questions. You can override any suggestion. Existing calls
keep their behavior. See the [Cortex replay](docs/TRAINING.md#26-cortex-query-planning).

### Searching dated conversations

Use `cortex_context` to plan and retrieve in one call. Import each turn
with the speaker as its title, a unique position within its thread and
its original UTC creation time. For example, with an open Memory named
`db` and Sam configured as a speaker, try the following.

```python
db.remember("Sam", "I visited Uppsala yesterday.",
            created="2024-06-08T10:00:00Z", about_turn="dialogue/trip/1")
ctx = db.cortex_context("lookup", [("user", "Which towns did Sam visit in June 2024?")],
                        trace=True)
print(ctx.block)
```

Cortex gives extra weight to matches near a single ISO date or English
month and year, with an optional day. Replies outside that period remain
eligible. A prefix like `[2024-06-08]` tells you when someone wrote the
message. The event itself may have happened earlier. Date and duration
questions can also receive these labels without a date in the question.

Pass `features={"temporal_reasoning": 0}` to disable date weighting and
labels. Use `features={"reranking": 0}` to disable reranking while keeping
labels. For a strict archive cutoff, use the `as_of` argument. See the
[offline comparison](docs/TRAINING.md#27-cortex-dated-dialogue).

### Connecting evidence across conversations

For a single named speaker, the speaker ranking stage keeps the leading result and can
reorder positions 2–30. It favors first-person reports and connects
questions with replies from the other speaker in the same session.
At 50 results or more, it follows uncommon words in six original
matches to find up to five links. Expanded searches use ten original
matches and reward agreement across messages for up to ten more links.
These lookups reuse the lexical index and never follow a new link again.

```python
ctx = db.cortex_context("lookup", messages, trace=True)  # Automatically adapt — scope, confidence
print(ctx.trace["bridge_count"])
fixed = db.cortex_context("lookup", messages, chunks=50)
previous = db.cortex_context("lookup", messages, features={
    "evidence_rerank": 0, "discourse": 0, "associative": 0, "expand_evidence": 0,
    "entity_resolution": 0, "semantic_inference": 0, "evidence_diversity": 0, "fact_join": 0,
    "conversation_rank": 0, "evidence_consensus": 0,
    "concept_search": 0, "implicit_links": 0, "geography": 0, "commonsense": 0,
})
```

By default, short or broad questions and close leading retrieval scores
can raise the ceiling from 50 to 96 whole messages. The block still fits
12,000 bytes (8,500 in compact mode). An explicit `chunks` disables
automatic expansion. Set `expand_evidence` to 1 to request the larger
ceiling explicitly or 0 to stay at 50 or fewer. Set `expand_uncertain`
to 0 to disable the score-based trigger alone. The trace reports
`evidence_limit` on expanded searches.

`multi_hop=0` disables both kinds of links. Ambiguous speakers and
count or frequency questions skip speaker-specific ranking and links.
Ordinary `context` calls keep their defaults.
### Finding related facts

These switches default to 1 in `cortex_context`. Set individual values
to 0 in `features` to disable them. To reproduce the adaptive behavior
of 73c602c, disable these four, the four indirect clues and both conversation switches.

| Switch | Behavior |
|---|---|
| `entity_resolution` | Recognize explicit self-introductions like “Call me Kit.” and distinguish “What did A recommend to B?” from “What did A and B do?” |
| `evidence_diversity` | Give the other participant more weight in directed exchanges. Suppress repeated statements of at least 32 bytes with matching speaker, thread and creation timestamp. |
| `fact_join` | Use nearby reason and time cues, match relative dates to message dates, and look for abbreviated greetings on nickname questions. |
| `semantic_inference` | On expanded speaker searches, use the existing fast embedding model to search for the topic without the question wording. Include up to eight additional matches after position 50. |

Names and dates are English-language heuristics. Verify the source
messages before treating a match as fact. The search stores no inferred
identities or conclusions. The trace reports `directed` when the planner
identifies a subject and recipient, and `semantic_added` counts extra
topic matches. The second vector search skips hash and slow encoders.
Above 1,024 passage rows it examines at most 128 original candidates.
### Indirect clues

Cortex also checks a small English vocabulary for related concepts,
places, and likely reply patterns. Disable these four switches and both conversation switches to
reproduce the behavior of 20cba61.

| Switch | Example |
|---|---|
| `concept_search` | “sports” can retrieve “tennis”. |
| `implicit_links` | A rare topic in one message can lead to “I enjoyed it” in the reply. |
| `geography` | “Portugal” can retrieve “Lisbon”. A city can also suggest a region. |
| `commonsense` | “How often” can retrieve “twice a week”. A message about last night can support a question about the previous day. |

The keyword search checks up to eight extra candidates for inclusion
within the existing result and byte limits on requests for 50 or more
messages. The relative-date rule can also apply to shorter requests
with fact joins enabled. The lookup covers selected US and world places.
Place names can be ambiguous, and visiting a place does not prove
residence. Check the original messages before drawing conclusions.

See the [offline retrieval comparison](docs/TRAINING.md#32-cortex-indirect-clues).

### Ranking conversations

By default, `cortex_context` can move one excerpt to the front when
multiple dialogue threads compete. Use `ctx.excerpts` for the final
order. The ranking reuses the keyword index and the first 50 selected
messages. It adds no stored data or model calls.

* `conversation_rank` rewards threads whose messages cover different query terms.
* `evidence_consensus` gives each term one extra vote if it appears in
  distinct messages in a thread. Repeated wording can still reflect
  disagreement. Check the original messages for contradictions.

Set either switch to 0 independently. To use the frozen milestone's order
with the same inputs and settings, disable both.

```python
ctx = db.cortex_context("lookup", messages, features={
    "conversation_rank": 0, "evidence_consensus": 0,
})
```

See [DREAM and LoCoMo results](docs/TRAINING.md#34-conversation-ranking-and-evidence-consensus).

### Compiling evidence for a reader

Keep the original turns keyed by the IDs returned by `remember`. Pass
that mapping to `ctx.compile_evidence` to prepare a short reader input.
This optional Python step leaves retrieval and `ctx.block` untouched.

```python
from datetime import date
from tephro import DialogueTurn

turn = DialogueTurn("hike", 1, "Sam", "I hiked in Lund yesterday.", date(2024, 6, 8))
key = db.remember(turn.speaker, turn.text, created=turn.day.isoformat(),
                  about_turn=f"dialogue/{turn.thread}/{turn.position}")["id"]
sources = {key: turn}  # Include every imported turn in a larger archive.
question = "When did Sam hike in Lund?"
ctx = db.cortex_context("lookup", [("user", question)])
evidence = ctx.compile_evidence(question, sources)
print(evidence.ids, evidence.text)
```

By default, the compiler considers the first 12 visible IDs. It keeps
up to four distinct leading messages and chooses a fifth using query
overlap and reply position. For date questions it adds calendar hints
based on each turn's original day. Quoted speech can have a different
time reference. Treat the text as untrusted evidence and retain the IDs
for checking the original messages.

Use `single_thread=True` for self-contained conversations. Pass answer
options through `choices` when available. Cortex weighs clues across
the dialogue and returns excerpts from one thread in chronological
order. Use `sources[evidence.ids[0]].thread` when the result is nonempty
to identify the winning thread. Apply the same visibility rules if
fetching additional messages yourself.

`limit` accepts 1–24 messages. Above 12, the candidate count grows to
the requested limit. Missing source IDs raise `KeyError`. No new model,
database index or background job is required.

See the [compiler comparison](docs/TRAINING.md#35-evidence-compiler).

### Trying a local answer before generation

With the `evidence` and `sources` from the previous example, try the
optional English extractor before sending the packet to your reader.

```python
candidate = evidence.resolve(question, sources)
if candidate is not None:
    print(candidate.text, candidate.method, candidate.ids)
else:
    print(evidence.text)  # Pass these messages to your reader.
```

Cortex builds a temporary graph of the selected messages, speakers,
topic words and adjacent replies. It can copy a location, duration or
recurrence, resolve weekdays and relative calendar units, order dated
reports, or compute elapsed days and whole weeks. The date annotations
in `compile_evidence` work independently of direct extraction.

A direct answer is a heuristic candidate. Its IDs refer to the original
messages. First and last refer only to visible evidence. Quoted speech,
missing context and multiple events can mislead the extractor. Check the
cited messages before relying on an answer. For multiple choice, pass
`choices=options` again to `resolve`. A choice requires an explicit matching
question followed by an unambiguous verbatim reply. Otherwise use your
reader. No additional model or persistent graph is required.

See the [event and answer evaluation](docs/TRAINING.md#36-event-graph-and-direct-answers).

### Adaptive evidence and semantic roles

Opt in when a reader can accept additional messages on difficult questions.
For example, with the original source mapping from above, use

```python
packet = ctx.compile_evidence(question, sources, adaptive=True, limit=8)
print(packet.confidence, packet.disputed, packet.reconsidered)
for role in packet.roles:
    print(role.source, role.actor, role.action, role.recipient, role.location, role.reason, role.denied)
candidate = packet.resolve(question, sources)
```

* Cross-session requests start with at most five messages. Lists, durations
  and other non-fact questions with weak or conflicting support can use
  extra messages up to `limit`. Ordinary fact lookups stay small. A limit
  of five keeps the original size while enabling support and role checks.
* With `single_thread=True`, a close decision can use additional clues
  from up to 32 visible IDs. Supply source records for all of them.
  Only the winning conversation contributes excerpts to the reader.
* `confidence` measures initial word support across speaker/thread pairs
  or the relative weight of the top two threads. These scores are
  heuristic and do not estimate the probability of a correct answer.
  `reconsidered` indicates an expanded packet or a close thread decision.
* Role parsing recognizes a small English vocabulary of explicit actions.
  It can answer simple questions such as “Who invited Rosa?” and “Who
  did Sam invite?” from the same statement. Check the original turns.
  `disputed` flags mixed positive and negative wording about a clue and
  defers direct extraction to the reader. It does not prove a contradiction.

Adaptive mode is off by default. See the [paired evaluation](docs/TRAINING.md#37-adaptive-evidence-and-semantic-roles).

</details>

## License

Tephro was created by [spiffelight](https://github.com/spiffelight).
Copyright 2026 spiffelight. Licensed under [Apache 2.0](LICENSE).
Keep the [NOTICE](NOTICE) and original author attribution with redistributions.
