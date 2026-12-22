# Tephro Cortex

Use Tephro Cortex when the answer depends on details scattered across
conversations. For a question like “Who invited Rosa, and when?”, Cortex
can connect a name in one message to a date in another and return the
source messages. It can also answer some questions directly.

## Which Tephro fits?

| Edition | Use it for | How it works |
|---|---|---|
| [Tephro](https://github.com/spiffelight/tephro/tree/main) | Notes, desktop apps and small local archives | Combines keyword and vector search. Keeps the installation small and works without a model server. |
| [Tephro Reflex](https://github.com/spiffelight/tephro/tree/codex/tephro-reflex) | Catalogs, inventory descriptions and large document collections | Adapts search to the workload. Use a database key for exact SKU lookups. |
| [Tephro Cortex](https://github.com/spiffelight/tephro/tree/codex/tephro-cortex) | Questions that span conversations | Connects speakers, dates and replies to find supporting messages. Can answer some questions directly. |
| [Tephro Synapse](https://github.com/spiffelight/tephro/tree/codex/tephro-synapse) | Changing facts and timelines | Adds an event index to Cortex as messages arrive. Spend more at write time to inspect earlier and later reports. Prototype. |

On a million passages, [Reflex](https://github.com/spiffelight/tephro/blob/codex/tephro-reflex/docs/TRAINING.md#passage-focus) took **0.503 ms** per warm search (median). Turning on `passage_focus` raised top-ten hits from 149 to 154 of 472 at **0.537 ms**, but reduced graded hits from 19 to 18 of 35. In the [earlier comparison](https://github.com/spiffelight/tephro/blob/codex/tephro-reflex/docs/TRAINING.md#18-real-web-passages), Tephro took 24.359 ms and Reflex took 0.508 ms.

**Recent edition tests** · [Cortex](https://github.com/spiffelight/tephro/blob/codex/tephro-cortex/docs/TRAINING.md#cortex-advice-and-calendar-test) prepared date questions in **31 µs** median, down from 296 µs. [Synapse](https://github.com/spiffelight/tephro/blob/codex/tephro-synapse/docs/TRAINING.md#synapse-history-test) found the latest matching reports in **2.4 µs** median on a 24-report LoCoMo history, down from 12.6 µs. These timings cover individual steps.

## Memory search compared

**Tephro Cortex · More evidence in under 1 ms.** It found evidence for 98.11% of LoCoMo questions at 0.918 ms median search time.

**Tephro · Fastest search.** Stock found evidence for 92.12% of questions in 0.630 ms median. At the same top-50 cutoff, Cortex found evidence for 82 more questions.

![LoCoMo evidence found and median search time for four Tephro editions and ten competitors. All four Tephro editions are below 1 ms. Evidence units and test setups vary. Numeric values and sources are in the table below.](docs/locomo-14-system-comparison.png?v=reflex-01)

Tephro versions are ordered by evidence found. The [ten other systems](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/benchmark_results/locomo.md) follow in order of published answer accuracy.

| System | Evidence % ↑ | Search ms ↓ | Answers % ↑ | Hits % | Tokens | Resources | Search setup |
|---|---:|---:|---:|---:|---:|---|---|
| [Tephro Cortex](https://github.com/spiffelight/tephro/tree/codex/tephro-cortex) | **98.11**<br>89.39 | 0.918 / 1.338 | 86.67¹ | 86.20<br>97.46 | 2,305 | 52.6 MiB RAM<br>34.3 MiB disk | Cross-chat dates and speakers. |
| [Tephro Synapse](https://github.com/spiffelight/tephro/tree/codex/tephro-synapse) | **98.11**<br>89.39 | 0.925 / 1.364 | 86.67¹ | 86.20<br>97.46 | 2,305 | 53.9 MiB RAM<br>34.3 MiB disk | Cortex plus a history index. Prototype. |
| [Tephro Reflex](https://github.com/spiffelight/tephro/tree/codex/tephro-reflex) | 94.60<br>85.16 | 0.770 / 1.179 | 84.00¹ | 83.79<br>94.60 | 2,364 | 52.4 MiB RAM<br>34.2 MiB disk | Speaker priority for large collections. |
| [Tephro](https://github.com/spiffelight/tephro/tree/main) | 92.12<br>80.47 | **0.630** / **0.841** | 77.33¹ | 80.34<br>92.12 | 1,736 | 47.3 MiB RAM<br>33.8 MiB disk | Keywords, vectors and nearby chat turns. |
| [AI-Memory-Book](https://github.com/Afloat16/AI-Memory-Book/blob/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/locomo/PIPELINE.md) | 98.24<br>94.14 | 103 / 135ᴸ | 92.14 | 7.10<br>27.15⁴ | 11,060 | 43.7 MiB peak RAM<br>1.24 MiB DB | SQLite. Chronological context. |
| [Counterparts](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-runs-2026-12) | 98.11<br>91.47ˢ | 211 / 223 | 90.97 | 97.27<br>98.11ˢ | 3,868 | [~30 MB model](https://counterparts.ai/guides/local-ai-memory/) | [Claude writes memories](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/counterparts.md). Copies store before search. |
| [cachly](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-locomo-results-20261030) | 89.26<br>78.26 | 1,470 / 4,662 | 90.71 | 59.24<br>81.71⁴ | 6,673 | [2.27 GB†](https://huggingface.co/BAAI/bge-m3/tree/main) | [Valkey and BGE-M3](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/cachly.md). Remote rerank of 25 hits. |
| [MemOS](https://arxiv.org/pdf/2507.03724v4#page=27) | 92.71<br>83.92⁵ | 784 / 972ᴸ | 90.65 | 21.22<br>47.40⁵ | 2,539 | 1017 MiB PSS<br>379.0 MiB store | AI writes. Neo4j and Qdrant. |
| [ThreadAtlas](https://github.com/jhffmn82/threadatlas/blob/main/omnimemeval/baseline/locomo/results/locomo/threadatlas-base-full/exp_report.md) | 88.09<br>75.33 | 499 / 574 | 88.90 | 69.79<br>88.02⁴ | 6,213 | [133 MB†](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/main) | [AI extracts facts at write time](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/threadatlas.md). CPU follows two links. |
| [Maasv](https://github.com/maasv-ai/omnimemeval-results/blob/main/locomo-20261031-r2/results/maasv-maasv_v0448_locomo_r2/exp_report.md) | 91.47<br>79.56 | 237 / 402 | 87.73 | 49.41<br>91.47⁴ | 1,551 | 11,902 B<br>peak context | [One self-hosted search](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/maasv.md). No memory-service LLM. |
| [CPersona](https://github.com/Cloto-dev/CPersona/blob/master/benchmarks/measurements/results-omnimemeval-2_6_11.md) | 75.98<br>63.54 | 8.450 / 11.145ᴸ | 84.03 | 40.17<br>75.52⁴ | 4,441 | 122.4 MiB peak RAM<br>5.63 MiB DB | Local keyword search. Answers used embeddings. |
| [Cognee](https://www.cognee.ai/ai-memory-retrieval-latency-at-scale) | 92.84<br>85.87⁴ | 339 / 375ᴸ | 83.48 | 30.27<br>60.74⁴ | 32,532 | 535 MiB PSS<br>155.1 MiB store | AI builds graph. Local context search. |
| [EverOS](https://github.com/EverMind-AI/EverOS/blob/main/benchmarks/throughput.md) | 97.72<br>94.34ˢ | 101 / 128ᴸ | 82.75 | 92.90<br>97.72ˢ | 8,559 | 755 MiB RSS<br>39.8 MiB store | AI writes. Hybrid session search. |
| [Hindsight](https://hindsight.ai/oss/blog/2026/10/13/memlake) | NR | [71](https://docs.hindsight.ai/enterprise/memlake/architecture/#query-latency-and-cold-starts) / 90 p99ᴾ | 81.99 | [95.0](https://benchmarks.hindsight.ai/models)ᴾ<br>NR | 24,683 | [2 GB RAM / ~4.5 GB image](https://hindsight.ai/oss/developer/installation)‡ | Decision rerank. Memlake timing. |

**Evidence** shows any/all labeled messages. **Hits** shows top 10/50. ˢ Counts sessions. ⁴ Distinct messages in returned order. ⁵ Source messages attached to returned memories.

**Search** shows median/p95 before answer generation. Times above 100 ms are rounded to the nearest millisecond. ᴸ Our local rerun on the Tephro PC. ᴾ Published test. Hindsight’s top 10 counts memories across 200 questions. Service RAM excludes the model host. **NR** means no verified figure.

¹ **Answers** in this four-edition comparison are earlier local model judgments on 300 LoCoMo development questions. Tephro used one read (232 correct). Reflex used 9 extra reads (252 correct), Cortex and Synapse 4 each (260 correct, identical prompts). Tokens include retries. The optional selector and compression were off. Competitors used different readers and tests.

**Search** covers 1,536 questions. It excludes generation and the optional reader preparation step (0.023–0.024 ms median on saved results). † Model file. ‡ Deployment guidance. [Search methods](https://github.com/spiffelight/tephro/blob/codex/tephro-cortex/docs/TRAINING.md#39-comparing-search-results) · [Reader methods](https://github.com/spiffelight/tephro/blob/codex/tephro-cortex/docs/TRAINING.md#conversation-reader)

### Answering from a conversation

The [latest local test](docs/TRAINING.md#cortex-advice-and-calendar-test)
compared the same 300 questions using AtomicChat for answering and grading.
Cortex went from **229 to 231 correct** (76.33% → 77.00%). One of the
two gains has a reversed speaker label. The earlier 86.67% result in the
table used a different model setup.

Build one reader per authorized conversation and reuse it across questions.
It resolves relative dates once and can bring in the question that prompted
a recommendation. It checks the latest 256 suggestions and adds up to 16
messages. Set `link_advice=False` to keep the earlier selection behavior.

```python
from tephro import ConversationReader

rows = [
    ("a", "2024-06-02", "Lee", "What helps a sore knee?"),
    ("b", "2024-06-02", "Pat", "Try swimming."),
]
reader = ConversationReader(rows)
ids, system, prompt = reader.prepare("What did Pat suggest for a sore knee?", ["b"])
assert ids == ["a", "b"]
```

Rebuild after edits or access changes. Check that the caller may see every
input row, including messages outside the initial search results.

#### Formatting excerpts without a conversation index

With `reader_prompt` and optional wider lists,
Cortex went from 246 to **257 of 300** model-judged LoCoMo answers
(85.67%). This [development test](docs/TRAINING.md#40-reading-dated-messages)
used the same local reader and judge. Search is unchanged.

```python
from tephro import reader_prompt

system, user = reader_prompt(
    "When did Sam buy a ticket?",
    "[2024-03-01] Sam: I bought a ticket yesterday.",
)
```

Pass the two strings to your model as system and user messages. Supply
only authorized messages in chronological order, one per line.
The default uses calendar hints. With 32 messages, it scored 256/300
(85.33%). For wider lists, cap ranked messages at
`tephro.reader_limit(question)` before sorting and pass `wide=True` to
`reader_prompt`. The cap applies in your code, before formatting.

## Earlier tests with a smaller model

We compared an earlier Tephro Cortex release with the version that
selects more messages for difficult questions. Both used the same local
Qwen3.5-2B model. The adaptive path can answer directly and otherwise sends five to eight
messages on LoCoMo. DREAM uses one selected conversation and three
choices. These are development results. The DREAM archive search is a
custom stress test.

| Answer task | Earlier | Adaptive | Adaptive median / p95 |
|---|---:|---:|---:|
| LoCoMo, 1,536 questions, normalized exact match | 22.01% | 25.98% | 1.356 / 2.004 ms |
| DREAM, 9 conversations, choices in search | 75.94% | 77.46% | 0.542 / 0.924 ms |
| DREAM, 99 conversations, choices in search | 71.09% | 72.81% | 1.136 / 1.689 ms |
| DREAM, 1,287 conversations, choices in search | 62.57% | 65.80% | 1.621 / 2.329 ms |

Times cover local search and evidence preparation, excluding reader
generation. Each DREAM row uses 2,041 questions. On LoCoMo the full search
block contained a labeled turn for **1,507/1,536 (98.11%)**. The smaller
reader input contained one for 1,251 questions. The system answered 399
exactly, with mean token F1 of 50.76%. Retrieval coverage and answer
accuracy measure different steps. See the [paired results and caveats](docs/TRAINING.md#37-adaptive-evidence-and-semantic-roles).

### What limits LoCoMo answers?

We disabled direct extraction and asked two local Qwen3.5 readers the
same 1,536 questions. Adaptive uses Cortex's selected messages. Labeled
only gives the reader the annotators' supporting messages, which are
unavailable in normal use.

| Reader | Evidence | Exact match | Token F1 | Judge accepted |
|---|---|---:|---:|---:|
| 2B | Adaptive | 396 (25.78%) | 50.73% | 735 (47.85%) |
| 2B | Labeled only | 518 (33.72%) | 61.09% | 916 (59.64%) |
| 9B | Adaptive | 442 (28.78%) | 52.66% | 784 (51.04%) |
| 9B | Labeled only | 527 (34.31%) | 61.63% | 955 (62.17%) |

With adaptive evidence, 9B produced 46 more exact answers than 2B.
Changing the evidence for 2B added 122. The 9B reader also served as
judge, so its acceptance rates may favor its own answers. See the
[reader experiment](docs/TRAINING.md#38-reader-and-evidence-comparison)
for the scoring rules and error breakdown.

The 98.11% search result covers the full set of retrieved messages.
A model reading a shorter selection can miss a source or misinterpret it.
The 300-question DeepSeek results for Tephro and Tephro Reflex use a
different model, question sample and scoring method.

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

## Dialogue guide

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

<details>
<summary>Inherited Reflex profiles</summary>

## Workload profiles

Use the Reflex build for these options. Pick one default per vault, then override
it for individual requests. Omitting both profile and features keeps the
original behavior.

```python
from tephro import Memory

# Automatically adapt - mixed workloads
with Memory("inventory", profile="auto") as db:
    # Instant - literal attributes
    hits = db.recall("blue cotton gloves", profile="instant")
    # Search - hybrid ranking
    matches = db.recall("warm winter gloves", profile="search")
    # Balanced - wider search
    alternatives = db.recall("cold weather accessories", profile="balanced")
    # Memory - conversation history
    messages = [("user", "Which gloves did I return?")]
    ctx = db.context("chat", messages, profile="memory")
    # Reasoning - dated evidence
    q = "How many returns did I make?"
    prompt = db.context("chat", [("user", q)], profile="reasoning").answer_prompt(q)
```

| Profile | Recall | Default context |
|---|---|---|
| instant | Keyword candidates, depth 48, up to 24 scored, no vector scan or reranking | Mixed shortlist |
| search | Vector and keyword candidates, depth 128, up to 32 scored | Mixed shortlist |
| documents | Content words, depth 96, vector scoring on shortlisted passages, up to 24 scored | Mixed shortlist |
| balanced | Hybrid depth 256, vault candidate setting | Facts and adjacent excerpts |
| memory | Vault retrieval settings | Facts and adjacent excerpts |
| speaker | Same as dialogue | Search by topic, then prefer replies by the named speaker |
| evidence | Same as dialogue | Ranked turns and nearby replies, up to 50 turns and 12,000 bytes |
| dialogue | Hybrid depth 256, up to 128 scored using nearby replies | Ranked dialogue turns, 12,000 bytes maximum when marked turns are present |
| reasoning | Hybrid depth 256, up to 128 scored | Facts and adaptive excerpts, grouping for collection questions |
| auto | Shortlist vector scoring on eligible all-term matches, otherwise search | Vault retrieval with adaptive excerpts, grouping for collection questions |

Auto routes by operation and question wording. Reasoning and auto provide a
guided English prompt through Python's `answer_prompt`. The host runs its
own reader if desired. Explicit `mode` selects the context format. Use
`recall` for ranked records. Keep authoritative SKUs, totals, permissions
and stock updates in your database. Instant matches complete tokens,
so use a separate prefix index for autocomplete.

For a two-person archive, use a unique thread per session and consecutive
turn numbers. Give repeated replies distinct slots so they survive deduplication.

```python
with Memory(model="models/potion-base-8M", user_name="Sam", assistant_name="Nova") as db:
    for i, (who, body) in enumerate([("Nova", "How often do you swim?"),
                                     ("Sam", "Twice a week.")], 1):
        db.remember(who, body, about_turn=f"dialogue/pool/{i}",
                    slot=dict(subject="turn", attribute=f"pool/{i}", value="message"))
    hits = db.recall("How often does Sam swim?", k=10, profile="dialogue")
```

Dialogue uses the existing vector and keyword scores of nearby candidates.
A speaker named in the query gets a boost. The default context includes
only marked turns if any are ranked, skips in-context turns and keeps each
message whole. It uses `chunks` or falls back to `k`, up to 128, and returns
IDs in `.excerpts`. Use `mode="shortlist"` for mixed archives. Disable the
profile's dialogue behavior with `features={"dialogue": 0}`. Disabling
reranking also skips the score adjustment, as do trained or conformal
parameters. [LoCoMo results](docs/TRAINING.md#20-dialogue-retrieval).

For a reader that needs multiple supporting turns, use the same marked
archive with `ctx = db.context("chat", [("user", question)], profile="evidence")`.
Pass `ctx.block` to the reader. The default format requires marked turns.
Use unique session identifiers, and separate vaults for separate access
boundaries. It reserves 20 ranked slots (36 for likely lists and compound
questions in English), expands up to two positions on either side of the
first ten, then fills remaining slots from the original ranking. Use
`chunks` to lower the maximum. The block contains speaker names and
messages, without dates. Explicit modes select their own context format.

* `features={"mixed_evidence": 0}` restores dialogue formatting.
* `features={"dialogue_usage": 0}` skips automatic usage updates for
  default dialogue and evidence contexts during independent replays.
  Normally evidence marks every returned turn as used in that conversation.
* The native JSON evidence context accepts `exclude` and time cutoffs.
  It rejects `about`, `type`, `transcript` and `when` filters.
  [Evaluation and limitations](docs/TRAINING.md#22-native-evidence-profile).

### Speaker-aware context

Use `speaker` for two-person archives with one-word speaker names and
the session and position metadata shown above. The default context
search uses the name as a speaker preference when the current question
mentions exactly one configured speaker. It falls back to Evidence if
neither or both are named, if removing the name leaves no words, or if
reranking is off. Name matching uses whole words with ASCII case folding.
For a question about someone described by others, Evidence can work better.

```python
# Use the same marked archive as above.
ctx = db.context("chat", [("user", "How often does Sam swim?")],
                 profile="speaker", features={"compact_evidence": 1})
```

Omit the compact flag for highest measured complete coverage. Compact
caps the block at 8,500 bytes and slightly favors shorter messages.
The full limit remains 12,000 bytes. Both keep at most 50 whole turns.
Use `chunks=10` for a short list. The speaker adjustment applies to
default context only. `recall` retains Dialogue ordering. Explicit modes
use their existing format. Leave `learned_rank` and `sufficiency` off
for Speaker. The trace's ranked array is the initial search pool, and
`ctx.excerpts` gives the final order after adding nearby replies.
[Paired measurements](docs/TRAINING.md#25-speaker-aware-evidence).

### Experimental context ranking

The default remains Evidence without learned ranking. For short dialogue
contexts you can supply a version 1 ensemble through the JSON config.
The following example assumes a locally trained model. The model and
one-off experiment runners are excluded from Git. See the [experiment
notes](docs/TRAINING.md#23-native-ranking-and-stopping) for the setup.

```python
import json
from pathlib import Path
from tephro import Memory

ranker = json.loads(Path("target/locomo-dialogue/rank10.json").read_text())
with Memory(model="models/potion-base-8M", config={"dialogue_ranker": ranker},
            user_name="Sam", assistant_name="Nova") as db:
    # Insert the marked conversation turns as in the example above.
    ctx = db.context("chat", [("user", "How often does Sam swim?")],
                     profile="dialogue", chunks=10, features={"learned_rank": 1})
```

The example model saw all ten LoCoMo conversations. Use held-out models
for evaluation. The Rust evaluator reorders at most 40 eligible marked
turns in default dialogue or evidence context. With learned ranking the
maximum is 50 messages. Recall and the underlying abstention decision
are unchanged. Trace probabilities remain the original retrieval scores.
The separate rank_scores list follows the reordered marked turns.

For the experimental stopping rule use an independently calibrated model
(e.g. conc0.json for evaluation on conversation zero), profile evidence
and both learned_rank and sufficiency enabled. With 40 candidates and a
sufficient lower bound, it returns up to ten ranked turns. Otherwise it
keeps ordinary Evidence. This reduces reader input only when the gate
fires. It still runs the initial search. Neither flag is enabled by default.

With Rust feature `ivf-pq`, `VecIndex::scan_ivf_priority` accepts a
contiguous row range to scan alongside approximate retrieval. Supply the
same exclusion bitmap as for ordinary retrieval. The range is a ranking
hint. Use a separate access boundary for each tenant. See the
[million-vector experiment](docs/TRAINING.md#24-contextual-vectors-at-one-million-rows).

For passage search, try `db.recall("how to fix a leaking faucet", profile="documents")`.
This preset uses weighted BM25 in blocks of 2,048 passages. It checks common
words on the final candidates and skips token reranking by default. It takes
precedence over term coverage. With fewer than max(k, 8) lexical candidates,
it falls back to broader vector search when enabled. No extra index is needed.
Shortlisting can miss paraphrases. Use `features={"shortlist_vectors": False}`
to allow broader vector discovery. See [the million-passage evaluation](docs/TRAINING.md#18-real-web-passages)
for timings and relevance tradeoffs.

```python
with Memory("inventory", config={"profile": "search", "features": {"reranking": 0}}) as db:
    hits = db.recall("red rain coat", features={"reranking": True})
```

The JSON operations `recall`, `resolve` and `context` accept the same
profile and flags. The request profile replaces the default profile.
Instance flags override presets and request flags override instance flags.
Use booleans or 1/0. Unknown names and disabling both retrieval sources
raise errors.

* `semantic_search` controls the vector scan and candidate cosine scores.
* `shortlist_vectors` lets auto recall skip the full vector scan when term
  coverage finds a visible passage matching every query word. Candidates
  still receive cosine scores. This can change the ranking and miss semantic
  alternatives. Use search for broader discovery.
* `keyword_search` controls lexical candidates. `term_coverage` lets instant
  and search count distinct matching terms for dense 2–8 word queries.
  Sparse, unknown and longer queries use BM25. Set it to 0 for BM25 throughout.
* `reranking` controls token or secondary-model reranking.
  `typo_tolerance` enables guarded correction.
* `temporal_reasoning` controls date cues and calendar hints. Explicit time
  filters always apply. `aggregation` groups related transcript excerpts
  for collection questions. `answer_reasoning` controls prompt guidance.

These are request switches. All profiles share the same model and indexes.
An instant request skips vector search but the index still contains vectors.

#### Optional IVF-PQ for large catalogs

Build the Reflex Python extension with the two Cargo features below. Omit
`tephro/ivf-pq` to compile out the index and its scoring backend entirely.
The regular Rust library uses `--features simd,ivf-pq`.

```sh
maturin develop --manifest-path python/Cargo.toml --release --features tephro/simd,tephro/ivf-pq
```

```python
from tephro import Memory

with Memory("inventory", profile="auto") as db:
    # Prepare after bulk ingestion, outside the request path.
    allocated = db.call("prepare_ivf")["bytes"]
    hits = db.recall("blue winter hiking boots", features={"ivf_pq": True})
    # Keep full vector discovery for comparisons.
    reference = db.recall("blue winter hiking boots", profile="search",
                          features={"ivf_pq": False})
```

Use `features={"ivf_pq": True}` on the constructor for a vault-wide
preference. A build without this feature rejects the unknown flag.
The index needs 256-dimensional INT8 vectors and at least 32,768 passages.
Preparation returns zero for unsupported collections. It holds a derived
index in RAM, approximately 20.4 MB for the measured million records.
Prepare again after reopening the vault, compaction, row erasure or
4,096 subsequent appends. Earlier appends are scored directly.

Auto keeps its shortcut for exact term coverage. For broader discovery,
Auto and Search can use approximate candidates when dense keyword
evidence supports the query. The original vectors rescore shortlisted
rows. Unprepared, vector-only and weak lexical queries keep full vector
scans. Approximation can change neighbors and confidence scores. Keep
the flag off when exact parity with the existing ranking is required.
See [catalog measurements](docs/TRAINING.md#17-guarded-ivf-pq) for the
speed, memory and quality tradeoffs.

</details>

## License

Tephro was created by [spiffelight](https://github.com/spiffelight).
Copyright 2026 spiffelight. Licensed under [Apache 2.0](LICENSE).
Keep the [NOTICE](NOTICE) and original author attribution with redistributions.
