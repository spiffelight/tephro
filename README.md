<p align="center">
  <h1 align="center">Tephro Cortex</h1>
  <p align="center">
    <strong>The SQLite of AI memory.</strong><br>
    A fast, local, CPU-only Rust memory engine for AI apps, coding agents, and Obsidian vaults.
  </p>
  <p align="center">
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-7c6cff.svg" alt="License: Apache 2.0"></a>
    <img src="https://img.shields.io/badge/Engine-Pure_Rust-orange.svg" alt="Pure Rust">
    <img src="https://img.shields.io/badge/Runtime-CPU_Only-f4c64f.svg" alt="CPU Only">
    <img src="https://img.shields.io/badge/Bindings-Python_%7C_JS%2FTS_%7C_HTTP_%7C_MCP_%7C_Obsidian-4dd4ac.svg" alt="Bindings">
  </p>
</p>

<p align="center">
  <img src="showcase/tephro-showcase.gif" alt="Tephro Showcase" width="760">
</p>
<p align="center">
  <sub><a href="https://raw.githubusercontent.com/spiffelight/tephro/main/showcase/tephro-showcase.mp4">Watch full 720p video with audio (MP4)</a></sub>
</p>

---

> **Cortex preview** · Query planning built on [Tephro Lab](https://github.com/spiffelight/tephro/tree/codex/tephro-lab). Build the Python binding from this checkout. Published packages follow the [main branch](https://github.com/spiffelight/tephro).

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

## 1. What Tephro Is & How It Works

Most AI memory tools (**Mem0**, **Zep**, **Letta**) are full platforms: they ask you to run a vector or graph database, manage cloud API keys, and pay thousands of LLM calls to index conversations.

**Tephro is not a platform — it is the engine.** Think **SQLite for AI memory**:

* **No database. No server. Just a local folder.** Tephro runs in-process on plain CPU and stores everything inside a normal directory on disk.
* **More accurate than feeding the entire chat — at 21k and 115k tokens.**
  * **LoCoMo** (multi-session chat): **88.0%** with agent tools (`85.0%` single-shot `full`) vs. Mem0 (**83.0%**) and Full-Context (**78.3%–82.7%**).
  * **LongMemEval-S** (ICLR 2025 · 500 questions over ~115k-token histories, ~57M tokens total): **84.2% overall / 86.3% task macro-average** (`94.4%` knowledge updates, `90.0%–93.3%` abstention) with **0 LLM indexing calls** (`8.16 s` total CPU indexing) — **+24 points above GPT-4o Full-Context (`60.2%`)** and ahead of Zep (`63.8%–71.2%`).
* **Sub-millisecond at personal scale, fast at 1,000,000 memories.** Searches `1,000` memories in **0.27 ms**, `10,000` in **0.91 ms**, `100,000` in **3.8 ms** (`25.7 MB` RAM, quantized `int8`), and scales to `1,000,000` in **~35 ms** (`~256 MB` RAM) — with **0 GPU** and **0 LLM calls** required to index.
* **Works anywhere.** Drop it into **Python**, **Rust**, **JavaScript/TypeScript**, **HTTP**, **MCP** (Claude / Cursor / agents), or directly on an **Obsidian vault** (live `[[wikilinks]]` + backlinks without ever modifying your own notes).
* **Clean lifecycle & provable `forget`.** Facts supersede old values cleanly when things change; deleting a memory scrubs its bytes out of files, logs, indexes, aliases, and caches before returning.

### How a Turn Works (In Plain English)

1. **Before your LLM replies:** Call `context()` with the conversation so far. Tephro scans your local folder in `< 1 ms` (combining meaning, exact words/stems, typos, dates, speaker attribution, and links) and returns a compact prompt block containing *only* the relevant past memories.
2. **After your LLM replies:** Call `after_turn()`. Tephro logs the exchange with resolved absolute dates (turning `"last Tuesday"` into `"2026-03-14"`), optionally extracts durable facts via your own LLM, and updates its local index in under a millisecond.

*(Want the full science behind how it achieves this on CPU? Jump to [How Tephro Actually Works: A Short Lecture](#how-tephro-actually-works-a-short-lecture) at the bottom.)*

---

## 2. Add Tephro to Your Project (or Let Your AI Agent Do It)

### Option A — Let Your AI Coding Agent Try Tephro for Your Project

If you use **Claude Code**, **Cursor**, **Antigravity**, **Codex**, or **Windsurf**, paste this prompt into your agent and let it inspect your codebase and wire Tephro in automatically:

```text
Inspect this project and evaluate adding Tephro (https://github.com/spiffelight/tephro) as our local long-term memory layer.
1. Check whether our stack fits Python (`from tephro import Memory`), JS/TS (`sdk/js`), HTTP (`tephro-server`), Rust (`tephro` crate), or MCP (`tephro-mcp`).
2. Prototype a minimal integration using `context()` before model calls and `after_turn()` after replies (start with `mode="compact"` for zero LLM extraction cost, or `mode="full"` for highest accuracy).
3. Keep all memory stored in a local folder (no external vector DB) and add a small test verifying recall across two separate conversations.
```

#### Give Any MCP Agent Local Memory in 10 Seconds

Add Tephro to your MCP client config (Claude Desktop, Cursor, Windsurf, etc.) — works with an empty folder *or* straight on an existing Obsidian vault. Needs Node.js 18+:

```json
{
  "mcpServers": {
    "tephro": {
      "command": "npx",
      "args": ["-y", "tephro", "mcp", "/path/to/your-vault"]
    }
  }
}
```

The first run downloads the binary (~10 MB) and the embedding model (~30 MB) once. Without Node, get `tephro-mcp` from the [latest release](https://github.com/spiffelight/tephro/releases/latest) or `cargo install tephro`, and use `"command": "tephro-mcp", "args": ["/path/to/your-vault"]`. For offline use, pass `--model <dir>` and set `TEPHRO_OFFLINE=1`.

---

### Option B — Add It Yourself in 3 Lines

#### Python *(recommended for AI apps & companions)*

Python ≥ 3.9, **no Rust toolchain required**:

```bash
pip install tephro
```

```python
from tephro import Memory

mem = Memory("my-vault", user_name="Sam", assistant_name="Nova")

def turn(conv, history, user_text):
    # 1. Before the reply: retrieve relevant memories for the system prompt.
    ctx = mem.context(conv, history + [{"role": "user", "content": user_text}])
    reply = my_llm(
        system=SYSTEM_PROMPT + "\n\n" + ctx.block,
        messages=history + [{"role": "user", "content": user_text}],
    )
    # 2. After the reply: log the turn (optionally pass llm=... to extract durable facts).
    mem.after_turn(conv, user_text, reply)
    return reply
```

`Memory` is thread-safe, caches and shares the embedding model across instances in the same process, supports zero-disk ephemeral mode (`Memory(":memory:")` or `Memory()`), and releases the Python GIL during Rust indexing and search. See [examples/companion.py](examples/companion.py) for a complete ~60-line app.

#### Workload profiles (Tephro-lab)

Use the lab build for these options. Pick one default per vault, then override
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

Build the lab Python extension with the two Cargo features below. Omit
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

#### JavaScript / TypeScript + HTTP Server

`npm install tephro`, then start a local server and get a ready client (the binary downloads on first use; see [sdk/js/](sdk/js/)):

```js
import { startServer } from "tephro/server";

const { client: mem, stop } = await startServer({ vault: "./my-vault" });
const { block } = await mem.context("conv-1", [{ role: "user", content: "What did I say about Tokyo?" }]);
await mem.afterTurn("conv-1", "What did I say about Tokyo?", reply);
```

Or run `tephro-server` yourself (single vault, or multi-tenant with LRU vault eviction; set `TEPHRO_TOKEN` to require a bearer token) and connect with the zero-dependency client, which also works in Bun, Deno and browsers:

```bash
tephro-server ./my-vault --port 7701
tephro-server --tenants-dir ./tenants --max-open 128 --port 7701
```

```js
import { TephroClient } from "tephro";
const mem = new TephroClient({ url: "http://127.0.0.1:7701", tenant: "user_42" });
```

#### Import Existing Chat History or Notes

Bring in ChatGPT exports (`conversations.json` or `.zip`), Claude exports, JSONL transcripts, or plain Markdown folders (idempotent — safe to re-run):

```bash
tephro import ./my-vault ~/Downloads/chatgpt-export.zip --user Sam --assistant Nova
```

#### Obsidian Vault Mode *(automatic)*

Point Tephro at any Obsidian vault (detected automatically via `.obsidian/`):

```python
mem = Memory("/path/to/MyObsidianVault")
```

* **Your notes are never rewritten.** Supersede/contradict marks go to `.tephro/marks.json`, and unknown YAML frontmatter keys are always preserved.
* **Clean folder separation.** Tephro writes its own transcripts and extracted facts under `Tephro/` (configurable via `tephro_folder`).
* **Graph-aware search.** Outgoing `[[wikilinks]]` and incoming backlinks receive 2-hop hub-damped spreading activation during search, and results include resolved links and attachment paths.
* **Safe delete & live sync.** Calling `forget` on a user note moves it to Obsidian's `.trash/`. External edits in Obsidian are indexed in milliseconds.

#### Rust Crate

`cargo add tephro`

```rust
use tephro::{Config, Memory, Tephro};
// Open a vault directly in-process:
let mut mem = Tephro::open("./my-vault", embedder, Config::default())?;
```

---

## 3. Context Modes & Model Function Calling

### Choosing a Context Mode

`context()` supports three modes depending on your token budget:

| Mode | What goes in the prompt | LoCoMo accuracy (`flash` / `v4-pro`) | Avg prompt tokens |
|---|---|---|---|
| `mode="full"` *(default)* | Top 5 saved facts + 10 non-overlapping chat episodes (each with ±1 neighbour chunks) | **85.0% / 85.3%** | ≈6,550 |
| `mode="compact"` | Top 10 chat excerpts only (0 LLM extraction needed) | **82.0% / 84.0%** | **≈2,670** |
| `mode="shortlist"` | Compact candidate list with IDs & probabilities + `get`/`recall` tools | **88.0% / 84.3%** | **≈500** initial *(≈5,100 w/ tools)* |

### Giving Your Model Direct Memory Tools

Expose Tephro as OpenAI-compatible function-calling tools (works with OpenAI, DeepSeek, Ollama, llama.cpp, vLLM, LM Studio):

```python
tools = mem.tools()
out = mem.handle_tool_call(name, arguments, conv=conv)
system_prompt += "\n\n" + mem.instructions
```

---

## 4. Benchmarks

### Accuracy & Speed Head-to-Head (LoCoMo, Identical Setup)

Evaluated on the same 300 stratified multi-session LoCoMo questions using the **exact same reader and judge** ([eval/mem0_locomo.py](eval/mem0_locomo.py), [eval/locomo_modes.py](eval/locomo_modes.py), [eval/results/tephro_locomo_summary.json](eval/results/tephro_locomo_summary.json)):

#### 1. Standard Head-to-Head (`deepseek-flash`)

| System | Answer accuracy | Multi-hop / Time / Open / Single | Context latency (p50) | Indexing LLM cost (10 convs) |
|---|---|---|---|---|
| **Tephro `shortlist` + tools** | **88.0%** | **72.7 / 87.3 / 66.7 / 95.7** | **0.69 ms** *(1.00 ms p95)* | 0 for chat log; ~2 min optional facts |
| **Tephro `full`** *(default)* | **85.0%** | 65.5 / 85.7 / 55.6 / 94.5 | **1.39 ms** *(3.11 ms p95)* | 0 for chat log; ~2 min optional facts |
| **Mem0** (`v2.2.1 + bge-small`) | 83.0% | 67.3 / 87.3 / 38.9 / 91.5 | 156 ms *(288 ms p95)* | 6,022 LLM saves (~8 h serial) |
| **Tephro `compact`** | **82.0%** | 63.6 / 81.0 / 33.3 / 93.9 | **0.79 ms** *(1.12 ms p95)* | **0 LLM calls** |
| **Full chat dump** (21k tokens) | 78.3% | 65.5 / 63.5 / 50.0 / 91.5 | 0.00 ms *(skips search)* | 0 |
| **Keyword search** (BM25) | 68.3% | 61.8 / 31.7 / 27.8 / 89.0 | 0.09 ms *(0.16 ms p95)* | 0 |

#### 2. Frontier Reader & Judge (`deepseek-v4-pro`)

| System | Answer accuracy | Multi-hop / Time / Open / Single | Avg prompt tokens | Gain vs. Full Chat |
|---|---|---|---|---|
| **Tephro `full`** | **85.3%** | 74.5 / **84.1** / 50.0 / 93.3 | 6,553 | **+2.6 pts** *(+23.8 pts on Time)* |
| **Tephro `shortlist` + tools** | **84.3%** | 72.7 / 82.5 / 50.0 / 92.7 | 5,144 | **+1.6 pts** |
| **Tephro `compact`** *(0 LLM indexing)* | **84.0%** | 72.7 / 79.4 / 50.0 / 93.3 | **2,667** | **+1.3 pts** *(at 10× fewer tokens)* |
| **Full chat dump** (all sessions) | 82.7% | **80.0** / 60.3 / 55.6 / 95.1 | 25,478 | baseline |

*Full 1,531-question LoCoMo evidence retrieval (no LLM): **93.7%** `any@10` (**62.5%** `any@1`) on raw `recall` at **0.85 ms** p50; **96.8%** `any` / **88.4%** `all` gold episodes covered in `full` mode at **0.97 ms** p50.*

#### 3. Comparing Against Public Cloud Leaderboards (Why Full-Context Baselines Differ)

Published LoCoMo blog posts use different LLM readers and judge rubrics (for example, GPT-4o-mini judges grade Full-Context around `~87.5%`, whereas DeepSeek judges grade the same Full-Context transcripts at `78.3%–82.7%`). Comparing **gain over each benchmark's own Full-Context baseline** puts systems on common ground:

| System | Architecture | Reported Accuracy | Own Full-Context Baseline | Gain vs. Full-Context |
|---|---|---|---|---|
| **Tephro (`shortlist` + tools / `full`)** | **In-process local Rust CPU engine** | **88.0% / 85.0%** | 78.3% | **+9.7 / +6.7 pts** |
| **OctaMem** *(vendor report)* | Cloud LLM insight & temporal pipeline | 93.5% | ~87.5% | ~+6.0 pts |
| **Mem0** *(our identical run)* | Hybrid vector + LLM extraction platform | 83.0% | 78.3% | +4.7 pts |
| **Backboard** *(vendor report)* | Managed cloud message-memory API | 90.1% | ~87.5% | ~+2.6 pts |
| **Memori** *(vendor report)* | Cloud LLM semantic-triple pipeline | 87.0% | 87.5% | −0.5 pts |

---

### LongMemEval-S (ICLR 2025 — 115k-Token Histories, 0 LLM Indexing Calls)

Evaluated across **all 500 questions** of `LongMemEval_S` (`23,867` sessions / `246,738` turns / ~`57M` tokens total) using the official task-specific judge prompts from `xiaowu0162/LongMemEval` ([eval/longmemeval.py](eval/longmemeval.py), [eval/results/longmemeval_summary.json](eval/results/longmemeval_summary.json)):

* **Zero-LLM CPU Ingestion:** Indexes and retrieves across all 500 histories (~57M tokens) on CPU in **8.16 seconds total** (`99.9 ms` p50 per 48-session / 115k-token history, **0 LLM calls**, **$0 indexing cost**).
* **Pure Session Retrieval (0 LLM calls):** **95.3%** `Recall@10` (**94.3%** `Recall@5`, **85.3%** `Recall@1`), `4.67 ms` p50 context assembly.

| Mode & Model | Overall / Macro Avg | Knowledge Update | Abstention (`_abs`) | Single (Asst / User) | Temporal / Multi-Session | Context p50 |
|---|---|---|---|---|---|---|
| **Tephro `full` (`deepseek-flash`)** | **84.2% / 86.3%** | **94.4%** | 90.0% | **100% / 98.4%** | **79.5% / 68.6%** | **4.67 ms** |
| **Tephro `full` (`deepseek-v4-pro`)** | 82.0% / 82.0% | 90.3% | **93.3%** | **100%** / 95.3% | 78.7% / 67.8% | **4.83 ms** |
| **Tephro `shortlist` + tools (`flash`)** | 77.8% / 82.8% | 76.4% | **93.3%** | 98.2% / 96.9% | 78.0% / 50.4% | **2.31 ms** |

#### Comparison Against Published LongMemEval-S Baselines

| System | Architecture | Overall Accuracy | Indexing LLM Cost (500 Histories / ~57M Tokens) |
|---|---|---|---|
| **Tephro `full`** | **In-process local Rust CPU engine** | **84.2%** *(86.3% macro)* | **0 LLM calls (8.16 s total on CPU)** |
| **Mem0** *(audited / vendor max)* | Cloud/hybrid vector + entity extraction | 66.4% *(audited)* / 93.4% *(vendor)* | Tens of thousands of LLM extraction calls |
| **Zep (Graphiti)** *(published)* | Temporal knowledge graph + vector DB | 63.8%–71.2% | Per-session LLM graph extraction calls |
| **GPT-4o Full-Context** *(published)* | Raw 115k-token context window | ~60.2% | 0 (115k prompt tokens per question) |

---

### Obsidian Vault & Contradiction Detection Benchmarks

* **Obsidian Help Vault ([eval/obsidian_eval.py](eval/obsidian_eval.py), [eval/results/obsidian_summary.json](eval/results/obsidian_summary.json)):** Across 80 casual everyday user questions (written without copying note titles), Obsidian mode reaches **86.3%** `R@10` (**80.0%** `R@5`, `1.84 ms` p50 search), returning resolved bidirectional `[[wikilinks]]` on **100%** of top hits and vault-relative `attachments` on **42%**.
* **Contradiction & Correction Detection ([eval/similar_eval.py](eval/similar_eval.py), [eval/results/similar_summary.json](eval/results/similar_summary.json)):** Across 40 `{fact, correction, update, unrelated}` test sets over `tephro-mcp`, mean-centered cosine similarity catches **95.0%** of user corrections at `0.60` with **0.0%** false-flagging of the target fact on unrelated notes (`4.02 ms` p50 `remember` over stdio MCP).

### CPU Scaling Ladder (`potion-base-8M`, Pure CPU, No GPU)

| Vault Size | Recall p50 | Vector Memory | Quantization |
|---|---|---|---|
| **1,000 memories** | **0.27 ms** | 1.4 MB | `f32` exact |
| **10,000 memories** | **0.91 ms** | 10.6 MB | `f32` exact |
| **100,000 memories** | **3.8 ms** | 25.7 MB | mean-centered `int8` SIMD |
| **1,000,000 memories** *(linear SIMD projection)* | **~35 ms** | ~256 MB | mean-centered `int8` SIMD |

*(For context, managed cloud/graph platforms such as Mem0, Zep, and Letta typically report `155 ms – 1,400+ ms` retrieval latency plus external DB/LLM overhead because they operate as full platform services rather than an embedded retrieval core.)*

---

## 5. Building, Models & Repository Layout

### Local research branch

For in-memory lexical search, use `tephro::search` or depend on the same source
through `tephro-lexical = { path = "minimal" }` from a local checkout. The latter
builds with the Rust standard library alone. Use one index per trust boundary.
The host supplies a collection and optional witness. Scores count distinct
matching words, with stable ID ties. A candidate cap can truncate the search.
The returned ranges are half-open UTF-8 byte offsets into the original text.

```bash
cargo test --manifest-path minimal/Cargo.toml --release
cargo run --release --no-default-features --example folder -- docs retrieval
cargo run --release --no-default-features --example witness
```

The folder example builds a fresh snapshot of a trusted directory, skips symlinks,
hidden and ignored entries, and reads at most 1 MiB of UTF-8 text per file plus
one byte for overflow detection. Its revision is local to that invocation.
The witness example returns only event IDs known to the selected NPC.

For an offline LoCoMo replay, build the local Python bindings as below, install
`tokenizers` in the same environment and provide `datasets/locomo/locomo10.json`
and `models/potion-base-8M`. Choose a new output directory for each run.

```bash
python eval/locomo_modes.py --replay --count-tokens --qa 300 --modes compact packed full shortlist full_chat --out target/replay-300
```

Use `--qa 0` for all category 1–4 questions with evidence. Replay indexes
transcripts in RAM, records IDs and offsets, and never invokes an extraction
model, reader, judge or tools. Shortlist coverage counts complete turns visible
before tools. The experimental `packed` arm reuses compact's ranked pool and
limits the rendered block by both UTF-8 bytes and local tokenizer counts.
Add `--group-dates` to share a date across adjacent turns in the same session.
These counts differ from provider billing tokens. See [the research notes](docs/TRAINING.md)
for limitations. The optional Cargo feature `simd` enables runtime selection
of an AVX2 integer kernel on supported x86-64 hosts.

### Smaller transcript prompts

Use `mode="lean"` to return the same ranked transcript bodies as compact,
with a timestamp in place of each generated chat title when its opener
already appears in the body. Custom titles are retained when the pattern
doesn't match. As in compact, saved facts and adjacent chunks are disabled.
The `chunks` argument sets the maximum number of excerpts.

```python
from tephro import Memory

with Memory("vault", model="models/potion-base-8M", watch=False) as mem:
    ctx = mem.context("current", [("user", "When did we book the trip?")],
                      mode="lean", chunks=10)
```

For a separate deployment, set `config={"max_candidates": 24, "maxsim_depth": 40}`
when opening memory to limit the number of records passed to the static
token scorer. This affects all searches on that instance. A zero depth keeps
the stock policy. The cap cannot reduce the pool below `max_candidates`.
For repeated comparisons, use the same local build, dataset and model.

```bash
maturin develop --manifest-path python/Cargo.toml --release --features tephro/simd
python eval/locomo_modes.py --replay --count-tokens --qa 0 --modes lean --lean-chunks 16 --max-candidates 24 --maxsim-depth 40 --out target/lean-16
```

See the [paired measurements](docs/TRAINING.md#11-stock-and-lab-comparison)
before choosing how many excerpts to send to a reader.

### Adaptive transcript experiment

The opt-in `adaptive` mode selects a fraction of eligible ranked excerpts
based on the leading score. Use an explicit upper bound via `chunks`.
Large budgets can return nearly the entire conversation. Check the
[coverage and QA results](docs/TRAINING.md#12-adaptive-transcript-retrieval)
before using this setting for an answer model.

```python
with Memory("vault", model="models/potion-base-8M", watch=False,
            config={"scan_k": 256, "max_candidates": 128}) as mem:
    ctx = mem.context("current", [("user", "Which trips did we plan?")],
                      mode="adaptive", chunks=128)
```

Reproduce the offline measurement in a fresh directory with the local
extension and tokenizer installed.

```bash
python eval/locomo_modes.py --replay --count-tokens --qa 0 --modes adaptive --lean-chunks 128 --max-candidates 128 --scan-k 256 --out target/lo-adaptive
```

### Focused transcript experiment

For the original Adaptive prompt at lower local latency, set
`mode="adaptive_lite"` with the configuration above. It preserves
`ctx.block` and `ctx.excerpts` and leaves `ctx.items` empty.
Use `adaptive` if you consume the individual passage objects.

To try a different prompt, use `mode="focused"` and
`chunks=128`. This mode returns a reader block and ranked source IDs
in `ctx.excerpts`. It leaves `ctx.items` empty to avoid copying the
passage text twice. The closest matches appear last in the block.
English question cues adjust the budget for dates and lists.
See the [paired results](docs/TRAINING.md#13-focused-transcript-retrieval)
for latency and coverage.

### Aggregating conversation history

Set `mode="aggregate"` with the Adaptive configuration above to group
excerpts by conversation and UTC day, then read each group in time order.
The block includes a short index of discussion dates for repeated query
terms. English list and count questions get a wider budget and chronological
groups. The reader still decides which mentions describe the same event.
Source IDs stay in retrieval order in `ctx.excerpts`, and `ctx.items`
is empty. No model calls are needed to assemble the block.

Use `mode="aggregate_auto"` to apply aggregation only to likely list
and count requests. Other questions use Adaptive Lite. Both modes are
experimental and leave the default unchanged.

See the [LoCoMo comparison](docs/TRAINING.md#14-aggregating-conversation-history).
For offline replay use `--modes aggregate` and a fresh output directory
with the Adaptive command above.

### Single-pass answers (Python)

For English questions, build a reader prompt from an existing context.
Tephro picks guidance for the requested answer type and can calculate
calendar references for time questions. Prompt construction runs locally.

```python
question = "In which country did we meet?"
with Memory("vault", model="models/potion-base-8M", watch=False,
            config={"scan_k": 256, "max_candidates": 128}) as mem:
    ctx = mem.context("current", [("user", question)], mode="aggregate_auto", chunks=128)
    prompt = ctx.answer_prompt(question)
```

Send the resulting prompt as user content to your reader. The default
asks it to flag uncertainty. The [LoCoMo answer test](docs/TRAINING.md#15-single-pass-answer-reasoning)
uses `allow_guess=True` to match the benchmark's best-guess setting.

### Standard builds

```bash
# Portable release binaries (add RUSTFLAGS="-C target-cpu=native" for maximum local SIMD speed):
cargo build --release --no-default-features --bins

# Run the Rust unit and integration test suite:
cargo test --release --no-default-features

# Build and test Python bindings:
cd python && maturin develop --release && cd ..
pytest python/tests

# Run JS/TS SDK tests:
node --test sdk/js/test.mjs
```

### Supported Embedding Models (`--model <dir>`)

| Model | Kind | Notes |
|---|---|---|
| `minishlab/potion-base-8M` | Model2Vec (`WordPiece`, 256-d) | **Default**; auto-downloaded in Python (~30 MB); microseconds/query |
| `minishlab/potion-multilingual-128M` | Model2Vec (`Unigram`, 256-d) | 100+ languages in pure Rust; microseconds/query |
| `BAAI/bge-small-en-v1.5` / `all-MiniLM-L6-v2` | BERT (`candle`, 384-d) | Optional `transformer` Cargo feature (~45–95 ms/passage on CPU) |

### Repository Layout

| Path | Contents |
|---|---|
| [src/memory/](src/memory/mod.rs) | Core engine (`mod.rs`), types (`types.rs`), sync & compaction (`sync.rs`), chat logs (`chat.rs`), learning & ACT-R (`learn.rs`) |
| [src/embed.rs](src/embed.rs), [src/bert.rs](src/bert.rs) | Pure-Rust `WordPiece` + Viterbi `Unigram` static embedders, `int8` MaxSim, optional BERT |
| [src/index.rs](src/index.rs), [src/bm25.rs](src/bm25.rs), [src/text.rs](src/text.rs) | Mean-centered `f32`/`int8` SIMD vector scan, dual-stem Block-Max WAND BM25, typo fallback |
| [src/decision.rs](src/decision.rs) | Decoupled 14-feature listwise `NONE` softmax, bootstrap CI gate, split-conformal calibration |
| [src/store.rs](src/store.rs), [src/reclog.rs](src/reclog.rs) | MFT-inspired scrubbable append-only logs, lineage-aware `forget`, OS vault lock |
| [src/api.rs](src/api.rs), [src/import.rs](src/import.rs) | Unified JSON API, Temporal NMS context builder, universal idempotent importer |
| [src/bin/](src/bin/) | `tephro` CLI, `tephro-server` (HTTP), `tephro-mcp` (stdio MCP) |
| [python/](python/), [sdk/js/](sdk/js/) | Thread-safe GIL-releasing PyO3 package (`tephro`) & zero-dependency JS/TS SDK and `npx` launcher (`tephro` on npm) |
| [docs/](docs/), [eval/](eval/) | Design history (`CONCEPT.md`, `ARCHITECTURE.md`, `MODULE.md`, `TRAINING.md`) & benchmark harnesses |

---

## 6. License & Attribution

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

**Copyright 2026 spiffelight.** You are free to use, modify, distribute, and build commercial or open-source software with Tephro. However, **all copies, redistributions, derivative works, and forks must preserve the [NOTICE](NOTICE) file and give clear attribution to `spiffelight` as the original author** (Apache-2.0 §§ 4(c)–4(d)).

---

## How Tephro *Actually* Works: A Short Lecture

How does a pure-Rust engine with **no GPU**, **no neural network at query time**, and **no external vector database** beat dumping an entire 21,000-token conversation into an LLM while running in under a millisecond?

The answer is that **long-term memory is not a single vector search problem**. A single dense embedding blurs names, dates, speakers, and exact phrases into one blurry average. Tephro instead combines **six lightweight, well-understood ideas from information retrieval, cognitive science, and statistics** into one tightly fused CPU pass.

### 1. Why Querying Takes Microseconds: Static Subword Lookup Instead of a Transformer

Running a BERT-class transformer on CPU takes ~30–90 ms per text because of self-attention layers. Tephro instead uses distilled **Model2Vec** static embeddings (`WordPiece` for English, or Viterbi `Unigram` SentencePiece for 100+ languages) implemented directly in pure Rust ([src/embed.rs](src/embed.rs)).

Embedding a query becomes an $O(\text{tokens})$ table lookup and vector mean — taking **~15 microseconds**. That leaves almost the entire millisecond budget free for sharper lexical, structural, and late-interaction signals.

```mermaid
flowchart LR
    Q["Query / Turn"] --> T["Normalize + Clitic/Hyphen Split + Dual Stem"]
    Q --> E["Static Subword Lookup (~15 us)"]
    Q --> TP["Relative Time Parser"]
    Q --> AC["Aho-Corasick Aliases"]

    T --> BM["Block-Max WAND BM25\n(exact + ~stem + guarded Damerau-1 typo)"]
    E --> VS["Mean-Centered SIMD Scan\n(f32 < 20k, int8 >= 20k)"]
    BM --> POOL["Top-K Candidate Pool"]
    VS --> POOL
    TP --> POOL
    AC --> POOL

    POOL --> MS["Static ColBERT int8 MaxSim\n+ Speaker-Scoped Attribution"]
    POOL --> GR["2-Hop Hub-Damped\nObsidian Link Spreading"]
    POOL --> ACT["ACT-R Power-Law\nUsage Activation"]

    MS --> DEC["14-Feature Listwise Softmax vs. NONE\n+ Split-Conformal Calibration"]
    GR --> DEC
    ACT --> DEC
    DEC --> NMS["1D Temporal NMS\n(±1 Neighbour Episodes)"]
    NMS --> OUT["Compact Prompt Block"]
```

### 2. Multi-Channel First Stage + Guarded Typo Recovery

In one pass, every note competes across orthogonal signals:
* **Dual-Stem Block-Max WAND BM25 ([src/bm25.rs](src/bm25.rs), [src/text.rs](src/text.rs)):** Every word is indexed both verbatim (`weight = 1.0`) and as a morphological `~stem` (`weight = 0.78`), with clitic/possessive stripping (`Caroline's → caroline`), hyphen-compound joining (`de-stress ↔ destress`), and question-scaffolding downweighting (`what/did/about` carry less weight than content nouns).
* **6-Gate Guarded Typo Fallback:** If an out-of-vocabulary query token (≥ 5 chars) has zero BM25 postings, Tephro checks for a **unique** Damerau-Levenshtein distance-1 match sharing the same first letter (`Carline → Caroline`) before falling back — catching real user name typos without causing false dictionary collisions.
* **ACT-R Usage Activation & 2-Hop Link Spreading ([src/memory/learn.rs](src/memory/learn.rs), [src/memory/mod.rs](src/memory/mod.rs)):** Recently and frequently recalled memories receive a bounded cognitive base-level boost modeled on Anderson's ACT-R power law ($B_i = \ln \sum t_j^{-d}$). In Obsidian vaults, outgoing `[[wikilinks]]` and incoming backlinks propagate activation across 2 hops damped by $1 / \sqrt{\text{degree}}$ so high-degree index/MOC notes never hijack retrieval.

### 3. Static ColBERT `int8` MaxSim & Speaker-Scoped Attribution

A single averaged sentence vector loses track of *who* said *what* inside a multi-turn dialogue chunk. Over the first-stage candidate pool, Tephro runs **late interaction (MaxSim)** — comparing each query subword against every document subword using a precomputed `int8` unit-normalized vocabulary table (`7.5 MB` in L3 cache) and 16-lane integer SIMD.

When a query names a single conversation speaker (e.g., *"What did Melanie paint?"*), Tephro partitions the candidate chunk's pre-tokenized IDs by speaker (`NoteTokens { all, by_speaker }`) and computes **speaker-scoped MaxSim** in the same SIMD loop with **zero extra dot products** — ensuring an utterance spoken *by* Melanie outranks a turn where someone else merely mentioned her.

### 4. Mean-Centered `int8` Compression & Scrubbable Storage

Once a vault exceeds `20,000` passages, Tephro quantizes stored passage vectors from `f32` to `int8` **centered around the corpus mean** with per-dimension scales ([src/index.rs](src/index.rs)). Subtracting the mean removes the shared "anisotropic cone" common to all embeddings (improving discrimination) while cutting vector RAM by **4×** (`25.7 MB` at `100k` passages) so exact linear scans remain memory-bandwidth-bound on CPU.

```mermaid
flowchart TD
    subgraph RAM ["In-Memory Index (Zero DB Daemon)"]
        V["Vectors: f32 (<20k) -> Mean-Centered int8 (>=20k)\n4x smaller · 16-lane SIMD exact scan"]
        B["Generation-Stamped Block-Max BM25\n(exact + ~stem postings)"]
        L["Explicit NoteLifecycle Table\n(Active | Contradicted | Superseded | Deleted)"]
    end

    subgraph DISK ["Local Folder (Source of Truth)"]
        MD["Readable .md Notes + YAML Frontmatter"]
        SL[".tephro/snapshot.log\n(Sequential MFT-style file cache)"]
        IL[".tephro/index.log\n(Pre-tokenized vector cache)"]
    end

    MD <--> SL
    SL --> RAM
    IL --> RAM
    L -- "forget(): zero-fill bytes in place" --> SL
    L -- "forget(): zero-fill bytes in place" --> IL
    L -- "compact(): reclaim tombstones without re-embedding" --> RAM
```

### 5. Explicit State Machines & Decoupled Calibration

Following Nam Suh's Axiomatic Design principle of keeping functional requirements uncoupled, each retrieval signal — dense cosine, z-score, BM25, aliases, temporal/session proximity, `maxsim_rel`, and `speaker_rel` — occupies its own independent column in a **14-feature listwise softmax** competing directly against an explicit `NONE` abstention option ([src/decision.rs](src/decision.rs)). Running `tephro refit` tunes per-vault weights under a bootstrap confidence gate and computes a **split-conformal nonconformity quantile** for finite-sample abstention calibration without distorting cosine scores.

Every memory follows an explicit lifecycle state machine ([src/note.rs](src/note.rs)) so superseded facts, contradicted slots, and scrubbed tombstones can never leak stale metadata back into recall:

```mermaid
stateDiagram-v2
    [*] --> Active : remember() / sync()
    Active --> Superseded : slot update (newer fact replaces older)
    Active --> Contradicted : conflicting slot marked
    Active --> Deleted : forget() — scrub files, logs, aliases & caches
    Superseded --> Deleted : forget()
    Contradicted --> Deleted : forget()
    Deleted --> [*] : compact() reclaims slot in RAM
```

### 6. Temporal Non-Maximum Suppression (NMS)

When assembling `mode="full"` context blocks, each retrieved chat chunk pulls in its `±1` neighbouring transcript chunks so multi-turn replies stay intact. Without deduplication, two adjacent top-ranked hits waste two slots on overlapping windows. Tephro applies **1D Temporal NMS** ([src/api.rs](src/api.rs)) — skipping any lower-ranked seed already covered by a higher-ranked episode's `±1` window — ensuring every context slot captures a distinct conversation episode.

---

### References

1. **Model2Vec (Static Subword Distillation):** MinishLab, *Model2Vec: Fast State-of-the-Art Static Embeddings*, 2024 — [github.com/MinishLab/model2vec](https://github.com/MinishLab/model2vec)
2. **BM25 & Block-Max WAND:** S. Robertson & H. Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in Information Retrieval (2009); S. Ding & T. Suel, *Faster Top-k Document Retrieval Using Block-Max Indexes*, SIGIR (2011).
3. **Late Interaction (ColBERT MaxSim):** O. Khattab & M. Zaharia, *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT*, SIGIR (2020) — [arXiv:2004.12832](https://arxiv.org/abs/2004.12832)
4. **ACT-R Base-Level Memory Activation:** J. R. Anderson & L. J. Schooler, *Reflections of the Environment in Memory*, Psychological Science (1991).
5. **Spreading Activation in Semantic Networks:** A. M. Collins & E. F. Loftus, *A Spreading-Activation Theory of Semantic Processing*, Psychological Review (1975).
6. **Split-Conformal Prediction:** J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani & L. Wasserman, *Distribution-Free Predictive Inference for Regression*, JASA (2018); A. Angelopoulos & S. Bates, *Conformal Prediction: A Gentle Introduction* — [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
7. **Edit Distance & Multi-Pattern Matching:** F. J. Damerau, *A Technique for Computer Detection and Correction of Spelling Errors*, CACM (1964); A. V. Aho & M. J. Corasick, *Efficient String Matching*, CACM (1975).
8. **Axiomatic Design (Uncoupled Feature Matrix):** N. P. Suh, *Axiomatic Design: Advances and Applications*, Oxford University Press (2001).
9. **LoCoMo Long-Term Memory Benchmark:** A. Maharana et al., *Evaluating Very Long-Term Conversational Memory of LLM Agents*, ACL (2024) — [arXiv:2402.17753](https://arxiv.org/abs/2402.17753)
10. **LongMemEval Benchmark:** D. Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory*, ICLR (2025) — [arXiv:2410.10813](https://arxiv.org/abs/2410.10813)
