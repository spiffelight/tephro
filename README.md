# Tephro Reflex

Tephro Reflex was previously called Tephro Lab. Choose how to search for each request. Use the documents setting for
large text collections and the speaker setting to find who said what.
For exact product IDs, use your database’s primary key lookup.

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

The optional [ConversationReader](docs/TRAINING.md#conversation-reader) scored
**251/300 (83.67%)** with one local read. Retrying 9 explicit
abstentions raised that to **252/300 (84.00%)** on the same LoCoMo
development sample. These scores use a local model judge. The table above includes these retries.

#### Formatting excerpts without a conversation index

With `reader_prompt` and optional wider lists,
Reflex went from 236 to **248 of 300** model-judged LoCoMo answers
(82.67%). This [development test](docs/TRAINING.md#26-reading-dated-messages)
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
The default uses calendar hints. With 32 messages, it scored 246/300
(82.00%). For wider lists, cap ranked messages at
`tephro.reader_limit(question)` before sorting and pass `wide=True` to
`reader_prompt`. The cap applies in your code, before formatting.

## Searching one million passages

For manuals or catalogs where a phrase like “green tea” carries meaning,
try `memory.recall("green tea", profile="documents", features={"passage_focus": 1})`.
It gives a small boost to intact phrases and words in the first 12 words
of a matching passage. Keep it off for broad or ambiguous lookups.

| Current Reflex | Median | p95 | First / 472 | Hits / 472 | Graded hits / 35 | Graded nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Documents | 0.503 ms | 1.559 ms | 36 | 149 | 19 | 0.4114 |
| Documents with passage focus | 0.537 ms | 1.603 ms | 39 | 154 | 18 | 0.4125 |

[Paired measurements](docs/TRAINING.md#passage-focus) used the same loaded
index. Both modes stayed below 1 ms at the median. Slower searches exceeded it.

### Earlier comparison

Warm serial recall over the first million MS MARCO passages, with a
top-ten cutoff. The 472-query development panel includes original queries,
typos, paraphrases and ambiguous variants. The graded test contains 35
separate queries. Latencies are for the development panel.

| Profile | Median | p95 | Hits / 472 | Graded hits / 35 | Graded nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Tephro | 24.359 ms | 39.478 ms | 140 | 22 | 0.4263 |
| Documents | 0.508 ms | 1.397 ms | 149 | 19 | 0.4114 |
| Documents with 24 candidates reranked | 0.915 ms | 1.882 ms | 154 | 19 | 0.4339 |
| Documents with 64 candidates reranked | 1.346 ms | 2.490 ms | 155 | 20 | 0.4421 |

Hits count queries with a labeled passage in the first ten. nDCG also
rewards highly relevant results near the top. The reranking comparisons
are exploratory. The documents profile saved time and recorded three
fewer graded hits than Tephro. See the [experiment and limits](docs/TRAINING.md#18-real-web-passages).

On LoCoMo, the [speaker profile](docs/TRAINING.md#25-speaker-aware-evidence)
returned at least one labeled turn for **1,449/1,536** questions and
all labeled turns for **1,305/1,536**. Median context time was 0.697 ms,
with p95 of 0.975 ms. Limiting the context to ten turns reduced those
counts to 1,276 and 1,072.

In a separate [300-question development run](docs/TRAINING.md#15-single-pass-answer-reasoning),
DeepSeek Flash answered and judged the reasoning prompts, accepting
273/300 answers (91.0%). This score uses a different reader and protocol
from Cortex's local exact-match evaluation.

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

<details>
<summary>Lexical index, transcript experiments and answer prompts</summary>

### Local keyword search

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
the default policy. The cap cannot reduce the pool below `max_candidates`.
For repeated comparisons, use the same local build, dataset and model.

```bash
maturin develop --manifest-path python/Cargo.toml --release --features tephro/simd
python eval/locomo_modes.py --replay --count-tokens --qa 0 --modes lean --lean-chunks 16 --max-candidates 24 --maxsim-depth 40 --out target/lean-16
```

See the [paired measurements](docs/TRAINING.md#11-stock-and-reflex-comparison)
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

</details>

## License

Tephro was created by [spiffelight](https://github.com/spiffelight).
Copyright 2026 spiffelight. Licensed under [Apache 2.0](LICENSE).
Keep the [NOTICE](NOTICE) and original author attribution with redistributions.
