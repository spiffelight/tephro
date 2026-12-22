# Tephro

Search notes and chat history on your own computer. Tephro combines
keyword and meaning-based search without a GPU or a hosted database.
You decide which results, if any, go to a language model.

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

## Other Tephro tests

The latest [stock optimization](docs/TRAINING.md#stock-search-optimization)
cut median search time **7.5%** in a separate paired run (0.776 → 0.718 ms).
The table above keeps the original four-edition measurements together.
All 300 answer prompts stayed identical.

| Workload | Result | Median local time |
|---|---:|---:|
| LoCoMo recall, 1,531 questions | At least one labeled chunk in the first ten on 93.7% | 0.85 ms |
| LoCoMo full context, same questions | All labeled chunks in 88.4% of contexts | 0.97 ms |
| LongMemEval-S, 500 histories | At least one relevant session in the first ten on 95.3% | 17.37 ms |
| MS MARCO, one million passages, 472 queries | 140 queries with a labeled hit in the first ten | 24.359 ms |

These older LoCoMo tests searched groups of messages, so their results
differ from the message-level test above. See the archived
[LoCoMo](eval/results/tephro_locomo_summary.json) and
[LongMemEval-S](eval/results/longmemeval_summary.json) reports.
On a separate 300-question LoCoMo sample, DeepSeek Flash with shortlist
and tools scored **88.0% answer accuracy**. Reader and judge inference
are outside the retrieval timings.

## Get started

Install the Python package with `pip install tephro` (Python 3.9+).
The first run can download the embedding model. Pass `model="/path/to/model"`
to use a local copy.

```python
from tephro import Memory

with Memory("my-vault", user_name="Sam", assistant_name="Nova") as db:
    db.remember("Trip", "Sam booked a train to Lund.")
    print(db.recall("Where is Sam going?"))
```

For chat, call `context` before generating a reply and `after_turn` after
the reply. Use `full` for facts and nearby messages, `compact` for shorter
excerpts or `shortlist` when the reader can request more detail.

For imported chats, save one message per note in conversation order.
Use the speaker as the title and a unique slot for each message.
The [stock benchmark](docs/TRAINING.md#10-stock-dialogue-retrieval) used
this format so a search can find a short reply through the question before it.

```python
with Memory(user_name="Sam", assistant_name="Nova") as db:
    for position, (speaker, text) in enumerate([
        ("Sam", "What did you name your telescope?"), ("Nova", "Orion")
    ], 1):
        turn = f"dialogue/astronomy/{position}"
        db.remember(speaker, text, about_turn=turn, created="2024-06-02T12:00:00+00:00",
                    slot={"subject": "turn", "attribute": turn, "value": "message"})
    print(db.recall("What is Nova's telescope called?"))
```

| Integration | Starting point |
|---|---|
| Python | [Chat example](examples/companion.py) and [API](python/pysrc/tephro/__init__.py) |
| JavaScript and HTTP | [SDK](sdk/js/README.md) and [client example](examples/http_client.js) |
| MCP | `npx -y tephro mcp /path/to/vault` |
| Obsidian | Point `Memory` at a vault containing `.obsidian/` |
| Import | `tephro import ./my-vault /path/to/chatgpt-export.zip` |
| Rust | `cargo add tephro` or [build from source](Cargo.toml) |

Use one owning process per vault. To share a vault across clients, run
`tephro-server ./my-vault --port 7701` and connect over HTTP.

## License

Tephro was created by [spiffelight](https://github.com/spiffelight).
Copyright 2026 spiffelight. Licensed under [Apache 2.0](LICENSE).
Keep the [NOTICE](NOTICE) and original author attribution with redistributions.
