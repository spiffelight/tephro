# Tephro

Search notes and chat history on your own computer. Tephro combines
keyword and meaning-based search without a GPU or a hosted database.
You decide which results, if any, go to a language model.

## Which Tephro fits your app?

| Version | Best for | Evidence found | Median search |
|---|---|---:|---:|
| [Tephro](https://github.com/spiffelight/tephro/tree/main) | Fast lookup in notes and chats | 83.46% | **0.665 ms** |
| [Tephro Lab](https://github.com/spiffelight/tephro/tree/codex/tephro-lab) | Large collections and searches by speaker | 94.60% | 0.770 ms |
| [Tephro Cortex](https://github.com/spiffelight/tephro/tree/codex/tephro-cortex) | Connecting people, dates and events across chats | **98.11%** | 0.918 ms |
| Tephro Synapse (local prototype) | Tracking how facts change over time | **98.11%** | 0.925 ms |

**Why choose Cortex?** Even with the same 50-result cutoff, it found
support for 215 more questions than Tephro. Its full search took about
a quarter of a millisecond longer at the median. Choose Tephro for straightforward
lookups and Cortex when missing a detail could change the answer.

All four searched locally on CPU. On 1,536 LoCoMo questions, a hit means
the returned messages included at least one labeled source. The clock
stopped when the app received the results. Answer generation comes later.

<details>
<summary>Search quality, memory and disk use</summary>

| Version | First 10 | First 50 | All sources found | 95% returned within | Added RAM | Model + engine |
|---|---:|---:|---:|---:|---:|---:|
| Tephro | 73.50% | 83.46% | 70.38% | 0.972 ms | 47.1 MiB | 33.7 MiB |
| Tephro Lab | 83.79% | 94.60% | 85.16% | 1.179 ms | 52.4 MiB | 34.2 MiB |
| Tephro Cortex | 86.20% | 97.46% | 89.39% | 1.338 ms | 52.6 MiB | 34.3 MiB |
| Tephro Synapse | 86.20% | 97.46% | 89.39% | 1.364 ms | 53.9 MiB | 34.3 MiB |

First 10 and First 50 count questions with at least one source in that
many results. All sources found uses the entire response. The longest
responses contained 48, 50, 96 and 96 messages respectively. The returned
speaker names and text averaged 1,754, 2,178, 2,498 and 2,498 tokens
using `cl100k_base`. Apps can send a smaller selection to a reader.

We indexed 5,882 messages across ten conversations, one conversation
at a time. We measured three serial passes on Windows with four CPU
worker threads, using the median of each pass statistic. Tephro used
`recall(k=50)`, Lab used the speaker profile and Cortex and Synapse
used `cortex_context` with usage tracking off. Synapse also held its
history index. These are development results on familiar conversations.

RAM is the largest sampled increase in process working set after loading
the test data. Whole-process peaks were about 112–113 MiB including
Python and the test harness. Disk figures count the Windows native
library and embedding model files. They exclude Python, saved user data
and any answer model.

</details>

<details>
<summary>Ten other memory systems · search time and resource use</summary>

Search times are medians unless marked otherwise. The first five come
from LoCoMo runs. The next four use separate tests. Hardware, network
calls and workloads vary. Answers and average input tokens come from
OmniMemEval. They measure a different task from finding a source.

| System | Search to results | Resource or setup | Answers | Tokens |
|---|---:|---|---:|---:|
| [CPersona](https://github.com/Cloto-dev/CPersona/blob/master/benchmarks/measurements/results-omnimemeval-2_6_11.md) | 72.7 ms | Pro mode, [BGE-M3](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/cpersona.md) | 84.03% | 4,441 |
| [Counterparts](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-runs-2026-12) | 211.2 ms | [About 30 MB model](https://counterparts.ai/guides/local-ai-memory/), SQLite | 90.97% | 3,868 |
| [Maasv](https://github.com/maasv-ai/omnimemeval-results/blob/main/locomo-20261031-r2/results/maasv-maasv_v0448_locomo_r2/exp_report.md) | 237.0 ms | Self-hosted, [no LLM in memory service](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/maasv.md) | 87.73% | 1,551 |
| [ThreadAtlas](https://github.com/jhffmn82/threadatlas/blob/main/omnimemeval/baseline/locomo/results/locomo/threadatlas-base-full/exp_report.md) | 498.8 ms | CPU, [BGE-small](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/threadatlas.md) | 88.90% | 6,213 |
| [cachly](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-locomo-results-20261030) | 1,470.2 ms | [Valkey, BGE-M3 and remote reranking](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/cachly.md) | 90.71% | 6,673 |
| [Cognee](https://www.cognee.ai/ai-memory-retrieval-latency-at-scale) | ~10 ms | Small lexical search, 15 results | 83.48% | 32,532 |
| [Hindsight Memlake](https://hindsight.ai/oss/blog/2026/10/13/memlake) | 71 ms | Engine only, 3 million memories | 81.99% | 24,683 |
| [MemOS](https://arxiv.org/pdf/2507.03724v4#page=27) | 440.5 ms mean | LoCoMo API test, 10 queries/s | 90.65% | 2,539 |
| [EverOS](https://github.com/EverMind-AI/EverOS/blob/main/benchmarks/throughput.md) | 720 ms | 595 MB peak, hybrid, 16 queries/s, simulated providers | 82.75% | 8,559 |
| [AI-Memory-Book](https://github.com/Afloat16/AI-Memory-Book/blob/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/locomo/PIPELINE.md) | Time unpublished | CPU, SQLite, up to 48,905 bytes of input | 92.14% | 11,060 |

The [OmniMemEval top ten](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/benchmark_results/locomo.md)
supplied the comparison set and lists answer scores and prompt tokens.
We calculated cachly’s median from 1,540 successful search records.
For scale, standard model files are [2.27 GB for BGE-M3](https://huggingface.co/BAAI/bge-m3/tree/main)
and [133 MB for BGE-small](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/main).
Deployed formats can differ. The [Hindsight full API recommends 2 GB RAM](https://hindsight.ai/oss/developer/installation)
for a separate deployment from the Memlake timing.

</details>

## Other Tephro tests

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

The [million-passage experiment](https://github.com/spiffelight/tephro/blob/codex/tephro-lab/docs/TRAINING.md#18-real-web-passages)
tested Tephro with warm serial queries. Tephro Lab’s documents profile
found 149 hits on the same development panel in 0.508 ms median. On a
separate 35-query graded test, Tephro found 22 hits and Tephro Lab found 19.
Check the tradeoff on your own data.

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
