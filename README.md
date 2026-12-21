# Tephro

Search notes and chat history on your own computer. Tephro combines
keyword and meaning-based search without a GPU or a hosted database.
You decide which results, if any, go to a language model.

## Memory search compared

**Tephro Cortex found a source for 98.11% of questions in 0.918 ms at the median.**
At the same 50-result cutoff it found evidence for 215 more questions than Tephro.
Choose Tephro for the fastest simple lookups.

Tephro versions come first, sorted by evidence found. The [ten other systems](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/benchmark_results/locomo.md) follow in order of answer accuracy. Answer scores use separate models and test protocols.

| System | Evidence % | Hits % | Search ms | Answers % | Tokens | Resources | Search setup |
|---|---:|---:|---:|---:|---:|---:|---|
| [Tephro Cortex](https://github.com/spiffelight/tephro/tree/codex/tephro-cortex) | **98.11**<br>89.39 | 86.20<br>97.46 | 0.918<br>1.338 | 51.04² | 397 | 52.6 MiB<br>34.3 MiB | Cross-chat dates and speakers. |
| Tephro Synapse | **98.11**<br>89.39 | 86.20<br>97.46 | 0.925<br>1.364 | 51.04² | 397 | 53.9 MiB<br>34.3 MiB | Cortex plus a history index. Prototype. |
| [Tephro Lab](https://github.com/spiffelight/tephro/tree/codex/tephro-lab) | 94.60<br>85.16 | 83.79<br>94.60 | 0.770<br>1.179 | 91.00¹ | 14,827 | 52.4 MiB<br>34.2 MiB | Speaker priority for large collections. |
| [Tephro](https://github.com/spiffelight/tephro/tree/main) | 83.46<br>70.38 | 73.50<br>83.46 | **0.665**<br>**0.972** | 88.00¹ | 5,066 | 47.1 MiB<br>33.7 MiB | Local keyword and vector search. |
| [AI-Memory-Book](https://github.com/Afloat16/AI-Memory-Book/blob/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/locomo/PIPELINE.md) | 98.24<br>94.14 | 7.10<br>27.15⁴ | 102.760<br>134.716ᴸ | 92.14 | 11,060 | 43.7 MiB peak RAM<br>1.24 MiB DB | SQLite. Chronological context. |
| [Counterparts](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-runs-2026-12) | 98.11<br>91.47ˢ | 97.27<br>98.11ˢ | 211.2<br>223.2 | 90.97 | 3,868 | [~30 MB model](https://counterparts.ai/guides/local-ai-memory/) | [Claude writes memories](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/counterparts.md). Copies store before search. |
| [cachly](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-locomo-results-20261030) | 89.26<br>78.26 | 59.24<br>81.71⁴ | 1,470.2<br>4,662.4 | 90.71 | 6,673 | [2.27 GB†](https://huggingface.co/BAAI/bge-m3/tree/main) | [Valkey and BGE-M3](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/cachly.md). Remote rerank of 25 hits. |
| [MemOS](https://arxiv.org/pdf/2507.03724v4#page=27) | 92.71<br>83.92⁵ | 21.22<br>47.40⁵ | 783.993<br>972.100ᴸ | 90.65 | 2,539 | 1017 MiB PSS<br>379.0 MiB store | AI writes. Neo4j and Qdrant. |
| [ThreadAtlas](https://github.com/jhffmn82/threadatlas/blob/main/omnimemeval/baseline/locomo/results/locomo/threadatlas-base-full/exp_report.md) | 88.09<br>75.33 | 69.79<br>88.02⁴ | 498.8<br>574.2 | 88.90 | 6,213 | [133 MB†](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/main) | [AI extracts facts at write time](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/threadatlas.md). CPU follows two links. |
| [Maasv](https://github.com/maasv-ai/omnimemeval-results/blob/main/locomo-20261031-r2/results/maasv-maasv_v0448_locomo_r2/exp_report.md) | 91.47<br>79.56 | 49.41<br>91.47⁴ | 237.0<br>401.8 | 87.73 | 1,551 | 11,902 B<br>peak context | [One self-hosted search](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/maasv.md). No memory-service LLM. |
| [CPersona](https://github.com/Cloto-dev/CPersona/blob/master/benchmarks/measurements/results-omnimemeval-2_6_11.md) | 75.98<br>63.54 | 40.17<br>75.52⁴ | 8.450<br>11.145ᴸ | 84.03 | 4,441 | 122.4 MiB peak RAM<br>5.63 MiB DB | Local keyword search. Answers used embeddings. |
| [Cognee](https://www.cognee.ai/ai-memory-retrieval-latency-at-scale) | 92.84<br>85.87⁴ | 30.27<br>60.74⁴ | 339.463<br>375.118ᴸ | 83.48 | 32,532 | 535 MiB PSS<br>155.1 MiB store | AI builds graph. Local context search. |
| [EverOS](https://github.com/EverMind-AI/EverOS/blob/main/benchmarks/throughput.md) | 97.72<br>94.34ˢ | 92.90<br>97.72ˢ | 101.394<br>127.756ᴸ | 82.75 | 8,559 | 755 MiB RSS<br>39.8 MiB store | AI writes. Hybrid session search. |
| [Hindsight](https://hindsight.ai/oss/blog/2026/10/13/memlake) | NR | [95.0](https://benchmarks.hindsight.ai/models)ᴾ<br>NR | [71](https://docs.hindsight.ai/enterprise/memlake/architecture/#query-latency-and-cold-starts)<br>90 p99ᴾ | 81.99 | 24,683 | [2 GB RAM / ~4.5 GB image](https://hindsight.ai/oss/developer/installation)‡ | Decision rerank. Memlake timing. |

**Evidence** shows any/all labeled messages. **Hits** shows top 10/50. ˢ Counts sessions. ⁴ Distinct messages in returned order. ⁵ Source messages attached to returned memories.

**Search** shows median/p95 before answer generation. ᴸ Our local rerun, on the Tephro PC. ᴾ Published test. Hindsight’s top 10 counts memories across 200 questions. Service RAM excludes the model host. **NR** means no verified figure.

**Answers and tokens** come from separate judged runs. ¹ DeepSeek Flash, 300 questions. ² Qwen3.5-9B, 1,536. † Model file. ‡ Deployment guidance. [Test details](https://github.com/spiffelight/tephro/blob/codex/tephro-cortex/docs/TRAINING.md#39-comparing-search-results)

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
