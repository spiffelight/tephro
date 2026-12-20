# Tephro

Tephro is a local memory engine for applications that need to remember
notes and earlier conversations. It searches a vault on CPU using
keywords and embeddings. Your application decides which results to send
to a language model. This branch is the release baseline.

## LoCoMo at a glance

| Run | Answers | Local ms | Tokens |
|---|---:|---:|---:|
| Lab · Reasoning | 91.00% | 1.206 | 14,827 |
| Stock · Shortlist + tools | 88.00% | 0.690 | 5,066 |
| Cortex · Adaptive 9B | 51.04% | 0.290 | 397 |
| Synapse · Indexed 9B | 51.04% | 0.130 | 397 |
| 1 · AI-Memory-Book | 92.14% | — | 11,060 |
| 2 · Counterparts | 90.97% | — | 3,868 |
| 3 · cachly | 90.71% | — | 6,673 |
| 4 · MemOS | 90.65% | — | 2,539 |
| 5 · ThreadAtlas | 88.90% | — | 6,213 |
| 6 · Maasv | 87.73% | — | 1,551 |
| 7 · CPersona | 84.03% | — | 4,441 |
| 8 · Cognee | 83.48% | — | 32,532 |
| 9 · EverOS | 82.75% | — | 8,559 |
| 10 · Hindsight | 81.99% | — | 24,683 |

[OmniMemEval top ten](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/benchmark_results/locomo.md)
by judged answers on 1,540 questions. Readers and judges vary. A dash means timing was unavailable.
Tokens are mean reader input, a cost proxy.

Tephro runs are separate. [Stock](https://github.com/spiffelight/tephro/blob/main/eval/results/tephro_locomo_summary.json)
and [Lab](https://github.com/spiffelight/tephro/blob/codex/tephro-lab/docs/TRAINING.md#15-single-pass-answer-reasoning)
used DeepSeek Flash on 300 questions, with median local context time.
[Cortex](https://github.com/spiffelight/tephro/blob/codex/tephro-cortex/docs/TRAINING.md#38-reader-and-evidence-comparison)
and local Synapse share identical inputs for 1,536 questions, Qwen3.5-9B as reader
and judge, and median compilation times after retrieval. All timings exclude generation.

## Choose a branch

| Branch | Use it for | What changes |
|---|---|---|
| [Stock](https://github.com/spiffelight/tephro/tree/main) | Local memory in an application | The release baseline for notes, chat history and vaults |
| [Lab](https://github.com/spiffelight/tephro/tree/codex/tephro-lab) | Large collections and retrieval experiments | Workload profiles, optional acceleration and speaker-aware search |
| [Cortex](https://github.com/spiffelight/tephro/tree/codex/tephro-cortex) | Answering questions across conversations | Selects evidence, resolves relative dates and can extract short answers |

Synapse is a local prototype based on Cortex. It moves some event and date
processing to ingestion. It is not part of the published packages.

## Measurements

| Workload | Result | Median local time |
|---|---:|---:|
| LoCoMo recall, 1,531 questions | At least one labeled chunk in the first ten on 93.7% | 0.85 ms |
| LoCoMo full context, same questions | All labeled chunks in 88.4% of contexts | 0.97 ms |
| LongMemEval-S, 500 histories | At least one relevant session in the first ten on 95.3% | 17.37 ms |
| MS MARCO, one million passages, 472 queries | 140 queries with a labeled hit in the first ten | 24.359 ms |

These are retrieval measurements. The first three come from the archived
[LoCoMo](eval/results/tephro_locomo_summary.json) and
[LongMemEval-S](eval/results/longmemeval_summary.json) reports.
On a separate 300-question LoCoMo sample, DeepSeek Flash with shortlist
and tools scored **88.0% answer accuracy**. Reader and judge inference
are outside the retrieval timings.

The [million-passage experiment](https://github.com/spiffelight/tephro/blob/codex/tephro-lab/docs/TRAINING.md#18-real-web-passages)
tested stock at `710374a` with warm serial queries. Lab's documents profile
found 149 hits on the same development panel in 0.508 ms median. On a
separate 35-query graded test, stock found 22 hits and Lab found 19.
Check the tradeoff on your own data.

## Get started

Install the stock Python package with `pip install tephro` (Python 3.9+).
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
