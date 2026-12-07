# Tephro vs Hindsight: real-data benchmark (2026-12-07)

Measured while replacing Hindsight (`hindsight_api_slim 1.0.0`) with Tephro as the memory engine in Juliette, a personal desktop AI companion. Windows 10, Python 3.11, CPU only.

## Data and questions

- **Corpus:** 769 real sources from one person's daily use: 112 Markdown notes and 657 completed chat exchanges. Private content was excluded.
- **Questions:** 30 paraphrased known-item questions ("find that thing I said about ..."). Each question has exactly one correct source.
- **Scoring:** whether the correct source is ranked first (top-1), in the first four (top-4, what Juliette puts in context) or in the first ten (top-10).
- The question text is not published because it quotes personal data. Only source ids and ranks were kept.

## Configurations

- **Hindsight:** an isolated copy of the live index, `budget=low`, with results mapped to source documents the same way as Juliette's integration. It uses an ONNX MiniLM embedder, a flashrank reranker, pg0 PostgreSQL, and DeepSeek for consolidation.
- **Tephro 0.2.0:** the `potion-base-8M` model loaded from a local path, with `k=10` in round 1 and `k=12` in round 2.

## Round 1: accuracy, engine vs engine (same text)

Both engines indexed the same text for each source.

| | Hindsight | Tephro | Tephro, whole exchange indexed |
|---|---|---|---|
| Top-1 | 14/30 | 13/30 | 15/30 |
| Top-4 | 20/30 | 20/30 | 21/30 |
| Top-10 | — | 25/30 | 26/30 |

The two engines missed different questions: 23/30 are in the top 4 of at least one engine. Hindsight was better on extracted facts, such as a price, because of its LLM-made "observations". Tephro has no equivalent.

## Round 2: accuracy, wired into the app

This round runs through Juliette's real `search()` path (`app/memory_index.py`), with the same freshness checks and source mapping as production. For chat exchanges, only the user's own words are indexed, not the assistant's replies.

| | Hindsight | Tephro |
|---|---|---|
| Top-1 | 14/30 | 20/30 |
| Top-4 | 20/30 | 24/30 |

## Round 3: speed

| | Hindsight | Tephro |
|---|---|---|
| Search, p50 | 313 ms | 1.2 ms |
| Search, p95 | 482 ms | 2 ms |
| First search | 827 ms | — |
| Startup / open | 9.8 s | 0.04 s |
| Index all sources | LLM-bound (background) | 3.3 s (engine), 4.56 s (in app) |
| Rescan with no changes | — | 0.24 s (in app) |

These are engine-only search times. Through the full app path, which also re-reads the original sources, Tephro searches took 275 ms at p50 and 400 ms at p95.

## Round 4: cost and footprint

| | Hindsight | Tephro |
|---|---|---|
| Resident memory | ~465 MB (~913 MB private) + PostgreSQL | ~75 MB whole process |
| On disk | 137 MB database | 3 MB store + 30 MB model |
| LLM calls to index | ~25M DeepSeek input tokens over 41 days | 0 |
| Failures in the log | 3,117 failed consolidation batches, 2,630 sidecar restarts | none observed |
| Moving parts | sidecar venv, PostgreSQL, LLM proxy, DB password | one in-process library |

In the app, Tephro's relation verdicts on first indexing were: new 763, duplicate 1, `needs_decision` 5.

## Integration size

Juliette's swap removed 989 lines (the Hindsight client, the runtime and its tests) and added 426 (`memory_index.py` and 11 tests), with the same search, fallback and receipt contract. After the release, the Daily install reported `ready` with 769/769 sources indexed and no PostgreSQL processes.

## Caveats

- 30 questions is a small sample from a single person's data.
- The questions were written from the source text, which may favour lexical overlap.
- Hindsight ran at `budget=low`. Its `mid` or `high` budget may score better, at a higher LLM cost.
- Hindsight's speed figures include its reranker. Tephro's engine figures exclude Juliette's own source re-reading; the in-app figures above include it.
- The benchmark scripts were not kept. The round 2 harness can be rebuilt from Juliette's `app/memory_index.py` interface.
