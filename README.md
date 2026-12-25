# Tephro

Search notes and chat history on your own computer. Tephro combines
keyword, vector, and optional neural reranking without a GPU or a hosted
database. You decide which results, if any, go to a language model.

**Tephro 0.6** unifies the former experimental editions (**Reflex**,
**Cortex**, **Synapse**, and **Prism**) into this single `main` engine
and Python package, and adds **zero-copy `mmap` INT8 vector + IVF slabs**,
**fault-injected storage hardening & `tephro doctor --repair`**,
**14-feature `explain` & an embedded `/ui` vault inspector**,
**federated project+global `tephro-mcp` + `ingest-git` + `init-mcp`**,
**one-flag neural cross-encoder auto-download (`l2` / `l6`)**,
**`.gitignore`-aware repository ingestion (`tephro ingest`)**,
**crash-safe reversible zero-LLM `tephro consolidate`**, and an **opt-in pure-Rust
INT8 neural cross-encoder tier (`EMBX0003`)**. Historical pre-unification
snapshots remain available as git tags (`v0.2.0-baseline`,
`archive/cortex-v6.1`, `archive/reflex-v6.1`, `archive/synapse-v6.1`).

## One engine, composable layers

| Layer | Import / CLI | What it gives you |
|---|---|---|
| **Core engine** | `Memory` / `tephro` CLI, MCP, HTTP | Sub-ms hybrid search (AVX2+FMA IVF-Q8 + inline-length BM25 + token MaxSim), dual-granularity `camelCase`/`snake_case` & Markdown heading-breadcrumb chunking, speaker/date dialogue ranking, and parallel batched disk persistence. |
| **Ember v4 Q8 + `EmberCross` v2** | Zero-config default (`7.32 MiB` INT8) + opt-in `--ember-cross` / `ember_cross=` | `7.32 MiB` quantized default embedding table (`~22 MiB` RAM) + optional `104 KB` pure-Rust AVX2+FMA Stage-2 reranker (`+5.5 MiB` shared INT8 vocab). |
| **Neural Cross-Encoder (`EMBX0003`)** | Opt-in `--neural-cross l2\|l6` / `neural_cross="l2"\|"l6"` (`16.3–23.2 MB` auto-downloaded & SHA-256 verified) | Zero-dependency AVX2+FMA pure-Rust BERT cross-encoder (`l2` fast tier at `53 ms`, `l6` flagship): pushes LoCoMo to **`97.27%` Any / `89.65%` All (`827` Top-1)**, LongMemEval-S Hit@10 All to **`90.0%`**, and General English-130 to **`69/130` Hit@1 (`10` misses, `0.663` MRR)**. |
| **Repo ingestion, diagnostics & UI** | `tephro ingest` / `ingest-git`, `tephro doctor --repair`, `tephro explain`, `GET /ui`, `tephro init-mcp` | `.gitignore`-aware code/git ingestion, zero-copy `mmap` slabs (`1.54×` faster cold open at 25k notes), 14-feature ranking explainability, zero-dep local `/ui` inspector, and federated project+global `tephro-mcp`. |
| **Memory hygiene** | `tephro consolidate` / `mem.consolidate()` / `undo_consolidate()` | Non-destructive, reversible (`op_id` undo journal), watermark-incremental zero-LLM duplicate merging, temporal supersession, and conflict surfacing. |
| **Conversation reader** | `ConversationReader`, `plan_question`, `reader_prompt` | Cross-chat speaker, date, and reply linking with calendar hints and query planning (formerly *Cortex*). |
| **History & event index** | `Synapse`, `EvidenceSelector`, `DialogueTurn` | Structured subject/relation timeline tracking across changing facts (formerly *Synapse*). |
| **Bounded memory** | `Prism` | Fixed-byte compressed, self-contained conversation snapshot with date/count grounding (formerly *Prism*). |

## Performance (`v0.6.0` — `mmap` Slabs, `Ember-Neural-Cross-L6`, AVX2 `u7×i8` `EMBX0003`, & Vault Hardening, CPU-only)

Measured on a local desktop CPU with zero-config `7.32 MiB` native `INT8` `ember-v4-q8` (streamed row-by-row with zero 30 MiB peak spike), zero-copy `mmap` vector + IVF slabs (`TPVSLAB1`), 4-way AVX2 MaxSim, and optional INT8 `EmberCross` v1/v2:

| Scale / Operation | Hybrid | Hybrid + Core `EmberCross` | Notes |
|---|---:|---:|---|
| **LoCoMo-10 (1,536 Qs, default 12 KB)** | **0.574 ms** p50 / **0.726 ms** p95 | — | Faster than old v0.2 Stock (`0.630 ms`), **`~22 MiB` peak RAM** |
| **LongMemEval-S (all 500 histories)** | **2.465 ms** p50 / **3.760 ms** p95 | — | **`95.6%` Any / `86.4%` All** (`+5.2 pp` complete via query-centered excerpt capping), **7× faster** than v0.2 |
| **10,000 notes** (p50 search) | **0.472 ms** (`965 ms` build) | **0.696 ms** (`75%` top-1) | `7.32 MiB` `ember-v4-q8` stays hot in L3 cache |
| **25,000 notes (`mmap` cold open)** | **376.5 ms** open / **0.893 ms** p50 | — | **1.54× faster** cold open via zero-copy `TPVSLAB1` (`12.8 MB` off-heap, `100/100` bit-exact Top-1) |
| **100,000 notes** (p50 search) | **0.94 ms** | **1.22 ms** (`37%` top-1) | Sub-millisecond at 100k, `52 µs` slot write |
| **1,000,000 notes** (p50 / p95) | **2.77 ms** / 3.19 ms | **2.97 ms** / 3.39 ms | `256 MB` int8 vectors, `85 µs` slot write |

### Budget Pareto Frontier on LoCoMo-10 (1,536 Qs, CPU-only, 0 LLM at ingest)

| Tephro Mode | Tokens | Search p50 / p95 | Evidence Any / All ↑ | Matched Competitor #1 |
|---|---:|---:|---:|---|
| `ConversationReader.prepare_compact()` | **1,499** | **0.574 / 0.726 ms** | **92.64% / 81.25%** | Beats **Maasv** (`1,551` tok, `91.47% / 79.56%`, `237 ms`) |
| `cortex_context` (default `12 KB`) | ~2,814 *(reader: 1,851–2,001)* | **0.574 / 0.726 ms** | **97.85% / 89.45%** | `~22 MiB` peak RAM, `0.93 MiB` vault, `7.32 MiB` I8 model |
| `cortex_context(max_bytes=16000)` | ~3,991 | **0.634 / 0.819 ms** | **98.31% / 91.60%** | Beats **Counterparts** (`3,868` tok, `98.11% / 91.47%ˢ`, `211 ms`) |
| `cortex_context(max_bytes=32000)` | **~7,987** | **0.858 / 1.037 ms** | **99.61% / 95.70%** | Beats **AI-Memory-Book** (`11,060` tok, `98.24% / 94.14%`, `103 ms`, `43.7 MiB` RAM) |
| `cortex_context(max_bytes=44000)` | ~10,525 | **0.924 / 1.122 ms** | **99.74% / 96.68%** | `1,532 / 1,536` any · `1,485 / 1,536` complete |

### End-to-End Fixed-Reader QA (`Qwen3.5-4B-Q4_0`, model-agnostic, zero tuning)

| Benchmark | Model / Mode | Prompt Tokens | Search p50 | **4B QA Accuracy ↑** |
|---|---|---:|---:|---:|
| LoCoMo-10 (120 balanced, 30/cat) | `potion-base-8M` (30.2 MiB, 12 KB) | `2,226` | `0.631 ms` | `56.67%` (68/120) |
| LoCoMo-10 (120 balanced, 30/cat) | `ember-v4-q8` (`prepare_compact`, 7.32 MiB) | **`1,622`** (`-27%`) | `0.627 ms` | **`56.67%`** (68/120) |
| LoCoMo-10 (120 balanced, 30/cat) | `ember-v4-q8` (7.32 MiB, 12 KB) | `2,186` | `0.630 ms` | **`58.33%`** (70/120, `+1.66 pp`) |
| LoCoMo-10 (120 balanced, 30/cat) | `ember-v4-q8 + Cross v2` (opt-in, 12 KB) | `2,204` | `1.164 ms` | **`60.00%`** (72/120, `+3.33 pp`) |
| LongMemEval-S (100 stratified) | `potion-base-8M` (30.2 MiB) | `2,807` | `2.253 ms` | `45.0%` (45/100) |
| LongMemEval-S (100 stratified) | `ember-v4-q8` (7.32 MiB, dated + capped) | `2,908` | `2.785 ms` | **`58.0%`** (58/100, `+13.0 pp`) |
| LongMemEval-S (100 stratified) | `ember-v4-q8 + Cross v2` (opt-in, `+5.5 MiB` RAM) | `2,911` | `4.7–5.9 ms` | **`50–60%`** (matched v0.4.1: `50.0%`) |
| LongMemEval-S (100 stratified) | `+ Ember-Neural-Cross-L2` (`16.3 MB`, opt-in, `a=0.65`) | `2,913` | `93–100 ms` | **`56.0%`** (56/100, **`+6.0 pp`** vs matched Cross v2) |
| LongMemEval-S (100 stratified) | `+ Ember-Neural-Cross-L6` (`23.2 MB`, opt-in, `a=0.65`) | `2,914` | `409–433 ms` | **`62.0%`** (62/100, **`+12.0 pp`** vs matched Cross v2, **`+17.0 pp`** vs `potion-base-8M`) |

## Memory search compared

![LoCoMo evidence found and median search time for Tephro editions and ten competitors. All Tephro editions are below 1 ms. Evidence units and test setups vary. Numeric values and sources are in the table below.](docs/locomo-14-system-comparison.png?v=reflex-01)

Tephro snapshots are ordered by evidence found. The [ten other systems](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/benchmark_results/locomo.md) follow in order of published answer accuracy.

| System | Evidence % ↑ | Search ms ↓ | Answers % ↑ | Hits % | Tokens | Resources | Search setup |
|---|---:|---:|---:|---:|---:|---|---|
| Tephro (Cortex/Synapse path) | **98.11**<br>89.39 | 0.918 / 1.338 | 86.67¹ | 86.20<br>97.46 | 2,305 | 52.6 MiB RAM<br>34.3 MiB disk | Cross-chat dates, speakers, and history index. |
| Tephro (Reflex path) | 94.60<br>85.16 | 0.770 / 1.179 | 84.00¹ | 83.79<br>94.60 | 2,364 | 52.4 MiB RAM<br>34.2 MiB disk | Large-collection lexical/vector search. |
| Tephro (v0.2 baseline) | 92.12<br>80.47 | **0.630** / **0.841** | 77.33¹ | 80.34<br>92.12 | 1,736 | 47.3 MiB RAM<br>33.8 MiB disk | Keywords, vectors and nearby chat turns. |
| [AI-Memory-Book](https://github.com/Afloat16/AI-Memory-Book/blob/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/locomo/PIPELINE.md) | 98.24<br>94.14 | 103 / 135ᴸ | 92.14 | 7.10<br>27.15⁴ | 11,060 | 43.7 MiB peak RAM<br>1.24 MiB DB | SQLite. Chronological context. |
| [Counterparts](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-runs-2026-12) | 98.11<br>91.47ˢ | 211 / 223 | 90.97 | 97.27<br>98.11ˢ | 3,868 | [~30 MB model](https://counterparts.ai/guides/local-ai-memory/) | [Claude writes memories](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/counterparts.md). Copies store before search. |
| [cachly](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-locomo-results-20261030) | 89.26<br>78.26 | 1,470 / 4,662 | 90.71 | 59.24<br>81.71⁴ | 6,673 | [2.27 GB†](https://huggingface.co/BAAI/bge-m3/tree/main) | [Valkey and BGE-M3](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/cachly.md). Remote rerank of 25 hits. |
| [MemOS](https://arxiv.org/pdf/2507.03724v4#page=27) | 92.71<br>83.92⁵ | 784 / 972ᴸ | 90.65 | 21.22<br>47.40⁵ | 2,539 | 1017 MiB PSS<br>379.0 MiB store | AI writes. Neo4j and Qdrant. |
| [ThreadAtlas](https://github.com/jhffmn82/threadatlas/blob/main/omnimemeval/baseline/locomo/results/locomo/threadatlas-base-full/exp_report.md) | 88.09<br>75.33 | 499 / 574 | 88.90 | 69.79<br>88.02⁴ | 6,213 | [133 MB†](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/main) | [AI extracts facts at write time](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/threadatlas.md). CPU follows two links. |
| [Maasv](https://github.com/maasv-ai/omnimemeval-results/blob/main/locomo-20261031-r2/results/maasv-maasv_v0448_locomo_r2/exp_report.md) | 91.47<br>79.56 | 237 / 402 | 87.73 | 49.41<br>91.47⁴ | 1,551 | 11,902 B<br>peak context | [One self-hosted search](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/maasv.md). No memory-service LLM. |
| [CPersona](https://github.com/Cloto-dev/CPersona/blob/master/benchmarks/measurements/results-omnimemeval-2_6_11.md) | 75.98<br>63.54 | 8.450 / 11.145ᴸ | 84.03 | 40.17<br>75.52⁴ | 4,441 | 122.4 MiB peak RAM<br>5.63 MiB DB | Local keyword search. Answers used embeddings. |
| [Cognee](https://www.cognee.ai/ai-memory-retrieval-latency-at-scale) | 92.84<br>85.87⁴ | 339 / 375ᴸ | 83.48 | 30.27<br>60.74⁴ | 32,532 | 535 MiB PSS<br>155.1 MiB store | AI builds graph. Local context search. |

See [docs/TRAINING.md](docs/TRAINING.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/READER-RESULTS.md](docs/READER-RESULTS.md), and [docs/PRISM.md](docs/PRISM.md) for detailed methodology and archived runs.

## Get started

### Python (`Memory`, `Synapse`, `Prism`)

```python
from tephro import Memory

with Memory("my-vault", user_name="Sam", assistant_name="Nova") as db:
    db.remember("Trip", "Sam booked a train to Lund.")
    print(db.recall("Where is Sam going?"))
```

#### Structured history tracking (`Synapse`)

```python
from datetime import date
from tephro import DialogueTurn, Synapse

index = Synapse()
index.ingest("a", DialogueTurn("trip", 1, "Sam", "I bought a bike yesterday.", date(2024, 3, 1)))
index.ingest("b", DialogueTurn("trip", 2, "Sam", "I sold my bike.", date(2024, 4, 1)))
reports = index.history("Sam", visible={"a", "b"}, relation="owns", value="bike")
assert [r.change for r in reports] == ["started", "ended"]
```

#### Fixed-byte bounded memory (`Prism`)

```python
from tephro import Prism

store = Prism()
store.add("2025-01-01", [("user", "I live in Berlin.")])
store.add("2025-03-01", [("user", "I moved to Lisbon.")])
print(store.context("Where did I live?", as_of="2025-02-01"))
```

### Default `ember-v4-q8` + Opt-in Rerankers & Agent Workflows

On first run (unless `--model`, `$TEPHRO_MODEL`, or `TEPHRO_OFFLINE=1` is set), Tephro automatically downloads the **`7.32 MiB` native `INT8` `ember-v4-q8`** model (~22 MiB peak RAM, with automatic fallback to `minishlab/potion-base-8M`).

For higher reranking accuracy, opt in to either the `104 KB` `EmberCross` v2 reranker or one-flag auto-downloaded pure-Rust INT8 neural cross-encoders (`l2` 16.3 MB fast tier, `l6` 23.2 MB flagship — SHA-256 verified):

```bash
# CLI recall & 14-feature ranking explanation
tephro recall ./my-vault "Where is Sam going?" --neural-cross l2
tephro explain ./my-vault "Where is Sam going?" --compare

# Codebase & git ingestion + vault health checks / repair
tephro ingest ./my-vault ./my-repo
tephro ingest-git ./my-vault ./my-repo --limit 500
tephro doctor ./my-vault --repair

# Local HTTP server + built-in /ui vault inspector (open http://127.0.0.1:7701/ui)
tephro-server ./my-vault --port 7701 --neural-cross l2

# Federated project + global MCP server & instant client config
tephro-mcp ./project-vault --global ~/.tephro/global-vault
tephro init-mcp ./project-vault --global ~/.tephro/global-vault --client claude-desktop
```

```python
from tephro import Memory

with Memory("my-vault", neural_cross="l2") as db:
    print(db.recall("Where is Sam going?"))
    print(db.explain("Where is Sam going?"))
```

### Integrations

| Integration | Starting point |
|---|---|
| Obsidian Plugin | [Tephro for Obsidian](https://github.com/spiffelight/tephro-obsidian) — zero-setup built-in search for desktop & mobile, with optional external desktop server mode |
| Python | [Chat example](examples/companion.py) and [API](python/pysrc/tephro/__init__.py) (`pip install tephro`) |
| JavaScript and HTTP | [SDK](sdk/js/README.md) and [client example](examples/http_client.js) |
| MCP | `tephro init-mcp ./vault` or `npx -y tephro mcp /path/to/vault` |
| Import | `tephro import ./my-vault /path/to/chatgpt-export.zip` · `tephro ingest` · `tephro ingest-git` |
| Rust | `cargo add tephro` or [build from source](Cargo.toml) |

Use one owning process per vault. To share a vault across clients, run
`tephro-server ./my-vault --port 7701` and connect over HTTP.

## Build from source

In an activated Python 3.9+ environment with Rust 1.80+ installed:

```bash
cargo test --release --no-default-features
python -m pip install maturin pytest
cd python && maturin develop --release && cd ..
TEPHRO_OFFLINE=1 python -m pytest python/tests -q -rs
```

## License

Tephro was created by [spiffelight](https://github.com/spiffelight).
Copyright 2026 spiffelight. Licensed under [Apache 2.0](LICENSE).
Keep the [NOTICE](NOTICE) and original author attribution with redistributions.
