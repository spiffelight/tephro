# Tephro

**Fast, private, local memory and semantic search for AI agents, apps, and Obsidian.**

Tephro searches your notes, chats, and codebases by meaning in **under 1 millisecond on CPU** — using a **`7.3 MB`** local model and **`~22 MB`** of RAM. No GPU, no Docker, no cloud database, and no LLM calls required to index.

- **Sub-millisecond at scale**: `0.57 ms` typical search, `0.94 ms` at 100,000 notes, `2.77 ms` at 1,000,000 notes.
- **100% local and private**: everything stays on your device; your data is never uploaded.
- **Zero infrastructure**: single Rust binary, Python package, MCP server, JS SDK, or zero-setup [Obsidian plugin](https://github.com/spiffelight/tephro-obsidian) (desktop & mobile).
- **Model-agnostic**: works with any LLM — or without an LLM at all.

---

## Why Tephro?

![Tephro vs. ten AI memory systems on speed, evidence recall, and memory footprint](docs/tephro-comparison.svg)

Measured on CPU-only **LoCoMo-10** (1,536 conversational memory queries) against ten published [OmniMemEval](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/benchmark_results/locomo.md) systems:

| System | Median Search ↓ | Evidence Found (Any / All) ↑ | Context Tokens ↓ | Footprint | Infrastructure Needed |
|---|---:|---:|---:|---|---|
| **Tephro (default)** | **0.57 ms** | **97.9% / 89.5%** | ~2,814 | **~22 MB RAM · 7.3 MB model** | **None (local CPU)** |
| **Tephro (compact)** | **0.57 ms** | **92.6% / 81.3%** | **1,499** | **~22 MB RAM · 7.3 MB model** | **None (local CPU)** |
| **Tephro (extended)** | **0.86 ms** | **99.6% / 95.7%** | ~7,987 | **~22 MB RAM · 7.3 MB model** | **None (local CPU)** |
| [AI-Memory-Book](https://github.com/Afloat16/AI-Memory-Book/blob/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/locomo/PIPELINE.md) | 103 ms | 98.2% / 94.1% | 11,060 | 44 MB RAM | SQLite |
| [Counterparts](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-runs-2026-12) | 211 ms | 98.1% / 91.5% | 3,868 | ~30 MB model | LLM writes memories |
| [Maasv](https://github.com/maasv-ai/omnimemeval-results/blob/main/locomo-20261031-r2/results/maasv-maasv_v0448_locomo_r2/exp_report.md) | 237 ms | 91.5% / 79.6% | 1,551 | Self-hosted | Memory service |
| [Cognee](https://www.cognee.ai/ai-memory-retrieval-latency-at-scale) | 339 ms | 92.8% / 85.9% | 32,532 | 535 MB RAM | LLM builds graph |
| [ThreadAtlas](https://github.com/jhffmn82/threadatlas/blob/main/omnimemeval/baseline/locomo/results/locomo/threadatlas-base-full/exp_report.md) | 499 ms | 88.1% / 75.3% | 6,213 | 133 MB model | LLM extracts facts |
| [MemOS](https://arxiv.org/pdf/2507.03724v4#page=27) | 784 ms | 92.7% / 83.9% | 2,539 | 1,017 MB RAM | Neo4j + Qdrant + LLM |
| [cachly](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-locomo-results-20261030) | 1,470 ms | 89.3% / 78.3% | 6,673 | 2.27 GB model | Valkey + remote rerank |
| [CPersona](https://github.com/Cloto-dev/CPersona/blob/master/benchmarks/measurements/results-omnimemeval-2_6_11.md) | 8.45 ms | 76.0% / 63.5% | 4,441 | 122 MB RAM | Local keyword + embeddings |

### Scales Cleanly on Any Laptop

| Vault Size | Median Search | p95 Search | Notes |
|---|---:|---:|---|
| **LongMemEval-S** (500 histories) | **2.47 ms** | 3.76 ms | **95.6% Any / 86.4% All** evidence found |
| **10,000 notes** | **0.47 ms** | — | Full build in under 1 second |
| **25,000 notes** | **0.89 ms** | — | **376 ms** cold open via memory-mapped index |
| **100,000 notes** | **0.94 ms** | — | Sub-millisecond search, `52 µs` writes |
| **1,000,000 notes** | **2.77 ms** | 3.19 ms | `256 MB` compact index, `85 µs` writes |

---

## Pick Your Speed / Accuracy Tier

Tephro ships with its own custom-trained local models — automatically downloaded once and verified by SHA-256:

| Tier | How to Enable | Model Size | Typical Latency | Best For |
|---|---|---:|---:|---|
| **Default** | Zero config | **7.3 MB** | **< 1 ms** | Instant everyday search, agents, Obsidian, massive vaults |
| **Fast Neural Reranker** | `--neural-cross l2` | **16.3 MB** | **~53 ms** | Stronger multi-session reasoning while staying snappy on CPU |
| **Flagship Neural Reranker** | `--neural-cross l6` | **23.2 MB** | **~280 ms** | Maximum CPU accuracy (**+17 pp** end-to-end QA on LongMemEval-S, **99.2% R@5** on technical docs) |

---

## Get Started

### 1. Obsidian (Desktop & Mobile — Zero Setup)

Install **[Tephro for Obsidian](https://github.com/spiffelight/tephro-obsidian)** to search your vault by meaning and view live related notes on Windows, macOS, Linux, iOS, and Android — no terminal or separate server required. Power users on desktop can optionally switch to the external `tephro-server` in Settings.

### 2. AI Agents (Claude Desktop, Cursor, Windsurf via MCP)

Generate a ready-to-paste MCP config in one command, with optional **project + global shared memory**:

```bash
tephro init-mcp ./project-vault --global ~/.tephro/global-vault --client claude-desktop
```

Or add directly to any MCP client with `npx`:

```json
{
  "mcpServers": {
    "tephro": {
      "command": "npx",
      "args": ["-y", "tephro", "mcp", "/path/to/vault"]
    }
  }
}
```

### 3. Python

```bash
pip install tephro
```

```python
from tephro import Memory

with Memory("my-vault", user_name="Sam", assistant_name="Nova") as db:
    db.remember("Trip", "Sam booked a train to Lund.")
    print(db.recall("Where is Sam going?"))
```

Add `--neural-cross` / `neural_cross="l2"` (or `"l6"`) for deeper reranking, or call `db.explain("...")` to inspect why every result ranked where it did.

### 4. CLI & Local Web Inspector

Download a prebuilt binary from [GitHub Releases](https://github.com/spiffelight/tephro/releases) or install via `cargo install tephro`:

```bash
# Index a codebase, git history, or ChatGPT export
tephro ingest ./my-vault ./my-repo
tephro ingest-git ./my-vault ./my-repo --limit 500
tephro import ./my-vault ./chatgpt-export.zip

# Search, inspect ranking breakdown, or check vault health
tephro recall ./my-vault "how does auth refresh work?"
tephro explain ./my-vault "how does auth refresh work?" --compare
tephro doctor ./my-vault --repair

# Start the local HTTP server + built-in web inspector (http://127.0.0.1:7701/ui)
tephro-server ./my-vault --port 7701
```

### 5. JavaScript & Rust

- **JavaScript / TypeScript**: `npm install tephro` — see [sdk/js/README.md](sdk/js/README.md) and [examples/http_client.js](examples/http_client.js).
- **Rust**: `cargo add tephro` — runs directly in-process with no runtime dependencies.

---

## Built-In Capabilities

- **Memory hygiene (`consolidate`)**: Non-destructive, reversible (`undo`) duplicate merging, temporal supersession, and conflict surfacing — without calling an LLM.
- **Fact timelines (`Synapse`)**: Track how facts change over time (`started`, `changed`, `ended`) across conversations.
- **Fixed-byte snapshots (`Prism`)**: Pack long conversation histories into a strict byte budget with exact dates and counts.
- **Ranking explainability & `/ui`**: Inspect all 14 ranking signals via `tephro explain` or browse your vault visually at `http://127.0.0.1:7701/ui`.

---

## Documentation & Benchmarks

- [Benchmarks & methodology](docs/BENCHMARKS.md)
- [End-to-end QA evaluations](docs/READER-RESULTS.md)
- [Architecture overview](docs/ARCHITECTURE.md)
- [Training & data lineage](docs/TRAINING.md)
- [Bounded snapshots (`Prism`)](docs/PRISM.md)

## Build from Source

Requires Rust 1.80+ (and Python 3.9+ for bindings):

```bash
cargo test --release --no-default-features
python -m pip install maturin pytest
cd python && maturin develop --release && cd ..
TEPHRO_OFFLINE=1 python -m pytest python/tests -q -rs
```

## License

Created by [spiffelight](https://github.com/spiffelight). Licensed under [Apache 2.0](LICENSE).
Keep the [NOTICE](NOTICE) and original author attribution with redistributions.
