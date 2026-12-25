# Changelog

All notable changes to Tephro. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change the store format or the API; such changes are listed here.

## [Unreleased]

## [0.4.0] - 2026-12-25

### Added
- **Code, Markdown & Technical Vault Hardening** ([src/text.rs](src/text.rs), [src/bm25.rs](src/bm25.rs), [src/embed.rs](src/embed.rs), [src/memory/evidence.rs](src/memory/evidence.rs)):
  - Dual-granularity identifier indexing (`identifier_parts`) bridging `camelCase` / `PascalCase` / `snake_case` / `SCREAMING_SNAKE` symmetrically without altering ordinary English prose.
  - Zero-overhead OOV `camelCase` splitting in `WordPiece::tokenize` & `embed_query_weighted` (fast-path borrow on plain prose, known words like `iPhone` untouched).
  - Markdown structure-aware passage chunking (`markdown_passages`): propagates `[H1 > H2 > H3]` heading breadcrumbs onto deep section passages, preserves fenced code blocks (` ``` ` / `~~~`) on line boundaries, and prevents title-only stub passages.
  - Held-out **TechVault-120** jump: `nl_to_code` `13/20 → 18/20` Hit@1 (`20/20` R@10, `0.717 → 0.950` MRR), `deep_md_section` **`0/20 → 20/20` MD-Heading+Answer**, `camel_snake_cross` **`20/20` Hit@1**.
- **Zero-LLM Reversible `tephro consolidate`** ([src/memory/consolidate.rs](src/memory/consolidate.rs)):
  - Non-destructive memory hygiene operating strictly on `Marks` (`valid_to`, `superseded_by`, `contradicts`) with atomic `op_id` undo journal (`--dry-run`, `--undo <op_id>`), `O(N_new * K)` incremental hash watermark, duplicate merging, temporal slot/topic supersession (`20/20` precision & recall on TechVault-120 in `~69 ms`, lifting overall Hit@1 to **`94.17%`**), and honest conflict surfacing.
  - Exposed across Rust (`Tephro::consolidate` / `undo_consolidate`), CLI (`tephro consolidate`), HTTP (`POST /v1/consolidate` & `/v1/undo_consolidate`), MCP (`tools/call`), and Python (`Memory.consolidate()` / `undo_consolidate()`).
- **Opt-In Pure-Rust INT8 Neural Cross-Encoder Tier (`EMBX0003`)** ([src/neural_cross.rs](src/neural_cross.rs)):
  - Zero-dependency, 4-way AVX2-accelerated single-file INT8 BERT cross-encoder runtime with embedded WordPiece vocabulary (0 external runtime deps, 0 overhead when disabled).
  - Exposed via `Tephro::load_neural_cross`, `--neural-cross` / `TEPHRO_NEURAL_CROSS` on `tephro-server` & `tephro-mcp`, and `Memory(..., neural_cross=..., neural_cross_alpha=..., neural_cross_top_n=...)`.
  - **`ember-neural-cross-l2.bin`** (`16.28 MB` INT8, L2-SP adapted on zero-leakage synthetic pairs): **`97.14%` Any / `88.54%` All** on LoCoMo-10 (Cat-1 multi-hop `174/282`), **`100%/84%` Hit@10** (`100%/97%` Full) on LongMemEval-S-100, **`94.17%` Hit@1 / `99.17%` Packed** on TechVault-120, `16–55 ms` p50.
  - **`minilm-l6-embx3.bin`** (`23.15 MB` INT8, max-precision tier): **`764` Top-1 (`+35`) / `86.52%` Top-10 / `88.61%` Full All** on LoCoMo-10, **`0.9653` MRR** on TechVault-120, and **General English-130 misses cut in half (`25 → 11`, Hit@1 `37 → 64 / 130`, MRR `0.445 → 0.634`)**.

## [0.3.3] - 2026-12-25

### Added
- Native Rust [`reader`](src/reader.rs) (`QueryPlan`, `plan_question`, `DialogueRow`, `ConversationReader`) and [`prism`](src/prism.rs) (`Prism` bounded-byte snapshot with JSON round-trip), re-exported from the `tephro` crate root.
- Query-centered excerpt capping (`MAX_EXCERPT_BODY = 750 B`, UTF-8-safe, zero-alloc pass-through for short turns) in `evidence_block`, preventing verbose multi-KB assistant essays from starving multi-session evidence.
- Automatic temporal/recency timestamp emission (`_TEMPORAL_CUE` + optional `source_dates` override) in `cortex_context`, boosting LongMemEval-S 4B QA by **`+17.0 pp`** (`43% → 60%` on `ember-v4-q8 + Cross v2`) and all-500 completeness by **`+5.2 pp`** (`81.2% → 86.4%`).

### Changed
- **Shared `Arc<QuantizedVocab>`** between `StaticEmbedder` and `EmberCross`: cuts `EmberCross` RAM overhead another **2.2×** (`+12.2 MiB → +5.5 MiB`, `12.5×` below v0.3.0).
- Deepened codebase modules: extracted `src/memory/evidence.rs` from `src/memory/mod.rs` and split Python `tephro/__init__.py` cleanly into acyclic `reader.py`, `synapse.py`, and `__init__.py`.
- Scoped GitHub Actions `ci.yml` push trigger to `main` with concurrency cancellation to avoid duplicate macOS runner queues on tag releases.

## [0.3.2] - 2026-12-25

### Added
- Zero-config **`ember-v4-q8` (`7.32 MiB` native INT8)** default model download in both Rust (`resolve_model_dir` / `download_model_from_url`) and Python (`ensure_model`), with automatic fallback to `minishlab/potion-base-8M` and full preservation of existing local/cached models.
- **`EmberCross` v2 (`EMBX0002`)** engine support: dilated Block-2 depthwise conv (`k=5, dilation=2`), vault-adaptive per-query-token IDF weighting, 18 domain-independent late-interaction features, and backward compatibility with `EMBX0001` weights.
- Python `Memory(..., ember_cross=..., ember_cross_alpha=...)` keyword forwarding to the Rust core.

### Changed
- **5.6× lower `EmberCross` RAM** (`+68.9 MiB → +12.2 MiB` RSS overhead): replaced duplicate `f32` vocab tables with streaming `INT8` `emb_q8` + `proj_q8` and fused AVX2 `i8×i16` scoring, plus zero-allocation reuse of cached `note_toks`.

## [0.3.1] - 2026-12-25

### Added
- Streaming row-by-row `INT8` `StaticEmbedder` (`F32`/`F16`/`I8` + `row_scales` safetensors support) cutting model load RAM by **4×** (`~22 MiB` peak RSS on LoCoMo).
- `ConversationReader.prepare_compact(question, ranked, *, max_tokens=1450)` and optional `max_bytes` deep budget on `context()` / `cortex_context()`.

### Changed
- 4-way AVX2 `i8×i16` MaxSim + SSE2 horizontal max reduction, `skip_why` fast path, `Candidate.idx` lookup elimination, and parallel cold tokenization: LoCoMo `cortex_context` p50 `0.574 ms` / p95 `0.726 ms`, LongMemEval-S (500 histories) p50 `2.045 ms`.

## [0.3.0] - 2026-12-25

### Added
- Unified **Reflex** (inline-length BM25), **Cortex** (`ConversationReader`, query planning), **Synapse** (`Synapse`, `EvidenceSelector`, `DialogueTurn`), **Prism** (`Prism` bounded memory), Turbo v6.1 (`rayon::join(vec, bm25)`, AVX2+FMA IVF-Q8, core `EmberCross`), and parallel batched `RecordLog` persistence into single `main`.

## [0.2.0] - 2026-12-07

First public release.

### Added
- Rust engine: hybrid retrieval (static subword embeddings, BM25, aliases, int8 MaxSim), calibrated `status`/`none_p`/`margin` signals, contradiction and correction detection, temporal parsing.
- Front ends: Python package (`from tephro import Memory`), `tephro` CLI, `tephro-server` (HTTP), `tephro-mcp` (MCP over stdio), and the `tephro` npm package (zero-dependency JS/TS client, `startServer()`, and `npx tephro mcp <vault>`, which downloads the matching binary on first use).
- Context modes `full` (default) and `compact`.
- Obsidian vault mode: index an existing vault in place, keep unknown frontmatter, watch for file changes.
- Import of ChatGPT exports, Claude exports, JSONL transcripts and Markdown folders.
- In-memory mode (`Memory(":memory:")`) and a shared embedder cache in the Python bindings.
- The CLI, server and MCP binaries download the default model (`potion-base-8M`, about 30 MB) on first run, as the Python package already did. Set `TEPHRO_OFFLINE=1` to prevent this, or pass `--model <dir>` / `TEPHRO_MODEL`.
- Benchmarks: LoCoMo, LongMemEval-S, a Mem0 head-to-head, Obsidian vault and contradiction evals (`eval/`).
- Release builds: CLI and server binaries for Linux (x86_64, arm64), macOS (Apple Silicon and Intel) and Windows x86_64, plus abi3 Python wheels (Python 3.9 and later).

### Changed
- The project was renamed from Mneme to Tephro.
- The license changed to Apache-2.0.

[Unreleased]: https://github.com/spiffelight/tephro/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/spiffelight/tephro/releases/tag/v0.2.0
