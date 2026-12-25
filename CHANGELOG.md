# Changelog

All notable changes to Tephro. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change the store format or the API; such changes are listed here.

## [Unreleased]

## [0.6.0] - 2026-12-25

### Added
- **Zero-Copy `mmap` Vector & IVF Slab (`TPVSLAB1`)** ([src/index.rs](src/index.rs), [src/memory/sync.rs](src/memory/sync.rs)):
  - Quantized INT8 codes (`Quant8`) and pre-built coarse-to-fine `IvfQ8` buckets now persist to generation-named `.tephro/vecs-<ulid>.slab` files (tracked atomically via `.tephro/vecs.current`) and reopen zero-copy via `memmap2::Mmap` — skipping all `f32` vector decoding and k-means IVF rebuilding on cold open.
  - Post-open `remember()` appends cleanly to an in-memory `tail`, `forget()` tracks zeroed rows without copy-on-write, and Windows-safe generation rotation drops old `Mmap` handles before unlinking superseded slabs.
  - Measured at **25,000 notes** (`ember-v4-q8` 256d + IVF): cold open dropped **`578.5 ms → 376.5 ms` (`1.54×` faster)** with **`12.8 MB`** mapped zero-copy off the heap, `0.893 ms` search p50, and **`100/100`** bit-exact Top-1 agreement.
- **Storage Fault-Injection Hardening & `tephro doctor --repair`** ([src/reclog.rs](src/reclog.rs), [src/store.rs](src/store.rs), [src/memory/doctor.rs](src/memory/doctor.rs), [tests/hardening.rs](tests/hardening.rs)):
  - Hardened `RecordLog` against corrupt/overflowing record lengths (`checked_add`), truncated/corrupt derived log headers (`open_or_reset` rebuilds `snapshot.log`/`index.log` cleanly instead of bricking open), and Windows NTFS `compact_if` sharing violations (closes active write handle before rename).
  - Added `sync_all()` durability to `Store::write_lines`, `marks.json` parseability checks, and opt-in `tephro doctor --repair` / `mem.doctor(repair=True)` to clean stale `.tmp`/`.part`/`.compact` artifacts, unreferenced `vecs-*.slab` files, and orphaned marks.
  - Added adversarial fault-injection, Windows compaction churn, and 6-thread concurrent API stress tests in `tests/hardening.rs`.
- **Ranking Explainability (`explain`) & Zero-Dependency Embedded `/ui` Vault Inspector** ([src/memory/explain.rs](src/memory/explain.rs), [src/bin/ui.html](src/bin/ui.html), [src/bin/tephro-server.rs](src/bin/tephro-server.rs)):
  - Added `Tephro::explain` / `tephro explain <vault> <query> [--compare <id>]` / `POST /v1/explain` / `mem.explain()` / `client.explain()` decomposing scores into all 14 weighted feature contributions, matched query terms, reranker `why` tags, and head-to-head comparison deltas.
  - Embedded a zero-external-dependency local web inspector directly into `tephro-server` at `GET /ui` (live Search & Explain contribution bars, Consolidate/Undo/Doctor/Repair console, and `mmap`/storage stats).
- **First-Class Coding-Agent MCP Platform** ([src/bin/tephro-mcp.rs](src/bin/tephro-mcp.rs), [src/import.rs](src/import.rs), [src/api.rs](src/api.rs), [src/bin/tephro.rs](src/bin/tephro.rs)):
  - Added `--global <global-vault>` federated project + global vault mode to `tephro-mcp` (sharing one `Arc<Embedder>` / `Arc<NeuralCross>` across both vaults, tagging recalled items with `"scope": "project" | "global"`, and routing `remember(..., scope="global")`).
  - Added incremental Git commit history ingestion (`tephro ingest-git` / `ingest_git`), exposed `explain`, `consolidate`, `undo_consolidate`, `ingest_dir`, `ingest_git`, and `doctor` in MCP `tools/list`, and added `tephro init-mcp` for one-command Claude Code / Cursor / Windsurf / Antigravity config generation.

## [0.5.0] - 2026-12-25

### Added
- **One-Flag Neural Cross-Encoder Auto-Download (`l2` / `l6`)** ([src/api.rs](src/api.rs), [python/pysrc/tephro/__init__.py](python/pysrc/tephro/__init__.py)):
  - Pass `--neural-cross l2` or `--neural-cross l6` (CLI, `tephro-server`, `tephro-mcp`, `TEPHRO_NEURAL_CROSS`) or `Memory(..., neural_cross="l2"|"l6")` in Python to auto-download `ember-neural-cross-l2.bin` (`16.3 MB`) or `ember-neural-cross-l6.bin` (`23.2 MB`) once into the OS cache with pure-Rust FIPS 180-4 SHA-256 and `EMBX0003` magic verification (supports `TEPHRO_OFFLINE=1` and `TEPHRO_NEURAL_CROSS_URL`).
  - Added global `--neural-cross`, `--neural-cross-alpha`, and `--neural-cross-top-n` flags to the `tephro` CLI binary.
- **`.gitignore`-Aware Repository & Folder Ingestion (`tephro ingest` / `ingest_dir`)** ([src/import.rs](src/import.rs)):
  - Incrementally walks code repositories and doc folders via `ignore::WalkBuilder` (honoring `.gitignore` / `.ignore`, skipping binaries and oversized files), enriches source files with compact top-level symbol headers (`[File: ... | Symbols: ...]`), skips unchanged files via deterministic per-path SHA-256 slots, and cleanly supersedes edited files.
  - Exposed across Rust (`tephro::import::ingest_dir`), CLI (`tephro ingest <vault> <dir>`), HTTP/MCP (`ingest_dir`), Python (`Memory.ingest_dir()`), and `sdk/js` (`client.ingestDir()`).
- **Non-Destructive Vault & Model Diagnostics (`tephro doctor`)** ([src/memory/doctor.rs](src/memory/doctor.rs)):
  - Checks live/superseded/contradicted counts, orphaned marks, dangling `superseded_by`/`contradicts` references, stale `.tmp`/`.part` artifacts in `.tephro/`, `consolidate_state.json` integrity, active embedder/reranker status, and `SHA256SUMS.txt` model checksum verification.
  - Exposed across Rust (`Tephro::doctor`), CLI (`tephro doctor <vault>`), HTTP/MCP (`doctor`), Python (`Memory.doctor()`), and `sdk/js` (`client.doctor()`).

### Changed
- **Updated `ember-neural-cross-l2.bin` (`16.28 MB` reply-chain v2)**: retrained with synthetic `[Prev speaker: ...]` reply-chain data (`dev_top1` `60.24% → 80.72%`), raising General English-130 (`41 → 46` Hit@1, `0.481 → 0.499` MRR), LongMemEval-S-100 Full All (`96% → 97%`, `78.9 ms` p50), and LoCoMo Cat-1 Multi-Hop (`177 → 178`, `53.0 ms` p50).

## [0.4.2] - 2026-12-25

### Fixed
- **Crash-safe WAL commit & rollback for `consolidate()` / `undo_consolidate()`** ([src/memory/consolidate.rs](src/memory/consolidate.rs)):
  - Forward `consolidate()` now stages all mark updates off-struct, writes `consolidate_state.json` (undo journal) **before** `marks.json` with `sync_all()`, rolls back `consolidate_state.json` best-effort if `marks.json` fails, and mutates in-memory `notes`/`marks`/`consolidate_state` only after both durable writes succeed. Eliminates the edge case where a failed `consolidate_state.json` write left notes permanently marked `superseded` without an undo entry across restarts.
  - Reverse `undo_consolidate()` writes restored `marks.json` before pruning the journal entry from `consolidate_state.json`, keeping retries 100% idempotent on mid-undo disk errors.
  - Added Rust and Python regression tests covering `.tephro/consolidate_state.json.tmp` and `.tephro/marks.json.tmp` failure injection, vault reopen recovery, and idempotent undo retries.

## [0.4.1] - 2026-12-25

### Added
- **`Ember-Neural-Cross-L6` (`ember-neural-cross-l6.bin`, `23.15 MB` pure-INT8 `EMBX0003`)**:
  - 6-layer (`H=384, A=12, I=1536`) zero-dependency neural cross-encoder fine-tuned with 1-epoch L2-SP anchor regularization, frozen pretrained embeddings, and zero-leakage synthetic `[Prev speaker: ...]` conversational reply-chain + technical vault data (`dev_top1` `72.77% → 89.40%`).
  - Strictly outperforms stock `MiniLM-L-6` across all 4 held-out retrieval suites:
    - **LoCoMo-10 (1,536 Qs)**: **`827` Top-1** (`+61` over stock `MiniLM-L-6`, `+98` over `Cross v2`), **`87.50%` Top-10**, **`96.74% / 88.48%` Top-50**, **`97.27% / 89.65%` Full** (`185/282` Cat-1 multi-hop, `+19` over `Cross v2`).
    - **LongMemEval-S-100**: **`100.0% / 90.0%` Hit@10** (`+5.0 pp` over `Cross v2`, `+6.0 pp` over stock `MiniLM-L-6`), lifting matched fixed-reader `Qwen3.5-4B-Q4_0` E2E QA by **`+12.0 pp`** (`50.0% → 62.0%`, `+17.0 pp` over `potion-base-8M`).
    - **General English-130**: **`69/130` Hit@1** (`+7` over stock `MiniLM-L-6`, `+30` over `Cross v2`), **`10` misses** (`120/130` Hit@10), **`0.6631` MRR**.
    - **TechVault-120 (consolidated)**: **`94.17%` Hit@1**, **`99.17%` R@5 & Packed**, **`0.9639` MRR**, `20/20` MD-Heading+Ans.
- **`sdk/js` v0.4.1 parity** ([sdk/js/index.mjs](sdk/js/index.mjs), [sdk/js/server.mjs](sdk/js/server.mjs)):
  - Added `TephroClient.consolidate()` / `undoConsolidate()`, `startServer({ emberCross, neuralCross, neuralCrossAlpha, neuralCrossTopN })`, TypeScript declarations, and unit tests.

### Changed
- **AVX2 `NeuralCross` engine overhaul** ([src/neural_cross.rs](src/neural_cross.rs)):
  - Replaced `i8 × i8` (`abs`/`sign`) matmul with provably overflow-free L1-resident `r`-outer `4-row × 2-token` offset-binary `u7 × i8` (`_mm256_maddubs_epi16`) GEMM, contiguous `[head, seq, head_dim]` AVX2+FMA multi-head attention, 8-wide AVX2+FMA GELU (`< 2e-5` max error vs erf-GELU), shared Q/K/V quantization, and exact last-layer `[CLS]`-only pruning (~207 GMAC/s on desktop CPU, zero heap allocations per query).
- **Conversational reply-chain context & execution order** ([src/memory/mod.rs](src/memory/mod.rs)):
  - Attaches `O(1)` immediate predecessor turn (`[Prev {speaker}: ...]`, `110`-char snippet) for dialogue turns scored by `NeuralCross` so pronoun/reply-chain turns resolve directly.
  - Runs `rerank_dialogue` **before** `NeuralCross` (zero change when `NeuralCross` is disabled) so dialogue neighbors enter `top_n` and neural rankings are never overwritten by heuristic length boosts — lifting `Ember-Neural-Cross-L2` (`16.28 MB`, `14–66 ms` p50) past stock 6-layer `MiniLM-L-6` on LoCoMo (`97.40%` Full Any / `89.00%` Full All) and LongMemEval-S (`100%/89%` Hit@10, `+6.0 pp` 4B E2E QA) at **4.4–4.8×** the speed.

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
