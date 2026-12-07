# Changelog

All notable changes to Tephro. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change the store format or the API; such changes are listed here.

## [Unreleased]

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
