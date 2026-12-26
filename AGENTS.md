# Tephro Agent Navigation

- **Core engine**: [src/memory/mod.rs](src/memory/mod.rs) (hybrid BM25 + INT8/IVF + MaxSim + rerankers), [src/index.rs](src/index.rs) (`TPVSLAB1` mmap slab), [src/embed.rs](src/embed.rs) (`ember-v4-q8` INT8 static vocab), [src/ember_cross.rs](src/ember_cross.rs) (`EMBX0002`), [src/neural_cross.rs](src/neural_cross.rs) (`EMBX0003` AVX2 `u7×i8`).
- **Storage & hygiene**: [src/reclog.rs](src/reclog.rs), [src/store.rs](src/store.rs), [src/memory/consolidate.rs](src/memory/consolidate.rs) (WAL crash-atomic), [src/memory/doctor.rs](src/memory/doctor.rs), [src/memory/explain.rs](src/memory/explain.rs).
- **Entry points**: [src/api.rs](src/api.rs), [src/bin/tephro.rs](src/bin/tephro.rs), [src/bin/tephro-mcp.rs](src/bin/tephro-mcp.rs), [src/bin/tephro-server.rs](src/bin/tephro-server.rs), [python/pysrc/tephro/__init__.py](python/pysrc/tephro/__init__.py), [sdk/js/](sdk/js/).
- **Model-agnostic guardrail**: Treat any local LLM (e.g. 4B test reader) strictly as an interchangeable eval tool; optimize retrieval and packing for model-agnostic quality and unload local inference servers afterwards.
- **Untracked scratch files**: Leave `TEPHRO-HANDOVER.md` and `UPSTREAM_TODO.md` untouched (never stage, edit, or delete).
- **Benchmarks & releases**: See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for locked eval protocols and activate the `tephro-release` skill before bumping versions, publishing, or updating public READMEs.
