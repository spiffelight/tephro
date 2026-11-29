# Tephro as a drop-in module: agreed spec

This is the outcome of a three-round debate on 2026-10-24 between a neural IR research
scientist and an AI-companion product developer. Both started from
[ARCHITECTURE.md](ARCHITECTURE.md) v0.4 and the measured results in
[TRAINING.md](TRAINING.md) §8. Every point below was agreed by both, except where it is
marked as a compromise. Nothing on this page is implemented yet, unless it says so.

---

## 1. What Tephro sells

**Correctness plus plumbing, not a verdict on which memory the user means.**

The data shows the right note reaches the candidate pool 91–92% of the time in ≤ 1.1 ms,
but it is ranked first only 28–40% of the time. The ranker can't drive confident
auto-injection. Tephro is a fast, honest candidate generator, and the host LLM, which is
already in the loop, makes the final pick.

| Tephro owns | The host owns |
|---|---|
| The vault (Markdown; SQLite option for hosted use) | Query rewriting |
| Versioned slot facts and provenance | The final pick among candidates |
| `forget` across every derived store | Phrasing, persona, tone |
| Candidate generation (static vectors, BM25, aliases, time, recency) | Writing `remember` ops and settling `needs_decision` |
| Abstention: `none_p`, `in_context` | Its own prompt templates |
| Deterministic write rules, feedback log, eval harness | |

**Tephro never makes an LLM call or a network call.**

**Out of scope:** persona and character state, chat summarisation, categories, `observe()`,
the 3D viewer, and multilingual support in v1.

---

## 2. One contract on every binding

The same API in Rust, Python (PyO3), Node (napi) and an MCP server binary.

```text
recall(query, k=8, exclude=[], filters={when, about, type}, as_of?) ->
  { status, items[{ulid, text, p, why[], source, validity, in_context}],
    none_p, margin, pool_size, timing_us }

resolve(conv_id, turns, k_max=8) ->
  { ...same fields...,
    inject_block?   # only when none_p < τ; k shrinks as margin grows
  }

get(ulids) -> full note text            # recall returns passages only

remember(op{op_id, text, type, source, entities, when, slot, about_turn}) ->
  { ulid, relation: new | duplicate | supersedes | contradicts | needs_decision,
    candidates? }

forget(ulid | confirmed query) -> { purged_from[], convs_to_rebuild[] }

feedback(turn_id, { used[], rejected[], correct_ulid? })
```

Field rules:

- **`why`** is a list of short, machine-readable tags, e.g. `["alias:Anna", "recent:2h",
  "bm25:interview", "time:2025-07", "cos_z:3.1"]`. A host LLM can judge from these, and a
  developer can debug from them.
- **`in_context`** marks memories that are probably already in the host's context, such
  as notes written earlier in the same conversation. Hosts can skip re-injecting them.
- **`remember` is idempotent on `op_id`**, so retries never create duplicates. Every
  note records `source` and `about_turn`.
- **The re-search loop** is a host calling `recall` again with `exclude`. It is capped at
  2 rounds, the cap is exposed in config, and each excluded item is logged as an implicit
  negative.

---

## 3. Retrieval and decision stack

1. **Candidates:** static potion embeddings, BM25, aliases, time spans and the
   recently-written channel, all as soft features, giving the top 30.
2. **Decision:** a listwise softmax with NONE, which produces `p`, `none_p` and `margin`.
3. **Gate:** as output fields, not a stage that removes results. `recall` and `resolve`
   always return `none_p` and `in_context`. `inject_block` is a documented function of
   those fields: emit only when `none_p < τ`, with k shrinking as the margin grows. τ
   ships from the global fit, chosen by precision at a fixed coverage, and hosts can
   override or ignore it.
4. **Version pinning:** τ and the decision parameters are versioned in the vault, so an
   upgrade never changes behaviour silently. Only an explicit `tephro refit` or a
   changelogged migration does.
5. **No transformer on the default path,** and no native ML runtime in the default
   package.
   - A cross-encoder or transformer reranker over the top k is an **opt-in plugin**.
   - It is gated on E1(d) showing ranking headroom.
   - Voice, phones and Steam Deck can't afford 100 ms or more next to a local LLM.

---

## 4. Learning loop

- **In the session:** rejections and corrections only exclude candidates for that
  conversation.
- **Always logged:** the shown set with ranks and propensities. Explicit corrections
  weigh more than `rejected`, which weighs more than implicit use.
- **Exploration** *(compromise)*:
  - off by default, and never in `resolve` auto-inject;
  - opt-in through a host config flag, at ≤ 5% of turns;
  - limited to swapping adjacent ranks (2↔3, 4↔5) inside the candidates the host
    already sees, so nothing worse is shown.
- **Learned aliases** need ≥ 2 independent corrections, a specificity check (IDF and fire
  rate) and an expiry. Title-name aliases cost 5 points of R@5 in the ablation.
- **Refit** *(compromise)*:
  - `tephro refit` runs offline, per vault, as L2 shrinkage toward the shipped global
    prior.
  - It is allowed from N ≥ 50 corrections, with the pull toward the prior scaled by
    1/N. In practice it stays close to the prior until about 200 labelled turns.
  - A new fit is kept only if it doesn't lose on a time-split and beats the prior on
    log-loss beyond its bootstrap CI. Otherwise the prior is kept, and the tool says so.
  - `tephro eval` prints the CI and the minimum detectable effect.
- **Global prior:** the hand-set weights, plus a synthetic set generated by one model
  family, labelled by another, and adjudicated by humans. It can also take opt-in
  contributions of parameter deltas or feature vectors only, with **no text**, under a
  published datasheet.
- **Telemetry:** opt-in, aggregate metrics only.

---

## 5. Forget, provably (the IR researcher held this; the developer agreed)

- Every derived artefact records the ULIDs it came from:
  - feedback log rows
  - learned aliases
  - embedding-cache entries
  - delta segments
  - fit snapshots
- `forget` purges everything that traces back to the ULID, marks the parameters stale,
  and returns `purged_from[]`. The next refit excludes those rows.
- **Tests, both required:**
  1. Grep the bytes on disk: no forgotten text anywhere.
  2. Lineage: no derived artefact refers to a forgotten ULID.
- **Known gap today:** the CLI's `embcache-<model>.json` is outside `forget`.

---

## 6. Hosting and packaging (the developer's top fight, agreed)

- **Packaging:** `pip install tephro`, `npm i tephro`, `cargo add tephro`, and an MCP server
  binary. The static model is bundled (~30 MB), with no configuration needed.
  Integration should take about 15 minutes.
- **Default deployment:** embedded and single-user, with one vault directory per user.
- **Multi-tenant hosting:**
  - one `Tephro` instance per tenant, in a pool keyed by `user_id` with LRU eviction and
    memory-mapped indexes;
  - a single writer per tenant, with snapshot-and-swap reads;
  - **never a shared index across tenants.**
- **Footprint:** ~1–2 MB per 1k-note user, plus one shared model, so about 10k tenants
  per box.
- **Writes** run asynchronously after the reply.

---

## 7. Metrics that count

- **Abstention:** gate AUROC; precision at fixed coverage and AURC. **ECE alone isn't
  enough**, because an always-NONE decision is "calibrated".
- **Ranking:** false injection at matched coverage; R@1 and R@k when the gate fires.
- **Candidates:** pool recall, split into **already-in-context vs new** referents.
- **Scale:**
  - Report pool recall at real size and padded to 100k with name-swapped distractors.
    That doesn't block v1, but it does block any "100k notes" claim.
  - Real vaults are 100–5k notes.
- **Forget compliance:** both tests in §5.

---

## 8. Before more modelling

1. **Human adjudication:** a human, or a model from a different family, adjudicates a
   sample of the Claude labels. E1(d) scored against Claude labels with a Claude model is
   circular.
2. **A second real user.**
3. **E1(d):** an LLM picks from the top 30. If it closes most of the ~55-point ranking
   gap, the recall path is the product, and M3/M4 stay unbuilt.

**Cut:** M1, M2, M5 (until E2), `observe`, categories, the viewer, multilingual in v1,
and candle on the default path.

---

## 9. Implementation status (2026-10-24)

| Item | State |
|---|---|
| `why[]`, `margin`, `none_p`, `in_context`, `pool_size`, `research_left`, `turn_id` on `Recall` | **Done** |
| `exclude`, `round` and hard filters (`when`, `about`, `type`) on `recall` | **Done** |
| `inject_block` gated by `none_p < τ` in `resolve`, with k set by the margin; τ versioned | **Done** |
| `remember`: `op_id` idempotency, `about_turn`, and all five relations | **Done** |
| Lineage-aware `forget`: vault, index, aliases, sessions, pending turns, feedback log, vector cache, params marked stale; byte and lineage test | **Done** |
| Feedback log (ids and numbers only; propensity field), session rejections | **Done**. Exploration itself is not built (off by default anyway) |
| `refit`: shrinkage toward the prior, ≥ 50 labels, time split, bootstrap CI gate, versioned params | **Done** |
| MCP server (`tephro-mcp`, stdio) with the six tools and host instructions | **Done**, smoke-tested |
| `tephro eval`: AURC, in-context vs new, simulated re-search, padded scale | **Done** |
| Learned aliases (≥ 2 corrections, specificity, expiry) | **Done**. A rare query word missing from the corrected note becomes an alias after corrections from 2 different conversations, if it occurs in at most 0.5% of passages (min 3) and isn't a stopword. Expires after 90 days unused; purged by `forget` |
| Vault lock (one process per vault) | **Done**: OS file lock in `.tephro/lock`; a second process gets "already open" |
| Automated MCP test over stdio | **Done** (`tests/mcp.rs`): initialize, tools, remember/duplicate, recall, feedback, an outside edit, the lock, forget, errors |
| Companion layer | **Done**: chat-log memory, `context` prompt block, LLM extraction, local HTTP server, Python package, example companion. LoCoMo: 79.7% answer accuracy, on par with the full conversation (78.3%) at 8× fewer tokens (TRAINING.md §8) |
| Live integration (DeepSeek over MCP) | **Run**. With the host calling `resolve` every turn, replies used the right memory 75% of the time (42% when the model had to search itself). Write, correct and forget worked. Two gaps it found are fixed: `remember` now returns `similar` and accepts `supersedes`, and `forget` tells the model not to re-save. In 4 reruns, every correction superseded the old note and nothing was re-saved (TRAINING.md §8) |
| E1 (d): LLM picking from the top 20 | **Run**. It ranks about as well as v1's top-1 (0.34–0.47 vs 0.40–0.45 R@1) but gets "none" right 91–94% of the time, so the host-pick `recall` path stays the default and no trained ranker for now (TRAINING.md §8) |
| Fast filters and pool cut | **Done**: type filter as a row bitmap, `as_of` from the time-sorted list, and the pool cut computes each key once. Resolve at 50k 6.1 → 3.2 ms; recall at 100k 4.2 → 3.4 ms; results identical |
| PyO3 and napi bindings; pip, npm and cargo packaging with the bundled model | To do |
| Snapshot-and-swap multi-tenant server | To do |
| Adaptive scan depth for large vaults (pool recall at 50k: 0.58 → 0.72) | **Done** |
| Optional reranking embedder (`from_notes_reranked`, `--rerank`) | **Done**, experimental (needs ONNX or a GPU to be practical) |
| Snapshot startup (`.tephro/snapshot.bin`, metadata reconcile, part of `forget` lineage) | **Done**: opening 50k notes went from 173 s to 4.6 s (`tephro open-bench`) |
| File watcher (`watch`) plus `sync` for outside edits, deletes and renames; own writes skipped by content hash; MCP server syncs before every call | **Done**: an outside edit is indexed in 13 ms at 1k notes and 135 ms at 50k; an idle `sync` takes 5 µs |
| Snapshot as an append log with in-place scrub (`snapshot.log`) | **Done**: an outside edit is applied in about 6 ms at any size (was 135 ms at 50k) |
| Index snapshot keyed by file hash (`index.log`), written at checkpoint/close, scrubbed by `forget` | **Done**: warm open at 50k is 1.6 s (was 4.6 s) |

**Measured with these changes** (consensus labels, static embedder, `--restructure`):
- **Pool recall** 0.967; **R@1** 0.45 (hand-set weights) / 0.43 (fitted).
- **AURC** 0.78 with the hand-set weights, **0.19 fitted**.
- **Already-in-context referents** are only 4 of 60, so the recency gain is mostly real.
- **Simulated re-search** (a host that spots a wrong top pick perfectly): right note
  found 45% on the first answer, 55% within 2 rounds, **62% within 3** (MiniLM: 42 /
  62 / **68%**).
- **Padded with recombined-sentence distractors:** pool recall falls to **0.85 at 5k
  notes and 0.58 at 50k.** These distractors reuse real sentences, so they are close
  to worst case. Still, no "100k notes" claim until candidate generation is improved
  (see TRAINING.md §8).
- **Latency:** `recall` takes 0.12 ms at 1k, 0.42 ms at 10k and 1.19 ms at 100k
  notes; `resolve` p50 is 0.32 ms on the eval companion.
