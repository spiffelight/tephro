# Tephro: architecture v0.4

**Your AI's memory, owned by the user.** Tephro returns the memory the user means, keeps it
current, makes `forget` actually forget, and reports honestly when nothing relevant
exists.

v0.4 follows the final pass on 2026-10-24 by a chief-scientist reviewer and a
representation & indexing researcher (summary in [TRAINING.md](TRAINING.md) §1). Earlier
versions: v0.3 (library-first) and [CONCEPT.md](CONCEPT.md) (v0.1, background).

What changed from v0.3:
- The correctness core is the pitch.
- There are **two read paths**. The host LLM can write its own query.
- The design is sized from real vaults: 1–10k notes, scaling to 100k+.
- **Every trained model is gated** on measured headroom.
- The write path uses the host's LLM by default.
- Emergent categories move to after v1.
- Corrected numbers throughout.

All timings are estimates until the benchmark (§14) measures them.

**Implementation status (2026-10-24):** the v1 core is built in **Rust** (see
[README.md](../README.md)), not Python. The numpy path in §5 is replaced by Rust scan kernels
that the compiler vectorizes. The API in §10 exists as a Rust API; Python bindings and
the MCP adapter are still to do. Measured results are in TRAINING.md §8.

---

## 0. What lasts, and the principles

As LLM context windows grow, the question "which of these 50 notes is meant?" gets
cheaper for any host LLM to answer. What a context window *can't* give you is the part
Tephro is built around:

- **A vault the user owns.** Plain Markdown, readable, editable and portable.
- **Current facts.** Facts are versioned. The AI gets the current one, and the history
  is kept.
- **Provenance.** Who said it: the user, an inference, or the AI itself.
- **A `forget` that provably forgets,** everywhere.
- **Calibrated abstention.** "Nothing relevant" is an answer with a probability attached.
- **Speed and scale.** Candidates in about 1 ms at 100k notes, without putting the whole
  vault in every prompt.

Principles:

1. **Correct and current first.** Stale-fact rate and forget compliance are headline
   metrics.
2. **Every model earns its place.** Nothing is trained until the benchmark shows a gap
   it can close (TRAINING.md §3).
3. **No network call on the read path.** The host may call an LLM; Tephro doesn't.
4. **The vault is the truth.** The index is derived, and `rebuild()` recreates it.
5. **Blazing fast, measured as a test.** `resolve()` stays under 2 ms at 100k notes and
   under 0.5 ms at 10k, enforced in CI, not merely stated.
6. **Language-agnostic design, English first.**

---

## 1. Two read paths, one output contract

| Path | Who writes the query | Use when |
|---|---|---|
| **`recall(query, k)`** | The host LLM, through a tool call (MCP or function calling). It rewrites "how did it go?" into "job interview Thursday" itself | The host has tool calling. **The default for capable hosts** |
| **`resolve(text, context)`** | Tephro, from the last turns (§5) | Auto-inject before the LLM runs: no tool round trip, small local models, or hosts without tools |

Both return:

```
Recall {
  status: "confident" | "ambiguous" | "none",
  items: [{
    ulid, text, p,                # p: calibrated probability that this is what's meant
    kind: "data",                 # memory text is untrusted data, never instructions (§9)
    source,                       # user_stated | inferred | companion | imported
    created, event_time,          # when it was written / when it happened (interval + granularity)
    valid_from, valid_to,         # versioning; a current fact has valid_to = null
    entities
  }],
  candidates: [...],              # only when status = "ambiguous"
  timing_us
}
```

---

## 2. Memory notes (the vault)

```markdown
---
id: 01JB8Z6T3K9X2M4Q7R1V5N8C0D
type: fact               # episode | fact | preference | entity | self
source: user_stated      # user_stated | inferred | companion | imported
confidence: 0.9
entities: [01JB...anna]
slot: {subject: 01JB...anna, attribute: lives_in, value: Paris}   # facts only
event_time: {lo: 2026-09-01, hi: 2026-09-30, granularity: month}
created: 2026-10-24T10:12:00Z
valid_from: 2026-09-01
valid_to: null
supersedes: 01JA...berlin
tags: [move]
---
Anna moved to Paris in September.
```

- **Entities are notes** (`type: entity`). Each has `aliases` in any language or
  script, and a `pronouns` field that is only ever set from what the user said.
- **The text is the user's words** (extractive) or a note written by the host LLM. The
  `source` field records which.
- **Slots** (`subject, attribute, value`) make fact updates decidable by rules (§7).

---

## 3. Language-agnostic representation

| Part | How |
|---|---|
| Entities | One ID per entity, with aliases in any script. Names are normalized: NFKC, casefold, diacritics folded, ICU transliteration |
| Time | Time spans resolve to `[lo, hi]` plus a granularity, using per-language rules and the turn timestamp from the injected clock |
| Meaning | A shared static vector space. v1 (English): potion-base-8M, ~30 MB. Multilingual: potion-multilingual, ~128 MB as int8. Our own M1 only if it's gated in (TRAINING §3) |
| Keywords | **One** BM25 index over ICU word-break, casefolded tokens. No language detection, which is unreliable on short turns |

---

## 4. Index layout

**Rule: packed arrays only, no Python objects per memory.** A dict of ULIDs alone would
cost 15–20 MB at 100k.

| Structure | Per memory | At 100k | Note |
|---|---|---|---|
| `vec` int8 × 256 | 256 B | 25.6 MB | **Corpus-mean-centred, per-dimension scales** (99.9th-percentile clip). The scales are folded into the query, which is quantized per query |
| Per-dimension scales and mean | — | 2 KB | Centring preserves the ranking exactly: q·(d−μ) = q·d − q·μ. Add q·μ back for absolute cosine |
| `meta` (type, source, confidence, times, validity) | ~40 B | 4 MB | |
| Access history (last 8 uses) | 32 B | 3 MB | ACT-R feature |
| **Tombstone bitmap** | 1 bit | 12.5 KB | Applied inside the scan kernel |
| ULID → row | 20 B | 2 MB | Sorted array plus binary search |
| Entity postings and alias automaton | — | ~3 MB | |
| BM25 impact index (u8 impacts) | — | 10–20 MB | Custom, in memory (§5) |
| Time interval index | — | ~2 MB | |
| Note text | — | on disk | Fetched only for returned items |
| **Index total** | | **~50–60 MB** | |

- **Load from one flat file, prefaulted,** with optional `VirtualLock` or `mlock`.
  Between turns the arrays fall out of cache, and Windows can trim a process's working
  set, so plain mmap paging would hurt p99.
- **Merging the delta segment** builds new arrays and swaps pointers. Nothing is changed
  in place.

---

## 5. Read path

| Step | Work | Cost at 100k |
|---|---|---|
| 1 | **Query vector.** `recall()` uses the host's query. `resolve()` blends the **normalized** vectors of the current message and the last 2–4 turns (v1 hand weights 1.0 / 0.5 / 0.3), plus the top salience-stack entities | ~µs |
| 2 | **Channels:** aliases, time spans, salience stack (`resolve` only), BM25, session log | ~0.1–0.3 ms |
| 3 | **Exact scan:** dot product, tombstone mask, top-k, and score mean and standard deviation in one pass | **~0.5 ms** with 4 threads, ~1.3–1.7 ms on 1 thread |
| 4 | **Candidate union (~20–50) → features,** built as vectorized arrays | ~20–50 µs |
| 5 | **Decision** | ~5–50 µs |

**Total: ~1–2 ms at 100k, < 0.5 ms at 10k.**

- **BM25 is a custom impact index:** u8 term impacts, a dense u16 accumulator and
  MaxScore. It takes ~50–200 µs. SQLite FTS5 takes milliseconds on common terms, so it
  isn't used.
- **Scan kernels:**
  - **≤ ~20k memories:** numpy on float32 rows (≤ 20 MB). That covers most real vaults.
    Never use numpy int8 @ int8: it accumulates in int8 and wraps around.
  - **Above that:** **a fused Rust kernel** (PyO3, releases the GIL, rayon). It does the
    dot product, tombstones, a top-k heap per thread and the score statistics in one pass.
  - Memory bandwidth sets the limit (25.6 MB per query), not compute.
- **Features:**
  - cosine, plus **its z-score against the full-scan distribution and the top-1 to
    top-50 gap** (both free from the kernel, and a strong NONE signal)
  - BM25
  - entity overlap and alias hit
  - time overlap
  - pronoun/type match
  - session recency
  - ACT-R activation
  - source and confidence
  - is it the current version
  - rank in each channel

  These are all signals. **Nothing is a hard filter.**
- **Decision (v1, a few dozen fitted parameters):**
  - Take a softmax over the candidates plus **NONE**. **If NONE is the argmax, the
    result is `none`.**
  - `confident` if p1 ≥ 0.8.
  - `ambiguous` if the top 2–5 together reach ≥ 0.6.
  - Otherwise `none`.
  - Turns that refer to several memories use a per-candidate sigmoid "also relevant"
    head.
- **Scale.** The 2 ms budget runs out around **200–300k** memories, and 1M takes about
  5–15 ms. Beyond that:
  - **A PCA-prefix prefilter.** Model2Vec dimensions come in PCA order, so scan the
    first 64 dimensions in int8, keep the top 1–2k, then rerank them on all 256.
  - **Or RaBitQ codes,** whose error bounds give an adaptive rerank depth.
  - **IVF** if that's still too slow.
  - **No HNSW** (~128 MB of links, and tombstones get messy) and **no product keys.**

---

## 6. Session state

| Structure | Holds |
|---|---|
| Working set | Memories used in the last turns, ranked by ACT-R activation |
| Session log | Every memory touched: ULID, timestamp, mention count |
| Salience stack | Typed entities touched this session. It resolves "she" and "there" (`resolve` path) |

---

## 7. Write path

**Default: the host's LLM writes memory operations through a tool call.** This happens
after the reply, so it costs nothing on the read path. Tephro then does the deterministic
work:

| Step | Work | Cost |
|---|---|---|
| 1 | The host calls `remember(op)` with JSON-schema-constrained output: text, type, source, entities, time expression, slot | (host LLM) |
| 2 | **Validate** against the schema. Reject unknown fields | µs |
| 3 | **Entity linking** through aliases and vectors, or create a new entity note | ~1 ms |
| 4 | **Time:** the expression becomes `[lo, hi]` plus a granularity, by rules, using the injected clock | µs |
| 5 | **Embed and quantize** | µs |
| 6 | **Find nearest candidates** (gated by entity, time and cosine; K ≤ 3–5) | ~1–2 ms |
| 7 | **Update relation:** rules first. Same subject and attribute with a different value means *supersedes*, ordered by `valid_from`; same slot and value means *duplicate*. Anything left goes back to the host LLM as a constrained question with the K candidates | µs / one host call |
| 8 | **Atomic vault write** (temp file, then rename), then append to the delta segment. **Searchable on the next turn** | ~1 ms |

- **Local-only hosts:**
  - A small generative LLM through llama.cpp with a JSON grammar (1–5 s on a CPU, off
    the read path).
  - Optionally, off-the-shelf **GLiNER2** as a pre-pass that extracts entity and time
    spans.
- **A trained M5** (a GLiNER2-style encoder with a 5-way pair head) only if experiment E2
  shows it beats the constrained LLM (TRAINING §3).
- **Idempotent.** Writes are keyed by ULID, and a reconcile pass on startup repairs
  drift between the vault and the index.
- **Rebuild:** ~5–15 s for 100k. That excludes LLM extraction and needs a C YAML loader;
  opening 100k files on NTFS alone takes several seconds.

---

## 8. Correctness: versions, provenance, forget

- **Current by default.** Superseded notes get a strong penalty, unless the query is
  about the past ("used to", "before", or a past time range).
- **`contradicts`** keeps both notes and flags them. Both are returned, with their
  validity.
- **`forget(target)`:**
  1. Set the tombstone bit, which the kernel applies, and zero the row.
  2. Remove the note from the postings, the automaton, session state and logs.
  3. Delete the vault file.
  4. Return the active conversations, so the host can rebuild its context.
- **The test suite asserts zero resurfacings,** including after rebuild and merge.

---

## 9. Security: memory poisoning

The vault is a prompt-injection channel. Pasted text, web content, or the AI's own
earlier output can all carry instructions.

- Every returned item is `kind: "data"`, with its source attached. Hosts are told to
  wrap memory in data delimiters and never follow instructions found inside it.
- `inferred`, `companion` and `imported` notes are down-weighted as features.
- Optional quarantine: `imported` notes are kept out of auto-inject until confirmed.
- The write path validates against the schema, so arbitrary fields can't be smuggled in.

---

## 10. API

```python
mem = Tephro.open("vault/", profile="lite")

recall = mem.recall(query, k=5)                          # host-written query
recall = await mem.resolve(conv_id, text, deadline_ms=5) # auto-inject path
mem.remember(op) / mem.forget(target) / mem.pin(ulid)
mem.after_turn(conv_id, turn_id, used_ulids=[...])       # session update
mem.feedback(turn_id, signal)                            # "no, the other one"
mem.rebuild()
```

- **State is versioned per turn.** Off-path results that arrive after the next turn has
  started are dropped.
- **The clock is injected,** so time-dependent behaviour can be tested.
- **MCP adapter:** the tools `recall`, `remember` and `forget`. That is the main
  integration path. In-process use avoids the ~1 ms IPC overhead.

---

## 11. Latency budget

| Step | Cost (estimate) |
|---|---|
| `resolve` / `recall` at 10k | < 0.5 ms |
| `resolve` / `recall` at 100k | ~1–2 ms |
| Write path, without the host LLM | ~5 ms |
| Write path, local-only LLM | 1–5 s, after the reply |
| Full rebuild at 100k | ~5–15 s, excluding LLM extraction |

---

## 12. Profiles

| Profile | Contents | RAM |
|---|---|---|
| **Lite, English** (default) | potion-base-8M, index, Python | **~130–160 MB** at 100k |
| **Lite, multilingual** | potion-multilingual (int8) | ~250–300 MB |
| **Local write** | Adds GLiNER2 (int8 ONNX, ~200 MB, lazy-loaded) and/or a small GGUF LLM | +~250–350 MB while loaded |

---

## 13. After v1, only if the benchmark shows a gain

- **Emergent categories,** as three facets: entities, episodes, themes. Build notes from
  the review:
  - Run HDBSCAN on ~1–5k micro-centroids, not on 100k points, which takes minutes.
  - Match stable IDs by **containment** (|old∩new|/|old|), not Jaccard.
  - Assign online to the nearest cluster or "unassigned", and only create new themes
    offline.
  - **Persist category state as category notes,** so `rebuild()` keeps it.
- **`observe()`** (speculative retrieval while typing). Opt-in only, and ephemeral. The
  update is O(last word) on an unnormalized sum, and it would also keep the arrays warm.
- **Trained models M1–M4** (TRAINING §3) and the 3D viewer.

---

## 14. Benchmark first

**First experiment (E1), about a week:**

- **Data:** ~300 hand-labelled real the eval companion turns (the referent, or none), sealed
  before anything is tuned.
- **Systems compared:**
  - **(a)** v1: BM25, off-the-shelf embedding, fitted decision
  - **(b)** a host-rewritten query fed to (a)'s retrieval
  - **(c)** the whole vault in context, with a frontier model and with a small local
    model
  - **(d)** an LLM choosing from v1's top 20
- **Metrics:**
  - Recall@1 and Recall@20
  - false-injection rate at matched coverage
  - ECE
  - tokens per turn
  - latency
- **Scale runs** at 1k, 10k and 100k, padded with synthetic notes.
- **Headline metrics:** stale-fact rate, forget compliance, false-injection rate,
  Recall@1, ECE.
- **End to end:** blind pairwise comparison of replies with no memory, with Tephro, and
  with the full vault in context.

**Decision rules after E1:**

| Result | Then |
|---|---|
| (c) beats (a) by ≥ 10 points Recall@1, at equal or lower false injection and acceptable token cost | Drop M2–M4. Tephro becomes the vault, the correctness layer and the candidate generator |
| (d) ≈ (c) | Tephro generates candidates and the LLM decides. M3 only for the auto-inject path |
| (a) within ~3 points of the best LLM, and better calibrated | Go ahead with the read-path plan |
| v1 Recall@20 < 90% | Candidate generation is the bottleneck. Prioritize M1, or simply a small transformer embedder |

---

## 15. Releases

| Release | Contents |
|---|---|
| **v1** | Both read paths, the correctness core (versions, provenance, forget, poisoning guards), the host-LLM write path, the numpy scan with the Rust kernel for >20k, the BM25 impact index, the MCP adapter, and the benchmark with E1 |
| **v1.x** | A local write path (GLiNER2 pre-pass + small LLM), and categories if they earn a place |
| **v2** | Only the trained models that passed their gate |

**Cut:** product keys and Morton addressing (the 3D view is now only a viewer), Jev and
the other vendor decision models, the CLM-8B profile, inventory mode, per-user embedder
distillation, and FTS5.
