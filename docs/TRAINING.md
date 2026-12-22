# Tephro: reviews and the gated training plan

This document goes with [ARCHITECTURE.md](ARCHITECTURE.md) v0.4. It records four reviews
from 2026-10-24 and turns them into a plan where **each model is trained only after a
measurement shows it is needed.**

Vendor claims (Jev, CLM-8B, GLiNER2.5-Decide, Qwen 3.5, Gemma 4) are treated as
unverified. Nothing in this plan depends on them.

---

## 1. What the reviews concluded

| Review | Main point |
|---|---|
| **Companion architect** (round 1) | The design decides *which* memory but not *whether* to mention it. **Scope decision:** Tephro only fetches the correct memory, and the host AI handles phrasing, tact and persona. The reviewer's points on correctness stayed in scope: versioned facts, provenance, a real `forget`, private typing |
| **Neural IR scientist** (round 1) | The query must include conversation context. The decision should be listwise with NONE. Masks should be soft, BM25 should come back, and event time should be separate from creation time. Bit-distance merging destroys data. The 300-turn gold set was being used for everything |
| **Chief-scientist reviewer** (final) | The value that lasts is the vault, current facts, provenance, `forget` and calibrated abstention. Picking a referent is what host LLMs get better at, so add **`recall(query)`**, benchmark against **LLM baselines** before training anything, gate every model, default the write path to the host LLM, and cut categories from v1 |
| **Representation & indexing researcher** (final) | The base is sound (static 256-d vectors, exact int8 scan, no product keys). It corrected the quantization (per-dimension, centred), the decision rule, the BM25 implementation (not FTS5), the scan costs (fused Rust kernel), the scale point (~200–300k), RAM figures, HDBSCAN cost and how `forget` is implemented. **M5 figures were inconsistent:** a GLiNER2-style model is ~200–280M parameters, ~200 MB int8, ~50–250 ms on a CPU |

The chief scientist's M5 advice (host LLM by default) and the indexing researcher's
(GLiNER2 encoder) are reconciled this way: **v1 uses the host LLM with schema-constrained
output plus rules. GLiNER2 is an optional pre-pass for spans. A trained M5 must win
experiment E2.**

---

## 2. Experiments before any training

### E1: is the read path worth building? (~1 week)

Defined in ARCH §14. the eval companion's real turns, hand-labelled and sealed, are compared across
four systems:

- (a) v1
- (b) a host-rewritten query
- (c) the whole vault in context
- (d) an LLM choosing from the top 20

The decision rules in ARCH §14 decide which of M1–M4 stay on the plan.

### E2: does a trained write model beat the host LLM?

- **Data:** held-out the eval companion (conversation → note) pairs, plus synthetic slot-update
  cases (moved city, new job, a birthday each year).
- **Systems:**
  - (a) the host LLM with a JSON schema and the rules from ARCH §7
  - (b) a small local LLM through llama.cpp with a grammar
  - (c) off-the-shelf GLiNER2 spans with rules
  - (d) a fine-tuned GLiNER2-style encoder with a 5-way pair head (only built if (a)–(c)
    leave a gap)
- **Metrics:**
  - update-relation accuracy (new / duplicate / elaborates / supersedes / contradicts)
  - entity-linking accuracy
  - event-time interval IoU
  - schema-violation rate
  - CPU latency

### Trustworthy evidence

- **Seal the real test set** before any generator or model is tuned, and pre-register
  the metrics.
- **Report the minimum detectable effect.** With about 75 conversations, bootstrap
  confidence intervals will be several points wide.
- **One labeller is a known weakness.** Recruit 3–5 consenting users for a second real
  set, and have a second person adjudicate a sample.

---

## 3. Models and their gates

| # | Model | Size | Train it only if… |
|---|---|---|---|
| **M1** | Static embedder: Model2Vec distilled from a sentence-transformer teacher (English first), fine-tuned with InfoNCE on hard negatives, with query-side token weights. One global model | 25–50 MB (vocabulary pruned to ≤ 100–200k tokens) | v1 Recall@20 on real turns < 90%, and a small transformer embedder isn't simpler |
| **M2** | Context query encoder: weights per role and position, plus a 256×256 projection | ~66k params | The `resolve()` path falls behind the `recall()` path on callback and pronoun turns |
| **M3** | Decision head: a set transformer over the top-20 features plus NONE, with sigmoid heads for multiple referents and temperature calibration | < 100k params | The fitted v1 decision falls behind "LLM over the top 20" on false injection or ECE, **and** there are thousands of real labels |
| **M4** | MiniLM-class cross-encoder reranker | 22–33M | Deferred. The host LLM already reranks in E1 (d) |
| **M5** | Write model: a GLiNER2-style encoder for spans and typed decisions, with a 5-way pair head over [new ⟂ candidate], batched over K ≤ 3–5 candidates | ~200–280M, ~200 MB int8 | It wins E2 by a clear margin, or target hosts often have no LLM available on the write path |

Training costs, if a model is gated in:
- M2 and M3 train in minutes on a CPU.
- M1 takes minutes to hours.
- M5 takes about 1–2 h on the RX 9060 XT, if PyTorch works on it (checked in T0). If
  not, a few hours of cloud GPU.

---

## 4. Data

### Real

**the eval companion** (`datasets/eval-vault/`, personal, never published):
- 122 vault notes
- 75 conversations
- 62 note histories
- 5 dismissed memories, which serve as real "don't store this" negatives
- character and reflection state

Many notes quote the conversation they came from. That gives (conversation → note,
turn → referent) pairs for E1, E2 and the sealed test set.

the eval companion's notes were likely written by an LLM. **The labels in the sealed set are
hand-checked.**

**From use:** the feedback API records corrections, ambiguity resolutions and
`used_ulids`. Exploration runs on a small share of turns, with logged propensities.

### Synthetic (only for models that pass their gate)

- **Generate with one model family, label with another,** and have humans adjudicate a
  stratified sample of at least 200 turns, reporting agreement.
- **Personas with planted fact changes,** near-duplicates, aliases and fuzzy event
  times. Vaults are padded to 1k, 10k and 100k notes with name-swapped distractors.
- **Round-trip filter:** a second model has to recover the referent. Turns it can't
  recover are **dropped, not relabelled as ambiguous,** so "hard" never gets taught as
  "ambiguous".
- **Report the sim-to-real gap directly:** a model trained on synthetic data, tested on
  the sealed real set, against v1. **If it doesn't beat v1 there, stop spending on the
  generator.**

---

## 5. Evaluation

| Area | Metrics |
|---|---|
| Headline | **Stale-fact rate, forget compliance (0 resurfacings), false-injection rate, Recall@1, ECE** |
| Retrieval | Recall@5/20, MRR, per-channel candidate recall, sliced by reference kind and antecedent distance |
| Against LLMs | The E1 systems at matched coverage, plus tokens per turn |
| Write path | The E2 metrics |
| End to end | Blind pairwise reply quality: no memory vs Tephro vs full context |
| Systems | `recall`/`resolve` p50/p99 at 1k, 10k and 100k, cold and warm; RSS; rebuild time |
| Security | Injection payloads planted in memories never change the host's behaviour, given the documented data delimiters |

---

## 6. Phases

| Phase | Deliverable | Done when |
|---|---|---|
| **T0** | Minimal v1 (vault reader, numpy scan, BM25 impact index, aliases, fitted decision, `recall`/`resolve`/`remember`/`forget`), labelling of ~300 the eval companion turns, the baselines, and the PyTorch check on the RX 9060 XT | E1 has run and its decision is recorded |
| **T1** | The correctness core: slot facts, supersession, provenance, the tombstone `forget`, poisoning guards, and the forget-compliance and stale-fact tests | Headline metrics are reported |
| **T2** | E2 on the write path | Write-path decision is recorded |
| **T3** | The Rust kernel and the 100k scale benchmark | The latency test passes in CI |
| **T4+** | Only the models and features that passed their gates (§3, ARCH §13) | Each beats v1 on the sealed real set |

---

## 7. Models used without training

| Role | Model |
|---|---|
| Embedder (v1) | potion-base-8M (English) or potion-multilingual |
| Write path (default) | The host's LLM, schema-constrained |
| Write path (local-only) | A small GGUF LLM (Qwen 3.5 0.8–2B or Gemma 3 1B) through llama.cpp with a grammar. Off-the-shelf GLiNER2 as a span pre-pass |
| Teacher (only if synthetic data is gated in) | Strong hosted models from **two different families**: one generates, the other labels |

To verify before use: the current release, size, licence and language coverage of
GLiNER2 (English-only backbone), Qwen 3.5 and Gemma, on their official pages.

---

## 8. T0 results (2026-10-24)

### Latency

`tephro bench`, synthetic notes, release build, this desktop:

| Notes | `recall` p50 | p99 | Vectors |
|---|---|---|---|
| 1k | 69 µs | 102 µs | 1.0 MB f32 |
| 10k | 350 µs | 447 µs | 10.2 MB f32 |
| 100k | 1.09 ms | 1.29 ms | 25.6 MB int8 |

This meets the v0.4 targets (< 0.5 ms at 10k, ~1–2 ms at 100k). Building the index takes
2.3 s for 100k notes. The synthetic top-1 figure is not an accuracy measure: the notes are
random draws from a 120-word vocabulary.

### E1, system (a) only

Run with `tephro eval --fit` on the eval companion's copy: 122 notes (1,152 passages) and 320
labelled user turns. 91 turns refer to a memory and 229 need none. `resolve` p50 is
243 µs and p99 1.2 ms.

| Decision | R@1 | R@5 | Right note in pool (30) | Confident | False injection | Missed | None correct | ECE |
|---|---|---|---|---|---|---|---|---|
| Hand-set weights | 0.374 | 0.637 | **0.857** | 4.1% | 2.5% | 41.8% | 79.5% | 0.162 |
| Fitted, 5-fold CV by conversation | 0.341 | 0.626 | 0.857 | 0% | 0% | 97.8% | 100% | **0.048** |

Adding note recency and note length as features raised R@1 from 0.297 to 0.374. The
fitted decision is calibrated but almost never confident: at a confident threshold of 0.3
it covers 2.5% of turns with 38% precision. **The features do not separate the right note
well enough to inject it confidently.**

**Decision by the ARCH §14 rules:** the right note is among the candidates for only
**86% of referent turns, below the 90% bar**, so **candidate generation is the
bottleneck.** The next step is a better embedder: a small transformer embedder, or M1.
Decision features alone won't get there. The fitted decision is calibrated enough to
fall back to `none` safely in the meantime.

### Embedder comparison and the recency channel

The 86% pool recall above was below the 90% bar, so two things were tried:

- **Small transformer embedders.** bge-small-en-v1.5 (CLS pooling, retrieval
  instruction on queries) and all-MiniLM-L6-v2 (mean pooling), run on the CPU in pure
  Rust through candle. Built with `--features transformer`, which is on by default.
- **A recency channel.** Notes written in the last 12 h (at most 8, newest first) join the
  candidate pool even without a text match, because many turns continue a thread whose
  note was written minutes earlier.

| Embedder | Recency channel | Pool recall | R@1 (fitted, CV) | R@5 (fitted, CV) | Index build, 1,152 passages | `resolve` p50 |
|---|---|---|---|---|---|---|
| potion-base-8M (static) | no | 0.857 | 0.341 | 0.626 | 0.16 s | 0.24 ms |
| potion-base-8M (static) | yes | **0.912** | 0.363 | 0.615 | 0.16 s | 0.24 ms |
| bge-small-en-v1.5 | no | 0.879 | 0.264 | 0.747 | 111 s | 343 ms uncached |
| bge-small-en-v1.5 | yes | **0.923** | 0.275 | 0.725 | (cached) | 0.11 ms cached |
| all-MiniLM-L6-v2 | yes | **0.923** | **0.385** | **0.736** | 51 s | 161 ms uncached |

Uncached `resolve` embeds up to 5 recent turns, some of them long. A single short query
is well under 0.2 s wall time, including process start.

**What this means:**

- **The 90% bar is passed** by every embedder once the recency channel is on. The
  channel did more than the embedders did: it adds 5–6 points, against 1–2 for a
  transformer.
- **Candidate generation is no longer the bottleneck. Ranking and the decision are.**
  R@1 stays at 0.28–0.39, and the calibrated decision still almost never says
  `confident`. Its best result is MiniLM at threshold 0.3: 3.1% of turns covered at 50%
  precision.
- **Next, following ARCH §14:**
  - Run E1 (d), an LLM choosing from the top 20, to measure how much ranking headroom
    there is. Only then build M3 or M4.
  - MiniLM is the best transformer here: about 2x faster than bge and better ranked.
- **Transformers on this CPU are slow under candle,** at 44–96 ms per passage. Indexing
  100k notes would take hours, so the transformer path suits small vaults. Faster
  options: ONNX Runtime (also DirectML on the RX 9060 XT), quantized weights, or using
  the transformer only to rerank the top 50.

### Restructuring the eval companion's notes (mechanical, no LLM)

Static embedder with the recency channel, on the same 320 labels:

| Change | Pool | R@1 (hand) | R@5 | Effect |
|---|---|---|---|---|
| None (baseline) | 0.912 | 0.374 | 0.626 | — |
| Strip generated boilerplate | 0.912 | **0.396** | **0.637** | Small gain; **kept** (`--restructure`) |
| Index long chapters by their opening only | 0.890 | 0.275 | 0.549 | **Worse.** Chapter text is what users talk about ("nobody died in that scene"), so chapters are memories here |
| Names from titles as aliases (98) | 0.912 | 0.374 | 0.582 | **Worse.** Names like the setting's own name occur in many turns and pull in the wrong notes; specificity drops from 0.82 to 0.72 |

**Lesson:** reformatting alone buys about 2 points. The misses that remain are vague
turns ("here you go", "what were you coming back to?"). Those depend on the thread the
turn belongs to, not on how a note is formatted.

### Second labeller: Codex (a different model family)

Codex (codex-cli 0.164, run read-only) labelled 288 turns **blind**, with the same policy
text and the note catalog, without seeing Claude's labels or v1's candidate pools. The
intimate conversation was left out to limit what was sent: 34 turns, all labelled "none".

| Agreement | Value |
|---|---|
| Turn needs memory or not | 85.7% agreement, **Cohen's κ 0.67** (substantial) |
| Turns where both say a memory is needed | 71 |
| …sharing at least one note | 84.5% |
| …picking the same set | 38 of 71 |

**Consensus set** (`labels-consensus.jsonl`, 234 turns): both say "none", or both share at
least one note, keeping only the shared notes as gold. Run with `--restructure`:

| Embedder | Pool | R@1 (fitted, CV) | R@5 (fitted, CV) | Best confident operating point (CV) |
|---|---|---|---|---|
| potion-base-8M | **0.967** | 0.433 | 0.667 | 0.4% of turns at 100% precision |
| all-MiniLM-L6-v2 | **0.967** | **0.467** | **0.750** | **2.6% of turns at 83% precision** |

**What changes:**

- **Part of the earlier weakness was label noise.** On turns that both labellers agree on,
  pool recall is 97% and R@1 reaches 0.47.
- **Ranking is still the gap.** The decision is still very conservative, but now it is
  right when it does speak up.

The consensus set is the best test set available until a human labels a sample.

### Candidate generation at scale (consensus labels, padded to 50k notes)

**Distractors (two kinds, both seeded and reproducible):**

| Kind | Made from | Difficulty |
|---|---|---|
| `recombine` | 2–4 random sentences from the vault's own notes | Near-copies of real notes, close to worst case |
| `chatter` | 2–4 random sentences from the assistant's own replies in the conversations | Same topics and style, but not memories |

Both are dated in 2025, before the real notes.

**Per-channel recall of the right note (note level), at 50k:**

| Channel | @30 | @100 | @300 | @1000 |
|---|---|---|---|---|
| Vector only (recombine / chatter) | 0.60 / 0.47 | 0.70 / 0.58 | 0.75 / 0.65 | 0.85 / 0.77 |
| BM25 only | 0.40 / 0.43 | 0.50 / 0.48 | 0.72 / 0.63 | 0.90 / 0.82 |
| Best of both | 0.67 / 0.57 | 0.75 / 0.70 | 0.87 / 0.80 | 0.97 / 0.92 |

The right note is in the deep lists, but the old 64-passage scan cut it off.

**Pool recall at 50k (recombine / chatter):**

| Setup | Pool @30 | Pool @100 | R@1 | `resolve` p50 |
|---|---|---|---|---|
| Old default (scan 64 passages) | 0.583 / 0.550 | — | 0.22 / 0.27 | ~1.8 ms |
| **Adaptive depth** (scan `max(64, passages/50)`, ≤1000), **now the default** | **0.717** / — | 0.883 / — | 0.22 | 6 ms |
| Adaptive depth + MiniLM rerank of the top 300 | **0.783 / 0.717** | **0.900 / 0.850** | 0.22 / 0.28 | 7 ms cached; indexing ~23 ms per passage (20 min for 52k) |

**Findings:**

- **Pool recall at 50k is back to 0.72** by default (0.78 with MiniLM), and 0.85–0.90 for
  hosts that take 100 candidates. Not all the way back to 0.97, but the right note is
  available to a host LLM that picks from a larger list.
- **Top-1 does not move with scale fixes** (0.22–0.28 at 50k). Ranking among look-alike
  notes is the open problem: the decision features, or the host LLM (E1 d).
- **Cost:** `recall` now takes 0.15 ms at 1k notes, 0.85 ms at 10k and 4.0 ms at 100k
  (was 0.12 / 0.42 / 1.19 ms). Still far below an LLM's first token.
- **The MiniLM rerank** adds 6–17 points of pool recall at a 30-item cut, but needs a
  transformer pass over every passage. With candle on this CPU that is impractical
  above ~10k notes. It needs ONNX Runtime or a GPU before it becomes a default.

### File-system ideas borrowed from MFT scanning

| Idea | Measured | Verdict |
|---|---|---|
| Read the MFT or USN journal directly | Not built: needs admin, NTFS only | **No.** Breaks portability, and plain walks are fast enough |
| One snapshot file instead of opening every note | 50k notes: **7.5 s** per file vs **0.35 s** from a 37 MB snapshot (22×); 10k: 1.6 s vs 79 ms | **Yes, worth building** for startup and `rebuild` on large vaults |
| Metadata-only scan for changes (size, mtime) | 66 ms at 50k notes | **Yes.** It's the cheap reconcile against the snapshot. A file watcher (`notify`) avoids even this after startup |
| File creation time as a fallback note date | Matches frontmatter within 1 h for 24 of 31 dated notes, but **6 gold notes get dates after the turn that cited them**, because safe writes (temp file + rename) reset creation time. Pool recall fell from 0.967 to 0.850 | **No.** The date must live in the note. Kept behind `TEPHRO_FS_DATES` for experiments |

### Snapshot startup and file watcher (built)

`tephro open-bench` on synthetic vaults (Windows, this desktop):

| Notes | `open`, no snapshot | `open`, snapshot (unchanged) | After one outside edit | Watcher: outside write → indexed | Outside delete → purged | Idle `sync` |
|---|---|---|---|---|---|---|
| 1k | 6.0 s | **0.13 s** | 0.13 s | 13 ms | 9 ms | 4 µs |
| 10k | 54 s | **0.95 s** | 0.92 s | 30 ms | 24 ms | 4 µs |
| 50k | 173 s | **4.6 s** | 4.7 s | 135 ms | 112 ms | 5 µs |

- **Reading files** at 50k: 169 s → 0.67 s (about 250×). Opening each file costs about
  3–6 ms on this machine, even for recently read files. The likely cause is real-time
  antivirus scanning; I haven't verified that.
- **What's left of startup** is indexing (embedding plus BM25), 3.9 s at 50k. An index
  snapshot is the next step.
- **Watcher updates** take 100+ ms at 50k because they rewrite the whole snapshot (37 MB)
  so edited-out or deleted text doesn't linger. An append log with compaction would make
  that cheaper.

### Prototypes: snapshot as an append log (option 1) and an index snapshot (option 4)

`tephro proto-bench <vault> --edits 200`, on the synthetic vaults. These are prototypes;
the library still uses the full-rewrite snapshot.

**Option 1: append-only log with in-place scrub**

| Notes | Per edit, log (no fsync / fsync) | Per edit, full rewrite today | Log load | Compaction |
|---|---|---|---|---|
| 1k | 30 µs / 0.98 ms | 2 ms | 1 ms | 1 ms |
| 10k | 33 µs / 0.98 ms | 7 ms | 7 ms | 7 ms |
| 50k | **32 µs / 1.0 ms** | **101 ms** | 37 ms | 113 ms |

Checks:
- After 200 edits and one delete, **0 old versions of edited text remain** in the file, and
  the deleted note is gone.
- A torn (half-written) tail record is ignored on load and cut off at the next append.
- Dead space after 200 edits is 0–16%, so compaction is rarely needed.

**Option 4: index snapshot (vectors, BM25, snippets)**

| Notes | Index build today (passages + embed + BM25 + snippets) | Index snapshot load | `open` estimate today → with snapshot | On disk |
|---|---|---|---|---|
| 1k | 65 ms | 7 ms | 72 → **14 ms** | 1.0 MB vectors, 0.3 MB BM25, 0.4 MB snippets |
| 10k | 669 ms | 12 ms | 742 → **85 ms** | 10.4 / 3.4 / 3.8 MB |
| 50k | 3,419 ms (embed 1.9 s, BM25 1.3 s) | 56 ms | 3,790 → **426 ms** (9×) | 52 MB f32 vectors (13 MB as int8), 17 MB BM25, 19 MB snippets |

BM25 round-trips identically.

**What a full implementation needs:**
- **Index files are derived data,** so they fall under `forget`. Vectors are fixed-size
  rows, so zeroing one in place is trivial. Snippets hold text, so they get the same
  in-place scrub as the log.
- **The index snapshot should be written at idle or shutdown,** keyed by each note's file
  hash, so `open` re-indexes only notes that changed since.
- **fsync:** batch it rather than paying about 1 ms per edit, and always fsync before
  reporting a `forget` as done.

### Built: snapshot log and index snapshot

Implemented in the library:
- `reclog.rs`: an append-only keyed log with in-place scrub, torn-tail repair, repair of
  an unscrubbed old copy left by a crash, and compaction.
- `.tephro/snapshot.log` holds file bytes; `.tephro/index.log` holds, per note: file hash,
  embedder, passage size, and per passage the token count, term counts and vector.
- Index records are written at `checkpoint`: on drop, every 20 MCP calls, or when the host
  calls it. Records are keyed by file hash, so `open` re-embeds only new or edited notes.
- `forget`, and deletes picked up by `sync`, scrub both logs in place and fsync before
  returning.

`tephro open-bench` (same synthetic vaults as above):

| Notes | Cold open (no logs) | **Warm open** (before → now) | Open after one outside edit | Outside edit applied (before → now) | Delete applied (before → now) | `forget` | Logs on disk |
|---|---|---|---|---|---|---|---|
| 1k | 5.3 s | 0.13 s → **0.07 s** | 0.07 s (1 note re-indexed) | 13 → **6 ms** | 9 → **3 ms** | 1.8 ms | 0.6 + 1.5 MB |
| 10k | 52 s | 0.95 s → **0.34 s** | 0.38 s | 30 → **7 ms** | 24 → **1 ms** | 2.7 ms | 5.8 + 15 MB |
| 50k | 157 s | 4.6 s → **1.59 s** | 1.58 s | 135 → **6 ms** | 112 → **1 ms** | 1.7 ms | 29 + 77 MB |

- **Edits are now constant-time** in vault size: about 6 ms through the watcher, about 2 ms
  for `forget`.
- **Warm open at 50k is 2.9× faster** (4.6 s → 1.6 s), short of the prototype's 0.43 s
  estimate. Decoding the 77 MB index log and rebuilding the BM25 term map from strings
  costs about 0.8 s each.
- **Next steps if startup matters more:**
  - a shared term dictionary instead of per-note term strings
  - f16 vectors (halves 52 MB)
  - memory-mapping the vector block
- **The one-time checkpoint after a cold open** costs 1.7 s at 50k; later checkpoints only
  write changed notes (≈1 ms each).
- **Tests:** 41 pass, covering:
  - reuse after reopen, re-indexing only edited notes
  - a reused index ranking exactly like a fresh one
  - scrubbed text absent from both logs after `forget`, after outside deletes, and after
    an edit replaces old text
  - torn tails, crash leftovers and compaction
  - replacing the old `snapshot.bin`
  - Tephro's own writes reopening without a re-read

### E1 (d): an LLM picks from v1's top 20

**Setup:** Codex (a different model family) saw each turn (two previous messages plus the
user message) and v1's top 20 candidates as id, title and a 160-character excerpt, and
answered with one id or `none`. The intimate conversation was left out, leaving 286
turns. `tephro export-pick` / `tephro score-pick`.

| Labels | System | R@1 (referent turns) | "none" right | Wrong memory handed over (share of all turns) |
|---|---|---|---|---|
| Claude labels (independent of Codex), 91 referent / 195 none turns | v1 top-1, always used | 0.396 | 0 | 0.874 |
| | **v1 decision** (only when `confident`) | 0.044 | **0.979** | **0.028** |
| | **LLM picks from top 20** | **0.341** | 0.908 | 0.129 |
| Consensus labels (partly circular: Codex co-labelled), 60 / 174 turns | v1 top-1, always used | 0.450 | 0 | 0.885 |
| | v1 decision | 0.067 | 0.977 | 0.026 |
| | LLM picks from top 20 | 0.467 | 0.937 | 0.103 |

**What it says:**

- **The LLM does not rank better than v1's top-1.** It gets 0.34 against 0.40 on
  independent labels, and 0.47 against 0.45 on the consensus labels. By the ARCH §14
  rule, the ranking stays and a trained ranker isn't justified yet.
- **Part of the remaining gap is label ambiguity, not ranking.** The two labellers picked
  the same exact referent set on only 38 of 71 turns. With labels this uncertain, a top-1
  score near 0.4–0.5 may already be close to the ceiling.
- **The two paths trade off differently:**
  - **v1's decision is the safe auto-inject path.** It hands over a wrong memory on under
    3% of turns, but finds only 4–7% of the referents.
  - **The host LLM picking from the shortlist** finds 7× more of them (34–47%), at the
    cost of a wrong pick on 10–13% of turns.
  - This confirms the module split: **`recall` plus the host's pick is the main path.
    `resolve`'s gated block is the conservative fallback** for hosts that can't call
    tools.
- **Caveats:** the LLM saw only short excerpts (calling `get` would show it the whole
  note), and the labels come from one user.

### Caveats

- **Who labelled:** Claude (`claude-opus-5-5`), as you asked, not you. That makes it one
  labeller with no second check. Any LLM baseline in E1 (b–d) that uses a Claude model
  would be scored against Claude's own judgement, so a human pass on a sample is needed
  before comparing.
- **Labelling policy:**
  - A referent is a note that already existed at the turn and that the AI should see to
    answer correctly.
  - Notes written *from* that turn don't count.
  - Two open-ended turns ("tell us a memory of us two", "look over your notes") were
    skipped.
- **Time-travel leakage:** 37 of 122 notes have no recoverable creation date, so
  `as_of` can't hide them on earlier turns. Long story notes (EV-1, Grave of Halos) show
  up in most pools partly because of this.
- **Not yet run:** E1 systems (b)–(d), which need an LLM, and E2.
- **Sample size:** 91 referent turns from one user give roughly ±10 points of confidence
  interval on R@1.

### Live integration: DeepSeek as the companion, Tephro over MCP (2026-10-24)

**Setup:** `eval/live_deepseek.py`.

- **Vault:** an imported copy (`tephro import-vault`, 122 notes) in a scratch folder.
- **Model and memory:** `deepseek-flash` with Tephro's tools (recall, get, remember, forget,
  feedback), with a short the eval companion persona.
- **Turns:** 100 consensus-labelled turns (60 referent, 40 none), each replayed `as_of` its
  own time with the 4 previous messages. The intimate conversation was excluded.
- **Judge:** a second DeepSeek call graded each reply against the gold label.
- **Two host designs:**
  - **tools only:** the model must decide to call `recall` itself.
  - **auto shortlist:** the host calls `resolve` before each turn and puts the top 8 into
    the system prompt as candidates.

| | tools only | auto shortlist |
|---|---|---|
| Referent turns: right memory reached the model | 17% | **80%** |
| Referent turns: **reply actually used the right memory** | 42% | **75%** |
| Referent turns: brought in a wrong memory | 3% | 7% |
| Referent turns: invented shared history | 10% | 12% |
| None turns: brought in a wrong memory | 2.5% | 5% |
| None turns: invented shared history | 15% | **7.5%** |
| Tephro call latency p50 / p95 | 0.5 / 8 ms | 0.8 / 7 ms |
| DeepSeek time per turn p50 | 2.1 s | 2.7 s |
| Tokens (100 turns) | 0.63 M | 1.01 M |

**Findings:**

- **The retrieval held up.** When a search ran, the gold note was in its results every
  time, and the model used it about 80% of those times.
- **The weak point is the model deciding to search.** In tools-only mode DeepSeek called
  `recall` on only 17% of referent turns. **Hosts should run `resolve` every turn**, and
  the README should say so.
- **The shortlist costs little.** Wrong-memory rates rise by 2–4 points, and invented
  history on none turns halves.
- **Tephro is 3–4 orders of magnitude faster than the model**, so it adds nothing noticeable
  to the reply time.
- **Write, update and forget work through a real model.**
  - It saved the scenario fact, recalled it, and saved the correction.
  - It answered the corrected city.
  - `forget` removed every note, and a byte scan found the name nowhere on disk.
- **Gap 1: corrections become separate notes.** The model didn't use slots, so the correction
  was a separate `new` note. `remember` gave no `related` hint, and the model resolved it by
  reading both.
- **Gap 2: deleted information can come back.** In auto mode, after `forget`, the model
  stored a new note saying "Mira's information is off-limits", which keeps the first name.
- **Model and harness quirks, handled:**
  - The model invented a tool from its conversation history (`run_project`), and Tephro
    returned a clean "unknown tool" error.
  - DeepSeek output limits can cut off long `remember` arguments, and they are rejected
    cleanly.
- **Both gaps fixed (same day):**
  - `remember` now returns `similar`: up to 3 current memories with cosine ≥ 0.6, scored
    with potion. The correction scored 0.92 against the old note, and 7 unrelated new
    facts listed nothing.
  - `remember` takes an explicit `supersedes`, which closes the old note and keeps it as
    history.
  - The MCP instructions and the `forget` result now tell the model never to save anything
    about a forgotten memory or the deletion.
- **Rerun of the scenario, 2× per mode:**
  - All 4 runs passed `supersedes` on the correction (relation `supersedes`).
  - Every run answered the corrected city.
  - No run re-saved anything after `forget`.
  - In 3 runs, `forget` left zero disk traces. In the fourth, the model asked the user to
    confirm before deleting; the scripted user never confirmed, so nothing was deleted.
    That is reasonable behaviour, not a Tephro fault.
- **Evaluation of the fix (`similar` / `supersedes`):**
  - **Speed** (`tephro bench`, in memory, including the similar scan):

    | Notes | `remember` p50 / p95 | Slot `remember` p50 / p95 |
    |---|---|---|
    | 1k | 0.11 / 0.27 ms | 0.05 / 0.07 ms |
    | 10k | 0.48 / 0.68 ms | 0.26 / 0.35 ms |
    | 100k | 0.72 / 1.45 ms | 0.43 / 1.28 ms |

    Through MCP with a file on disk it is about 7 ms, mostly the atomic write and fsync.
  - **Catch rate** (`eval/similar_eval.py`): DeepSeek wrote 40 sets of
    fact/correction/update/unrelated notes, written into the the eval companion vault copy.

    | Cosine threshold | Corrections caught | Updates caught | Unrelated note flags anything |
    |---|---|---|---|
    | **0.6 (default)** | **90%** | 65% | 45% |
    | 0.7 | 78% | 28% | 20% |
    | 0.8 | 28% | 3% | 15% |

    - No unrelated note ever flagged its own case's fact.
    - All 26 stray flags landed on other short "the user's X" test facts, never on
      the eval companion's notes, and some were genuine look-alikes.
  - **Real vault** (`tephro similar-audit`): at 0.6, 109 of 122 notes list something. Long
    documents in one style (periodic log notes, chapters) resemble each other. At 0.8, 24
    notes list something, and the flagged pairs are genuine overlaps.
  - **Tried and dropped:** requiring a shared rare word as well. In a vault of about 1k
    passages almost every word counts as rare, so it removed almost nothing (45% vs 47%).
  - **Choice:** keep cosine 0.6. Missing a correction leaves a stale fact, while a stray
    flag costs a few tokens. The model judges the titles, and in the live runs it never
    forgot anything because of a stray flag.
  - **Follow-up: mean-centred `similar`.**
    - **Change:** candidates still come from the plain scan (top 64 passages). They are
      then re-scored with the vault's mean vector subtracted from both sides, so the shared
      style of a vault stops counting as similarity. The mean is a running sum in
      `VecIndex`; vaults under 50 rows use plain cosine.
    - **Results at 0.6** (plain → centred):

      | | Plain | Centred |
      |---|---|---|
      | Corrections caught | 90% | **95%** |
      | Updates caught | 65% | 65% |
      | the eval companion notes with a flag | 109/122 | **36/122** |
      | Synthetic unrelated note flags something | 45% | 55% |

      The remaining real-vault flags are genuine (the two reference-board notes, the two
      watchalong notes, near-identical periodic logs). The synthetic noise rise is
      partly an artefact: the eval vault's mean is the eval companion's style, so the short "the
      user's X" test notes stand out from it together.
    - **Cost:** `remember` p50/p95 went 0.72/1.45 → 0.85/1.32 ms at 100k (unslotted) and
      0.43/1.28 → 0.79/1.18 ms (slot facts), well under the 7 ms disk write.
    - **Live scenario:** passes. The correction was stored as `supersedes`, and forget
      left no disk traces.
  - **Live regression check** (100 replay turns, auto mode, new instructions; before → after):
    - Right memory used: 75% → 80%.
    - Wrong memory on referent turns: 7% → 2%.
    - Invented history on none turns: 7.5% → 2.5%.
    - Invented history on referent turns: 12% → 18%.
    - All of these are within run-to-run noise.
    - The model wrote 13 notes and passed `supersedes` on 4, all updates of chapter and
      design notes. Tool errors: 0.
- **Caveats:**
  - The judge is the same model family and saw only a 1,200-character gold excerpt. The
    model sometimes read full notes with `get`, so "invented" is overcounted.
  - One run per design, so differences of a few points are noise.

### Companion layer and public benchmark (2026-10-24)

**Built:**

- **Chat-log memory:** `log_turn` buffers turns and writes about 800-character transcript
  notes (`source: transcript`, dated by their turns, under `chat/`). The buffer survives a
  crash in `.tephro/log-buffer.json`.
- **Shared `api` module:** `context` builds the per-turn prompt block and leaves out the
  live conversation's own transcript. `extract_prompt` and `apply_extraction` let the
  host's LLM save durable facts; writes are deduplicated by op_id, and a made-up
  `supersedes` id falls back to a new memory.
- **Front ends:** the local HTTP server, a PyO3 Python package (`Memory.context` /
  `after_turn` / `tools` / `handle_tool_call`), and an example companion.

**LoCoMo** (`eval/locomo.py`, all 10 conversations):

- **Setup:** 5,882 turns logged through the Python package with session dates, then 300
  stratified category 1–4 questions. The reader is DeepSeek; a separate DeepSeek call
  judged each answer.

| Reader context | Accuracy | Cat 1 multi-hop | Cat 2 temporal | Cat 3 open | Cat 4 single-hop | Tokens |
|---|---|---|---|---|---|---|
| Tephro, top 10 transcript | **0.797** | 0.564 | 0.778 | 0.500 | 0.915 | 2,572 |
| Tephro, transcript + extracted facts | 0.780 | 0.600 | 0.794 | 0.500 | 0.866 | **639** |
| Full conversation | 0.783 | 0.655 | 0.635 | 0.500 | 0.915 | 21,183 |
| BM25, top 10 (dated chunks) | 0.773 | 0.582 | 0.746 | 0.333 | 0.896 | 2,322 |

- **Retrieval** of the evidence turns (all 1,536 questions), Tephro vs BM25:
  - top 1: 0.520 vs 0.539
  - top 5: 0.827 vs 0.795
  - top 10: 0.892 vs 0.862
- **Recall latency:** 0.18 / 0.28 ms (p50 / p95). About 106 chunks per conversation.
- **Extraction** stored facts from both speakers, one call per side per session.

**Reading:**

- **Accuracy:** the four accuracy rows are within sampling noise of each other (±4.6
  points at n=300).
- **Tokens:** Tephro matches the full conversation at 8× fewer prompt tokens, or 33× with
  extracted facts.
- **Time questions:** it is clearly better than the full conversation on temporal
  questions (0.78 vs 0.64), because dated memories beat one long undated-feeling context.
- **Multi-hop** is the weak spot: top-10 chunks miss one of several evidence turns.
- **Fairness fix:** the first BM25 run had undated chunks (0.683). After giving it the same
  date prefix it scores 0.773, and that is the number reported.
- **k=20 follow-up** (same 300 questions):
  - Tephro transcript: 0.810, with multi-hop 0.564 → 0.636, at 5,087 tokens.
  - Tephro + facts: 0.793, with multi-hop 0.655, at 1,137 tokens.
  - Evidence in the top 20: all 0.781, any 0.907.
  - More context helps multi-hop, and both modes stay above the full conversation at 4–19×
    fewer tokens.
  - The `context` default stays k=8 to keep prompts small; companions that can afford it
    should pass `k=16..20`.
- **Not yet tried:** mixing facts and transcript in fixed shares.

### Obsidian mode (2026-10-24)

**Built:**

- **Detection:** auto-detected by `.obsidian/`.
- **Indexed text:** cleaned of Obsidian syntax (`[[a|b]]` becomes b, embeds become
  "(image: name)"), with aliases and tags added. The index records are keyed `+obsidian`.
- **Results:** carry `links` (resolved by file name or title) and `attachments` (resolved
  by file name anywhere in the vault).
- **Writes:** Tephro's own notes go under `Tephro/`. Marks on the user's notes go to
  `.tephro/marks.json`, and `forget` moves the user's notes to `.trash`.
- **Frontmatter:** unknown keys are preserved on every rewrite, in all modes.

**Test:** `eval/obsidian_eval.py` on the Obsidian Help vault (English, 179 notes, 1,687
wikilinks, 350 embeds), with 80 DeepSeek-written casual questions, each answered by one
note.

| Mode | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| Plain | 0.475 | 0.775 | 0.838 | 0.602 |
| Obsidian | 0.487 | 0.787 | 0.863 | 0.621 |

- **Ranking:** equal within noise. Search p50 is 0.25 vs 0.44 ms (links and attachments
  are resolved per result), and the first open takes under 0.5 s.
- **Results:** 100% of top results carry linked notes, and 42–45% carry attachments.
- **Tried and dropped:** anchor text, meaning the words other notes use when they link to a
  note, added to its indexed text. R@1 went 0.487 → 0.463 (noise to slightly worse), and
  hub notes such as Settings collect many unrelated anchors. Removed.

---

## 9. Open decisions

1. **Private mode:** should the eval companion's private-mode data stay out (the current choice)?
2. **Real users:** who are the 3–5 consenting users for a second real test set?
3. **Teacher budget,** only if synthetic data passes its gate. I'll price it at current
   rates first.

## 10. Tephro reflex experiments, 13 December 2026

The local branch starts at `710374a`. Reproduction commands are in the
[README](../README.md#local-research-branch). The first two search examples
share a single Rust implementation. The separate local manifest in `minimal/`
has zero dependencies. The folder example uses a development dependency for
ignore files. The RAM index keeps text for revision comparisons and postings
for matching. Its candidate budget limits scoring. It does not bound the number
of invisible postings visited or the total number of returned ranges.

### Offline LoCoMo

Use the release Python extension with four Rayon threads, the local 256-dimensional
potion-base-8M model and tokenizers 0.23.2. The Windows host ran rustc 1.98.1 on
a Ryzen 7 7800X3D. At `1bbb47b`, a fresh transcript-only replay across ten
conversations had 114 to 234 vector rows per conversation. Of 1,536 questions
with evidence in categories 1–4, five had no resolvable labels. Four more had
partial labels. Count only known labels for those four and repeat on the
1,527 fully mapped examples. No reader, judge, extraction or tool calls ran.

| Arm | All known turns present / 1,531 | Fully mapped / 1,527 | Mean local block tokens |
|---|---:|---:|---:|
| Ranked transcript pool | 1,440 | 1,437 | — |
| Compact | 1,267 | 1,265 | 2,586 |
| Packed with a date on every turn | 1,255 | 1,253 | 2,559 |
| Packed with dates shared across adjacent turns | 1,270 | 1,268 | 2,556 |
| Full with neighbours | 1,354 | 1,351 | 6,054 |

These are complete turn coverage results. QA accuracy remains unmeasured.
Both packing experiments used compact's ranked result, protected the first
two chunks and enforced each question's byte and local token budgets.
The first version had 32 wins and 44 losses against compact. Grouped dates
had 36 wins and 33 losses. The grouped difference was +0.20 percentage points,
with a conversation bootstrap interval from −0.87 to +1.41 points. The ten
conversation deltas in sample order were +1, +5, +2, −5, +2, −1, −3, −1, +2,
+1. The signed differences are counts of questions. The sample is small and
the second layout followed inspection of the first. Keep both experimental.

The grouped harness measured a 7.38 ms median including Python selection,
rendering and token checks, versus 0.91 ms for instrumented compact. This
fails the latency gate. Candidate ranking and selection are timed separately
in the traces. The in-memory source map is valid only for the fresh, fully
authorized, immutable conversation in this harness. No persistent turn cache
or production expansion policy was installed. Shortlist coverage counts
whole, identifiable turns in the visible snippet before tools. Repeated
ambiguous text is conservatively excluded. The 300-question seed-7 sample
had one exclusion and two partial cases. Compact covered 250 of 299, and
per-turn dates covered 241.

### Compute controls and working notes

The baseline and the opt-in AVX2 build each scanned 256-dimensional synthetic
rows with four Rayon threads, k = 48, seed 7, one initial query and 100 warm
queries per size. The ordered row and score-bit checksums matched at 1k, 10k,
100k and 1M rows. Disassembly showed XMM pmaddwd in the baseline and YMM
vpmovsxbd and vpmaddwd in the AVX2 path. In one sequential comparison,
1M INT8 scan p50 fell from 7.16 to 5.14 ms, while 100k p95 rose from 0.87
to 1.04 ms. Peak working set at 1M was about 272 MB for both. The portable
release CLI grew from 5,182,464 to 5,201,408 bytes. No end-to-end speed claim
or mobile result follows from these scans.

The baseline check used 900 normalized prompt hashes and ranked IDs on the
same ten disk vaults. One full context changed its last seed on a warm reopen
with the original binary too. A separate shortlist prompt varied with identical
selected IDs. Investigate snapshot order, ties and formatting before claiming
prompt equivalence. The AVX2 build stays opt-in.

For repeat runs, use a fresh output directory and keep the JSONL, span table,
manifest, ledger and summary together. Caching the compact result per question
avoids ranking twice and prevents pool drift between policies. An early pilot
spent most of its packing time re-tokenizing entire blocks. The harness now
estimates costs from cached turn counts and verifies the final rendered block.
The separate span table avoids duplicating every offset in every trace.
The negative tests cover empty evidence, missing runs, changed control hashes
and over-budget candidates. Run the full sample after pilot checks.

## 11. Stock and reflex comparison

These are paired measurements against the frozen `710374a` extension. Both
release builds opened the same ten local transcript-only vaults, with four
Rayon threads and the same CPU, model, date and dataset as section 10. The
reflex used the new signed AVX2 kernel. Compact reproduced every stock prompt
hash and ordered excerpt list on the 1,531 eligible questions. Lean retained
those same ten excerpts and removed duplicated opener text.

Coverage requires **all labeled turns** in the rendered context. Each returned
body was verified in the block. The denominator includes the four partial
labels, evaluated on their known IDs. Tokens are local WordPiece counts.
Timings are warm Python context calls on the historical 300 questions,
four repetitions after warmup per vault and arm, with rotating arm order.
The evaluation counted tokens separately. Reader, extraction, tool and judge
calls were all zero. These results measure retrieval and cannot establish
answer accuracy or end-to-end reader latency.

| Arm | Chunks | Candidates / MaxSim cap | All turns | Mean tokens | p50 / p95 / p99 µs | Wins / losses vs stock compact |
|---|---:|---|---:|---:|---|---|
| Stock compact | 10 | 48 / auto | 1,267 (82.76%) | 2,586 | 792 / 1,128 / 1,340 | — |
| Stock full | 10 + neighbours | 48 / auto | 1,354 (88.44%) | 6,054 | 882 / 1,274 / 1,489 | 87 / 0 |
| Reflex compact | 10 | 48 / auto | 1,267 (82.76%) | 2,586 | 684 / 957 / 1,081 | 0 / 0 |
| Lean | 10 | 48 / auto | 1,267 (82.76%) | 2,318 | 699 / 972 / 1,127 | 0 / 0 |
| Lean | 12 | 16 / 24 | 1,257 (82.10%) | 2,774 | 481 / 638 / 738 | 17 / 27 |
| Lean | 16 | 24 / 40 | 1,302 (85.04%) | 3,663 | 617 / 846 / 1,014 | 47 / 12 |
| Lean | 24 | 24 / 48 | 1,355 (88.50%) | 5,514 | 733 / 1,003 / 1,201 | 97 / 9 |
| Lean | 48 | 48 / auto | 1,440 (94.06%) | 10,747 | 1,108 / 1,417 / 1,682 | 173 / 0 |
| Lean | 64 | 96 / auto | 1,479 (96.60%) | 13,759 | 1,396 / 1,798 / 2,034 | 212 / 0 |

Use the [README commands](../README.md#smaller-transcript-prompts) with the
three numeric columns as `--lean-chunks`, `--max-candidates` and
`--maxsim-depth` (0 means auto). Keep the 800-byte chunk target. A 500-byte
trial used about 54% more vector memory on the first five conversations and
gained just two questions over 800-byte chunks at around 2,500 tokens.
Reducing the final candidate cap alone still scored at least 64 records in
the static reranker. The extra depth setting limits that earlier work.

At 16 excerpts the net gains by conversation were 4, 6, 5, 5, 3, 1, 3, 1, 5,
2, or +2.29 percentage points overall (95% conversation bootstrap interval
+1.55 to +3.20). The first five conversations informed the parameter sweep.
The other five gained 12 questions, from 634 to 646 of 772. The entire
dataset had already informed earlier experiments. Treat these gains as
exploratory until checked on independent data. Against stock full, 24
excerpts gained 44 and lost 43. The advantage there is cost, with no
convincing coverage improvement. The 64-excerpt arm covered 244/281
multi-hop and 318/320 temporal questions, up from 121/281 and 288/320 for
stock compact. The larger prompts could make reading slower or less accurate.

Local run artifacts are under `target/probes/results/`. The paired benchmark
uses an isolated extension per build and shares snapshots sequentially to
avoid vault-lock contention. For repeated analysis, reuse the numeric timing
arrays and question-level hashes in those artifacts. Recounting all nine
arms' tokens dominated the runtime. An independent check reconciled all
13,779 evidence records and 10,800 timing samples with the report.

## 12. Adaptive transcript retrieval

The opt-in adaptive mode takes 12% of eligible excerpts for a leading
score of at least 0.90, 35% for at least 0.60 and 95% otherwise, subject
to the chunk cap. This experiment used scan_k 256, max_candidates 128
and chunks 128. The public LoCoMo data informed tuning, so treat these
as exploratory results. The default stays unchanged.

| Transcript replay | All mapped evidence visible | Coverage |
|---|---:|---:|
| Stock compact | 1,267 / 1,531 | 82.76% |
| Stock full | 1,354 / 1,531 | 88.44% |
| Reflex Deep | 1,479 / 1,531 | 96.60% |
| Reflex adaptive | 1,505 / 1,531 | 98.30% |

Five questions lacked usable labels. Excluding four more with partial
labels gives 1,501 / 1,527. Adaptive gained 35 and lost 9 versus Deep.
Mean block size was 13,788 local tokens versus 13,759 for Deep and
2,586 for stock compact. In 735 cases adaptive returned at least 90%
of the conversation. On a Ryzen 7 7800X3D with four Rayon threads,
four warm passes over 300 questions took 1.498 ms median and 2.517 ms
p95 per adaptive retrieval, versus 1.397 and 1.867 ms for Deep.
These timings exclude model calls.

### Answer test

On the seed 7 sample, DeepSeek Flash judged 257 of 300 answers correct
(85.67%). The transcript-only run used 300 reader and 300 judge calls,
zero extraction calls and a mean of 13,752 reader prompt tokens.

| Question type | Correct | Accuracy |
|---|---:|---:|
| Multi-hop | 38 / 55 | 69.1% |
| Temporal | 55 / 63 | 87.3% |
| Open-domain | 9 / 18 | 50.0% |
| Single-hop | 155 / 164 | 94.5% |

Of 294 questions with all mapped evidence visible, 252 passed.
Four of five with missing evidence passed, as did the one unmapped
question. Thus 42 of 43 errors occurred with all mapped evidence in
view. Test focused evidence selection and multi-hop reasoning next.
The historical Flash runs in the README used different indexing settings.
Only adaptive received a fresh answer test.

For repeat analysis, cache ranked IDs during budget sweeps and materialize
only selected passages at runtime. Check final rendered spans independently.
The local audit in target/adaptive-300/qa/verified.json uses dataset
positions because equal question records can occur at distinct indices.
It checked all 600 cached prompt hashes and all 299 comparable context
hashes offline, avoiding duplicate charges. See summary.json alongside
it and target/replay-adaptive/summary.json for the full retrieval run.

## 13. Focused transcript retrieval

Focused uses the same candidate pool as Adaptive. It narrows the budget
for time questions, widens it for some lists, and puts the closest
matches at the end of the prompt. Callers get source IDs in rank order
and an empty items array. This avoids copying, serializing and parsing
the same passage twice. The mode is opt-in. The English heuristics were
tuned on these public questions and can misclassify plurals or intent.

| Metric | Adaptive | Focused |
|---|---:|---:|
| All mapped evidence | 1,505 / 1,531 | 1,511 / 1,531 |
| Multi-hop coverage | 262 / 281 | 268 / 281 |
| Mean local block tokens | 13,788 | 13,119 |
| Temporal block tokens | 12,914 | 9,242 |
| Median retrieval (ms) | 1.664 | 1.117 |
| p95 retrieval (ms) | 2.854 | 1.736 |
| p99 retrieval (ms) | 3.287 | 2.075 |

Both modes ran on the same release build with the same warm disk vaults,
four Rayon threads, one warmup and four timed passes over 300 questions.
Alternating the order by conversation produced 1,200 samples per mode.
Timings include Python context construction and exclude model inference.
The full offline replay gained six multi-hop cases and lost none on
complete coverage. Five unmapped questions were excluded. Removing the
four partially mapped cases leaves 1,507 / 1,527 for Focused. On the 43
previous answer misses, coverage stayed at 42 and mean block length grew
from 16,464 to 17,086 tokens. Coverage alone cannot establish QA gains.

To reproduce, substitute `--modes focused --out target/replay-focused`
in the adaptive replay command. During tuning, reuse the saved ranks to
compare candidate budgets without rebuilding the vault. For verification,
the local audit rechecked every selected source against the turn spans
and paired questions by conversation and dataset index. A missing run
fails the audit. Raw timing samples are in target/probes/speedfocus.json.

### Paired answer test and Adaptive Lite

Focused scored 255/300 (85.0%) with the same Flash reader and judge
settings and seed 7 questions as Adaptive. The 600 new calls completed
without retries or truncated responses. The independent replay matched
all cached prompt hashes. Both modes covered 294/299 mapped questions
in this subset and scored 252/294 on those cases.

| Category | Adaptive | Focused |
|---|---:|---:|
| Multi-hop | 38/55 | 39/55 |
| Temporal | 55/63 | 53/63 |
| Open-domain | 9/18 | 9/18 |
| Single-hop | 155/164 | 154/164 |

Focused corrected 11 answers and lost 13 (exact paired McNemar p = 0.84).
The sample provides no clear evidence of an accuracy gain. Mean reader
input dropped from 13,752 to 13,314 tokens. Remote median reader time
rose from 705 to 758 ms across separate runs. Service load and network
timing were uncontrolled. See target/focused-300/paired.json.

Both modes missed 32 questions, including 13 multi-hop questions.
Several answers omitted list entries or gave vague counts. The current
reader prompt asks for a very short answer even on aggregation questions.
Test a separate list and count instruction on fresh examples before
increasing context further.

To isolate the local speedup, Adaptive Lite skips the duplicate item
payload and preserves Adaptive's prompt. The final three-way run with
the same warm benchmark protocol produced these times in milliseconds.

| Mode | Median | p95 | p99 |
|---|---:|---:|---:|
| Adaptive | 1.647 | 2.811 | 3.529 |
| Adaptive Lite | 1.126 | 1.786 | 2.061 |
| Focused | 1.142 | 1.824 | 2.290 |

The scratch verifier regenerated and matched all 1,531 Adaptive block
hashes and all 300 reader prompts using Lite. Reusing the saved responses
also verified all judge prompts without another paid run. The Adaptive
score belongs to the original run. Timings are in target/probes/speedlite.json.
Use Lite for prompt-only clients and Adaptive for clients needing items.

## 14. Aggregating conversation history

The opt-in aggregate mode groups the selected excerpts by conversation
and UTC day. Each group is sorted by source time. For English questions
that look like lists or counts, the groups are also chronological.
Otherwise the strongest matching group comes first. The list budget
keeps at least 65% of the eligible pool and up to eight excerpts for
short histories, always subject to the caller's cap. English plural
endings are a heuristic and can misclassify names.

Up to five query terms link repeated mentions across at most eight
dates each. Only the first 48 selected excerpts are scanned for links.
These dates locate discussions. The reader still has to distinguish
events from retellings and plans. All selected passages remain intact.
The source IDs retain retrieval order and the items array is empty.

| Warm retrieval (ms) | Median | p95 | p99 |
|---|---:|---:|---:|
| Adaptive | 1.503 | 2.443 | 2.798 |
| Adaptive Lite | 1.072 | 1.611 | 1.822 |
| Aggregate | 1.151 | 1.733 | 1.974 |

Same local protocol as section 13 with 1,200 measurements per mode
in target/probes/speedag.json. The full offline replay covered all
mapped labels on 1,511/1,531 questions (98.69%). It gained six multi-hop
cases over Adaptive with no losses. Five questions had no usable labels.
Excluding the four partial mappings gives 1,507/1,527. Mean block size
grew from 13,788 to 14,864 local tokens. The public benchmark informed
development, so these results are exploratory.

For repeated analysis, filter the full replay by conversation and
question index to get the 299 mapped QA cases. This avoids repeating
tokenization. Rebuild the 300 live prompts and verify the mapped block
hashes before any calls. The local diagnostic script reuses the saved
responses, fails on missing judgments, and separates collection queries
from the rest using the actual rendered guidance.

### Answer results

The new run used 300 DeepSeek Flash answers and 300 Flash judgments.
It used the same seed 7 sample, reader and judge templates and settings.
One reader response reached the 120-token limit and was judged wrong.
No calls were retried. The 300 saved reader and judge prompt pairs
matched the independent offline reconstruction.

| Category | Adaptive | Aggregate | Selective (cached) |
|---|---:|---:|---:|
| Multi-hop | 38/55 | 46/55 | 44/55 |
| Temporal | 55/63 | 53/63 | 55/63 |
| Open-domain | 9/18 | 9/18 | 9/18 |
| Single-hop | 155/164 | 152/164 | 155/164 |
| Total | 257/300 | 260/300 | 263/300 |

Aggregate gained 14 judgments and lost 11 relative to Adaptive. The
overall difference is inconclusive (exact paired McNemar p = 0.69).
Multi-hop gained eight and lost none. For example, the movie question
gained both missing titles. One gain came from an identical judge prompt
receiving a different verdict. One loss involved a change in punctuation.
Keep the original labels when comparing these runs.

Aggregate averaged 14,899 reader tokens versus 13,752 for Adaptive.
Median remote reader time was 739 ms versus 705 ms across separate runs
with uncontrolled network and service load. On the 294 questions with
complete visible evidence it scored 255/294. Nine of the 32 questions
missed by both Adaptive and Focused now passed.

### Selective aggregation

After inspecting the run, we added aggregate_auto. It applies the same
collection heuristic used in Aggregate to choose between the two prompts.
It uses no answer labels or benchmark categories at runtime. Of 74 likely
collection queries, Aggregate scored 58 and Adaptive 52. On the other
226 queries Adaptive scored 205 and Aggregate 202. The offline check
matched every generated reader prompt to a saved hash and verified the
corresponding judge prompt. The 263/300 result is a retrospective estimate
on the development sample, including the truncated response. It needs a
fresh sample for validation. No additional calls were made.

| Final paired retrieval (ms) | Median | p95 | p99 |
|---|---:|---:|---:|
| Adaptive Lite | 1.137 | 1.747 | 2.062 |
| Aggregate Auto | 1.164 | 1.816 | 2.051 |
| Aggregate | 1.204 | 1.907 | 2.274 |

The final build used the same 1,200 measurements per mode with rotated
order in target/probes/speedauto.json. See target/aggregate-300/ for
paired.json, changes.json, diagnostics.json, auto.json and qa/summary.json.
Comparing hashes before reusing answers avoided another 600 paid calls.

## 15. Single-pass answer reasoning

The Python Context.answer_prompt method puts the question before and
after the retrieved evidence. It extracts simple English answer types,
asks the reader to bridge clues with ordinary background knowledge,
and handles counts, lists and predictions separately. For date queries
it calculates the weekday and previous day for up to six distinct
timestamps near the start of the evidence. These are lookup hints.
The reader still has to identify the relevant statement. A timestamp
inside user text can look like a heading. Use the prompt as user content.

The live benchmark uses aggregate_auto with scan_k 256, max_candidates
128, chunks 128, and allow_guess enabled to match the existing task.
The default for applications asks the reader to acknowledge missing
evidence. Neither the routing nor the prompt sees benchmark categories,
reference answers or evidence labels.

Offline replay of aggregate_auto showed all mapped evidence for
1,511/1,531 questions (98.69%). Five questions lacked usable labels.
Excluding four partial mappings gives 1,507/1,527. The live sample had
294/299 mapped questions fully covered. All 300 went to the reader.

| Warm local work (ms) | Median | p95 | p99 |
|---|---:|---:|---:|
| Adaptive Lite retrieval | 1.165 | 1.805 | 2.176 |
| Aggregate Auto retrieval | 1.192 | 1.915 | 2.300 |
| Aggregate Auto plus answer prompt | 1.206 | 1.955 | 2.276 |

The benchmark rotated three arms over the same warm vaults and collected
1,200 measurements per arm in target/probes/speedreason.json. To verify
the new live CLI without paying twice, the scratch smoke test replaced
the provider with a stub, required 300 reader and 300 judge requests,
rejected extraction and checked that an all-wrong run reported zero.
The paid run reused the CLI's reasoning_prompts generator and cached
each response and prompt hash for verification.

### Results on the seed 7 development sample

| Category | Aggregate live | Aggregate Auto cached | Reasoning live |
|---|---:|---:|---:|
| Multi-hop | 46/55 | 44/55 | 44/55 |
| Temporal | 53/63 | 55/63 | 56/63 |
| Open-domain | 9/18 | 9/18 | 14/18 |
| Single-hop | 152/164 | 155/164 | 159/164 |
| Total | 260/300 | 263/300 | 273/300 |

DeepSeek Flash answered and judged the questions in 600 calls. No
responses were truncated or retried. Offline verification matched all
600 prompt hashes and all 299 comparable context hashes. Against the
previous live Aggregate run, 21 judgments improved and eight regressed.
Against the cached Auto baseline with the same retrieved evidence,
19 improved and nine regressed. Five open-domain questions improved
and none regressed. One answer changed from Paris to France when
the question requested a country. The sample is small, model judgments
can vary and earlier misses informed the design. This is a development
result with no independent holdout.

Reader prompts averaged 14,827 tokens. Median remote reader latency was
759 ms (p95 1,104 ms) versus 739 ms (p95 1,010 ms) for Aggregate in a
separate run. Network and service load were uncontrolled. All 27 misses
had complete visible evidence. Eleven involved multi-hop questions.

The paid CLI option is `--modes reasoning --qa 300 --workers 12` with
a fresh `--out` directory and the standard DeepSeek credentials. It uses
transcripts only. For offline verification use `--replay --modes aggregate_auto
--lean-chunks 128 --max-candidates 128 --scan-k 256 --qa 0 --count-tokens`.
Local artifacts include target/reasoning-300/qa/summary.json,
target/reasoning-300/auto-changes.json and target/replay-reasoning/summary.json.

## 16. Workload profiles and the million-record catalog

The Python Memory constructor accepts `profile` and `features` as keywords
or in config. The Rust JSON dispatcher applies defaults to recall, context
and resolve. Native Rust callers can set `QueryOpts.retrieval` directly.
Profiles are opt-in. The original modes still select passage formatting.
No new dependency, network call, persistent index format or deadline was added.

### Measuring retrieval

Stock 710374a and reflex use the same release Rust driver, no default features,
four Rayon threads, potion-base-8M, 256 dimensions and INT8 after 20,000
passages. Reflex enables its SIMD feature. The catalog is the Cartesian product
of ten values each for color, size, material, use, style and product type.
Insert 1,000,000 distinct six-word facts in a deterministic permutation,
one passage per record. Build via Tephro::from_notes and verify note and
passage counts and storage type before starting. The timer wraps api::call
for recall with k=10, including query embedding when used, ranking, feedback
bookkeeping and construction of the JSON value. It excludes transport,
external readers and text serialization. One process runs at a time.

Rotate reflex profiles on the same live index, so they share caches. Discard
ten warmups per arm. Measure 100 reordered descriptions, 100 four-attribute
queries and 100 product word substitutions (including singular forms).
The correct ID is known for complete and variant queries. Any product
matching the four specified attributes qualifies for partial queries.
Nearest-rank percentiles. Top-ten overlap is set intersection with stock
divided by ten. It measures ranking changes, not relevance. The synthetic
catalog has many ties, a small vocabulary and no concurrency. Confidence
scores for the new retrieval paths have not been recalibrated.

### Implementation and efficiency notes

Initial literal-only measurements hid the cost of lexical shortcuts on
variants. Use the mixed panel for decisions. Dense terms occurring in at
least 1/64 of passages can use a lazy bitmap cache targeting 8 MiB of
bitmap payload. The counter computes term coverage in 64-row groups.
Masks apply before selection. Sparse and unknown terms use BM25.
Auto's shortcut requires a visible all-term hit, uses candidate cosines
and omits the global cosine distribution. Look for `vector:shortlist` in
the result's why tags. Use search to retain a full vector scan.

Building all temporary embeddings simultaneously dominated peak working
set. In-memory bulk loads now process 4,096 notes per batch after global
alias discovery. Disk vault loading retains the original cache path.
In scratch under target/probes, catalog.rs, runcat.py and sumcat.py replace
manual timing and log inspection. The checker rejects missing arms, counts,
duplicate queries and invalid result lists. Verified rejection against the
shorter pilot run. profci.py runs checks sequentially with the virtualenv
set explicitly because session launch does not interpret POSIX environment
prefixes. Use separate output names per experiment.

### Results on this desktop

| Recall setting | p50 ms | Mean ms | p95 ms | p99 ms | Valid first | Stock top-ten overlap |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 19.075 | 19.189 | 20.724 | 21.858 | 300/300 | 100% |
| Reflex default | 17.727 | 17.872 | 19.687 | 20.662 | 300/300 | 100% |
| Instant | 0.451 | 1.434 | 3.951 | 4.193 | 211/300 | 41.5% |
| Search | 6.930 | 7.832 | 11.237 | 11.938 | 300/300 | 91.8% |
| Balanced | 11.715 | 11.857 | 13.581 | 15.200 | 300/300 | 95.8% |
| Memory | 17.783 | 17.933 | 19.803 | 20.657 | 300/300 | 100% |
| Reasoning | 12.086 | 12.227 | 14.143 | 15.108 | 300/300 | 93.4% |
| Auto | 0.709 | 3.835 | 10.930 | 11.983 | 300/300 | 82.5% |

| Panel | Stock p50 ms | Instant p50 ms | Search p50 ms | Auto p50 ms |
|---|---:|---:|---:|---:|
| All six attributes | 19.978 | 0.451 | 6.449 | 0.674 |
| Four attributes | 18.485 | 0.203 | 6.557 | 0.490 |
| Word variants | 18.988 | 3.489 | 10.264 | 10.037 |

Instant found the intended product first on only 11/100 word variants.
All eight settings included a valid product in the top ten for every
query. Every top-ten item satisfied all four attributes on partial
queries. Auto reduces median time by 26.9× and mean time by 5.0× versus
stock for this specific mixture. Within the earlier reflex run without the
shortlist optimization, auto took 6.778 ms median and had 91.8% top-ten
overlap. A product search that prioritizes alternative recommendations
can use search to keep full-vector discovery.

Peak process working set across creation and queries was 3,882,127,360
bytes for stock and 1,767,948,288 for reflex, a 54.5% reduction. Both
reported 256,002,048 vector bytes. Catalog generation through index
construction took 15.983 s and 13.467 s respectively, one build each.
Separate processes may encounter different system load. The reflex default
is the closest comparison for existing applications. Profile speedups
also include changes to candidate depth, ranking and retrieval strategy.
These numbers do not measure LoCoMo answers or production throughput.

Local artifacts in target/probes include stockfinal.out, autorun.out,
autorun.json and the independent recheck.py. The second checker
reconstructs the four-attribute oracle using integer digits and verifies
all 2,480 rows including 80 warmups, all percentiles, hit rates and overlap.

## 17. Guarded IVF-PQ

### Design

Cargo feature `ivf-pq` adds a derived index for large 256-dimensional
INT8 collections. Train 256 coarse centers on a deterministic sample of
8,192 rows, assign by approximate squared distance, then encode residuals
in 32 eight-dimensional subspaces. Each subspace uses a 16-entry codebook.
Two four-bit assignments share each byte. Aligned 640-byte tiles contain
32 row IDs and 512 transposed code bytes. Const-generic kernels specialize
training and dense term counting. The optional AVX2 implementation and
the portable implementation share the fixed-size ProductKernel interface
in src/compute.rs. This is a Rust boundary for a possible future adapter.
No Blood compiler, library, FFI or new dependency is required.

The search probes 4 to 12 cells according to the spread of coarse scores,
rescoring survivors with the stored INT8 vectors. Quantized lookup tables
sum into u16 lanes. Merge lexical seeds into vector ranking so candidates
outside probed cells can compete. A separate 512-row sample estimates
score moments. Low sample counts and too few survivors trigger full scans.
The low-level VecIndex::scan_ivf API accepts approximate vector-only
search and can initialize lazily. The normal recall path requires host
preparation, a visible dense lexical match covering all or all but one term,
no about filter and depth at most 256. Without these conditions the full
vector path remains available. Auto's existing all-term shortcut runs first.
The in-memory cache is dropped on erasure and after 4,096 appends. Newly
appended rows are checked until rebuild. Do not rely on these measured
scores as calibrated probabilities.

### One million records

Same setup as section 16. Stock 710374a and previous reflex 113fb6c were
rerun using their archived release binaries stock2 and labauto. New builds
use the same harness with explicit preparation, the new flag and in-process
controls. Each process runs alone, rotating arms within a shared index.
The old and new processes differ in cache sharing and system load. Reflex Auto
and Search had identical top-ten sets between the old and new controls.
Numbers are microseconds across 300 measured queries after ten warmups.
The comparison covers retrieval only and uses four Rayon workers.

| Setting | Median | Mean | p95 | p99 | Valid first |
|---|---:|---:|---:|---:|---:|
| Stock | 19532 | 20227 | 28838 | 31509 | 300 |
| Previous reflex Auto | 804 | 3475 | 9757 | 10921 | 300 |
| Previous reflex Search | 5893 | 6866 | 9634 | 10554 | 300 |
| New Auto, flag off | 471 | 3192 | 9008 | 9755 | 300 |
| New Auto, flag on | 466 | 518 | 925 | 1056 | 300 |
| New Search, flag off | 5702 | 6711 | 8999 | 9804 | 300 |
| New Search, flag on | 655 | 701 | 959 | 1136 | 300 |

The faster dense bitmap kernel also benefits flag-off requests in the
feature build. Most Auto median gains come from that change and run
conditions. The main effect of IVF-PQ is on slower queries. Median Auto
latency for word variants fell from 8,989 to 761 microseconds. The p95
for that subset alone was 1,027 microseconds. Both hybrid settings kept
the previous first result on every measured query. Auto retained 2,982
of 3,000 top-ten slots by set overlap and Search retained 2,978. All
1,000 partial-query results matched the specified attributes.

A second panel used disjoint product IDs with the same vocabulary and
query templates. Auto median/mean/p95 were 457/508/890 microseconds,
Search 647/691/923. Both matched all 300 first choices from their flag-off
controls. Top-ten sets retained 2,939 and 2,930 of 3,000 slots respectively.
This validates the synthetic product task only. A production corpus can
have much sparser terms, skew, frequent updates and concurrent load.

The derived index reported 20,367,232 bytes in addition to the 256,002,048
bytes for INT8. It took 1.337 seconds to prepare after 11.624 seconds of
catalog generation and indexing, versus 12.762 seconds for previous reflex
and 15.526 for stock. Peak working sets were 1.762 GB, 1.764 GB and
3.882 GB respectively. The temporary ingestion peak can hide additional
resident storage. No reduction in resident memory versus previous reflex
is inferred.

### Failures, safeguards and efficiency

The initial unseeded run lost two first choices on word variants. Merging
lexical seeds restored them. A separate trial disabling lexical candidates
also lost two first choices and retained only 69.4% of variant top-ten
neighbors. Consequently the high-level API uses the full scan without
strong lexical support. The final vector-only check matched all 300 top-ten
sets and took about 5.3 to 5.6 ms median per subset. Direct approximate
VecIndex usage does not have this guarantee.

Scratch in target/probes contains ivfbuild.py, ivfcat.rs, ivfcompare.py,
ivfhold.py, ivfraw.py and ivfci.py. The main comparison uses ivfstock,
ivfbase and ivfguard. The extra panels use ivfguardhold and ivfguardraw.
The fixed arm and row checker rejected an incompatible earlier run.
A second checker reconstructs expected attributes from decimal digits
and verifies disjoint IDs. These checks replace repeated inspection of
individual rankings. Comparing controls in the same process avoids
attributing bitmap improvements to vector pruning. The benchmark build
and checks run serially with separate outputs, so linking and indexing
do not compete with timing. CI logs use the ivfcheck prefix.

## 18. Real web passages

We used the first 1,000,000 distinct [MS MARCO passages](https://huggingface.co/datasets/BeIR/msmarco)
and the [BEIR relevance judgments](https://huggingface.co/datasets/BeIR/msmarco-qrels).
These are short web passages. Corpus IDs ran from 0 to
999999. We replaced embedded newlines and tabs with spaces and loaded
one note per ID. Tephro indexed 1,004,139 chunks. The first million are
a contiguous subset and may differ from the full collection.

Stock 710374a and the previous reflex 8d2fcfb were built before changing
retrieval. Each process loaded potion-base-8M and int8 passage vectors
(257,061,632 bytes). We used release builds with default features off,
four Rayon threads, and SIMD and IVF-PQ compiled in for reflex. Previous
reflex auto and search used a prepared IVF index and alternated query order
in a shared process with a keyword control. The document runs needed
no IVF preparation. Stock and each final document setting ran in
separate processes. No simultaneous timing jobs.

The clock covers the local recall API with k=10, including query embedding
and result construction. It excludes indexing, network, client parsing and
answer generation. We excluded 12 unrelated warmups per setting. This
measures serial warm retrieval. It does not measure concurrent SaaS traffic.
Build times were 53.704 s for stock, 51.145 s plus 1.406 s preparation for
previous reflex and 51.627 s for documents. Peak process working sets including
loading were 5.40, 3.00 and 3.00 GB respectively (decimal). Most memory
savings already existed in reflex.

### Development panel

We retained all 238 dev queries with a labeled positive inside the subset.
We added 120 single internal adjacent-letter swaps, 64 manual synonym or
paraphrase variants and 50 deliberately ambiguous short forms. The shuffled
panel used seed 92173. Variants share original labels, so observations are
correlated. Ambiguous forms test recovery of the original intent only.
The driver received query text and IDs, with judgments kept in a separate
scorer. We used this panel during development. Labels are sparse and
unjudged results count as misses. Hits count queries with a labeled
passage in the top ten. MRR averages the reciprocal of the first matching
rank with zero for misses. Neither measure is answer accuracy.

Times in milliseconds. The +24 and +64 settings enable token reranking
with maxsim_depth 24 and the default 0 (64 candidates here), respectively.

| Setting | Median | Mean | p95 | p99 | Under 1 ms | First | Hits / 472 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock | 24.359 | 25.181 | 39.478 | 44.603 | 0 | 34 | 140 | 0.1352 |
| Previous reflex auto | 14.351 | 14.954 | 28.543 | 35.075 | 0 | 35 | 137 | 0.1357 |
| Previous reflex search | 14.079 | 14.774 | 29.092 | 34.556 | 0 | 35 | 137 | 0.1357 |
| Documents | 0.508 | 0.626 | 1.397 | 2.315 | 392 | 36 | 149 | 0.1356 |
| Documents repeat | 0.518 | 0.643 | 1.450 | 2.290 | 390 | 36 | 149 | 0.1356 |
| Documents + 24 | 0.915 | 0.997 | 1.882 | 2.574 | 266 | 33 | 154 | 0.1318 |
| Documents + 64 | 1.346 | 1.383 | 2.490 | 2.980 | 124 | 33 | 155 | 0.1353 |

Each cell below gives hits / MRR@10 / median milliseconds.

| Query type | Count | Stock | Documents | Documents + 24 | Documents + 64 |
|---|---:|---:|---:|---:|---:|
| original | 238 | 83 / 0.1460 / 23.096 | 86 / 0.1480 / 0.583 | 89 / 0.1428 / 0.982 | 90 / 0.1466 / 1.390 |
| typo | 120 | 35 / 0.1367 / 32.538 | 41 / 0.1404 / 0.518 | 41 / 0.1371 / 0.876 | 40 / 0.1395 / 1.280 |
| synonym | 64 | 18 / 0.1586 / 24.388 | 16 / 0.1427 / 0.593 | 18 / 0.1406 / 1.055 | 19 / 0.1471 / 1.595 |
| ambiguous | 50 | 4 / 0.0500 / 15.801 | 6 / 0.0560 / 0.153 | 6 / 0.0560 / 0.505 | 6 / 0.0560 / 0.940 |

Documents improved the first relevant rank on 68 queries and regressed
on 65 compared with stock. The first keyword-heavy trial hit 140 but
fell to 0.1299 MRR. Checking common words on the final candidates helped
without traversing their full posting lists. Shortlisting still loses
some synonyms. The repeat after guarding against simultaneous term
coverage changed 0 ordered top-ten lists.

### Separate graded test

We kept 35 of 43 test queries with at least one passage graded 2 or
higher in this million. These IDs are disjoint from development. Linear
nDCG@10 divides discounted gain by the ideal within this subset, with
unjudged passages scored zero. First and hits require grade 2 or higher.
Judged counts include all labeled results among the 350 returned.
The initial documents comparison was held out. We subsequently checked
the two reranking configurations on the same set, so those comparisons
are exploratory.

| Setting | Median ms | p95 ms | nDCG@10 | First | Hits / 35 | Judged |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 23.083 | 34.985 | 0.4263 | 12 | 22 | 192 |
| Documents | 0.478 | 1.092 | 0.4114 | 9 | 19 | 208 |
| Documents + 24 | 0.916 | 1.488 | 0.4339 | 10 | 19 | 206 |
| Documents + 64 | 1.538 | 2.645 | 0.4421 | 10 | 20 | 205 |

For a sub-millisecond median with stronger graded ranking, try the 24-candidate
setting. It recovered stock's synonym hit count and raised nDCG on this
small sample. Stock still won on strongly relevant first results and hits
in the graded panel, and on development MRR versus this setting. None of
the settings met a sub-millisecond p95. Keep documents opt-in and test
against your own relevance labels before switching.

```python
with Memory("articles", profile="documents", config={"maxsim_depth": 24}) as db:
    hits = db.recall("repair leaking faucet", features={"reranking": True})
```

### Reproduction and efficiency notes

Local scratch lives under target/probes/real and realtest. extract.py
reads only row group zero from the corpus parquet because the local
partial download omits later groups. queries.py generates both development
inputs. The SHA-256 values for docs.tsv and queries.tsv are
`0bcf7ed925eb3b55a0fb31ff75fcddca27944848540583c76a3ef0fadf93c3f8`
and `bc9a3fc1fa917294969fdeae373f14e2960d54d40fbea472589ca58016903f4d`.
real.rs and launch.py build and run the local API driver. metrics.py and
trec.py score the two panels. pack.py pack checks completeness and saves
results.json. Use distinct run labels because existing raw outputs are
protected against overwrites. The baseline executables are pinned local
copies. Rebuilding them requires the revisions above.

The initial corpus read attempted to read unavailable parquet groups.
Selecting the required group and reusing a hard link for validation
avoided downloading the rest of the corpus and a duplicate corpus. Manual log
comparison made it easy to confuse settings, so the combined scorer
checks expected arms, query IDs, distinct returned IDs, process exits,
corpus checksum and disjoint panels. A deliberately mislabeled stock
run failed the check. The serial verification runner realci.py uses
separate realcheck logs and can resume at a failed step.

## 19. Offline LoCoMo comparison at f278590

We ran the local potion-base-8M model on all 10 dialogues and 5,882 turns.
Of 1,986 questions, we excluded 446 adversarial and four without evidence.
The stock replay parser skipped five more and partially mapped four.
The comparison splits combined evidence references and normalizes extra
colons and leading zeros in memory. Two missing turn references were
dropped while retaining the other labels for those questions. We made
zero reader, extraction or judge calls. These scores measure evidence
retrieval only.

Each turn was one note with speaker title, text and supplied photo caption.
A unique slot per dialogue ID prevents identical replies from merging.
The first attempt detected a merged reply and stopped. The new check
requires distinct IDs and validates every returned turn against its
conversation. The four profiles rotate order within each query, sharing
a warm in-memory store per conversation. Timings cover Python recall.
All 1,536 questions returned full lists at both cutoffs. The top ten
counts agreed in both runs.

| Profile | Any @10 | All @10 | Any @20 | Median @10 ms | p95 @10 ms |
|---|---:|---:|---:|---:|---:|
| Reasoning | 1130 | 921 | 1235 | 0.646 | 0.938 |
| Memory | 1124 | 917 | 1210 | 0.367 | 0.525 |
| Auto | 1125 | 919 | 1211 | 0.352 | 0.492 |
| Documents | 1048 | 857 | 1149 | 0.149 | 0.189 |

Reasoning found every cited turn for 52/282 multi-hop, 236/321 temporal,
27/92 open-domain and 606/841 single-hop questions. Outside the earlier
300-question development sample it found any evidence for 911/1236.
Separately, aggregate_auto with 128 excerpts, 128 candidates and scan
depth 256 included every mapped turn in 1515/1536 contexts, averaging
14,749 local tokens. Median traced context time was 1.322 ms, p95 1.900 ms.

Published comparisons, not local reruns. [Link](https://github.com/gowtham0992/link/blob/main/benchmarks/RESULTS.md)
reports 79.4% Hit@10 with reranking and adjacent-turn context.
[Memnest](https://github.com/Blue-B/memnest/blob/main/docs/benchmarks.md)
build 1f20127 reports 77.9% any and 64.8% all at ten.
[Dakera](https://dakera.ai/blog/dakera-benchmark-methodology) reports
88.2% any at twenty. [ECHO](https://arxiv.org/abs/2608.21755) reports
96.29% development Hit@10. Its evidence packaging may differ from
our strict single-turn records. These results do not establish a common
latency ranking or compare generated answers.

Local scratch under target/locomo-offline-f278590 holds the two
comparison JSON files, per-question traces and normalized/summary.json.
The unique.py and top20.py runners accept turns and report, with context
on unique.py for normalized replay. Use fresh output paths for new runs.
The scorer rejected absent input in a negative test. Saving the ranked
IDs and validating the two cutoffs together avoids repeating retrieval
for each category and catches inconsistent comparisons.

## 20. Dialogue retrieval

Paired replay on the same 1,536 questions as section 19. The only extra
input is the session and ordinal position of each message. Both profiles
share this metadata. We alternate which profile goes first and time the
warm Python recall call through return of the ten records. Local
potion-base-8M, four Rayon threads, Ryzen 7 7800X3D, release SIMD build.
Each query searches one conversation of 369–689 turns. These numbers
cover neither ingestion nor million-record workloads.

| Profile | Hit@1 | Any @10 | All @10 | Mean fraction found @10 | Median / p95 ms | Mean top ten tokens |
|---|---:|---:|---:|---:|---:|---:|
| Reasoning | 576 | 1130 | 921 | 66.10% | 0.633 / 0.905 | 385 |
| Dialogue | 691 | 1254 | 1053 | 74.76% | 0.690 / 0.974 | 457 |

Each hit requires an exact labeled turn ID. All requires every mapped
turn, impossible for the four questions citing more than ten turns.
Tokens include speakers and bodies with the local WordPiece tokenizer.
Dialogue recovered 138 misses and lost 14 hits. On the 1,236 questions
outside the pilot, hits rose from 911 to 1001 and complete sets from
749 to 845. This is a development benchmark with repeated conversations.
Complete multi-hop sets rose from 52 to 72 of 282. The same Dialogue
rankings match a cited session on 1439 questions if any message in that
session counts. That diagnostic illustrates how scoring granularity can
move the result.

For example, on question index 310 the baseline found the question
about taking children to the park in its first three, but missed John's
reply in the first ten. Dialogue ranked his reply first. It uses neighboring
ranks and cosine scores within two positions, speaker cues, a bounded
length bonus, a question penalty and complementary clause matches.
No second model, index or extra search. The 300-question pilot used
cached candidate pools to compare heuristics before rebuilding.

The separate context replay with chunks=100 averaged 75 turns and
2,832 tokens (maximum 3,141). Any evidence was present for 1404/1536,
all for 1216/1536. Median and p95 were 0.791 and 1.088 ms, excluding
token counting. The cap is in bytes. This format omits dates and can
lose time information. No reader or judge ran.

### External reference points

| Published run | Hit@10 | All @10 | Reported time | Processing |
|---|---:|---:|---|---|
| [Memnest 1f20127](https://github.com/Blue-B/memnest/blob/main/docs/benchmarks.md) | 77.9% | 64.8% | 37.3 / 43.0 ms client median / p95 | Local multilingual E5, rank fusion and term weighting |
| [Link](https://github.com/gowtham0992/link/blob/main/benchmarks/RESULTS.md) | 79.4% | — | ~500 ms per recall | Adjacent text indexed, 50 pairs rescored with MiniLM and ranks merged |
| [Total Recall](https://total-recall.dev/benchmarks) | 95.05% | 91.17% as defined there | — | Deep-session validation, no search-time LLM |
| [ECHO](https://arxiv.org/abs/2608.21755) | 96.29% | — | — | Development run with episodic memory |

The last two lack verified equivalent single-turn packaging and timing.
Link's 71.7% evidence recall is a fractional metric. Memnest's client
timings span 1,986 requests. Hardware and measurement boundaries vary.
No external systems were timed here.

Reproducibility and efficiency. Local scratch in target/locomo-dialogue
contains dialogbench.py (turns then report), dialctx3.py (turns) and
dialpair.py (eval). Choose fresh output filenames for new runs. The
report rejected absent input. Stored rankings let us measure regressions,
session overlap and token counts without timing another run. The first
context validation flagged trailing whitespace stripped on ingestion.
The final check trims source boundaries and verifies the entire ordered
block against the cited IDs for every question.

## 21. Search routes and context size

Offline follow-up to section 20, same dataset, exclusions, label handling,
machine and warm local model. No answer generation or judging. Experimental
host-side rerankers and context builders only. No changes to the profiles.
Each run rotates the variants within each question. Counts below are out
of 1,536. Multi-hop complete counts are out of 282.

| Strict ten turns | Any | All | Multi-hop complete | Median / p95 ms |
|---|---:|---:|---:|---:|
| Dialogue | 1254 | 1053 | 72 | 0.685 / 0.953 |
| Merge original and speaker-stripped searches, favor target speaker | 1270 | 1067 | 83 | 1.653 / 2.191 |
| Boost overlap with distinctive words in first three results | 1254 | 1052 | 73 | 0.890 / 1.156 |
| Penalize repeated sessions | 1206 | 991 | 68 | 0.922 / 1.195 |

The first run timed search through ID selection. A second run timed
through speaker and body assembly from the host's in-memory transcript.
Token counting is outside timing. Stripping the speaker and using one
search yielded 1247 hits. A second search triggered by fewer than four
target-speaker results in the first five yielded 1254, no net gain.

| Assembled messages | Mean turns | Mean tokens | Any | All | Multi-hop complete | Median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Dialogue ten | 10 | 455 | 1254 | 1053 | 72 | 0.687 / 0.968 |
| Ten plus two each side | 37.2 | 1429 | 1384 | 1206 | 98 | 0.703 / 0.964 |
| Twenty plus two each side of first ten | 44.4 | 1735 | 1417 | 1249 | 118 | 0.757 / 1.030 |
| Ranked fifty | 50 | 1961 | 1382 | 1195 | 123 | 0.910 / 1.176 |

Keep ranked order, append neighbors by offsets -1,+1,-2,+2 in the
same session, deduplicate and stop at 50. For the mixed strategy,
matched-count ranked retrieval gave 1379 hits and 1190 complete sets.
Against 50, hit count rose in eight dialogues, tied in one and fell in
one. Outside the earlier 300, mixed retrieval hit 1140/1236. Maximum
11,744 bytes and 2,683 local tokens. All assembled token counts exclude
special tokens. Mixed retrieval assumes fully visible benchmark sessions.
Production would need to enforce permissions, lifecycle, time and other
filters on every neighbor. Multi-hop complete sets still favor ranked 50.

The second process peaked at 109 MiB including Python, dataset, tokenizer,
model and scratch indexes. Total time opening ten in-memory stores and
inserting 5,882 turns was 0.720 s, excluding dataset parsing, auxiliary
maps and model downloads. No million-record inference follows.

[ECHO development paper, sections V–VI](https://arxiv.org/html/2608.21755v1)
reports local Qwen embeddings, HNSW, eight workers, up to three subqueries,
256 candidates, 29.4 kB context and 13.9 minutes of LoCoMo indexing on
an i9-13900H laptop with RTX 4060 and 8 GiB Docker limit. The authors
flag benchmark-specific expansion phrases. Treat 96.29% as provisional.
[A later aggregate](https://pith.science/paper/2608.21755) gives 19.54 ms
mean retrieval and 98.04% source hits without establishing an equivalent
LoCoMo run. Keep those figures separate. See section 20 for other sources.

Efficiency notes. Saving rotated per-query rankings made equal-count
controls and an independent reconstruction possible without more searches.
The scorer rejected the partial run after a Windows counter size error.
The mixed-route dispatch error also stopped before scoring. Only completed
files routes2.jsonl and packed2.jsonl in target/locomo-dialogue were used.
Run ec2.py or ec4.py with a fresh output path, append report to read it.
Use the matched rows for coverage only, as their timing is a placeholder
from ranked fifty. ecverify.py independently checked the saved files,
all 5,882 turn positions, identical shared rankings, and complete mixed
blocks against local tokenizer counts. No skipped benchmark variants.

## 22. Native evidence profile

Same local setup, inputs, normalization and exclusions as sections 19–21.
The final run includes vector search, assembly and return through Python
context. A new conversation ID per question alone did not isolate the
first attempt. Marking results used updates note-level practice scores,
so one test arm could affect the next. Discarded native.jsonl. Repeated
with dialogue_usage=0 in every arm, rotated order and the same store
per dialogue. All 1,536 top tens match the earlier read-only benchmark.
Token counts include the header and exclude tokenizer special tokens.
No paid calls, generated answers or judgments.

| Context | Any / 1536 | Complete / 1536 | Complete multi-hop / 282 | Median / p95 ms | Mean tokens |
|---|---:|---:|---:|---:|---:|
| Dialogue ten | 1254 | 1053 | 72 | 0.688 / 0.972 | 467 |
| Dialogue fifty | 1382 | 1195 | 123 | 0.711 / 0.990 | 1971 |
| Evidence | 1433 | 1271 | 132 | 0.707 / 0.984 | 1971 |

Evidence max 1.537 ms, 2,920 tokens. The process peaked at 100.9 MiB
including all benchmark infrastructure. Opening stores and inserting
5,882 turns took 0.740 s. Outside the earlier 300 questions, hits rose
from 1111 to 1154 versus fifty. Repeated development on the same ten
conversations limits generalization. These are warm single-conversation
measurements. The few microseconds separating the two wider formats
are too small to claim a speed lead.

The incremental position index covers marked turns only. It is built
at ingestion and cleared on rebuild. As-of, context cutoff, rejection,
exclusion, active lifecycle and same-session checks apply to expansion.
A duplicate position is skipped for neighbor lookup. The 12,000-byte
limit skips whole turns. Context uses up to 50 turns and preserves the
original ranked order before adding nearby turns. See the README for
flag behavior. The English list/compound heuristic is experimental.

### Alternative approaches

Replayed the same 128-candidate rankings with equal 50-turn and 12 kB
caps. The first mixed prototype averaged only 44.4 turns. Independent
ranked matches fill unused slots in the new profile.

| Selection | Any | Complete | Multi-hop complete |
|---|---:|---:|---:|
| Original mixed strategy | 1417 | 1249 | 118 |
| Fill with further ranked messages | 1429 | 1267 | 131 |
| Fixed 28 ranked anchors before expansion | 1430 | 1266 | 133 |
| Expand three positions | 1420 | 1253 | 119 |
| Six-turn summaries by term frequency and inverse document frequency | 1423 | 1257 | 122 |
| Residual query terms weighted by their rarity in the top ten | 1423 | 1256 | 120 |
| Expand from terms repeated in top results | 1422 | 1256 | 121 |
| Greedy selection with diminishing returns for repeated terms | 1426 | 1259 | 125 |
| Native adaptive 20/36 plus fill | 1433 | 1271 | 132 |

Summary consolidation and term postings were built offline from the
transcripts before replay. Combined scratch structures took about 59 ms
to compute across all ten dialogues and at most 287 kB serialized per
dialogue. The extra index and a background worker were left out of the
engine. None of these alternatives needs a remote reader.

### Learned ranking experiment

For each of ten folds, train on nine conversations and predict the
remaining one. Use the first 40 candidates and 23 generic features
including original rank, local word rarity, speaker, message length,
questions, nearby matches and session concentration. No conversation
IDs, label fields or reference answers enter the features. Evidence
labels train the classifiers on the nine training conversations only.
Feature design still benefits from prior exploration of this dataset.

| Reranker | Hit@1 | Hit@10 | Complete @10 |
|---|---:|---:|---:|
| Dialogue | 691 | 1254 | 1053 |
| Logistic regression | 724 | 1262 | 1063 |
| 45 shallow boosted trees | 740 | 1280 | 1084 |

Trees added 37 hits and lost 11. Eight conversation totals improved,
one tied and one declined. Replaying the tree order with native
selection yielded 1438 hits, 1274 complete sets and 2061 mean tokens.
Tree ordering for neighbors alone yielded 1435 and 1274. Neither
learned model ships. No end-to-end timings for these simulations.

### Verification and efficiency

Scratch in target/locomo-dialogue. evr2.py isolated.jsonl runs the timed
arms and accepts report after the filename for scoring. evt.py
trace128.jsonl records a separate untimed trace. With isolated.jsonl as
argument, evfinal.py reconstructs all evidence blocks and compares the
alternatives, and evfeat.py prepares features.json. Use system Python
with scikit-learn for evtree.py target/locomo-dialogue/features.json,
then reflex Python for evcombo.py isolated.jsonl. Write fresh outputs
when repeating. Runners reject missing or incomplete input. A negative
test failed on truncated rankings. The initial reconstruction caught a
message skipped by the byte limit in the top fifty. Storing the full
pool separately let us check all ordered IDs, bodies and token counts
and try new policies without repeating inference or timing trace export.

## 23. Native ranking and stopping

Section 22 setup and exclusions. These are development results. No reader,
judge or external model calls. Each fold trains on nine conversations
and scores the tenth. The 45-tree Rust evaluator uses 16 integer features
from the query and up to 40 eligible marked candidates, including position,
speaker, adjacent candidate ranks and shared terms. English word splitting,
at most 32 non-name terms, one-word speaker names. The bounded feature set
omits the original experiment's corpus-wide IDF and unranked neighbors.
The JSON all-data export is 18,670 bytes. Only the ten held-out models
contributed to the following measurements.

| Context | First | Any | Complete | Median / p95 ms | Mean tokens |
|---|---:|---:|---:|---:|---:|
| Dialogue 10 | 691 | 1254 | 1053 | 0.693 / 0.960 | 467 |
| Native trees 10 | 740 | 1259 | 1061 | 0.735 / 1.016 | 498 |
| Evidence 50 | — | 1433 | 1271 | 0.705 / 0.982 | 1971 |
| Native trees with Evidence | — | 1433 | 1268 | 0.766 / 1.048 | 2058 |

Across all 1,536 queries Rust produced the same ordered first ten as the
bounded Python reference. The earlier 1,280 hits used different features.
Keep the ranker optional. It helped most at rank one, with 13 top-ten
wins and eight losses. All stages time warm Python context including
Rust ranking, assembly and return. Training, token counting and JSON
model loading occur outside that interval.

### Bayesian sufficiency

A different split fits the ranker on seven conversations and calibrates
on the next two, keeping the test conversation out of both. Rotate over
ten test conversations. Within each bin of peak score divided by sum of
40 scores (cutoffs 0.15, 0.30 and 0.50), count questions with every label
in the learned ten. Use a uniform Beta(1,1) prior and the 5th posterior
percentile of Beta(1+complete, 1+incomplete). This measures bin-level
evidence coverage under a simplifying independence assumption. It gives
no guarantee about answers or a new conversation distribution.

The largest lower bound was 0.847. Peak alone and a two-condition rule
also failed to qualify any cases at 0.98. With concentration and a 0.98
minimum, zero stops, 1433 hits, 1271 complete sets, 1971 mean tokens,
0.770/1.048 ms versus paired 0.722/1.001 ms. At 0.80, 52 stops (48
complete at ten), 1431 hits, 1269 complete sets, 1922 tokens and
0.770/1.048 ms. Every decision was checked against saved predictions.
Retain the full context by default.

Reproduction from the reflex root uses ignored target/locomo-dialogue.
Use its rfeat.py isolated.jsonl with reflex Python and rtrain.py with system
Python and argument target/locomo-dialogue/rustfeat.json. Rank0 through
rank9 are fold models. rank10 is trained on all cases. Run rrun.py with
target/locomo-dialogue/rust.jsonl. Append report to validate a saved run.
For calibration, gtrain.py, gc.py and gj.py use the same training input.
Only gc.py exports the concentration bounds for the native gate. Run
grun.py with target/locomo-dialogue/p98.jsonl 0.98 or p80.jsonl and
0.80 in the same directory. Append report after the threshold. Fresh
paths are required for new raw runs. Stored per-query predictions permit
an exact rank-order check and gate replay without training during timing.

### Windows clock verification

The immediate-read smoke test exposed a discrepancy between Python's
coarser wall clock and completed Rust writes. A new conversation could
hide a just-saved reply as already in context. The Windows Python wrapper
now uses precise FILETIME. The new 12-write regression and both saved
model smoke tests passed. Repeating the three section 23 runs with
separate -clock outputs reproduced every ordered list, token count and
label. Final medians / p95 in ms were 0.705 / 0.969 for Dialogue,
0.743 / 1.014 with ranking, 0.716 / 0.990 for Evidence and 0.776 / 1.061
for ranked Evidence. The 0.98 and 0.80 stopping runs measured 0.780 /
1.065 and 0.775 / 1.059 respectively. rrepeat.py verifies all outputs
against the first runs and fails on missing or changed results.

## 24. Contextual vectors at one million rows

Separate vector-only stress test. Load the 5,882 real turns from ten
dialogues and the first 994,118 distinct MS MARCO passages from section
18 as distractors. One 256-dimensional Potion vector per row. The
relationship experiment normalizes the current vector plus half the
preceding vector for 5,610 noninitial turns within the same sessions.
Passages and first turns stay unchanged. These are static public inputs.
A live archive would need to rebuild affected neighbors after edits,
access changes or deletions. The projection remains in the benchmark.

The 1,536 questions search the entire million with no conversation
filter. All arms include query embedding and 50-row vector search.
No cross-encoder, keyword channel, dialogue reranking or context packing.
Each arm runs serially with four Rayon threads. Results report the
fraction of questions where at least one annotated turn was returned.

| Vector route | Hits in 10 | Hits in 50 | Median / p95 ms |
|---|---:|---:|---:|
| INT8 exhaustive | 498 | 804 | 4.282 / 4.681 |
| Contextual INT8 exhaustive | 569 | 899 | 4.311 / 4.766 |
| IVF-PQ | 300 | 417 | 0.218 / 0.298 |
| Contextual IVF-PQ | 374 | 526 | 0.211 / 0.288 |

Each INT8 payload is 256,002,048 bytes. Tephro retains it for reranking
and adds 20,367,872 bytes for the contextual IVF-PQ index, including
32 four-bit codes per row. Two indexes took 2.57 s to prepare after
25.43 s building both vector stores together. The approximation trades
coverage for speed and increases memory versus INT8 alone.

### Priority-range experiment

Second run, same linked vectors. Supplement IVF-PQ with the strongest
INT8 candidates from a contiguous range, rerank and deduplicate, applying
the same mask throughout. The control scans 5,882 unrelated passages.
Also check the 466 section 18 queries with targets in the retained web
subset. Six of 472 original web queries lack retained targets.

| Route | Dialogue hit@50 | Web hit@50 | Dialogue median / p95 ms | Web median / p95 ms |
|---|---:|---:|---:|---:|
| Full INT8 | 899 | 173 | 4.084 / 4.460 | 4.086 / 4.523 |
| IVF-PQ | 526 | 125 | 0.187 / 0.259 | 0.164 / 0.241 |
| IVF-PQ + conversation range | 972 | 125 | 0.281 / 0.374 | 0.259 / 0.348 |
| IVF-PQ + unrelated range | 526 | 126 | 0.276 / 0.365 | 0.252 / 0.342 |

The conversation range contains every possible LoCoMo target. This
strong source prior retained all 899 INT8 hits and gained 73 because
approximation can omit competing web passages. Only 72.08% of the full
top 50 were reproduced on average. No general accuracy advantage follows.
The same route lost 64 web hits and recovered 16 versus the full scan.

Local scratch files pqdata.py, pqbuild.py and prioritybuild.py prepare
and run the experiments against target/probes/real. Use reflex Python for
pqdata.py and system Python for builds from the reflex root. pqverify.py
million.tsv and priverify.py priority.tsv check all 6,144 and 8,008
rankings respectively. Fresh output files prevent accidental merges.
The validators rejected malformed and incomplete inputs in negative
tests. Saving IDs separately from timing permits recomputing overlap,
wins and losses without rerunning the million-row build.

## 25. Speaker-aware evidence

Section 22 setup and exclusions. Of the 461 annotated turns missing from
Evidence, 319 were outside the initial pool. With one named speaker, 339
of 359 missing turns were spoken by that person. The experiment separates
the topic from the speaker. One ordinary search uses the current message
with the single configured name and possessive ending removed. We keep
the caller's message unchanged. Both-speaker and unnamed questions use
the existing Evidence behavior.

Rank eligible candidates and same-session neighbors within three positions
of the first 35 direct matches. Give the strongest nearby match half
weight, favor replies immediately following a match and triple the weight
for the named author. Direct retrieval decides the lead among the first
ten. This recovered the earlier experiment's first-place regression.
Compact mode adds a fourth-root length penalty and tighter byte limit.
Both use the existing position index and the same visibility checks.
No trained model, new persistent index or second retrieval pass.

Warm Python context, four interleaved arms, usage updates disabled. All
1,536 questions scored per arm. The initial Evidence lists exactly match
section 22. Token counts include the header and exclude special tokens.

| Context | First | Any | Complete | Multi-hop complete / 282 | Median / p95 ms | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| Evidence | 691 | 1433 | 1271 | 132 | 0.723 / 0.994 | 1971 |
| Speaker | 704 | 1449 | 1305 | 153 | 0.697 / 0.975 | 2242 |
| Speaker compact | 704 | 1445 | 1293 | 142 | 0.695 / 0.968 | 1947 |
| Speaker ten | 704 | 1276 | 1072 | 74 | 0.670 / 0.949 | 499 |

The corresponding first ten Evidence turns hit 1254 questions and
completed 1053. Speaker recovered 25 full-width misses and lost nine.
It newly completed 45 questions and lost 11 previously complete sets.
Complete counts improved in all ten conversations. The compact preset
lost one complete temporal case on net. Full Speaker had the same
temporal complete count (287). Its extra 34 complete cases comprised
21 multi-hop, three open-domain and ten single-hop. Maximum observed
full Speaker latency was 1.839 ms. The full run peaked at 106 MiB for
the whole process. These are small, conversation-scoped searches.

A separate replay gave each Speaker list at most the baseline token count
for that question, skipping whole messages that did not fit. It reached
1441 hits and 1289 complete sets at 1960 tokens on average. This is a
cost control, not a serving feature. Speaker gained 13 hits and 27
complete sets outside the earlier 300 questions. The same benchmark
was used to compare variants, so this is a development result. No
generated answers or external services were used.

### Reproduction and efficiency

Ignored target/locomo-dialogue contains sreport.py for timed runs with
argument target/locomo-dialogue/speaker2.jsonl (use a fresh filename
to rerun). Append report to score. smatched.py takes speaker2.jsonl
relative to that folder. It checked the full ordered labels, token
counts and original control against isolated.jsonl. It rejected partial
rankings in a negative test. Reusing the stored rankings let us evaluate
token controls and variants without repeating timed searches. The
exploratory runners include topics.py, topiccheck.py, rad2.py, radtrain.py
and cost.py. A 15-feature alternative trained on nine conversations
per fold reached 1443 hits and 1278 complete sets, at 2273 mean tokens.
The single-pass rule was simpler and performed better on this replay.

The Python wrapper for the scratch verification runner now escapes
unprintable compiler diagnostics on Windows. The separate token audit
loads the Python extension, so finish the audit before rebuilding it.
An overlapping build encountered a Windows file lock and was restarted
from the binding stage after the audit exited.

### Reflex baseline handoff

The branch includes the engine, tests and evaluation sources. Paths
under target/ refer to local experiments and generated artifacts that
are excluded from Git. A pre-push review checked the outgoing history
as well as the working tree for private files, binary artifacts and
credentials. The Python profile tests use the wrapper's normal model
resolution when a checkout has no repository-local embedding model.

## 26. Cortex query planning

Cortex starts at Reflex c6596d3. The first Python planner is opt-in. It
recognizes ten English answer types using a bounded prefix and the
existing target-noun pattern. The suggested profile is separate from
the original question. No state or embedding is created during planning.

For the first routing experiment, reusing section 25 results let us
evaluate a choice between two profiles without re-indexing the archive.
The scorer rejected absent input. Sending lists to Evidence lost ten
complete sets compared with Speaker. Keeping only count and frequency
questions on Evidence gave 1450 hits and 1307 complete sets versus
1449 and 1305 for Speaker. The same cases informed the rule, so these
small changes are exploratory.

A fresh local replay with the Cortex binding checked all 5,882 turns and
1,536 questions. Every ordered ID list matched the chosen Reflex profile.
Median planning plus context time was 0.686 ms and p95 was 0.992 ms
with four Rayon threads. Section 25 exclusions and limits apply. No
reader or judge ran. Other archive types have functional tests only.
Scratch scripts cval.py and cfresh.py under target/probes use the Reflex
checkout's ignored dataset, hash manifest and saved profile results.

## 27. Cortex dated dialogue

This exploratory replay restored UTC session dates on both sides.
Section 26 used ingestion times, so its counts are not the baseline here.
Both paths planned the original question and used the same profile.
Only Cortex passed the window and requested source labels. The timed
interval included planning and context retrieval. Order alternated by
question with dialogue usage off and four Rayon threads.

| Path | Hit at 1 | Hit at 10 | Hit at 50 | Complete at 50 | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Profile only | 715 | 1284 | 1454 | 1310 | 0.703 ms | 0.988 ms |
| Cortex | 726 | 1299 | 1461 | 1317 | 0.710 ms | 0.995 ms |

Across 1,536 questions, a hit means at least one labeled turn appeared
within the limit. Complete requires all resolved references. Section 25
exclusions apply. No reader or judge ran. Latencies describe a single
local replay on ten conversations. They do not predict large-vault latency.

For 150 questions with an explicit date window, top-ten hits rose from
115 to 130 with no losses. Eight complete sets were gained and one was
lost. One first-place hit was lost. All 1,097 ordinary questions retained
identical ordering. The other 289 received labels only. After inspecting
misses, we excluded cutoff wording such as “as of” from month weighting.
These results include that adjustment on the same data.

The ranker needs a visible matching turn in the window. It examines up
to 256 creation-index entries from the start of the window, limited to
threads already in the candidate set. Busy months may exhaust that scan.
A discussion date is an imperfect proxy for an event. Preserve original
timestamps on import and use the explicit cutoff for historical views.

To avoid separate indexing runs and manual ID checks, the ignored
target/probes/ctimed.py reuses each archive for both paths and checks
ordered message text, byte limits, unique IDs, dataset hash and case
counts. Run it from the checkout with the Cortex Python environment and
the section 26 local inputs. Pass target/probes/timed.json to rescore
a saved run. Missing input was tested and failed loudly.

## 28. Cortex multi-hop retrieval

Cortex follows a term from one of six leading messages into other
visible marked messages in the same archive. It checks up to 40 words
of at least four bytes in the first 384 characters per message. Terms
must occur in 2–20 indexed passages. Each distinct shared term contributes
once per anchor, weighted by rank, frequency and speaker. A score of
0.5 qualifies a link. The algorithm never follows a newly added link.
The search is limited to 50-result Speaker requests with one resolved
speaker and reranking enabled. It reuses the lexical index.

The paired offline replay uses section 27 dates, exclusions and timings.
Each disabled ranking matched the saved 1d85b27 result. We checked the
ordered text, IDs, byte cap and protected prefix in both modes. All
three repeats gave the same counts. Timing columns show the median of
the three per-run statistics on this machine.

| Mode | Hit at 10 | Hit at 50 | Complete at 50 | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disabled | 1299 | 1461 | 1317 | 0.714 ms | 1.006 ms |
| Enabled | 1299 | 1466 | 1327 | 0.747 ms | 1.033 ms |

Of 1,536 questions, 1,305 had a changed result list. Eight gained their
first hit and three lost theirs. Seventeen gained complete coverage and
seven lost it. On the 413 questions with multiple resolved references,
complete sets rose from 243 to 250. All first 45 positions were preserved.
The benchmark's own multi-hop category contains 282 questions. Complete
coverage there rose from 157 to 163 (11 gains and five losses). The
temporal category stayed at 293 of 321. Open-domain rose from 50 to 52
of 92 and single-hop from 817 to 819 of 841. We compared every ranked
ID across the three repeat runs and found no changes.
This is exploratory retrieval performance. The same cases informed the
choice of limits. No answer generation or judging ran.

The initial eight-anchor version cost 74 additional microseconds at the
median. To avoid repeated builds, we simulated limits using saved turns
and rankings, then replayed the selected six-anchor variant in Rust.
Bounding text before normalization and reusing borrowed word slices
reduced extra work. The ignored target/probes/chbench.py runs both arms
on one index per archive and validates against timed.json. Pass hops.json
from that directory as an argument to rescore. Missing input failed
loudly. Separate hops-0.json through hops-2.json retain the repeat runs.

## 29. Cortex missed evidence at 9317090

The offline audit verified all 1,536 ordered lists against section 28.
There were 70 misses and 139 partial matches, with 362 missing labeled
turns across questions. The 209 incomplete sets split into four groups
using the first applicable rule below.

1. For 57 questions all missing labels appeared in the 128 raw results.
2. For 48 more, every label outside that pool was within two positions
   of a returned message in its session.
3. For 68 more, every remaining distant label shared a non-query word
   with a top-ten message. This check uses lowercase ASCII letter runs
   of length four or more occurring in 2–20 messages in the conversation.
4. For 36, at least one label was beyond all those routes.

These are possibilities identified using known labels. Shared words
occurred in 997 of 2,080 random controls using ten non-gold messages
per draw, so the third route needs stronger evidence. Simulating the
replacement of the last five results with unseen replies in first-result
order (+1, -1, +2, -2), retaining the original list when short or over
the byte limit, gained nine complete sets and lost 19.

To avoid re-indexing during diagnosis, we cached raw traces only for
incomplete cases and reused the saved rankings. Missing input failed
loudly. The local ignored target/probes/Cortex-LoCoMo-misses.csv was
read back and checked against all 209 rows. Section 19 exclusions
still apply. No label changes, reader calls or answer scoring.

## 30. Cortex adaptive evidence

Compared with 9317090 on the same 1,536 questions and 5,882 turns.
Section 19 exclusions apply (446 adversarial and four unlabeled questions,
two unresolved references). This is exploratory retrieval on a reused
archive. No reader, judge, paid calls or measurement of answer accuracy.

Three offline paired runs alternated call order by question with dialogue
usage off. Each baseline ranking matched the saved section 28 output.
All repeats agreed on ordered IDs and byte counts. We checked unique
IDs, exact source text, dates, result limits and the 12,000-byte cap.
Times are medians of three per-run statistics for the Python context
call, including planning. They exclude indexing and answer generation.

| Mode | Hit@10 | Hit@50 | Complete@50 | Any in block | Complete in block | Median | p95 | Mean bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous | 1299 | 1466 | 1327 | 1466 | 1327 | 0.782 ms | 1.108 ms | 9724 |
| Adaptive | 1311 | 1466 | 1327 | 1478 | 1346 | 0.806 ms | 1.134 ms | 10961 |

The first result stayed at 726 hits. Top ten gained 15 questions and
lost three. All first-50 sets matched. The full block gained 12 hits
and 19 complete sets without losses. Of 1,536 questions, 58 still had
no hit and 132 had partial evidence. Reaching 98% needs 28 more hits or
160 more complete sets, depending on the metric.

| Question type | N | Any before → after | Complete before → after |
|---|---:|---:|---:|
| Multi-hop | 282 | 270 → 273 | 163 → 170 |
| Temporal | 321 | 304 → 308 | 293 → 298 |
| Open domain | 92 | 71 → 74 | 52 → 57 |
| Single hop | 841 | 821 → 823 | 819 → 821 |

The planner permits extra messages for lists, counts, frequency,
duration, yes/no questions, short prompts (six words or fewer), or
specific conjunctions and uncertainty cues. A second eligible score
at least 65% of the first also qualifies. This heuristic uses no labels.
For the 765 queries actually returning over 50 messages, median latency
went from 0.777 to 0.814 ms. For the other 771 it went from 0.788 to
0.798 ms. Extra context can increase downstream reading costs.

### Component checks

With the same adaptive expansion, first-person weighting alone yielded
1302 top-ten hits, discourse alone 1309 and both 1311. Without extra
associations the block reached 1475 hits and 1345 complete. Always
expanding without the three new ranking changes reached 1477 and 1350
at 11954 mean bytes. The adaptive default saved space and recovered
one more hit at the cost of four complete sets versus that alternative.

An earlier pass reranked the entire pool and lost five net hits at 50.
We limited reordering to the leading 30 when they fit and kept the
original anchors for associations. The first six and wider ten now
share one index traversal. A bit mask counts distinct supporting turns.

For faster iteration we compared seven configurations per archive load,
then timed only paired runs in isolation. Separate ignored run32 files
let us verify all ordered lists without reindexing. The scratch timing
check rejected an intentionally empty repeat. Generated results stay
under target/probes and are excluded from Git.

## 31. Cortex related facts

Three paired offline runs against 73c602c used the same archive, model,
exclusions and timing procedure as section 30. Each baseline list matched
the saved run32 result. All three repeats agreed on ordered IDs and byte
counts. Checked dates, complete rendered messages, unique IDs, and the
96-message and 12,000-byte caps. Development and measurement reused the
same 1,536 questions. This is exploratory evidence retrieval only.

| Mode | Hit@1 | Hit@10 | Hit@50 | Complete@50 | Any in block | Complete in block | Median | p95 | Mean bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 73c602c | 726 | 1311 | 1466 | 1327 | 1478 | 1346 | 0.799 ms | 1.114 ms | 10961 |
| Related facts | 729 | 1323 | 1473 | 1336 | 1484 | 1357 | 0.819 ms | 1.138 ms | 11009 |

At ten, 14 questions gained a hit and two lost one. At 50 the seven
new hits and nine new complete sets came without losses. In the full
block seven gained a hit and one lost it. Twelve gained complete evidence
and one lost it. The lost match for the May 25 question about Nate and
Joanna previously ranked 78th. There were 52 misses and 127 partial
sets. A 98% threshold needs 22 more hits or 149 more complete sets.

| Question type | N | Any before → after | Complete before → after |
|---|---:|---:|---:|
| Multi-hop | 282 | 273 → 273 | 170 → 175 |
| Temporal | 321 | 308 → 311 | 298 → 301 |
| Open domain | 92 | 74 → 75 | 57 → 58 |
| Single hop | 841 | 823 → 825 | 821 → 823 |

The 759 queries returning over 50 messages in the new mode went from
0.803 to 0.843 ms median on the same questions. The remaining 777
went from 0.794 to 0.805 ms. Forcing expansion on all directed
questions increased mean bytes to 11092 without additional hits or
complete sets, so the adaptive trigger stayed unchanged.

### Component replay

| Enabled in addition to the prior defaults | Hit@10 | Any | Complete |
|---|---:|---:|---:|
| Entity resolution | 1321 | 1479 | 1349 |
| Entity resolution and diversity | 1319 | 1480 | 1350 |
| Both plus fact joins | 1323 | 1484 | 1354 |
| Both plus semantic inference | 1319 | 1480 | 1353 |
| All four | 1323 | 1484 | 1357 |

Diversity recovered evidence at the expense of two top-ten hits versus
entity resolution alone. Fact joins retrieved a shortened greeting and
three relative-date matches at position two. The topic vector pass
improved completeness by three sets. These are conditional comparisons.
The reasoning step ranks original sources and does not generate answers.
There were no reader or judge calls.

### Verification notes

Reused the archived baseline and ran six configurations per index load
for attribution. Timing used separate paired runs in isolation. The
scratch comparison rejected an empty repeat. Generated run45 and ab45
files stay in target/probes. Testing from a copy without the repository
model still found a cached model. The regression test now checks the
active backend. Use an explicit missing TEPHRO_MODEL path for the
hash fallback test, in addition to testing normal model discovery.

## 32. Cortex indirect clues

Paired against 20cba61 using the section 30 procedure. The 1,536 questions
cover ten conversations and 5,882 turns. We excluded 446 adversarial and
four unlabeled questions and dropped two unresolved references. Each
disabled ranking matched the saved baseline. Three isolated paired runs
agreed on all ordered IDs and byte counts. We checked unique IDs, whole
messages, source dates, and the 96-message and 12,000-byte ceilings.
Time is measured at the Python context call and reported as the median
of three per-run statistics. No reader, judge or paid API was used.

We inspected misses and adjusted English rules on this same archive.
This is a development result. It cannot establish performance on unseen
conversations or the accuracy of generated answers.

| Mode | Hit@10 | Hit@50 | Complete@50 | Any in block | Complete in block | Median | p95 | Mean bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20cba61 | 1323 | 1473 | 1336 | 1484 | 1357 | 0.849 ms | 1.206 ms | 11009 |
| Indirect clues | 1324 | 1497 | 1352 | 1507 | 1373 | 0.872 ms | 1.220 ms | 11008 |

Both had 729 first-result hits. At 50, 24 questions gained hits and
none lost hits. Complete at 50 gained 21 and lost five. Full-context
coverage reached 98.11%, one question above the 1,506 minimum for 98%.
There were 23 gains and zero losses for any evidence. Complete evidence
reached 89.39% with 20 gains and four losses (questions 11, 42, 939 and
1293 in the zero-based replay). There were 29 misses and 134 partial
matches. The 762 cases returning over 50 messages in the new mode went
from 0.876 to 0.902 ms median on those same queries. The other 774 went
from 0.833 to 0.861 ms.

| Category | Questions | Any before → after | Complete before → after |
|---|---:|---:|---:|
| Multi-hop | 282 | 273 → 278 | 175 → 175 |
| Temporal | 321 | 311 → 315 | 301 → 305 |
| Open domain | 92 | 75 → 82 | 58 → 64 |
| Single hop | 841 | 825 → 832 | 823 → 829 |

### Component checks

| Enabled over 20cba61 | Any | Complete |
|---|---:|---:|
| Concepts alone | 1487 | 1360 |
| Implicit links alone | 1486 | 1359 |
| Geography alone | 1489 | 1363 |
| Concepts, geography and commonsense | 1503 | 1374 |
| All four | 1507 | 1373 |

The last comparison trades one complete set for four more hits. The
first broad expansion lost seven previous hits. Limiting weak pronoun
links and keeping fewer hints on predictions and directed questions
reduced displacement. The existing lexical index provides postings.
Queries inspect up to 512 characters, with a 1,200-posting collection
limit plus bounded checks for shared speakers and nearby replies.
Only original source messages are returned. No additional model,
persistent index or network lookup is required at runtime.

The US place hints use selected city/state pairs from
[Plotly's US cities data](https://github.com/plotly/datasets/blob/master/us-cities-top-1k.csv).
We selected unambiguous ASCII names within that table by population
(100,000 or the largest two available per state), then added a few
common names and manually supplied international examples. This is a
partial set of associations. Names can refer to multiple locations.

### Verification notes

We reused saved run45 rankings for diagnostics, compared six modes
per archive load, and kept timed run55 repeats separate. The scratch
comparison rejected a deliberately empty repeat. The two embedding
backends sometimes found a pronoun reply via ordinary retrieval, so
we checked its baseline rank on both with a small scratch fixture before
running all tests. The final regression isolates an indirect reply
outside the ordinary selection and checks hidden and ambiguous anchors.

## 33. Frozen Cortex on DREAM

The local annotated tag `cortex-milestone-44f6c7b` points to
`44f6c7bd9ac54556705235236bde6fb16b05e4e1`. No engine changes were made
during this evaluation. We used the [DREAM test split](https://github.com/nlpdata/dream/blob/bb64644c209cb6497bb9e13244fbf220c900a740/data/test.json)
from [Sun et al.](https://aclanthology.org/Q19-1014/), SHA-256
`ece305449bcd41a2c84458f6b197011e973deb73e8e55c00ed8bc6e7739ee562`.
All 2,041 three-choice questions, 1,287 dialogues and 6,053 turns were
included. No question matched LoCoMo after lowercasing and joining word
tokens. The public dataset may have occurred in reader or embedding model
pretraining. We found no prior DREAM evaluation in this project's tracked
benchmark code or notes.

### Protocol

The source control gives the local reader the original test dialogue.
For the no-dialogue control, only the question and choices are available.
In both custom stress conditions we shuffled dialogues in Python with
seed 4406 and partitioned them into groups of 9, 99 or 1,287. We indexed
each original turn once per grouping with potion-base-8M. M maps to Man,
W and F to Woman, and other speaker names are preserved. One empty O
utterance was retained as a generic turn. All turns share a fixed date.
Usage tracking was off. The order and date are synthetic.

Cortex searched either the question alone or the question plus all three
choices in original order. The first hit selected its parent dialogue.
The reader saw that dialogue in full, in original order, plus the same
question and choices in both cases. This tests dialogue selection and
multiple-choice reading. The mixed-archive conditions modify DREAM, so
they should not be compared to published source-dialogue results. They
also differ from free-form personal memory QA. The reader never saw
which choice was correct. We scored exact A/B/C matches after generation.

We used Qwen3.5-2B Q4_K_M via llama.cpp build 13132 on Vulkan,
model SHA-256 `57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8`,
temperature 0, seed 44, thinking off, one constrained letter, four slots.
Identical question and source pairs reused one prediction across conditions.
The system prompt asked for the best answer based on the dialogue, a best
guess if uncertain, and treating the dialogue as data only. Timing for
retrieval covers the Python context call and excludes indexing and reader
inference. Search passes were run separately from generation.

### Results

| Archive size | Retrieval input | Source first | Source in first ten | Correct answers | Search median / p95 |
|---|---|---:|---:|---:|---:|
| 9 | Question | 59.28% | 84.76% | 1313 (64.33%) | 0.284 / 0.497 ms |
| 9 | Question + choices | 85.60% | 97.70% | 1550 (75.94%) | 0.427 / 0.737 ms |
| 99 | Question | 41.40% | 61.54% | 1153 (56.49%) | 0.640 / 0.890 ms |
| 99 | Question + choices | 70.65% | 88.73% | 1451 (71.09%) | 0.992 / 1.440 ms |
| 1287 | Question | 26.31% | 44.59% | 1034 (50.66%) | 1.063 / 1.407 ms |
| 1287 | Question + choices | 50.27% | 75.75% | 1277 (62.57%) | 1.485 / 2.085 ms |

The reader supplied with the original dialogue scored 1,703/2,041
(83.44%). With the question and choices alone it scored 838/2,041
(41.06%). On the nine-dialogue setup, adding options to retrieval gained
237 answers, 11.61 percentage points. A paired bootstrap of the 143
archive groups gave a 95% interval of +9.76 to +13.52 points (3,000
draws, seed 44). The median reader request took about 232 ms under
four-way concurrency for either nine-dialogue condition.

Disabling concept_search, implicit_links, geography and commonsense
changed zero first-source selections in the nine-dialogue setup. The
test sends only the first hit's parent to the reader. Changes deeper in
the list cannot help this policy. In the largest grouping, 510 questions
shared normalized wording with another question, so the query alone can
underspecify the intended conversation.

Both annotators marked 146 questions as requiring commonsense. The
reader scored 77.40% with the source supplied. Choice-assisted retrieval
scored 60.96%, 54.79% and 49.32% as archive size increased. In the
largest archive, choice-assisted accuracy was 874/1026 (85.19%) when
the first source was correct versus 403/1015 (39.70%) otherwise. The
correct dialogue was represented in the first ten hits on 1,546
questions. A session selector could use that additional evidence.

### Verification and efficiency

The scorer rejected incomplete data. We checked source membership and
turn bounds, required unique valid predictions for every needed pair,
and verified the exported CSV totals by reading it back. The two
annotation files have 512 and 514 entries. Type-specific slices use
agreement on a label in their 512 shared entries. No question was
excluded from the overall score. Caching by question and dialogue
required 8,891 local generations for 16,328 condition/question pairs.
Append-only checkpoints let the larger runs reuse the original reader
answers. The local ignored results are under
`target/probes/dream-44f6c7b/`. The question-level export is
`dream-all-sizes.csv`. No paid service or remote judge was used.

## 34. Conversation ranking and evidence consensus

Compared against `cortex-milestone-44f6c7b` using the same build with
both switches disabled as a paired control. We tried variants on these
datasets, so these are development measurements. A fresh holdout is
needed to test generalization.

The final pass groups up to 50 visible messages by dialogue thread.
It ignores duplicate trimmed bodies within each thread and checks the
first indexed passage of each message for up to 24 distinct terms from
the first 512 topic characters. Two bitsets track coverage and repetition.
A second distinct message contributes 55% of the term's inverse document
frequency once. Scores retain a preference for earlier results and
discount longer threads. Only the winning thread's leading excerpt moves
to the front. Candidates must start within the first ten positions, or
the first three for fewer than four terms or any group of eight or more
messages. With at least 24 threads or a challenger of eight or more
messages, promotion needs three distinct matching terms.

### DREAM

Section 33's archive stress test used all 2,041 questions per row.
Q uses the question for retrieval. Q+ adds all three choices without
the correct label. The local Qwen3.5-2B Q4_K_M reader received the
winning dialogue, question and choices and selected one letter.
All arrows run from frozen to both switches enabled. Search times
exclude answer generation.

| Dialogues | Query | Correct source first | Correct answers | Accuracy | Fixed / lost | Median ms | p95 ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 9 | Q | 1210 → 1252 | 1313 → 1325 | 64.33% → 64.92% | 19 / 7 | .277 → .285 | .493 → .496 |
| 9 | Q+ | 1747 → 1795 | 1550 → 1575 | 75.94% → 77.17% | 37 / 12 | .430 → .439 | .762 → .777 |
| 99 | Q | 845 → 878 | 1153 → 1172 | 56.49% → 57.42% | 44 / 25 | .665 → .672 | .968 → .968 |
| 99 | Q+ | 1442 → 1536 | 1451 → 1475 | 71.09% → 72.27% | 73 / 49 | 1.027 → 1.045 | 1.548 → 1.535 |
| 1287 | Q | 537 → 551 | 1034 → 1032 | 50.66% → 50.56% | 35 / 37 | 1.087 → 1.097 | 1.464 → 1.511 |
| 1287 | Q+ | 1026 → 1176 | 1277 → 1344 | 62.57% → 65.85% | 143 / 76 | 1.497 → 1.523 | 2.143 → 2.216 |

All 12,246 control winners matched the saved milestone. Seven lists
differed lower down from the saved controls. Five paired result sets
differed in membership. Tail variation also occurred between control
runs, so attribution of individual changes is uncertain. One turn used
the speaker fallback. No answers were missing or invalid. Even with the
correct dialogue supplied, the earlier reader control scored 83.44%.
In the largest Q+ archive the new reader inputs yielded 998/1176
correct answers with the intended dialogue and 346/865 otherwise.
That leaves 178 errors even when the source was correct.
Median local generation took roughly 232–275 ms at concurrency four.

### LoCoMo

We kept 1,536 questions across ten conversations, excluding 446 adversarial
and four unlabeled questions and dropping two unresolved evidence references.
All control IDs matched the frozen run in order. Across three paired runs
with alternating order, results were stable and both modes returned the
same messages and byte counts. Median search time rose from 0.9811 to
1.0004 ms and p95 from 1.4269 to 1.4675 ms (medians of three runs).

| Evidence or answer measure | Frozen | Both enabled |
|---|---:|---:|
| Any evidence at 1 | 729 | 743 |
| Any evidence at 5 | 1213 | 1211 |
| Any evidence at 10 | 1324 | 1324 |
| Any / all at 50 | 1497 / 1352 | 1497 / 1352 |
| Any / all in full block | 1507 / 1373 | 1507 / 1373 |
| Normalized exact answers | 338 (22.01%) | 337 (21.94%) |
| Mean token F1 | 43.945% | 44.058% |

The same local reader saw only the first five messages in order and the
question, with a 36-token limit, temperature zero and seed 44. One answer
per mode reached the cap. No answers were empty. Exact match compares
case-folded word sequences without English articles. F1 uses multiset
word overlap. These scores penalize paraphrases and alternate dates.
Only 65 of 230 prompt changes altered the generated answer text.
One exact answer improved and two regressed. Only 78.84% of new reader
inputs contained any labeled evidence, versus 98.11% for full retrieval.
The 98% answer target remains open. Median local generation took about
362 ms at concurrency four.

### Verification and efficiency

Repeated generation dominated elapsed time. The scratch runners reused
DREAM answers for identical question and source pairs and LoCoMo answers
for identical prompts. Only 230 LoCoMo prompts changed, giving 1,766
distinct inputs for the pair. A separate CSV audit rejected an omitted
row and checked all answer totals and token scores. Separate logs for
each sequential build check preserve failures and avoid repeating builds
to recover truncated output. Local exports are in the ignored directory
`target/probes/consensus/` as `dream-63-scores.csv` and
`locomo-63-scores.csv`. No paid calls were made.

## 35. Evidence compiler

The optional Python `Context.compile_evidence` step uses an application
mapping of original turns by returned ID. Building this mapping at import
is outside search timings. No model or persistent index was added. The
first 12 visible messages supply the default candidates. The compiler
looks for query terms in each message's first 512 characters.

* Single-thread selection weighs words by their frequency across candidate
  conversations. A conversation that matches both the question and one
  or more choices gets extra weight. We keep a stronger prior on the
  retrieval order when choices expand the search vocabulary.
* Cross-session selection keeps the leading four distinct turns. It uses
  query overlap, rank and adjacency to a leading question to pick the
  fifth. Date questions receive English calendar annotations anchored to
  the message day. These preserve the relative expression for inspection.

### Design and verification

An initial 24-message version reconsidered every slot except the first.
It improved LoCoMo exact answers to 378 but reduced evidence hits in the
first five messages to 1,195. We tried different ranking weights and
shortlists on these data and reduced how much of the order can change.
The following results are development comparisons, not held-out estimates.

We repeated section 34's paired retrieval with both ranking flags disabled
and no compilation for the frozen control. The control matched every
saved first conversation on DREAM and every ordered LoCoMo ID from
`cortex-milestone-44f6c7b`. Nine DREAM control lists differed lower down
from the saved lists and three paired lists differed in membership.
Timings below include the new Python compilation on the candidate side.
They exclude the local Qwen3.5-2B Q4_K_M reader. Reader settings, answer
limits and scoring stayed fixed. Identical inputs reused local predictions.

### DREAM

All 2,041 questions in each condition. Q retrieves using the question,
Q+ includes all three answer choices. The winning thread identifies the
complete dialogue passed to the reader as in section 33. One turn used the
speaker fallback. No skipped questions or invalid answers.

| Dialogues | Query | Frozen | Ranking only (7bc4391) | Compiler | Correct source first, frozen → compiler | Median ms | p95 ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 9 | Q | 64.33% | 64.92% | 65.31% | 1210 → 1258 | .300 → .414 | .529 → .689 |
| 9 | Q+ | 75.94% | 77.17% | 77.51% | 1747 → 1808 | .456 → .587 | .782 → .970 |
| 99 | Q | 56.49% | 57.42% | 58.60% | 845 → 902 | .689 → .835 | .970 → 1.146 |
| 99 | Q+ | 71.09% | 72.27% | 72.56% | 1442 → 1541 | 1.054 → 1.221 | 1.562 → 1.764 |
| 1287 | Q | 50.66% | 50.56% | 50.76% | 537 → 565 | 1.128 → 1.242 | 1.519 → 1.673 |
| 1287 | Q+ | 62.57% | 65.85% | 65.26% | 1026 → 1173 | 1.549 → 1.693 | 2.234 → 2.390 |

The largest choice-assisted condition gained 144 and lost 89 answers
against frozen. Against the previous ranking it gained 17 and lost 29.
For that workload the prior ranking remains a good default. The largest
question-only comparison gained 50 and lost 48 against frozen. The
two-answer margin offers little evidence of a reliable improvement.

### LoCoMo

The same 1,536 questions and five-message limit as section 34.
We excluded 446 adversarial and four unlabeled questions and dropped
two unresolved evidence references. The full block contained at least
one labeled message for 1,507 questions in both modes.

| Measure | Frozen | Ranking only | Compiler |
|---|---:|---:|---:|
| Any evidence at 5 | 1213 | 1211 | 1224 |
| All evidence at 5 | 1007 | 1007 | 1019 |
| Exact answers | 338 (22.01%) | 337 (21.94%) | 376 (24.48%) |
| Mean token F1 | 43.945% | 44.058% | 48.687% |
| Exact temporal answers | 19/321 | 19/321 | 55/321 |

Of 57 exact gains and 19 losses against frozen, temporal questions
accounted for 40 gains and four losses. Multi-hop went from 21 to 22,
open-domain from 10 to 9 and single-hop from 288 to 290. Two compiled
answers and one frozen answer hit the token limit. No empty predictions.
Exact match still penalizes equivalent wording. No semantic judge
or paid service was used. The first prototype had two more exact
answers but worse F1 (46.019%) and fewer evidence hits at five.

Across three alternating paired repeats, median search time increased
from 1.008 to 1.144 ms and p95 from 1.461 to 1.641 ms. Local reader
generation took hundreds of milliseconds. Median recorded LoCoMo reader
time was 376 ms across unique prompts at concurrency four, including
cached measurements. This is separate from search and compilation.

### Efficiency and checks

The costliest steps were repeated indexing and generation. We screened
shortlist sizes and weights by replaying the previous rankings in scratch,
then ran both benchmarks end to end with the chosen settings. The final
LoCoMo comparison used 2,487 distinct prompts including 951 changed inputs.
Exact input reuse reduced new generations for the final pass to 920 on
LoCoMo and 30 on DREAM. A separate CSV audit rejected an intentionally
missing row and recomputed all answer scores. We also verified source
labels, frozen predictions, repeat stability and the README example.
The ignored exports in `target/probes/consensus/` are
`dream-65-scores.csv` and `locomo-65-scores.csv`.

When copying the Python suite to a model-free temporary directory, add
the repository's `eval` directory to `PYTHONPATH` so both replay tests
can import their helpers. The corrected scratch runner passed both
fallback suites with only the expected model-dependent skip.

## 36. Event graph and direct answers

We added a temporary event graph and extractive answers to the Python
compiler. Only the selected turns participate. The graph links speakers
and lexical clues to reports, and links adjacent questions and replies
within a thread. We compare dates at their stated precision and use the
message day for relative dates. An event here is a reported statement,
not a verified real-world fact. The graph and date rules are English
heuristics. The reader handles abstentions.

### Paired results

We repeated section 35's development protocol against
`cortex-milestone-44f6c7b`. The control reproduced the archived first
source on all 12,246 DREAM trials and the ordered IDs on all 1,536
LoCoMo questions. Five control lists differed below the DREAM winner.
Eight paired lists differed in membership. Each DREAM row includes
2,041 questions. Q+ adds the choices during search. The reader received
the complete selected conversation and choices in both modes. One turn
used the speaker fallback. No DREAM questions were skipped or invalid.

| Dialogues | Query | Frozen accuracy | New accuracy | Median ms | p95 ms |
|---:|---|---:|---:|---:|---:|
| 9 | Q | 64.33% | 65.31% | .266 → .378 | .473 → .635 |
| 9 | Q+ | 75.94% | 77.51% | .412 → .534 | .745 → .929 |
| 99 | Q | 56.49% | 58.60% | .610 → .702 | .877 → 1.000 |
| 99 | Q+ | 71.09% | 72.56% | .950 → 1.067 | 1.389 → 1.546 |
| 1287 | Q | 50.66% | 50.76% | .988 → 1.097 | 1.323 → 1.464 |
| 1287 | Q+ | 62.57% | 65.26% | 1.379 → 1.508 | 1.946 → 2.122 |

A prototype that accepted unique literal mentions of an option lost
accuracy to the previous compiler. The final direct path requires an
explicit matching question and reply. It abstained on all DREAM trials.
Every final answer matched the previous compiler at `a2f0e60`. The
improvements over frozen come from the earlier retrieval work.

### LoCoMo answers

Same five-message limit, 446 adversarial and four unlabeled questions
excluded and two unresolved evidence references removed. Normalized
exact match and token F1 use section 34's scoring. An alternate wording
or date format can miss exact match. There was no semantic judge.

| Measure | Frozen | Previous compiler | New |
|---|---:|---:|---:|
| Exact answers | 338 (22.01%) | 376 (24.48%) | 395 (25.72%) |
| Mean token F1 | 43.945% | 48.687% | 50.158% |
| Temporal exact | 19/321 | 55/321 | 72/321 |
| Multi-hop exact | 21/282 | 22/282 | 23/282 |
| Single-hop exact | 288/841 | 290/841 | 291/841 |
| Open-domain exact | 10/92 | 9/92 | 9/92 |
| Any evidence at five | 1213 | 1224 | 1224 |

Against frozen, 76 answers improved and 19 regressed. The first runner
computed direct candidates but omitted them from the LoCoMo export.
Its reader-only results supplied a matched control with the same updated
calendar hints. We verified identical prompts and reran the benchmark
with explicit direct-answer recording. Hints alone yielded 392 exact
answers and 50.170% F1. Direct extraction gained four exact answers and
lost one compared with that control, with a small decrease in mean F1.

The extractor answered 79/1536 questions (5.14%). Calendar answers
matched on 25/69 and copied spans on 7/10, versus 24 and 5 for the
reader on those same questions. The remaining 1,457 reader answers
included 363 exact matches. One frozen and two candidate answers
reached the generation cap. None were empty.

Median LoCoMo latency rose from 0.885 to 1.061 ms, p95 from 1.236 to
1.542 ms (medians of three alternating paired repeats). Search timings
include compilation and the extraction attempt where enabled. They
exclude reader inference. On the 79 direct questions the median
through the local answer was 1.329 ms across all three repeats.

### Verification and efficiency

Generation and repeated index builds dominated earlier runs. We reused
local Qwen3.5-2B Q4_K_M predictions for identical inputs and ran only
142 new reader prompts for this round's calendar changes. The final
replay needed no additional generations. No paid calls were made.
These datasets informed the design, so the results need a fresh holdout.

After the missing direct-answer export we added a scratch check that
requires a nonempty direct subset, verifies support IDs within the five
messages, compares each method and text across repeats and checks
fallback answers against the reader-only control. It rejected a
deliberately corrupted method label. A separate CSV audit recomputed
accuracy and token scores. The final files under the ignored
`target/probes/consensus/` directory are `dream-68-scores.csv` and
`locomo-68-scores.csv`. The LoCoMo `new_stop` field identifies
`calendar` or `span` for direct answers. The matched reader control is
`locomo-66-scores.csv`.

## 37. Adaptive evidence and semantic roles

The opt-in Python compiler uses a Beta(1,1) prior for each lexical clue.
It counts each speaker/thread pair once per polarity, ignores questions
and separates denials by sentence. The mean of the per-clue posterior
means estimates initial support. This heuristic assumes independent
reports and does not give a calibrated probability of correctness.
Mixed polarity defers direct answers to the reader. A small English
parser records source ID, actor, verb, recipient, location, explicit
reason and negation. Its narrow direct-answer rules require matching
direction. No persistent store or new model is required.

For cross-session compilation we started with the same five excerpts as
section 36. We allowed up to eight on broad, disputed or weakly supported
non-fact questions. Extra turns come from the first twelve visible
messages. The single-thread path normalizes the top two log weights
and checks candidates within 1.4 points when the top weight is below
80%. Additional messages through position 32 can each supply previously
missing terms to an existing contender. Only one dialogue goes to the
DREAM reader.

### DREAM

Section 36's development benchmark, with 2,041 questions per row. Q+
uses the choices in retrieval. The frozen control matched all archived
winners. Six control lists varied further down and four paired result
sets differed in membership. One speaker fallback, zero skipped or
invalid predictions. Every trial used the reader. Times include
retrieval, compilation and the extraction attempt, excluding generation.

| Dialogues | Mode | Frozen | Previous (460edd4) | Adaptive | Median ms, frozen → adaptive | p95 ms |
|---:|---|---:|---:|---:|---:|---:|
| 9 | Q | 64.33% | 65.31% | 65.51% | .260 → .400 | .469 → .671 |
| 9 | Q+ | 75.94% | 77.51% | 77.46% | .403 → .542 | .725 → .924 |
| 99 | Q | 56.49% | 58.60% | 58.45% | .633 → .763 | .929 → 1.117 |
| 99 | Q+ | 71.09% | 72.56% | 72.81% | .991 → 1.136 | 1.516 → 1.689 |
| 1287 | Q | 50.66% | 50.76% | 50.81% | 1.040 → 1.181 | 1.461 → 1.668 |
| 1287 | Q+ | 62.57% | 65.26% | 65.80% | 1.450 → 1.621 | 2.140 → 2.329 |

The largest choice-assisted condition reconsidered 520 questions,
correcting 17 answers and losing six versus the previous compiler.
The small choice-assisted and medium question-only conditions lost
one and three answers respectively. Small differences warrant caution.

### LoCoMo

The same 1,536 questions, with 446 adversarial and four unlabeled
questions excluded and two unresolved evidence references removed.
The frozen ID order matched the saved milestone throughout. All three
paired repeats agreed on message order, expansion counts and direct
predictions. Results use normalized exact match and token overlap.
Equivalent paraphrases can lose credit. No semantic judge was used.

| Measure | Frozen | Previous | Adaptive |
|---|---:|---:|---:|
| Exact answers | 338 (22.01%) | 395 (25.72%) | 399 (25.98%) |
| Mean token F1 | 43.945% | 50.158% | 50.760% |
| Temporal exact | 19/321 | 72/321 | 74/321 |
| Multi-hop exact | 21/282 | 23/282 | 22/282 |
| Single-hop exact | 288/841 | 291/841 | 293/841 |
| Open-domain exact | 10/92 | 9/92 | 10/92 |
| Any evidence at five | 1213 | 1224 | 1224 |
| Any evidence in reader packet | 1213 | 1224 | 1251 |

Against frozen, 80 answers improved and 19 regressed. Adaptive mode kept
five messages on 1,152 questions, six on 45, seven on 44 and eight on
295. All eight gains and four losses against the previous version were
among the 384 expanded packets. The comparison gives adaptive mode
more reader context (5.66 turns on average). The full search block
still hit evidence on 1,507 questions. Its 98.11% hit rate is separate
from answer accuracy.

The parser returned roles on 340 questions, with no direct role answers
on this set. Mixed polarity appeared in 301 packets. The extractor gave
72 direct answers, of which 24/62 calendar and 7/10 span answers matched.
The other 1,464 answers used Qwen3.5-2B Q4_K_M. No empty predictions.
One frozen and three adaptive predictions reached the generation cap.

Median local processing increased from 0.947 to 1.356 ms and p95 from
1.407 to 2.004 ms (medians of three alternating paired repeats).
Generation is separate. Median recorded LoCoMo reader time across
distinct prompts was about 370 ms including previously cached runs.

### Verification and efficiency

These are development comparisons. A first pass that also expanded
ordinary facts scored 389 exact answers. Limiting expansion to other
question types reached 401. Restricting denials to their own sentence
reduced conflict flags from 527 to 301, removed 88 expansions and cost
two exact answers. We retained the narrower interpretation.

Generation dominated iteration time. The scratch runner now reuses
identical question/packet predictions across multiple trial versions.
The final replay needed only 51 new local LoCoMo generations and
reused all DREAM question/dialogue pairs. A separate comparison script
checks packet sizes, direct provenance, repeated decisions, frozen
labels and paired outcomes. It rejected a deliberately missing row.
The score audit recomputed all answer scores. No paid calls were made.
Local exports under the ignored `target/probes/consensus/` directory
are `dream-71-scores.csv` and `locomo-71-scores.csv`.

## 38. Reader and evidence comparison

We held the question, prompt and decoding policy fixed and changed
the reader and its evidence. This isolates the reader from the 72
direct answers in section 37. The resulting 2B adaptive baseline is
396 exact matches, compared with 399 with the extractor enabled.

| Reader | Evidence | Exact match | Token F1 | Judge accepted |
|---|---|---:|---:|---:|
| 2B | Adaptive | 396 (25.78%) | 50.73% | 735 (47.85%) |
| 2B | Labeled only | 518 (33.72%) | 61.09% | 916 (59.64%) |
| 9B | Adaptive | 442 (28.78%) | 52.66% | 784 (51.04%) |
| 9B | Labeled only | 527 (34.31%) | 61.63% | 955 (62.17%) |

### Where the difference comes from

The columns below count normalized exact answers. Each arrow changes
only the input from the adaptive selection to the labeled turns in
conversation order.

| Labeled turns in the adaptive input | Questions | 2B | 9B |
|---|---:|---:|---:|
| All | 1,042 | 361 → 415 | 407 → 423 |
| Some | 209 | 19 → 35 | 18 → 37 |
| None | 285 | 16 → 68 | 17 → 67 |

Even on the 1,042 questions where Cortex selected every labeled turn,
2B gained 86 matches and lost 32 with the shorter, reordered input.
That leaves 54 net gains associated with evidence presentation.
The other 68 came from questions missing one or more labeled turns.
Selection and ordering changed together. This test cannot separate
their effects, and annotations can omit useful context. Labeled input
is a diagnostic condition, not an achievable production score or a
strict upper bound.

### Protocol and limits

We reused the section 37 LoCoMo development set at `dab5e02`, excluding
446 adversarial and four unlabeled questions and dropping two unresolved
references. We reconstructed and checked all adaptive inputs against
the saved text. For the other condition, we kept only the labeled
turns in source order. Both used the same speaker and date rendering.
The median prompt lengths were 382 and 158 tokens respectively.

Both readers ran locally with llama.cpp, Vulkan, Q4_K_M weights,
thinking off, temperature zero, seed 44 and a 36-token limit. The
prompt requested the shortest complete answer, date resolution and
a best inference on hypotheticals. Generation stopped at a newline.
No answer was empty. In table order, 3, 2, 2 and 1 reached the cap.
Different concurrency levels and cached predictions preclude a fair
speed comparison between models.

Exact match compares case-folded word sequences after removing English
articles and punctuation. F1 averages the per-answer token overlap with
multiplicity. The local Qwen3.5-9B judge saw just the question, reference
and candidate without reader identity. It accepted matching facts,
paraphrases, aliases and equivalent dates and was instructed to reject
incomplete lists or changes in time precision. Identical answers after
case and whitespace normalization passed automatically. The 9B judge
also generated half the candidates. Treat acceptance as an exploratory
estimate subject to self-preference and grading error. No human review
or fresh holdout was used.

### Verification and efficiency

Generation dominated this run. Reusing 1,533 identical 2B inputs,
checkpointing individual responses and deduplicating by question and
candidate reduced the work to 3,262 model judgments for 6,144 answers.
After interruption the 9B run resumed with 640 responses outstanding.
A separate check matched every answer to its saved prediction, recomputed
the metrics and checked the votes. Removing one row made the check fail.

## 39. Comparing search results

The README groups Tephro versions by retrieval coverage, then sorts
[OmniMemEval's ten leading reproduced runs](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/benchmark_results/locomo.md)
by judged answer accuracy. There is no common accuracy ranking. Readers,
judges, result sizes and test conditions differ.

### Reading the table

The upper and lower values in each paired column follow the header order.
Any and all refer to finding at least one labeled message and every
labeled message respectively. Top 10 and 50 apply the any-source test
at fixed cutoffs. The AI-Memory-Book [reader input analysis](https://github.com/Afloat16/AI-Memory-Book/blob/4a286c86ff2044937500547e6f6abef1188d9366/benchmarks/reports/round23-20261218/locomo/PIPELINE.md)
uses 1,522 and 1,470 hits out of 1,540. Its measured peak was 48,905
input bytes including instructions. This is a different stage from the
full response measured for Tephro.

The median is the midpoint of the search times. The 95th percentile is
the time by which 95% of searches returned. We used the original timing
reports linked in the table. For cachly we sorted 1,540 successful
duration_ms records from the published archive and used the median and
the observation at zero-based index 1,463. MemOS reports mean and p90.
Hindsight reports p99 for its engine under a separate load test.
Cognee and EverOS also use separate timing tests. The EverOS run used
16 requests per second with simulated providers. Network traffic,
AI reranking, concurrency and store size can affect latency. The
published timings do not isolate how much each step costs.

### Tephro retrieval

We used Tephro 647e61b, Reflex 20d62c7, Cortex 70fc100 and Synapse a17a228
on Windows with Python 3.11 and four Rayon worker threads. The same
5,882 LoCoMo turns were indexed one conversation at a time in memory.
We scored 1,536 questions using the exclusions in section 37. Tephro
requested 50 hits, Reflex used the speaker profile and Cortex and Synapse
used cortex_context. Dialogue usage tracking was off. Synapse also
held its history index. These are development results.

We ran three passes in different orders, using a fresh process for
each version per pass. The table reports the median of each statistic.
Search includes returning results to Python and excludes evidence
compilation, answer generation and judging.

| Version | Top 10 | Top 50 | Any | All | Most messages | Mean source tokens |
|---|---:|---:|---:|---:|---:|---:|
| Tephro | 1,234 | 1,415 | 1,415 | 1,236 | 48 | 1,775 |
| Tephro Reflex | 1,287 | 1,453 | 1,453 | 1,308 | 50 | 2,178 |
| Tephro Cortex | 1,324 | 1,497 | 1,507 | 1,373 | 96 | 2,498 |
| Tephro Synapse | 1,324 | 1,497 | 1,507 | 1,373 | 96 | 2,498 |

Source tokens count speaker names and message text using cl100k_base.
The current README prompt tokens are measured in the matched local
reader run below. Earlier runs used separate configurations. The
[Tephro shortlist with tools](https://github.com/spiffelight/tephro/blob/647e61b/eval/results/tephro_locomo_summary.json)
and [Reflex reasoning](https://github.com/spiffelight/tephro/blob/20d62c7/docs/TRAINING.md#15-single-pass-answer-reasoning)
used DeepSeek Flash. Cortex and indexed Synapse supplied identical
inputs for the adaptive 9B run in section 38. Their matching answer
scores reflect reuse of the same predictions.

RAM is the largest sampled increase in working set after loading the
dataset. Whole-process peaks were about 112–113 MiB including Python
and the benchmark. Disk counts the native Windows library and three
embedding files, excluding the application, user data and answer model.
Reference model files for other systems can differ from installed
formats. A deployment recommendation is separate from measured use.

### Matched local reader run

All four Tephro editions answered the same stratified sample of 300 LoCoMo
questions using the original seed 7 sampler. The sample uses categories 1–4
with evidence labels. The underlying data has ten conversations and 5,882 turns.
Retrieval used per-conversation in-memory stores with the Potion base 8M
embedder. Stock used recall at 50, Reflex used the speaker profile at 50, and
Cortex and Synapse used cortex_context with dialogue usage tracking off.
In each case the reader received up to the first 32 distinct retrieved turns,
rendered with dates and speakers in conversation order. The Synapse learned
selector was outside the tested configuration.

The local reader was Qwen4-35B-A3B Unbound Compact using the Strata
HIP WMMA profile, Compact weights, Q4 PLE, and 1207 MTP. The benchmark
copy used four concurrent 8,192-token slots. Thinking was off for the
short-answer task, with a 96-token output budget and newline stop.
Qwen3.5-9B Q4_K_M independently judged factual equivalence with thinking
disabled. A normalized exact match passed without a judge call.
Both backends received temperature zero and seed 44. Prompt tokens are means
reported by the reader. These are development results. OmniMemEval's answer
results keep their original protocols, and the retrieval latency column
continues to measure search separately.

The earlier DeepSeek Flash runs remain useful as standalone results
(88.00% for Tephro with tools and 91.00% for Reflex reasoning). The separate
Qwen3.5-9B reader experiment accepted 51.04% across 1,536 adaptive inputs.
Those result sets used different answer setups from this matched run.

| Edition | Judge accepted | Answer accuracy | Mean prompt tokens | Empty | Output cap |
|---|---:|---:|---:|---:|---:|
| Tephro | 232/300 | 77.33% | 1,735.99 | 0 | 2 |
| Tephro Reflex | 236/300 | 78.67% | 1,989.47 | 0 | 0 |
| Tephro Cortex | 246/300 | 82.00% | 1,991.03 | 0 | 1 |
| Tephro Synapse | 246/300 | 82.00% | 1,991.03 | 0 | 1 |

Category counts in order: 55, 63, 18, 164. Dataset SHA-256 prefix `79fa87e90f040813`.

Reusing identical question and context pairs reduced the number of local generations. The audit separately matched the original sample, answers and judge votes, and recomputed every reported value. Local GPU model hosts ran sequentially.

### Verification notes

We reused saved ranked IDs to confirm source counts at both cutoffs
and checked the ten peer rows against the pinned report. Keeping the
measurement procedure here lets the four guides share a single visible
table without repeating the full methodology.

Only the stock row was rerun for [dialogue retrieval](https://github.com/spiffelight/tephro/blob/main/docs/TRAINING.md#10-stock-dialogue-retrieval).
Its source tokens count each message as `speaker: text` with photo captions.
The other rows and the earlier whole-process range describe the original run.

### Coverage recovered from published search logs

Each archive has 1,540 successful queries in the same order within each
of the ten [LoCoMo conversations](https://github.com/snap-research/locomo/blob/main/data/locomo10.json).
We checked the question text and order, including duplicates. Four
questions have no usable source labels. The other 1,536 match the Tephro
labels question by question. We counted a question once per column.

| Search log | Any | All | First 10 | First 50 | SHA-256 prefix |
|---|---:|---:|---:|---:|---|
| [Maasv](https://github.com/maasv-ai/omnimemeval-results/blob/main/locomo-20261031-r2/results/maasv-maasv_v0448_locomo_r2/maasv_locomo_search_results.json) | 1,405 | 1,222 | 759 | 1,405 | b212191fcdc0 |
| [ThreadAtlas](https://github.com/jhffmn82/threadatlas/blob/main/omnimemeval/baseline/locomo/results/locomo/threadatlas-base-full/threadatlas_locomo_search_results.json) | 1,353 | 1,157 | 1,072 | 1,352 | f10d8d3dc188 |
| [cachly](https://github.com/cachly-dev/OmniMemEval/releases/tag/cachly-locomo-results-20261030) | 1,371 | 1,202 | 910 | 1,255 | c29bc7eb9053 |
| [Counterparts](https://github.com/mlapeter/counterparts-omnimemeval/releases/tag/omnimemeval-runs-2026-12) (sessions) | 1,507 | 1,405 | 1,494 | 1,507 | 555b5d90c24b |

These are our calculations on returned context. We kept each source
once in order of appearance. That order can differ from relevance rank.
The cutoffs apply to the identifiable sources available, even when
fewer than 50 are returned.

- Maasv returns up to 20 distinct messages oldest first. We matched
  timestamp, speaker and message text, normalizing whitespace and
  zero-width joiners. We left 24 unmatched occurrences out. The largest
  UTF-8 context was 11,902 bytes, including repeated text.
- ThreadAtlas cites session timestamps and one-based turn numbers.
  We counted explicit references even when the passage was abbreviated.
- For cachly we matched complete speaker and message strings unique
  within the date, normalizing whitespace and removing added ISO date
  annotations in parentheses. Edited messages can be missed.
- Counterparts tags summaries with sessions. We checked the dates on
  all 56,790 tags and compared distinct sessions with the sessions
  containing the labeled messages. A session hit can miss the relevant
  message entirely. These percentages cannot rank message retrieval.

The remaining reports did not provide enough matching source data for
these cutoffs. The AI-Memory-Book audit gives reader input statistics
without per-query search times. Cognee's small production example also
allocates 16 GB to PostgreSQL. Hindsight's image size is for AMD64.
Neither sizing example measures the timed workload.

For repeat checks, index unique dialogue strings by date once per
conversation. This cut the four-log check from about 28 to 8 seconds.
Verify the hashes above before reusing counts. The check rejected an
empty-context test and reported unmatched occurrences separately.

### Same-PC competitor retrieval

We reused the 5,882 LoCoMo turns and checked the same 1,536 question
labels against the Tephro run. Competitor reruns used Python 3.12 on the
same Windows PC, one process at a time, with one warmup query per
conversation. The clock includes each engine query and output rendering,
up to the point where the benchmark can read the returned text. We
excluded ingestion, warmup and reference matching. We used the median
and nearest-rank p95. Result coverage matches complete speaker-prefixed
lines unique within the conversation. The first 10 and 50 apply to
distinct matched messages in output order. Edited and ambiguous text
can lower these counts. Local search runs did not call an answer model.

We also repeated Cortex's Python 3.11 run. It found evidence for 1,507
questions and returned all labeled evidence for 1,373. Its median was
0.866 ms, p95 was 1.207 ms and whole-process peak was 112.4 MiB. The
table retains the original multi-run Tephro timings.

- **AI-Memory-Book** returned 1,509 any-source hits and 1,446 all-source hits. The first 10 and 50 contained a source for 109 and 417 questions. 0 queries had no exact message match. Whole-process peak was 43.7 MiB from a post-import working set of 30.0 MiB. The SQLite database occupied 1.24 MiB.
- **CPersona** returned 1,167 any-source hits and 976 all-source hits. The first 10 and 50 contained a source for 617 and 1,160 questions. 0 queries had no exact message match. Whole-process peak was 122.4 MiB from a post-import working set of 79.6 MiB. The SQLite database occupied 5.63 MiB.


AI-Memory-Book used [the frozen dialogue selector](https://github.com/Afloat16/AI-Memory-Book/tree/b5287e065f9334708859e5a90b115c2da16641e4/benchmarks/omni_locomo)
and [its adapter](https://github.com/Afloat16/OmniMemEval/tree/b8385a72132317c63a0a51c0b8c59fb0bfa6805c)
at top-k 2,000. It rebuilds the per-conversation retrieval index per search.
The returned context follows dialogue order.

CPersona v2.6.11 used the Python reconstruct entry point, Pro mode with
its default item limit, session records and embedding mode set to none. Its
published answer result used a BGE-M3 embedding service. The local
measurements describe keyword retrieval without transport overhead.

Tephro RAM is incremental, as described above. The reruns show total
working-set peak and database size in their resource cells. These
footprints use different accounting. All answer scores and prompt
token counts still describe their original runs.

The [published OmniMemEval configurations](https://github.com/MemTensor/OmniMemEval/blob/a396a2ed19c4b7e8c112d06dbf0d611227f0056a/docs/user_memory/benchmark_results/locomo.md)
use hosted MemOS, Cognee, Hindsight and EverOS backends. Self-hosted
versions need their own runs and model settings. We preserved the
published results and marked unverified cells NR.

We reused the same dataset reader, label checks, timing and output
matcher for both adapters. That made missing output and label or
denominator drift visible before entering a number in the table.

### Exact search timings behind the README

The README rounds times above 100 ms to the nearest millisecond. These
are the original timings for the remaining rows affected by rounding.
Run scope and source links appear in the [comparison table at full precision](https://github.com/spiffelight/tephro/blob/a825ccc37d57e67af13f91171426e1daaadbc864/README.md#memory-search-compared).

| System | Median ms | p95 ms |
|---|---:|---:|
| AI-Memory-Book | 102.760 | 134.716 |
| Counterparts | 211.2 | 223.2 |
| cachly | 1,470.2 | 4,662.4 |
| ThreadAtlas | 498.8 | 574.2 |
| Maasv | 237.0 | 401.8 |

### Self-hosted LoCoMo services on the Tephro PC

These local retrieval runs use the same 1,536 validated evidence
questions (5,882 source turns) on the Ryzen 7 7800X3D / Radeon RX 9060 XT
Tephro PC. The timed search runs were serial and used WSL2 with
inference through Windows Ollama. Timing includes loopback HTTP and
query-side model calls and ends when retrieval returns. Published answer
results and prompt tokens use their original configurations.

PSS is the largest sampled combined proportional set size of the service
processes at five-second intervals. RSS is the process's recorded resident
memory high-water mark. Both exclude the Windows model host and its GPU
allocations. Store size is the logical byte size of the indexed workload.
Model blobs add about 2.11 GiB for BGE-M3 plus MemOperator, or 3.40 GiB for
BGE-M3 plus Qwen3 4B. Tephro's resource cells use the Windows process and
library measurements described above.

Top 10 and 50 apply to distinct source units in returned order. Session
coverage uses whole sessions. Verbatim coverage requires unique source
text in the returned context and can miss paraphrases.

| System | Evidence unit | Any | All | First 10 | First 50 | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| MemOS | linked | 1,424 | 1,289 | 326 | 728 | 783.993 | 972.100 |
| EverOS | sessions | 1,501 | 1,449 | 1,427 | 1,501 | 101.394 | 127.756 |
| Cognee | verbatim | 1,426 | 1,319 | 465 | 933 | 339.463 | 375.118 |

- **MemOS** MemOS at 6c63b6eb with Neo4j 5.26.6, Qdrant 1.15.3, BGE-M3 and MemOperator 1.7B Q4_K_M. The pinned adapter queried both role stores at top-k 20. A post-timing capture matched linked turn text inside the cited source session. Search archive SHA-256 prefix `721f8272e6e7`.
- **EverOS** EverOS 1.8.0 native memory API and hybrid search at top-k 20, with Qwen3 4B Q4_K_M for schema-constrained ingestion and BGE-M3 for embeddings. The endpoint returns ranked episodes with session IDs.
- **Cognee** Cognee 1.6.3, schema-constrained Qwen3 4B Q4_K_M via the built-in Instructor Ollama adapter, and BGE-M3. The pinned adapter requested graph context without a completion. Search archive SHA-256 prefix `77e206376525`.

Hindsight's local importer was stopped after repeated timeouts.
The [published decision benchmark](https://benchmarks.hindsight.ai/models)
reports an evidence memory in the top 10 for 95.0% of 200 LoCoMo questions,
from up to 300 candidates, using hs-decide-1-flash. Its separate
[passage embedding benchmark](https://hindsight.ai/oss/blog/2026/10/21/nemotron-3-5-embed-in-hindsight)
reports 81.9% evidence recall at 10 using Nemotron 3.5 Embed.
[Memlake](https://docs.hindsight.ai/enterprise/memlake/architecture/#query-latency-and-cold-starts)
reports 71 ms median and 90 ms p99 warm engine recall for a 3.08-million-memory bank
on one 6-vCPU node. [Installation guidance](https://hindsight.ai/oss/developer/installation)
specifies 2 GB recommended RAM and an approximately 4.5 GB AMD64 full image.
The any/all, top 50 and p95 figures for a matched search remain unavailable.

We checked all report question orders and evidence labels before updating the tables. The shared collector validates each completed run independently. It rejected an empty search fixture and identified missing local receipts before the table update. For Cognee, a two-session preflight established that unique filenames avoided the adapter’s document-name conflict, and that schema-constrained Ollama extraction returned source text. That check caught an ingestion failure a one-session smoke could not detect.

For the README layout pass, one transformation validated all 14 timing pairs before applying the same layout to the four editions. Matching comparison and image hashes caught edition drift without rereading four large tables.

## 40. Reading dated messages

These paired development runs used 300 LoCoMo questions (categories 1–4,
seed 7, dataset SHA-256 prefix `79fa87e90f040813`). We reproduced all
900 baseline contexts. The reader was local Qwen4-35B-A3B Unbound Compact
with Strata, temperature zero, seed 44 and a 96-token answer cap.
Normalized exact matches passed directly. Qwen3.5-9B Q4_K_M graded other
answers with the original prompt. No retrieval or compression changes.

| Edition | Baseline /300 | Calendar /300 | Calendar + lists /300 | Selected | Mean input tokens | Gains / losses |
|---|---:|---:|---:|---:|---:|---:|
| Reflex | 236 | 246 | 248 | 82.67% | 2,193.2 | 15 / 3 |
| Cortex | 246 | 256 | 257 | 85.67% | 2,200.7 | 15 / 4 |
| Synapse | 246 | 256 | 257 | 85.67% | 2,200.7 | 15 / 4 |

The selected score uses calendar and wider lists.
The baseline used the first 32 distinct ranked turns in chronological order.
The calendar rule detected 105 questions from text alone. It distinguishes
reporting dates from events and annotates relative dates beside the original
phrase, up to four per line. Month and year offsets retain their precision.
It assumes English and literal dates. Quotes and ambiguous relative phrases
can still mislead the reader.

The second trial used up to 50 turns and a short deduplication instruction
on 50 separate list or count questions. Neither rule sees labels or answers.
Both trials used a single request per question. Identical prompts across
editions shared answers. Only changed inputs required new generation
(202 calendar and 98 list prompts). We verified the saved question order,
answer keys and judge votes against the original sample. The audit rejects
missing runs. Cortex and Synapse supplied the same prompts, so they are
one observation. The Synapse learned selector was off.

These are machine judgments on familiar conversations. A secondary check
of standalone calendar dates found one accepted wrong date per edition
both before and after the calendar change. The judge accepted 8 December
instead of 11 December in the new run. Other mistakes may remain.

The [Mem0 benchmark prompts](https://github.com/mem0ai/memory-benchmarks/blob/main/benchmarks/locomo/prompts.py)
distinguish reports from events. [LongMemEval](https://arxiv.org/html/2410.10813v1)
studies structured reading. We used local date arithmetic and kept
Tephro's existing grading criteria.

Prompt preparation over five passes of 300 saved contexts took about
0.003 ms median and 0.27 ms p95 with calendar hints. A cheap check for
date words on ASCII lines reduced p95 from about 0.55 ms. We checked
the resulting prompts against both runs. These times exclude message
selection, search, generation and judging.

### Speaker grouping experiment

[Unmodified sources and summaries in ECHO](https://arxiv.org/html/2608.21755v2)
and [persona memory in Synthius-Mem](https://arxiv.org/abs/2604.11563)
inspired a smaller experiment. We grouped the existing messages by
speaker, named participant first, retaining dates and order within each
group. We did not reproduce either system. ECHO's 98.04% is aggregate
source Hit@10. Synthius-Mem reports 98.64% on core facts and 94.37%
overall. Neither is the answer metric on this 300-question sample.

| Correct out of 300 | Existing wide reader | Grouped lists with original short-answer instructions |
|---|---:|---:|
| Reflex | 248 | 246 |
| Cortex | 257 | 253 |
| Synapse | 257 | 253 |

Only 50 list and count questions changed per edition. Grouping saved
about 390 input tokens per changed prompt. It also separated questions
from replies. We retained chronological order. A separate experiment
with revised instructions improved judged inference on 11 questions
from 5 to 8 in Reflex and 6 to 8 in Cortex and Synapse. The judge accepted
different answers such as Power Yoga for Hatha Yoga. One response hit
the output cap. We excluded that change too.

We shared identical prompts and reused votes only for identical question,
reference and prediction triples. One draft used escaped line breaks.
We discarded that run and verified all 98 unique corrected prompt keys
against an independent reconstruction. Check separators and prompt keys
before starting future reader runs to avoid unnecessary regeneration.

### Conversation reader

Build once per authorized conversation. Give the reader only rows that
the caller may see, including any query-specific restrictions. Expansion
may include messages outside the initial ranking. Rebuild when access,
filters or messages change. Use ISO dates and chronological input.

```python
from tephro import ConversationReader

reader = ConversationReader([
    ("a", "2024-02-29", "Pat", "Did you finish the mural?"),
    ("b", "2024-02-29", "Lee", "Yes, this morning."),
])
question = "What did Lee say on 29 February 2024?"
ranked = ["a"]  # Replace with the IDs returned by search.
ids, system, user = reader.prepare(question, ranked)
```

Pass system and user to your reader. For an optional second call, use
`reader.retry(question, ranked, answer)` with the original ranking. It
returns the same tuple or None. Only retry once. The helper does not
contact a model. Allow space for up to 80 messages and check your model's
token limit separately.

The first pass starts with the existing 32 or 50 messages. For a single
explicit day it considers the first 32 messages from that day and adds
up to 16. For duration questions it considers up to 256 messages with
time units and adds up to 12 from dates already retrieved. The prompt
separates event and reporting dates and asks for elapsed time. After
an explicit “Not enough information” response, an optional second pass
adds up to 32 adjacent or lower-ranked messages in chronological order.

| Edition | Previous wide | One read | With retry | Extra reads | Complete evidence / 1,536 | Prepare median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Reflex | 248 | 251 | 252 | 9 | 1,270 → 1,277 | 0.024 / 0.332 |
| Cortex | 257 | 259 | 260 | 4 | 1,300 → 1,303 | 0.023 / 0.324 |
| Synapse | 257 | 259 | 260 | 4 | 1,300 → 1,303 | 0.024 / 0.328 |

Answers are model-judged counts on the same 300 development questions
as the preceding reader comparison. The first pass averaged 2,253 input
tokens. Including retry calls, Reflex averaged 2,364 and Cortex and Synapse
2,305. One Reflex output hit the length limit. The judge accepted about two
months against nearly three months in Reflex. Treat small gains cautiously.
Cortex and Synapse supplied the same prompts.

The separate 1,536-question run counts every labeled message present
in the first reader input. Timings are medians of three fresh local passes
over saved ranks, including selection, ordering and formatting. They
exclude index construction, search, generation and retries.

We reproduced the original rankings for all 900 cases before reusing
unchanged predictions. We checked generated prompts against saved keys
and reused judgments only for identical questions, references and answers.
A separate list expansion recovered six more complete sets for Reflex and
seven for Cortex and Synapse, but added zero correct Reflex answers and
lost three for each other edition. It was excluded. Running that comparison
separately avoided regenerating the date and duration answers.

### Edition comparison maintenance

Generate the four edition guides and the chart from the same comparison
and check row counts and equality before publishing. This catches stale
names and figures when the search and answer runs change separately.
The original 32-turn reader scores remain historical. The newer table
uses the conversation reader where available. Saved prompts and judgments
were checked for all 900 advanced-edition cases to avoid rerunning inference.

### Cortex advice and calendar test

We compared c04d88a with the updated ConversationReader on the same
300 LoCoMo development questions and saved retrieval results. We used
the AtomicChat Qwen4 35B A3B IQ2_XS model locally with lazy loading,
one 32K slot, temperature zero, seed 44 and thinking disabled. The
answer limit was 96 tokens. Matching normalized references passed
directly. The same model judged other answers in a separate call.

| Measure | Previous | Updated |
|---|---:|---:|
| One read | 228/300 | 231/300 |
| Extra reads after abstention | 5 | 4 |
| Correct including retries | 229/300 (76.33%) | 231/300 (77.00%) |
| All labeled messages in final input | 258/300 | 259/300 |
| Mean input tokens including retries | 2,321 | 2,350 |
| Median generation time including retries | 3.604 s | 3.629 s |
| p95 generation time including retries | 7.026 s | 7.005 s |

Two judgments changed, both to correct. One answer recovered the actual
knee advice from the speaker's reply. In the other, the reference asks
what Gina told Jon, but the labeled message D7:5 is Jon advising Gina.
We retained the benchmark label. Only one gain is clearly supported.
One updated answer reached the token limit. Both versions matched 89
normalized references exactly. The small gain on a development sample
with self-grading leaves substantial uncertainty. The earlier four-way
test used a different reader and a separate judge.

The trial also tested longer instructions on eight duration questions.
Both variants scored 5/8. We dropped these instructions. We verified
the final prompts and possible retry inputs for all 300 questions.
The final reader changed 14 first reads, improving advice answers from
8/14 to 10/14. We reused identical inputs by exact key and saved each
response immediately. This let us resume at 173 completed pairs after
a shutdown. Offline replay verified all 300 pairs from 326 generations
and 224 judgments across the trial, including the discarded variant.
Timings include reused generation measurements and exclude judging.

#### Reader preparation

We alternated six passes per version across 1,536 saved rankings.
These measurements exclude search and model inference. Values are
medians across passes. p95 is the 95th percentile within a pass.

| Step | Before | After |
|---|---:|---:|
| All questions, median / p95 | 33.55 / 417.75 µs | 28.15 / 63.10 µs |
| Date and duration questions, median | 296.03 µs | 31.35 µs |
| Advice questions, median | 26.98 µs | 63.47 µs |
| All labeled messages in initial input | 1,303 | 1,305 |
| Build all ten readers, median of three | 34.77 ms | 114.51 ms |
| Retained Python allocations, ten readers | 1.57 MB | 2.20 MB |

The reader stores changed calendar lines and uses bit masks to find
recommendation exchanges. Building the index costs more up front.
Reuse it within one visibility scope and rebuild after edits or access
changes. Set `link_advice=False` to skip recommendation indexing and
restore the previous selection behavior. All 1,536 prompts with this
setting matched the previous reader.
