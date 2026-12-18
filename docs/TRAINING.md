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

## 10. Tephro lab experiments, 13 December 2026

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

## 11. Stock and lab comparison

These are paired measurements against the frozen `710374a` extension. Both
release builds opened the same ten local transcript-only vaults, with four
Rayon threads and the same CPU, model, date and dataset as section 10. The
lab used the new signed AVX2 kernel. Compact reproduced every stock prompt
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
| Lab compact | 10 | 48 / auto | 1,267 (82.76%) | 2,586 | 684 / 957 / 1,081 | 0 / 0 |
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
| Lab Deep | 1,479 / 1,531 | 96.60% |
| Lab adaptive | 1,505 / 1,531 | 98.30% |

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

Stock 710374a and lab use the same release Rust driver, no default features,
four Rayon threads, potion-base-8M, 256 dimensions and INT8 after 20,000
passages. Lab enables its SIMD feature. The catalog is the Cartesian product
of ten values each for color, size, material, use, style and product type.
Insert 1,000,000 distinct six-word facts in a deterministic permutation,
one passage per record. Build via Tephro::from_notes and verify note and
passage counts and storage type before starting. The timer wraps api::call
for recall with k=10, including query embedding when used, ranking, feedback
bookkeeping and construction of the JSON value. It excludes transport,
external readers and text serialization. One process runs at a time.

Rotate lab profiles on the same live index, so they share caches. Discard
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
| Lab default | 17.727 | 17.872 | 19.687 | 20.662 | 300/300 | 100% |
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
stock for this specific mixture. Within the earlier lab run without the
shortlist optimization, auto took 6.778 ms median and had 91.8% top-ten
overlap. A product search that prioritizes alternative recommendations
can use search to keep full-vector discovery.

Peak process working set across creation and queries was 3,882,127,360
bytes for stock and 1,767,948,288 for lab, a 54.5% reduction. Both
reported 256,002,048 vector bytes. Catalog generation through index
construction took 15.983 s and 13.467 s respectively, one build each.
Separate processes may encounter different system load. The lab default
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

Same setup as section 16. Stock 710374a and previous lab 113fb6c were
rerun using their archived release binaries stock2 and labauto. New builds
use the same harness with explicit preparation, the new flag and in-process
controls. Each process runs alone, rotating arms within a shared index.
The old and new processes differ in cache sharing and system load. Lab Auto
and Search had identical top-ten sets between the old and new controls.
Numbers are microseconds across 300 measured queries after ten warmups.
The comparison covers retrieval only and uses four Rayon workers.

| Setting | Median | Mean | p95 | p99 | Valid first |
|---|---:|---:|---:|---:|---:|
| Stock | 19532 | 20227 | 28838 | 31509 | 300 |
| Previous lab Auto | 804 | 3475 | 9757 | 10921 | 300 |
| Previous lab Search | 5893 | 6866 | 9634 | 10554 | 300 |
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
catalog generation and indexing, versus 12.762 seconds for previous lab
and 15.526 for stock. Peak working sets were 1.762 GB, 1.764 GB and
3.882 GB respectively. The temporary ingestion peak can hide additional
resident storage. No reduction in resident memory versus previous lab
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

Stock 710374a and the previous lab 8d2fcfb were built before changing
retrieval. Each process loaded potion-base-8M and int8 passage vectors
(257,061,632 bytes). We used release builds with default features off,
four Rayon threads, and SIMD and IVF-PQ compiled in for lab. Previous
lab auto and search used a prepared IVF index and alternated query order
in a shared process with a keyword control. The document runs needed
no IVF preparation. Stock and each final document setting ran in
separate processes. No simultaneous timing jobs.

The clock covers the local recall API with k=10, including query embedding
and result construction. It excludes indexing, network, client parsing and
answer generation. We excluded 12 unrelated warmups per setting. This
measures serial warm retrieval. It does not measure concurrent SaaS traffic.
Build times were 53.704 s for stock, 51.145 s plus 1.406 s preparation for
previous lab and 51.627 s for documents. Peak process working sets including
loading were 5.40, 3.00 and 3.00 GB respectively (decimal). Most memory
savings already existed in lab.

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
| Previous lab auto | 14.351 | 14.954 | 28.543 | 35.075 | 0 | 35 | 137 | 0.1357 |
| Previous lab search | 14.079 | 14.774 | 29.092 | 34.556 | 0 | 35 | 137 | 0.1357 |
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
