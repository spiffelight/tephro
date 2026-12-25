# Tephro: concept v0.1

> **Background only.** The current design is [ARCHITECTURE.md](ARCHITECTURE.md) (v0.4),
> and the training plan is [TRAINING.md](TRAINING.md). The 3D address now drives only the
> viewer, and Jev and the other vendor decision models are no longer used.

A fast, local, human-readable memory system for AI companions. It also works for
inventory or any other hierarchical collection.

Core idea: every memory has a **spatial address**, a path of 3D cells through nested
"rooms". Recall walks that path. A short-term buffer holds what the conversation is
using right now, and a conversational index remembers what came up earlier this session.

> This is the method of loci (the "memory palace"), built as a data structure.

---

## 1. The three layers

| Layer | What it is | Analogy |
|---|---|---|
| **Vault** | Markdown files with YAML frontmatter, Obsidian-compatible. The source of truth. | The diary |
| **Palace index** | A compiled binary index of addresses, embeddings, tags and centroids. It can be rebuilt from the vault at any time. | The memory palace |
| **Session memory** | Working buffer plus conversational index, in RAM, one per conversation | What's on your mind |

The vault stays human-editable. Everything that makes recall fast is derived, so you can
delete the index and rebuild it.

---

## 2. The address: your 3D planes, made compact

You proposed that each level is a 3D plane, so `CHILDHOOD = 1,0,5`, and inside it
`5,3,6` is the next level down. We keep that and pack it into a single 64-bit integer.

```
level:      L1        L2        L3        L4   ...  L7
cell:     (1,0,5) > (5,3,6) > (2,2,7) > (0,1,1) ...
bits:      9 bits    9 bits    9 bits    9 bits     = 63 bits -> one u64
```

- Each level is an **8x8x8 cube = 512 cells**. With 3 bits per axis, a level is 9 bits.
- **7 levels deep x 512 = 512^7, about 10^19 slots**, which is far more than enough.
- Within each level the x/y/z bits are **Morton-interleaved** (Z-order). Cells that are
  close in 3D get integers that are close too.
- The address is written as hex: `0x0405_B2C7...`. It is the "hex/instruction" form you
  were reaching for.

### Why this is fast

1. **Exact recall** (address known): hash lookup, about 100 ns.
2. **"Everything under CHILDHOOD"**: each subtree is a **contiguous integer range**
   (`prefix` to `prefix | ~mask`). Range-scan a sorted array in microseconds. IP routing
   works the same way: `10.1.5.x` is a subnet, and CHILDHOOD is a subnet too.
3. **Category check**: `(addr & mask) == prefix`. One CPU instruction.

### The critical fix: positions must *mean* something

If addresses are handed out sequentially (first memory `0,0,0`, next `1,0,0`), the
coordinate is just a counter. It tells you nothing about content, so finding "that
beach trip" turns back into a scan.

Instead, **position = meaning**:

- **L1–L2: human-defined planes** (meta-tag categories): `PEOPLE`, `CHILDHOOD`, `WORK`,
  `PREFERENCES`, `EVENTS`... You choose these. They mirror the vault's top folders.
- **L3+: auto-organised.** The memories inside a room are clustered by embedding. Each
  cluster becomes a sub-room, and its 3D cell is placed by projecting cluster centroids
  into the 8x8x8 cube. Similar memories end up as **physical neighbours**.

The ML literature calls this **Semantic IDs**: hierarchical codes where each prefix is a
coarser category, built with residual quantization. Google, Meituan and JD use them in
production recommenders, and 2026 work is fixing their weak spots (see §8).

### Identity vs address

The address can change when a room fills up and splits, much like a B-tree node
splitting. So each memory also gets a stable **ULID** in its frontmatter. Links, the
buffer and the vault use the ULID. The index maps ULID to address.

---

## 3. The decision at each step: Jev

**Jev** (TypeSafe, early access since Sep 2026) is a "System One" model. It writes no
text. You give it a state plus a list of **typed questions**, and it returns one typed
answer per question in a single parallel pass. An answer can be a yes/no probability, a
pick from a list you defined, or a position on a scale. Every answer comes with
calibrated probabilities. TypeSafe describes it as "a smart if statement".

Claimed numbers: about 70–500 ms per call, a 32k-token context, and $0.042 per million
input tokens with free output. It is available on Cloudflare Workers AI as
`typesafe/jev`. These are vendor claims and still need verifying.

### Where Jev fits, and where it doesn't

At about 100 ms per call, Jev is **far slower than geometry**. A centroid comparison takes
about 0.1 ms. One Jev call per level would mean 7 levels × ~100 ms ≈ 0.7–3.5 s, which
breaks the design. So:

**Use Jev once per turn, for all the judgment calls together.**
**Use geometry for the descent.**

One Jev call per user turn, with every question batched:

| Question | Type | Feeds |
|---|---|---|
| Does this turn need a memory at all? | bool | Skip retrieval entirely if no |
| Is the user referring to something from earlier? | pick: T1 labels + `none` | T1 hit → instant reload |
| Which plane(s)? | pick: L1/L2 room **names** | Pins the top of the descent |
| Has the topic shifted? | bool | Buffer decay rate |
| For each T0 item: still relevant? | bool × n | Eviction |
| Should this turn become a new memory? | bool + scale (salience) | Write path |

That call runs **in parallel with embedding the query**, so its latency mostly hides
behind work that has to happen anyway.

### Calibrated probabilities become the beam width

Calibration is what makes Jev a good fit, rather than just an LLM-shaped classifier:

- `P(T1 item) ≥ 0.8`: answer from T1 and skip long-term search.
- `P(CHILDHOOD) = 0.55, P(PEOPLE) = 0.40`: descend **both** planes (beam = 2).
- Top plane is under 0.3: low confidence, so skip the tree and go straight to flat ANN.
- `P(needs memory) < 0.2`: don't retrieve.

The thresholds are plain config, which makes them tunable and testable.

### The full router, cheapest first

1. **Tag gate (deterministic, ~µs).** An exact name, date or `#tag` in the query pins
   L1/L2 directly, without waiting on anything.
2. **Jev turn call (~100 ms, parallel with embedding).** Handles reference resolution,
   plane choice, topic shift, eviction and write decisions, as above.
3. **Centroid beam (~0.1 ms/level) for L3+.** Deep rooms are auto-clustered and have no
   human names. Jev reads words better than numbers, so it can't choose well between
   "cluster 0x2C7" and "cluster 0x2C8". Embeddings can.
4. **Flat ANN safety net (HNSW), in parallel.** Tree descent has one known failure mode:
   **an early wrong turn propagates down the whole path**. The flat search catches those
   cases.

**Rule: give Jev labels, never coordinates.** It sees `CHILDHOOD`,
`"grandma's kitchen (2 min ago)"`. It never sees `0x0405B2`.

### Fallback without Jev
Jev is cloud-only and still waitlisted. For local or offline mode, a small local
classifier handles the bool and pick questions, and the centroid beam handles plane
choice. The interface stays the same: typed questions in, probabilities out. Jev is a
swappable backend, not a dependency.

### Decision-model options (as of 24 Oct 2026)

Jev started a category. Within six weeks, all of these appeared. Every figure is
vendor-reported unless marked otherwise.

| Model | Who | Runs | Speed | Fit for Tephro |
|---|---|---|---|---|
| **CLM-8B** | Stanford + NVIDIA, Apache-2.0 | Local GPU (frozen Qwen3-8B + 75 MB heads) | **0.6–1.7 ms** on an RTX 4090 (3 options, cached); up to 13x faster than Jev at ~1,000 options | **Best fit for a decision at each level.** Options are embedded separately and cached, so room labels are precomputed once and each level costs about 1 ms |
| **Jev 1.14** | TypeSafe | Cloud (API, Cloudflare, OpenRouter) | ~70–500 ms | Turn-level judgment call; now also supports images and "smart if" |
| **d1-ultra** | Liquid AI | Cloud | ~190 ms P50 (OpenRouter-measured) | Turn-level; tops public decision indices |
| **d1-omni-600M / d1-3B** | Liquid AI, open | Local | 8–50 ms (600M) | Local turn-level or per-level on CPU |
| **Elephant-1** (9B) | Baseten Base Labs, open | Local or cloud | n/a | Tied #1 on the Artificial Analysis Decision Index; 16k context |
| **GLiNER2.5-Decide** (340M) | Fastino, Apache-2.0 | Local CPU/GPU | 167 ms CPU, 38 ms V100 | Small, local, English only |
| **Julia 1** (144M) | Supersonic Labs, Apache-2.0 | CPU, browser (WebGPU/ONNX) | n/a | Tiny; 2–20 options per question only, weaker with many labels |
| **OpenAI Decisions API** | OpenAI | Cloud | ~100–180 ms | Turn-level; ranks lower on public indices |

**What this changes:** CLM-8B makes your original **"decision maker at each level"**
idea viable. Its options (room names) are encoded once and cached, and the state (the
conversation) is encoded once per turn. After that, each level is just a dot product
against cached room vectors plus a softmax, so 3 levels cost about 2–5 ms in total. It is
the centroid beam, but with a model trained to make decisions.

**Suggested stack:**
- **Per level (L1–L3):** CLM-8B on a local GPU. Without a GPU, use d1-omni-600M or
  GLiNER2.5-Decide.
- **Once per turn (reference resolution, topic shift, eviction, write decisions):** one
  of Jev, d1-ultra or Elephant-1, in parallel with embedding.
- **The same typed interface everywhere,** so backends can be swapped and benchmarked
  against each other.

**Hardware note:** CLM-8B needs a GPU with roughly 16 GB of memory (fp16) or a quantized
8B setup. The Hetzner CPX12 (2 GB RAM, no GPU) cannot run it. There, use a cloud decision
model or a sub-1B local one.

### Target machine: AMD RX 9060 XT 16 GB, Windows

- **CLM's official path doesn't apply.** It is built on vLLM, which targets CUDA, or ROCm
  on Linux.
- **Practical path:** run the Qwen3-8B backbone in **llama.cpp (Vulkan)** at **Q8_0
  (~8.7 GB)** with last-token pooling. Apply CLM's 75 MB projection heads in Python. fp16
  (~16.4 GB) won't fit in 16 GB of VRAM.
- **Validate the quantization.** The heads were trained on full-precision embeddings. Run
  a few dozen states through both a bf16 reference (CPU is fine, just slow) and the Q8
  path, and check that the top-1 picks agree.
- **Realistic latency (my estimate, untested):** the card has ~320 GB/s of memory
  bandwidth, and one forward pass reads all ~8.7 GB of weights. That puts a hard floor of
  **≈27 ms per state encode**, or **~30–150 ms** depending on context length. The vendor's
  sub-2 ms figures were measured on an RTX 4090, and they don't transfer.
- **The design fix: encode the state once per turn and reuse it at every level.** Room
  options are full paths (`CHILDHOOD/School/Lunch hall`), so the state needs no
  per-level context. Each level is then a dot product against cached room vectors, which
  takes microseconds. Total: **one forward pass (~30–150 ms) for all levels.** That is
  about the cost of one Jev call, but local and free, and it runs in parallel with the
  query embedding.
- **Lighter fallbacks on the same card:** GLiNER2.5-Decide (340M) or Liquid d1-omni-600M
  via ONNX Runtime + DirectML, or the plain centroid beam with a small embedding model.
  That last one needs no decision model at all.

Meta-tags are also stored as **roaring bitmaps** (one compressed bitset per tag).
`#person:anna AND #year:2019`, intersected with the CHILDHOOD subtree range, takes
microseconds.

---

## 3b. Profiles: lightweight by default

Tephro must not bog down the machine. **Lite is the default.** Heavier backends are
opt-in plugins behind the same typed-question interface.

| Profile | Embedder | Decision maker per level | Turn-level judgment | RAM | GPU | Idle cost |
|---|---|---|---|---|---|---|
| **Lite (default)** | Static embeddings (Model2Vec / potion, ~30 MB), sub-ms on CPU | Tag gate + centroid beam (dot products) | Rules + T1 label match | **~100–200 MB** | none | ~0 |
| **Plus** | Small transformer embedder (e.g. MiniLM/bge-small, int8) | Same, plus **Julia 1 (144M)** or **GLiNER2.5-Decide (340M)** only when the beam is unsure | Same small model, or a cloud decision model (Jev, d1-ultra) | ~0.5–1 GB | none | ~0 |
| **Max** | Any | CLM-8B on GPU, one encode per turn | Cloud or local decision model | ~10 GB VRAM | yes | model kept loaded |

Rules that keep it light:
- **Escalate only on doubt.** The tag gate and centroid beam answer most turns. A
  decision model runs only when the top two options are close (low margin), so most
  turns never touch it.
- **Lazy-load, auto-unload.** Models load on first need and unload after N minutes idle.
- **No background daemons doing work.** Indexing happens on write (a few ms per memory),
  not by polling.
- **Small index.** For 100k memories: 256-dim int8 vectors ≈ 25 MB, addresses ≈ 0.8 MB,
  tag bitmaps ≈ a few MB. Memory-mapped, so the OS pages it in only as needed.
- **Cloud is the zero-load option.** A Jev or d1-ultra call costs the PC nothing but a
  network request, if the user is fine with sending conversation snippets out.

## 4. Session memory: buffer, conversational index, long-term

Your design already describes three tiers. Here they are in concrete form:

```
query --> T0 working buffer --hit--> use it (content already in context)
            | miss
            v
          T1 conversational index --hit--> reload by address (µs)
            | miss                         "oh, THAT thing from 5 min ago"
            v
          T2 long-term palace --> router + ANN (sub-ms to few ms)
                                  result enters T0, address logged in T1
```

### T0: Working buffer ("what's on my mind")
- Holds about **5–9 memories with full content**, injected into the model's context. That
  is close to human working-memory capacity (Cowan: about 4 chunks; Miller: 7±2).
- Each item has an **activation score**, borrowed from cognitive science (ACT-R):
  `activation = recency/frequency decay + relevance to current topic`.
- **Topic drift detection**: keep a rolling embedding of the last few turns. When it moves
  away from an item, that item's activation drops faster. When a new memory needs room,
  the lowest-activation item falls off.

### T1: Conversational index ("we talked about that")
- Stores **only addresses** plus a short label, timestamp, mention count and a small
  embedding for everything touched this session. This is a few KB, so it never needs
  eviction.
- It resolves vague references ("that thing", "the place you mentioned") by matching
  against labels, weighted by recency.
- Hit: fetch the content by address and promote it back to T0.

### T2: Long-term palace
- Full router descent, explained in §3.

### Keep the "natural delay" honest
The real latency gap between T1 and T2 is **microseconds against milliseconds**, and no
one can perceive it. If you want the human "stop jumping topics!" feel, return the
**tier and age with each result**
(`{tier: "T1", last_seen: "6 min ago"}`) and let the companion's persona react to that.
Don't add artificial sleeps.

---

## 5. Write path (making a memory)

1. The AI (or the user) writes a memory note. It gets a ULID, tags and a timestamp, and
   the file is saved to the vault.
2. Embed it (small local model, about 5–20 ms).
3. The router descends to the best leaf room, and the note takes the free cell nearest its
   projected position.
4. When a room passes 512 entries, it **splits** into sub-rooms (re-cluster, then re-address
   that subtree only). ULIDs stay the same.
5. The index is updated incrementally. A full rebuild from the vault stays possible at any
   time.

A memory often belongs to more than one category (e.g. "Grandma's kitchen" is both
CHILDHOOD and PEOPLE). The tree gives it **one home address**. **Tags and `[[links]]`**
give it the other memberships, the same way Obsidian does.

---

## 6. File formats

**Vault note** (`vault/CHILDHOOD/grandmas-kitchen.md`):
```markdown
---
id: 01JB8Z6T3K9X2M4Q7R1V5N8C0D
tags: [childhood, person/grandma, place/kitchen, sense/smell]
created: 2026-10-24T10:12:00Z
salience: 0.8
links: ["[[Grandma]]", "[[Cinnamon buns]]"]
---
User remembers the smell of cinnamon buns in grandma's kitchen every Sunday.
```

**Palace index (v1):** SQLite. Addresses are `INTEGER PRIMARY KEY`, so range queries are
free. Add `sqlite-vec` (or `usearch`) for vectors and FTS5 for keywords. It is boring,
fast and portable.
**Palace index (v2, only if profiling says so):** one memory-mapped binary file holding the
sorted u64 address array, int8/binary-quantized embeddings, per-room centroids and roaring
bitmaps. It would load instantly and need zero parsing.

---

## 7. Evaluation: is this a good position for fast long-term recall?

**Yes for speed. The real risk is recall accuracy.**

### Latency budget (estimates for ~100k memories on a laptop)

| Step | Typical cost |
|---|---|
| T0 buffer check | < 10 µs |
| T1 conversational index | < 50 µs |
| Address/prefix lookup | ~0.1–10 µs |
| Tag bitmap intersection | ~1–50 µs |
| Router descent, 7 levels, beam 3 | ~0.2–1 ms |
| Flat HNSW fallback | ~0.5–2 ms |
| Jev turn call (parallel with embedding) | ~70–500 ms (vendor claim) |
| **Embedding the query** | **~5–30 ms local, 50–200 ms via API** |
| **LLM generating the reply** | **hundreds of ms or more** |

Retrieval itself is sub-millisecond, so **the palace will not be your bottleneck**.
With Jev, the critical path is `max(Jev call, embedding)` plus about 1 ms, so roughly
100–200 ms before the LLM starts. A T1 hit can skip the embedding entirely. A T0 hit can
skip Jev too, if the tag gate already settled the question.
Embedding the query and the LLM call are. The design decisions that matter are about
fetching the *right* memory, not about fetching faster.

### Strengths
- Prefix addresses in a u64: compact, cache-friendly, subtree = contiguous range. This is
  proven tech (IP routing, B-trees, Semantic IDs).
- The tiered buffer matches what MemGPT/Letta showed works (core, recall and archival memory).
- Hierarchical memory with position indices is an active 2026 research direction (H-MEM,
  EACL 2026, uses a position index per layer, which is very close to this design).
- The vault as source of truth means it is inspectable, editable, portable and safe to
  rebuild.

### Weak spots and their fixes
| Risk | Fix |
|---|---|
| Sequential coordinates carry no meaning | Semantic placement (§2) |
| Wrong turn early in the tree propagates | Beam search plus flat ANN fallback (§3) |
| Memories with multiple categories | One home address plus tags/links (§5) |
| Rooms overflow or get lopsided | B-tree-style splits, variable-depth addresses |
| Addresses change on split | Stable ULID identity, address is index-only |
| "Fast" but wrong | Benchmark recall on **LongMemEval / LoCoMo**, not just latency |

---

## 8. Relevant tech (as of Oct 2026)

- **TypeSafe Jev**: a System One decision model that returns typed answers with calibrated
  probabilities. Trained with RLCD (reinforcement learning for calibrated decisions). It is
  the turn-level router (§3). It can't invent an option outside your list, but a
  *confidently wrong* pick is still possible, so measure its calibration on your own data.
  Typed output doesn't stop prompt injection either (Check Point showed it still works),
  so memory text fed to any decision model is untrusted input.
- **Other decision models**: CLM-8B, Liquid d1 family, Elephant-1, GLiNER2.5-Decide,
  Julia 1, OpenAI Decisions API. See the comparison table in §3.

- **Semantic IDs / residual quantization**: hierarchical codes where prefix = category,
  the closest prior art to your coordinate idea. 2026 work addresses collisions for popular
  items, variable-length codes (SA²CRQ, SIGIR '26), soft routing at cluster boundaries
  (CapsID) and better residual steps (PRQ-KMeans, Meituan's DOS).
- **H-MEM (EACL 2026)**: a 4-layer hierarchy, summarized layer by layer, with position
  indices to sub-memories.
- **HiMem (Jan 2026)**: a hierarchical memory for long-horizon agents.
- **Letta (MemGPT)**: OS-style tiered memory (core, recall, archival). It is the model for T0/T1/T2.
- **Zep / Graphiti**: a temporal knowledge graph. Useful later for "when did this
  change?" questions.
- **HippoRAG**: knowledge graph + Personalized PageRank, inspired by the hippocampus.
  Good for multi-hop ("the friend of the person I met at...").
- **HNSW**: a layered graph ANN index, used as the safety net and as a baseline to beat.
- **Matryoshka embeddings**: vectors whose first N dimensions are a coarse version. Use
  short prefixes at upper levels and full vectors at leaves.
- **Binary/int8 quantization**: 32x smaller vectors, Hamming distance with popcount.
- **Roaring bitmaps**: compressed bitsets for meta-tag filtering.
- **ACT-R activation**: a cognitive model of memory decay, used for buffer eviction.

---

## 9. Roadmap

| Phase | Deliverable | Done when |
|---|---|---|
| 0 | Vault spec (frontmatter, ULIDs, folder = L1/L2) | 50 hand-written sample memories |
| 1 | Indexer (Lite profile): static embeddings, cluster, u64 addresses, SQLite | Rebuild from vault in seconds; < 200 MB RAM |
| 2 | Router + ANN fallback | Recall@5 ≥ flat search on a test set |
| 3 | Session tiers T0/T1, eviction, reference resolution | "That thing earlier" resolves via T1 |
| 4 | **MCP server** (`remember`, `recall`, `forget`) | Claude or any companion can use it |
| 5 | 3D palace viewer (three.js): fly through the cubes | You can *see* your memories |
| 6 | Rust core + mmap format | Only if profiling demands it |

**Inventory mode** works without changes: L1 = warehouse, L2 = room, L3 = shelf, and the
cell = the actual bin position. In that case the 3D coordinates are literally physical.

---

## 10. Open questions

1. Do you have Jev early access, or should v1 use Cloudflare Workers AI (`typesafe/jev`)
   or the local fallback?
2. Expected scale: 1k memories per companion, or 1M+?
3. Local-only, or synced/multi-device?
4. Who writes memories: the AI automatically after each conversation, the user, or both?
5. Language preference: Python (fastest to prototype), TypeScript, or Rust?

## Prism experiment

### Calendar, counts and recommendations

Prism extracts candidate event dates and quantities alongside their source
text, matches plural event questions against singular reports and gives
stated preferences more weight for direct recommendations. Dates missing
years and relative durations can be ambiguous. Check the original reports.
Retrieval uses neither Potion nor a generative model.

| LongMemEval-S | 8b8638f | Updated |
|---|---:|---:|
| Accepted | 348/500 | 377/500 |
| Temporal reasoning | 69/133 | 84/133 |
| Multi-session | 73/133 | 85/133 |
| Preferences | 19/30 | 21/30 |
| Knowledge updates | 69/78 | 69/78 |
| Assistant recall | 50/56 | 50/56 |
| User recall | 68/70 | 68/70 |
| Abstention subset | 25/30 | 25/30 |
| Mean reader input tokens | 1,637 | 1,496 |
| Median context time | 4.16 ms | 4.36 ms |
| 95th percentile | 5.79 ms | 6.76 ms |

The same local Qwen3.5 4B Q4 MTP answered and judged. Repeated tuning on
these 500 questions makes this a development score. Independent evaluation
is still needed. Times cover context construction after loading the snapshot,
excluding generation. The paired run alternated query order. The largest
saved history used 122,917 bytes of 128 KiB. No sessions were evicted.

To reduce repeated inference, reuse only matching prompt and model records.
The final check rebuilt all 500 histories from raw input and verified both
arms against the saved reader and judge prompts, answers and decisions.
No missing rows, skipped questions or empty contexts. Comparing category
changes caught regressions from applying plural matching to current state
and from changing event ordering. Keep the narrower event-count rule.

### Previous experiment

### Calendar and question routing

Compared with c3417f5, Prism now distinguishes requests for advice from
requests to recall recommendations. Follow-ups keep the request and its
reply near each other in ranking. For changing facts Prism shows the
strongest comparable reports in date order. Simple offsets use the message
date or the caller's as_of date. A missing comparison subject is flagged
only against the retained text. These are reading cues, not verified claims.
The rule for relative weekdays uses the most recent prior occurrence.
A session timestamp may differ from the event date. Ambiguous mentions,
compressed replies, abbreviations and multiple events can mislead the reader.

| LongMemEval-S category | Before | After |
|---|---:|---:|
| User facts | 67/70 | 68/70 |
| Assistant replies | 49/56 | 50/56 |
| Knowledge updates | 64/78 | 69/78 |
| Multi-session | 70/133 | 73/133 |
| Preferences | 12/30 | 19/30 |
| Temporal reasoning | 52/133 | 69/133 |
| All questions | 314/500 | 348/500 |
| Abstention subset (already included) | 24/30 | 25/30 |

On this reused development set the same Qwen3.5 4B Q4 MTP model answered
and judged. There were 39 gains and five losses, three multi-session and
two preference questions. Repeated selection on this set can inflate gains.
This is not independent validation or a comparison with another model.
The previous local run below describes the judge settings. Mean actual
input fell from 1,663.7 to 1,636.9 tokens. No skipped, capped, empty or
unparseable outputs. No remote calls.

A final paired CPU replay alternated evaluation order across histories.
Median evidence preparation after loading fell from 4.34 to 4.16 ms.
P95 rose from 5.65 to 5.75 ms. The snapshots were identical across readers.
Largest snapshot 122,917 bytes, no sessions evicted. The byte limit covers
serialized history only. An independent execution of the offline command
returned 500 nonempty blocks.

Iteration reused snapshots for unchanged ingestion and model responses
for matching prompt digests. This avoided repeating 500 model calls for
each small experiment. Final verification rebuilt every snapshot from
source, checked both prompt sets against the answer and judge requests
and checked all response digests. Reusing the session word sets and
stripping trailing ellipses for matching saved median CPU time without
changing the rendered evidence. Keep both p95 and median in future checks.

### Original prototype at c3417f5

Use the Python binding from this checkout. From the repository root run

\`\`\`sh
python eval/longmemeval.py --prism-offline --data PATH/longmemeval_s_cleaned.json --out target/prism
\`\`\`

This command rebuilds a private snapshot per question from the dated
history alone and restores it before reading. It reports empty prompts
and session evictions. It never requests an API key. It does not grade
answers. In the 500-history Windows development replay, the largest
snapshot was 122,917 bytes, zero sessions were evicted, and all 500
queries returned text. Median evidence preparation after loading was
4.5 ms. The cl100k_base tokenizer estimated 1,544 input tokens on
average including the stock reader prompt, with a range of 524 to 2,381.

In a local Qwen3.5 4B Q4 MTP regression screen, both runs used the same
reader and stock question instructions. Eight answerable questions per
category and six unanswerable cases were sampled with seed 582. Manual
review with visible arms gave the stock user-only prompt 26/54 and Prism
34/54. Prism gained seven assistant answers and two preference answers,
gained one date answer and lost one each on user facts and multi-session
questions. Both declined all six unsupported premises. The sample was
used during development. Do not compare it to another reader's full score.

For iteration, validate the question identity and exact prompt digest
before reusing a response. Only 11 changed requests needed rerunning in
the second pass. A date-gap hint cost a correct answer and was removed.
The local 4B is a testing tool only. No weights or data ship here.

### Local 500-question regression

The local Qwen3.5 4B Q4 MTP reader graded its own answers with the
benchmark's task prompts. Treat this as a development diagnostic.
It cannot establish a win over runs with other readers or judges.
The reader used temperature zero, thinking off, up to 220 output tokens
and a 16-token judge limit. All 500 questions ran, without empty answers,
length stops or ambiguous verdicts. The model measured 1,663.7 input
tokens per question on average with its own tokenizer and chat wrapper.
Median warm answer time was 712 ms. Total accepted was 314/500 (62.8%).

| Type, including unanswerable cases | Accepted |
|---|---:|
| User facts | 67/70 |
| Assistant replies | 49/56 |
| Updates | 64/78 |
| Multi-session | 70/133 |
| Preferences | 12/30 |
| Temporal | 52/133 |

Of 30 unanswerable cases across these types, 24 were accepted. Among
answerable misses, 64 of 79 temporal and 33 of 62 multi-session prompts
contained all labeled messages verbatim. Excerpts often retain only part
of a message, so verbatim coverage is a lower bound on usable evidence.
Test event dates and cross-session aggregation separately from retrieval.

The scratch report checks all 1,000 checkpoint digests, model inputs and
IDs, rejects incomplete panels and verifies the CSV round trip. It failed
as intended during a partial run. Reuse these checkpoints to analyze
misses without loading the model. The replay in this repository is offline
and produces evidence metrics only.
