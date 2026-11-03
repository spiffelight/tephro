# Mneme

**Long-term memory for AI companions and chat apps that runs on the user's own PC.**
Mneme gives your companion the memory the user means, keeps it current when facts change,
forgets for real when asked, and says so when nothing relevant exists, so the companion
doesn't invent shared history.

- **Fast and local.** Rust engine, CPU only, no server or database to run. Searching
  100,000 memories takes about 3–4 ms; an 8 MB embedding model is downloaded once.
- **Built for chat.** Every conversation is kept as dated transcript memory, your own LLM
  turns it into durable facts, and each turn gets a ready-to-use memory block for the prompt.
- **Knows when to stay quiet.** A calibrated "none" decision. In a live test the companion
  brought up a wrong memory on 2–7% of turns.
- **Plain files.** Memories are Markdown notes in a folder: readable, editable (Obsidian
  works, edits are picked up live), easy to back up. `forget` removes a memory from the
  notes, index, logs and caches.
- **Easy to plug in.** Python package, local HTTP server for any language, MCP server for
  agent apps, or the Rust crate.

## Quickstart (Python)

```bash
pip install mneme-memory
```

Until it is on PyPI, build it from this repo: `pip install maturin`, then
`maturin develop --release` inside `python/` (with a virtualenv active).

```python
from mneme import Memory

mem = Memory("my-vault", user_name="Sam", assistant_name="Nova")

def turn(conv, history, user_text):
    # 1. Before the reply: memory for this turn, as a block for the system prompt.
    ctx = mem.context(conv, history + [{"role": "user", "content": user_text}])
    reply = my_llm(system=PERSONA + "\n\n" + ctx.block,
                   messages=history + [{"role": "user", "content": user_text}])
    # 2. After the reply: log the exchange; your LLM picks durable facts to save.
    mem.after_turn(conv, user_text, reply, llm=lambda prompt: my_llm_json(prompt))
    return reply
```

That's the whole integration.

### Choosing a mode

`context()` has two modes. Pick by how much your model can read per turn:

| Mode | What goes in the prompt | LoCoMo accuracy | Reading per question |
|---|---|---|---|
| `mode="full"` (default) | 5 saved facts + 10 chat excerpts, each with the turn before and after | **84.7%** | ≈5,800 tokens |
| `mode="compact"` | the 10 best chat excerpts only | 79.7% | **≈2,600 tokens** |

```python
ctx = mem.context(conv, messages)                  # full (default): most accurate
ctx = mem.context(conv, messages, mode="compact")  # less than half the reading
```

- **For comparison:** pasting the whole conversation reads about 21,000 tokens and scores
  78.3%. So `compact` matches it at 8× less reading, and `full` beats it at 3.6× less.
- **Tuning:** `full` takes `facts=`, `chunks=` and `neighbours=` (defaults 5, 10, 1).
- **When `compact` fits:** small local models with short context windows, or when every
  token costs money.
- **Facts need extraction:** saved facts only exist if you pass `llm=` to `after_turn`.
  Without it, `full` is chat excerpts with neighbours.
- **Dates:** in both modes, relative dates in the chat log are written out when saved
  ("yesterday" becomes "yesterday (7 May 2023)"). That alone lifted time questions from
  67% to 84%.

### Model tools

Optionally give the model the memory tools as well, so it can
search again, save, correct and forget on request:

```python
tools = mem.tools()                          # OpenAI format: OpenAI, DeepSeek, Ollama, llama.cpp, LM Studio
out = mem.handle_tool_call(name, arguments, conv=conv)   # the tool message content
system_prompt += "\n\n" + mem.instructions
```

[examples/companion.py](examples/companion.py) is a complete companion in about 60 lines.
It works with any OpenAI-compatible endpoint (Ollama, LM Studio, llama.cpp, vLLM, DeepSeek).

The first `Memory(...)` downloads the default embedding model (potion-base-8M, about 30 MB)
into `%LOCALAPPDATA%\mneme` or `~/.cache/mneme`. Pass `model=` or set `MNEME_MODEL` to use
another copy.

## Other languages: the local HTTP server

```bash
mneme-server path/to/vault --model models/potion-base-8M --port 7701
```

It binds to 127.0.0.1 only. Every operation is `POST /v1/<operation>` with a JSON body, and
`GET /v1/openai_tools` returns the tool schemas. Set `MNEME_TOKEN` to require a bearer
token. See [examples/http_client.js](examples/http_client.js).

## Agent apps: the MCP server

```bash
mneme-mcp path/to/vault --model models/potion-base-8M
```

```json
{ "mcpServers": { "mneme": { "command": "/path/to/mneme-mcp",
  "args": ["/path/to/vault", "--model", "/path/to/models/potion-base-8M"] } } }
```

The server's `initialize` reply carries usage instructions for the model.

## Operations

The Python methods, HTTP routes and MCP tools are the same operations (`mneme::api`).

**Each turn (host side):**

| Operation | Input | Returns |
|---|---|---|
| `context` | `conv`, `turns[{role, text}]` (the last few, ending with the user's message), `mode` (`full` · `compact` · `shortlist`), `facts`, `chunks`, `neighbours`, `k`, `context_since`, `as_of` | `block` for the system prompt, `turn_id`, `status`, `none_p`, `items`, `excerpts` |
| `log` | `conv`, `turns[{role, text, at?}]` | ids of transcript notes written |
| `extract_prompt` | `turns`, `user_name`, `assistant_name`, `max` | `prompt` for your LLM (which memories to save, with possibly related existing ones so updates supersede) |
| `apply_extraction` | `answer` (the LLM's reply), `as_of` | what was stored; replays are deduplicated |
| `flush`, `drop_log`, `checkpoint`, `stats` | | housekeeping |

In Python, `after_turn` is `log` plus, with `llm=`, `extract_prompt` and `apply_extraction`.

**Model tools** (function calling):

| Tool | Input | Returns |
|---|---|---|
| `recall` | `query`, `k`, `exclude[]`, `round`, `conv`, `when`, `about`, `type`, `transcript` (true: chat log only, false: saved memories only), `as_of` | `status`, `items[{id, title, text, p, why[], in_context, source, created, valid_from/to}]`, `none_p`, `margin`, `research_left`, `turn_id` |
| `get` | `ids[]` | the full text of each memory |
| `remember` | `title`, `body`, `type`, `source`, `aliases[]`, `slot{subject, attribute, value}`, `when`, `valid_from`, `op_id`, `supersedes` | `id`, `relation`, `related[]`, `similar[{id, title, score}]` |
| `forget` | `id` | `purged_from[]`, `convs_to_rebuild[]` |
| `feedback` | `turn_id`, `used[]`, `rejected[]`, `correct`, `correct_none` | `ok` |
| `resolve` | `conv`, `turns`, `k`, `as_of` | like `recall`, plus `inject_block` when memory is likely (MCP only) |

`relation` from `remember` is one of:
- **`new`**
- **`duplicate`**: the same text, slot value or `op_id`; nothing is written.
- **`supersedes`**: a newer slot value, or an explicit `supersedes: <id>`, closes the old
  memory and keeps it as history.
- **`contradicts`**: another value for the same moment; both are kept and flagged.
- **`needs_decision`**: a near-duplicate.

`similar` lists up to 3 other current memories close to the new one, measured as cosine
after subtracting the vault's mean vector.

## How well it works

| Measurement | Result |
|---|---|
| Search latency, 100k memories | p50 3.6 ms, p95 4.8 ms (one CPU core, int8 vectors) |
| `remember`, 100k memories | p50 0.85 ms in memory; about 7 ms with the safe file write |
| Live companion test (DeepSeek, 100 real labelled turns) | replies used the right memory 75–80% of the time with `context` each turn, against 42% when the model had to search on its own; a wrong memory on 2–7% of turns |
| Corrections caught by `similar` | 95% |
| LoCoMo public benchmark | **84.7%** answer accuracy (default mode), ahead of Mem0 under the same setup (83.0%) and of pasting the whole conversation (78.3%); 79.7% in compact mode at 8× less reading than the whole chat; see below |

Details and every negative result: [TRAINING.md](TRAINING.md) §8.

### LoCoMo (public long-conversation benchmark)

The setup: 10 conversations of about 27 sessions each, ingested turn by turn through
`Memory.log` (and `Memory.extract` for the second Mneme row). The reader is DeepSeek
(`deepseek-flash`), and a separate DeepSeek call judged each answer. 300 questions from
categories 1–4 were sampled, stratified by category.

Current package, `Memory.context` as shipped ([eval/locomo_modes.py](eval/locomo_modes.py)):

| What the reader gets | Answer accuracy | Multi-hop | Time | Open | Single-hop | Prompt tokens |
|---|---|---|---|---|---|---|
| **Mneme `full` (default)** | **84.7%** | 69.1 | 87.3 | 50.0 | 92.7 | 5,844 |
| Mneme `compact` | 79.7% | 58.2 | 81.0 | 44.4 | 90.2 | 2,644 |
| The full conversation | 78.3% | 65.5 | 63.5 | 50.0 | 91.5 | 21,183 |

How `full` got there: each idea was added one at a time on the same questions
([eval/locomo_ladder.py](eval/locomo_ladder.py)):
1. Baseline: 79.7%.
2. Neighbouring chunks: 80.3%.
3. Relative dates written out: 84.3%.
4. Facts and chunks searched separately (5 + 10): 86.3% in the prototype, 84.7% through the
   package. The difference is within noise.
5. A cross-encoder reranker on top: 85.7%, at about 600 ms per question, so it was dropped.

Earlier measurements (before these changes):

| What the reader gets | Answer accuracy | Prompt tokens per question |
|---|---|---|
| Mneme: top 10 transcript memories | 79.7% | 2,572 |
| Mneme: transcript plus LLM-extracted facts | 78.0% | **639** |
| The full conversation | 78.3% | 21,183 |
| BM25 keyword search, top 10 of the same chunks | 77.3% | 2,322 |
| Mneme: top 20 transcript memories | **81.0%** | 5,087 |
| Mneme: transcript plus facts, top 20 | 79.3% | 1,137 |

Twenty memories help multi-hop questions most (0.56 → 0.64).

Retrieval on all 1,536 category 1–4 questions:

| | Evidence in top 1 | Top 5 | Top 10 |
|---|---|---|---|
| Mneme | 52.0% | **82.7%** | **89.2%** |
| BM25 | 53.9% | 79.5% | 86.2% |

Search on these vaults takes 0.18 ms (median).

### Head-to-head with Mem0, same setup

We ran [Mem0](https://github.com/mem0ai/mem0) open source (v2.2.1) ourselves:
- **Same questions, model and grader:** the same 300 LoCoMo questions, the same DeepSeek
  reader, and the same grader.
- **Mem0's configuration:** Mem0 used the same DeepSeek model and a local
  BAAI/bge-small-en-v1.5 embedder, which is stronger than Mneme's default. It also had its
  optional NLP extras enabled.
- **Mem0's method:** Mem0's own LoCoMo method, with one memory per speaker and messages
  added two at a time with the session date.
- **Script:** [eval/mem0_locomo.py](eval/mem0_locomo.py).

| | Mem0 | Mneme `full` (default) | Mneme `compact` |
|---|---|---|---|
| Answers right | 83.0% | **84.7%** | 79.7% |
| Multi-hop / time / open / single-hop | 67.3 / 87.3 / 38.9 / 91.5 | 69.1 / 87.3 / 50.0 / 92.7 | 58.2 / 81.0 / 44.4 / 90.2 |
| Reading per question (tokens) | **2,093** | 5,844 | 2,644 |
| Building the memory block / search | 156 ms median (288 ms p95) | **0.40 ms** (0.47 ms p95) | **0.22 ms** |
| Cost to store the 10 conversations | 6,022 LLM-driven saves, 4.8 s each (≈8 h of LLM work) | no LLM for the chat log; 2 LLM calls per session for facts (≈2 min in total, in parallel) | no LLM at all |

- **Accuracy:** in its default mode Mneme is 1.7 points ahead of Mem0, within the
  ±4.6-point noise of 300 questions. It's level or ahead in every question category.
- **What Mem0 does better:** it reads less per question, 2.8× less than `full`, because its
  LLM condenses memories when it saves them.
- **Where the gap is large:** speed (about 390× faster) and the cost of building memory
  (minutes of optional LLM calls instead of hours of mandatory ones).
- **`compact`:** reads about as much as Mem0 and trails it by 3 points. It needs no LLM
  at all.

### Next to other memory systems

Published LoCoMo numbers use different readers and judges, so raw percentages from
different papers are not comparable. The fairest comparison is each system against the
full-conversation baseline in its own setup, and on latency.

| System | vs its own full-context baseline | Search latency p95 | Runs |
|---|---|---|---|
| **Mneme** | **+1.4 pts** with the top 10 (79.7 vs 78.3), **+2.7 pts** with the top 20 (81.0); DeepSeek reader and judge, 300 questions | **0.28 ms** (4.8 ms at 100k memories) | In-process, local CPU |
| Zep | +2.2 pts (75.14 vs 72.90), Zep's own figure [2] | 0.632 s [2] | Hosted service |
| Mem0 (graph) | −4.5 pts (68.44 vs 72.90) [1] | — | Hosted or self-hosted |
| Mem0 | −6.0 pts (66.88 vs 72.90) [1] | ≈0.20 s [1] | Hosted or self-hosted |
| LangMem | — | 59.82 s (p50 17.99 s) [1] | Library plus an LLM |
| Full context | 0 | none; answering takes 17.1 s at p95 [1] | About 26k tokens per question [1] |

- **Latency:** the competitor latencies are as published, for hosted services, so they
  include the network and embedding API calls. Mneme searches in-process. That difference
  is the point of a local memory, but it isn't a like-for-like engine benchmark.
- **The −4.5 and −6.0 rows:** Zep disputes those Mem0-paper figures, and the Mem0 paper's
  own Zep figure (65.99) is lower than Zep's.
- **Our own same-setup run** (above) put Mem0 at 83.0%, above its whole-chat baseline
  (78.3%). So the published Mem0 rows here understate Mem0 under our setup. Use the
  head-to-head table for Mem0.

[1] Chhikara et al., *Mem0: Building Production-Ready AI Agents with Scalable Long-Term
Memory*, [arXiv:2504.19413](https://arxiv.org/abs/2504.19413) (GPT-4o-mini reader and judge).
[2] Zep, [*Is Mem0 Really SOTA in Agent Memory?*](https://blog.getzep.com/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/)

- **Accuracy:** with a 300-question sample, the four accuracy rows are within noise of each
  other (about ±4.6 points).
- **Tokens:** Mneme matches the full conversation using 8× fewer tokens, or 33× fewer with
  extracted facts.
- **Retrieval:** it finds the evidence more often than keyword search in the top 5 and
  top 10. BM25 wins narrowly at top 1.
- **Caveats:** the reader and the judge are the same model family, and absolute LoCoMo
  scores are not comparable across papers that use different readers and judges.

## Obsidian

Point Mneme at your Obsidian vault and it works. When the folder contains `.obsidian/`,
Mneme switches to Obsidian mode by itself (force it with `Config.obsidian`). In that mode:

- **Your notes are never rewritten.**
  - When a memory replaces one of your notes, the "superseded" mark is kept in
    `.mneme/marks.json`, not in your file.
  - Unknown frontmatter keys are always preserved, in any vault.
- **Mneme's own notes go in one folder,** `Mneme/` (chat transcripts, saved facts), so your
  folders stay as they were. It's configurable as `Config.mneme_folder`.
- **Links and embeds become plain words for search:** `[[Note|shown text]]` becomes the
  shown text, and `![[photo.png]]` becomes "(image: photo)".
- **Results show what a note connects to:** `links` (linked notes with ids, to `get`) and
  `attachments` (vault paths of embedded images or PDFs, for a model that can open them).
  Mneme finds attachments; it doesn't try to read them.
- **`forget` on one of your notes moves it to Obsidian's `.trash`,** where you can restore
  it. Mneme's own notes are deleted for real.
- **Edits you make in Obsidian** are picked up in milliseconds through the file watcher.
- **Aliases and tags:** `aliases:` frontmatter is matched as alternative names, and tags
  are searchable.

Tested on Obsidian's own help vault (179 notes, 1,687 links, 350 embeds), with 80 casual
questions written by DeepSeek:

| | Right note first | In top 5 | In top 10 | Search |
|---|---|---|---|---|
| Plain Markdown mode | 47.5% | 77.5% | 83.8% | 0.25 ms |
| Obsidian mode | 48.7% | 78.7% | 86.3% | 0.44 ms |

- **Ranking:** about the same in both modes; the difference is within noise for 80
  questions.
- **What results carry:** in Obsidian mode, every top result comes with its linked notes,
  and 45% come with attachment paths.
- **Load:** the vault opens in under 0.5 s the first time.

## How it works

Experimental branch: [stigmergic feedback traces and reservoir ranking](EXPERIMENTAL.md)
are available as independent, opt-in switches. [LoCoMo feedback-holdout tests](eval/ADAPTIVE_RESULTS.md)
show a small top-1 evidence-retrieval gain; the reservoir still fails the targeted
delayed-context test. Both results and reproducible runners are included.

Six ideas carry the numbers above. Each was measured (see [TRAINING.md](TRAINING.md)).

1. **Coordinates.**
   - Every memory becomes a point in 256-dimensional space, and similar meaning lands
     nearby.
   - Instead of running a transformer for every text (≈44 ms on CPU), Mneme uses a static
     embedding model: [Model2Vec](https://github.com/MinishLab/model2vec)'s potion-base-8M,
     distilled from a transformer into a word-vector lookup table. Turning text into
     coordinates takes microseconds, in pure Rust ([src/embed.rs](src/embed.rs)).
2. **Three ways to find, in one pass.**
   - **Meaning:** an exact vector scan.
   - **Exact words:** a BM25 keyword index.
   - **Names and nicknames:** Aho-Corasick multi-pattern matching.
   - **Time:** a parser that turns phrases like "last summer" into date ranges.
   - The candidates from all four are merged before ranking
     ([src/memory.rs](src/memory.rs), [src/bm25.rs](src/bm25.rs),
     [src/alias.rs](src/alias.rs), [src/timeparse.rs](src/timeparse.rs)).
3. **Compression that keeps answers.**
   - Above 20,000 passages, vectors switch from 32-bit floats to 8-bit integers, with
     per-dimension scales and the mean subtracted first.
   - That makes them 4× smaller, and the scan is bound by memory bandwidth, so 100,000
     memories search in about 3 ms on one core ([src/index.rs](src/index.rs)).
4. **Knowing when to say "none".**
   - Candidates compete in a softmax against an explicit "nothing matches" option.
     Defaults are hand-set; experimental weights were fitted on AI-labelled real
     conversations. The isolated Hindsight comparison used built-in defaults, not those
     fitted parameters. Softmax alone does not guarantee calibration.
   - When "none" wins, the companion is told so instead of being handed a weak guess
     ([src/decision.rs](src/decision.rs)).
5. **The MFT idea.**
   - Opening thousands of note files one by one is slow. Like the Master File Table in
     NTFS, Mneme keeps one append-only log with every note's text and index record, keyed
     by file hash.
   - Unchanged notes are read sequentially from it, and only changed files are opened.
     Edits overwrite the old copy in place.
   - Startup at 50,000 notes went from 4.6 s to 1.6 s, and applying an outside edit from
     135 ms to 6 ms ([src/reclog.rs](src/reclog.rs), [src/store.rs](src/store.rs)).
6. **Ignoring the house style.**
   - Notes written in one voice all look alike to plain cosine similarity. Subtracting
     the vault's mean vector leaves what actually differs.
   - The "possibly the same memory" check went from flagging 109 of 122 real notes to 36,
     while catching more real corrections (90% → 95%).

## How memory is stored

A vault is a folder:
- `chat/`: transcript notes (a few turns each, dated).
- `fact/`, `episode/`, `preference/`, `entity/`, `self/`: memories saved by your LLM or the
  model's tools.
- `.mneme/`: derived data.
  - `snapshot.log` and `index.log`: append-only logs that make re-opening fast.
  - `feedback.jsonl`: ids and numbers only.
  - `log-buffer.json`: chat turns not yet written as a note, so a crash loses nothing.
  - `lock`: one process per vault.

Edits made outside Mneme (an editor, Obsidian, a sync tool) are picked up automatically.
`forget` scrubs a memory from the notes, both logs, feedback rows and caches before it returns.

**Privacy:** nothing leaves the machine except what you send to your own LLM: the memory
block in the prompt, and the turns you pass to extraction.

**Forgetting chat content:** a memory saved as a fact can be forgotten by id, but the
conversation that mentioned it is in the transcript too. The tool instructions tell the model
to forget the matching transcript notes as well. Use `drop_log(conv)` to discard the
not-yet-written turns of a conversation.

## Build from source

```bash
cargo build --release
```

```bash
cargo test --release
```

The binaries are `mneme-server`, `mneme-mcp`, and `mneme` (CLI and evaluation tools).

Embedding models are picked with `--model <dir>`:

| Directory | Kind | Notes |
|---|---|---|
| `potion-base-8M` | Model2Vec static, 256-d | Default; microseconds per text |
| `all-MiniLM-L6-v2` | BERT, mean pooling, 384-d | Feature `transformer` (default on in the Rust build); about 44 ms per passage on CPU |
| `bge-small-en-v1.5` | BERT, CLS pooling, 384-d | Feature `transformer`; about 96 ms per passage |

Build with `--no-default-features` to leave the transformer code (candle) out. Without a
model, Mneme falls back to a much weaker hashing embedder and says so. English is the tuned
language today: the default embedder and the time-expression parser are English.

## Evaluation tools

| Tool | What it does |
|---|---|
| `eval/locomo.py` | LoCoMo: retrieval of the evidence turns and LLM-judged answer accuracy against BM25 and the full conversation |
| `eval/live_deepseek.py` | A live companion loop with DeepSeek over MCP: replayed labelled turns plus a write, correct and forget scenario |
| `eval/similar_eval.py` | How well `similar` catches corrections and updates |
| `mneme bench` | Latency of recall and remember at 1k, 10k and 100k notes |
| `mneme eval`, `mneme similar-audit`, … | Evaluations on a private labelled dataset (not included) |

## Layout

| Path | Contents |
|---|---|
| `src/api.rs` | The JSON operations shared by every front end, the prompt block, extraction |
| `src/memory.rs` | `Mneme`: recall, resolve, remember (slot rules, similar, supersedes), forget, chat log |
| `src/index.rs` | Packed vectors, exact scan (f32 or int8), running mean, tombstones |
| `src/bm25.rs`, `src/alias.rs`, `src/timeparse.rs` | Keyword, alias and time channels |
| `src/decision.rs` | Calibrated softmax over candidates and NONE, fitting from feedback |
| `src/store.rs`, `src/reclog.rs` | Crash-safe logs, feedback, learned aliases, lock |
| `src/bin/` | `mneme-server`, `mneme-mcp`, `mneme` |
| `python/` | The Python package (PyO3) |
| `examples/` | A full companion in Python, and an HTTP client in JS |

Design history: [CONCEPT.md](CONCEPT.md), [ARCHITECTURE.md](ARCHITECTURE.md) and
[MODULE.md](MODULE.md).

## License

MIT

