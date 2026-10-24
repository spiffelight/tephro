# Mneme

A local memory layer that tells your AI which memory the user means, or that it doesn't
know. Design: [ARCHITECTURE.md](ARCHITECTURE.md) (v0.4). Plan and results:
[TRAINING.md](TRAINING.md).

This is **v1 core (phase T0)**, written in Rust. It has no trained models: static
embeddings, an exact vector scan (f32, switching to int8 at 20k passages), BM25, alias
matching, time spans, versioned slot facts, a tombstone `forget`, and a listwise decision
with NONE.

## Build and test

```bash
cargo build --release
```

```bash
cargo test --release
```

Embedders are picked with `--model <dir>`, which defaults to `models/potion-base-8M`. The
directory's `config.json` decides how the model is loaded:

| Directory | Kind | Notes |
|---|---|---|
| `models/potion-base-8M` | Model2Vec static, 256-d | Default; µs per text |
| `models/all-MiniLM-L6-v2` | BERT, mean pooling, 384-d | Feature `transformer` (default on); ~44 ms per passage on this CPU |
| `models/bge-small-en-v1.5` | BERT, CLS pooling, query instruction, 384-d | Feature `transformer`; ~96 ms per passage |

All three come from huggingface.co and are git-ignored. Transformer embeddings are cached
in `datasets/juliette/work/embcache-<model>.json`. Build with `--no-default-features` to
leave candle out. With no model at all, everything falls back to a hashing embedder.

## Use it from any AI: the MCP server

```bash
cargo build --release
```

```bash
target/release/mneme-mcp path/to/vault --model models/potion-base-8M
```

The server speaks MCP over stdio. Its `initialize` reply carries usage instructions for the
host model. Register it in an MCP client, for example Claude Code's `.mcp.json`:

```json
{ "mcpServers": { "mneme": { "command": "G:/Cowork/MnemeAI/target/release/mneme-mcp.exe",
  "args": ["G:/path/to/vault", "--model", "G:/Cowork/MnemeAI/models/potion-base-8M"] } } }
```

| Tool | Input | Returns |
|---|---|---|
| `recall` | `query`, `k`, `exclude[]`, `round`, `conv`, `when`, `about`, `type`, `as_of` | `status`, `items[{id, title, text, p, why[], in_context, source, created, valid_from/to}]`, `none_p`, `margin`, `pool_size`, `research_left`, `turn_id` |
| `resolve` | `conv`, `turns[{role, text}]`, `k`, `as_of` | The same, plus `inject_block` only when `none_p < τ` (k shrinks as the margin grows) |
| `get` | `ids[]` | The full text of each note |
| `remember` | `title`, `body`, `type`, `source`, `aliases[]`, `slot{subject, attribute, value}`, `when`, `valid_from`, `op_id`, `about_turn`, `supersedes` | `id`, `relation`, `related[]`, `similar[{id, title, score}]` |
| `forget` | `id` | `purged_from[]`, `convs_to_rebuild[]`, `host_note` |
| `feedback` | `turn_id`, `used[]`, `rejected[]`, `correct`, `correct_none` | `ok` |

The `relation` from `remember` is one of:
- **`new`**
- **`duplicate`:** the same slot value, the same text, or a replayed `op_id`; nothing is written.
- **`supersedes`:** a newer value for the slot, or an explicit `supersedes: <id>`, closes the
  old memory, which is kept as history (recall tags it `superseded`).
- **`contradicts`:** another value for the same moment; both are kept and flagged.
- **`needs_decision`:** a near-duplicate; stored, and the host decides.

`similar` lists up to 3 other current memories close to the new one (cosine ≥ 0.6 after
subtracting the vault's mean vector, so notes that only share the vault's style don't match). If one is
what the new memory corrects, the host should `forget` it, or pass `supersedes` next time.

**Wiring it into a companion:** call `resolve` on every turn and put its candidates in the
prompt. Don't rely on the model to call `recall` itself. In a live DeepSeek test it searched
on its own in only 17% of the turns that needed a memory. With the shortlist, its replies
used the right memory 75% of the time instead of 42% (TRAINING.md §8).

**Re-search loop:** when an item is wrong, the host calls `recall` again with
`exclude=[wrong ids]` and `round+1`, at most `research_left` times, then asks the user.
`feedback` rejections hide a memory for the rest of that conversation and are logged.

**What is stored where:** the vault holds plain Markdown notes. Derived data is in
`<vault>/.mneme/`:
- `feedback.jsonl`: ids and numbers only, never text.
- `vectors-<model>.jsonl`: only for slow (transformer) embedders.
- `params.json`: versioned decision parameters.

`<vault>/.mneme/` also holds two append-only logs:
- `snapshot.log`: each note file's bytes, so `open` skips opening unchanged files.
- `index.log`: each note's vectors and term counts, keyed by file hash, so `open` skips
  re-embedding them. It's written at `checkpoint()`, on close, and every 20 MCP calls.

A changed note is appended to a log, and its old copy is zeroed where it sits (in-place
scrub), so edits cost the same at any vault size.

`forget` purges all of these: matching feedback rows, cached vectors, and both logs'
entries (scrubbed in place and fsynced before it returns). Fitted parameters are marked
stale.

Use one Mneme process per vault.

**Edits made outside Mneme** (Obsidian, a sync tool) are picked up automatically. The MCP
server watches the vault and applies changes before every tool call: edited notes are
re-indexed, new ones added, deleted ones forgotten. In the library, call `watch()` once,
then `sync()` before reads. `mneme refit <vault>` refits from the log (shrinkage toward the current
parameters, adopted only on a held-out win beyond the bootstrap CI, at least 50 labels).

## Commands

All of them are read-only on Juliette's data and work on the copy in
`datasets/juliette/`, never on `G:\cowork\juliette`.

| Command | What it does |
|---|---|
| `mneme query "text"` | Recall path over Juliette's notes; prints the JSON result |
| `mneme catalog` | Every note: id, folder, created, title, summary |
| `mneme turns` | Export user turns, with context and candidate pools, for labelling |
| `mneme label` | Interactive labelling; appends to `datasets/juliette/labels.jsonl` |
| `mneme eval [--fit] [--labels f] [--pad N]` | E1 system (a): metrics, AURC, in-context vs new referents, simulated re-search, optional CV fit and threshold sweep, optional N distractor notes |
| `mneme refit <vault>` | Refit a vault's decision from its feedback log |
| `mneme bench` | Latency on synthetic notes at 1k/10k/100k |

## Layout

| Path | Contents |
|---|---|
| `src/memory.rs` | `Mneme`: recall, resolve, remember (slot rules), forget, rebuild |
| `src/index.rs` | Packed vectors, exact scan (f32 or per-dimension int8), tombstones, top-k |
| `src/bm25.rs` | In-memory BM25 |
| `src/alias.rs` | Aho-Corasick alias matching on word boundaries |
| `src/embed.rs` | Model2Vec loader (WordPiece and safetensors in pure Rust), hashing embedder |
| `src/decision.rs` | Features, softmax over candidates and NONE, fitting |
| `src/note.rs` | Vault notes: lenient frontmatter, atomic writes |
| `src/timeparse.rs` | English time expressions to intervals |
| `src/juliette.rs` | Read-only adapter for the Juliette copy |
| `src/bin/mneme.rs` | CLI |
| `tests/core.rs` | Integration tests: recall, none, forget compliance, supersession, aliases, `as_of` |
