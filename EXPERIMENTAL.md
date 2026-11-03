# Stigmergy and reservoir ranking experiment

This branch tests two small, independent additions to Mneme's existing retrieval
engine. Both are **off by default**. LoCoMo evidence retrieval shows a small
feedback-conditioned top-1 gain, while the reservoir fails a controlled temporal
retrieval task; see [evaluation results](eval/ADAPTIVE_RESULTS.md). Candidate generation, hard filters, and the baseline probability
of NONE stay as they are; this experiment redistributes probability among the
existing candidates.

## Try it

```python
mem.configure_experiment(stigmergy=True, reservoir=True)
ctx = mem.context("conversation-id", messages)
# After the host or user identifies the relevant memory:
mem.feedback(ctx.turn_id, used=[memory_id])
```

In `full` mode, `ctx.turn_id` refers to the transcript search. Saved facts have a
separate `ctx.fact_turn_id`. Use that id
when labelling a saved fact. Each feedback turn can be consumed once. The host must
report feedback: injecting a memory or calling `after_turn` never teaches either
experiment. Feedback from an LLM is still a noisy label and may reinforce mistakes.

Rust callers can set `Config.experiment` before opening a vault, or call:

```rust
memory.configure_experiment(mneme::ExperimentConfig {
    stigmergy: true,
    reservoir: true,
});
```

HTTP, MCP and generic Python hosts can invoke the host operation
`configure_experiment` with `{"stigmergy": true, "reservoir": true}`. It is absent
from the model's tool schemas. Every invocation resets existing experimental
learning, including an invocation with the same flags. Send `{}` to disable both.
The settings and learning last for this process only; reopening starts cold.

## Mechanisms

**Stigmergy:** explicit `used`/`correct` feedback deposits a positive trace on a
returned memory; `rejected` or `correct_none` deposits a negative one. Traces are
shared across conversations within this vault instance. Their influence depends
on query-vector similarity to the feedback query (positive cosine to the fourth
power), and decays with a seven-day half-life. At most 1,024 deposits are kept,
evicting the oldest deposit. Per-memory influence saturates at ±0.3 log units.
This is an environment-mediated feedback trail, rather than a popularity counter.

**Reservoir computing:** the last 32 supplied turns are embedded and fed oldest
first through a fixed 32-unit leaky tanh reservoir. Its signed ring has recurrent
spectral radius 0.75 and leak 0.5. A deterministic signed projection maps embedding
dimensions to reservoir inputs. User input has weight 1.0 and assistant input 0.6.
The state captures nonlinear, order-sensitive fading context. A linear readout
learns relevance from products of the reservoir state and a projected candidate
passage vector, using normalized least-mean-squares updates. Only this readout is
trained. Its output is clipped to ±0.3; weights are clipped to ±4.

The reservoir is rebuilt from the caller's window on each read. Calls with the
same history cannot advance a hidden state, and activations cannot leak between
conversation ids. The learned readout is shared across conversations. `resolve`
and all `context` modes use it. A standalone `recall` has no turn window and uses
only stigmergy; Rust callers can use `recall_with_context` to supply one.

The Python wrapper normally supplies three recent turns. Enabling the reservoir
expands that window to 32, which can also give its baseline query builder more
earlier user context. The Rust ablation runner supplies identical windows in all
four modes to isolate the adaptive mechanism.

The combined offset is clipped to ±0.5. Candidate probabilities are multiplied by
`exp(offset)` and normalized back to their original total mass. `none_p` is copied
unchanged. Ranking, margin, candidate confidence and the number of snippets chosen
by `resolve` can change. Preserving NONE mass is a constraint, not proof that the
modified candidate probabilities are calibrated. `why` tags expose each nonzero
contribution as `stigmergy:+0.123` or `reservoir:-0.123`.

## Forgetting and replay

No trace, query vector, reservoir feature or readout weight is written to disk.
The existing ids-and-numbers feedback log continues to work. Unindexing any note
(forgetting, deletion, or replacement during sync) resets **all** adaptive learning
and invalidates every pending adaptive training example. This conservative reset
also removes indirect influence: another memory's feedback query may mention the
forgotten note, and aggregate readout weights cannot be selectively unlearned.
`forget` reports `experimental_state` when the experiment is enabled.

Traces dated after a query's `now` are ignored; a reservoir readout trained after
that time is bypassed. For evaluation, use separate instances per split and feed
training examples chronologically. Do not train on held-out answers. The runner
below does this separation explicitly. A train/test split from one conversation
still measures personalization within that conversation; split conversations or
users as well when testing transfer.

## Reproduce the comparison

```bash
cargo test --release --no-default-features
cargo run --release --no-default-features --example adaptive_eval -- --train-passes 10
# Use a real local static embedding model and your own labelled dataset:
cargo run --release --no-default-features --example adaptive_eval -- \
  --dataset path/to/labelled.json --model models/potion-base-8M
```

The JSON format is shown in `eval/adaptive_fixture.json`: `notes` have stable
external ids, `train` and `test` have `turns` and `gold` (an id, or `null` for NONE).
Four fresh instances run baseline, stigmergy only, reservoir only and both.
Training uses gold labels and explicitly rejects the other returned candidates;
testing never sends feedback. Metrics are top-1 and MRR on answerable questions,
false-injection counts on NONE cases, NONE-probability drift, and p50/p95 latency.
The example requires no API key or LLM. `--model` fails on an invalid model path
instead of silently reporting a different embedder.

The bundled fixture is deliberately tiny: four memories, 13 training questions
and ten test questions (eight answerable, two unrelated). Topic cues sit outside
the baseline five-turn window; final test questions differ from training queries.
It is a mechanism probe, not a realistic quality or latency benchmark. Runs with
both hashing and the default potion-base-8M model, with ten training passes,
produced **25% top-1 and
0.521 MRR in all four modes**, zero false injections, and zero NONE drift. The
bounded additions did not overturn the baseline ranking on these probes. This
negative result is retained; passing the unit tests is not evidence of better
retrieval.

Recorded outputs: [hashing](eval/results/adaptive_synthetic.json) and
[potion-base-8M](eval/results/adaptive_synthetic_potion.json). Timings are a single
local release run with ten test cases and concurrent build activity; they are not
reliable performance estimates.

The [LoCoMo holdout and controlled mechanism tests](eval/ADAPTIVE_RESULTS.md)
supplement this initial synthetic result. Before considering defaults, extend
evaluation to chronological companion use, unseen conversations and answer quality. Measure topic
switches, stale corrections, unrelated turns, answer quality, confidence and
latency as well as ranking. The current reservoir adds up to 32 turn embeddings
per search; in `full` mode facts and transcripts each build the reservoir. That
cost is modest for static embeddings but may be substantial for transformers.
