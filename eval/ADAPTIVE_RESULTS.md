# Adaptive ranking: LoCoMo and controlled mechanism tests

These tests assess the branch's implementation without changing its ranking logic.
They use the actual Python/Rust package and the default potion-base-8M embedder
for LoCoMo. The controlled probes use a declared synthetic embedder to isolate
the added mechanisms. Results are retrieval metrics, **not LLM answer accuracy**.

## LoCoMo evidence retrieval

Source: [snap-research/locomo](https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376),
`data/locomo10.json`, all ten conversations. SHA-256 and model/evaluator fingerprints
are recorded in [locomo_adaptive.json](results/locomo_adaptive.json). The native
Python extension was built in release mode.

There are 1,540 category 1–4 questions. This evaluator excludes four without
evidence and nine with at least one evidence id missing from the source transcript,
leaving **1,527**. Unlike the older script, it does not silently score a partial
set of evidence when some annotations cannot be mapped. Category 5 is excluded.

**Cold retrieval:** all four modes are identical across all 1,527 eligible questions:
51.87% evidence hit@1, 83.50% hit@5, 89.85% hit@10, MRR@10 0.6532. This confirms
that enabling a cold adaptive ranker leaves these rankings unchanged.

**Feedback holdout:** a fixed seed-7 hash split groups normalized duplicate
questions together within each conversation. Train on 451 questions, once, then
evaluate 1,076 different questions without feedback. Train retrieves 30 candidates;
test retrieves 10. Returned annotated supporting chunks receive positive labels;
other returned chunks receive negative labels. This uses oracle annotations,
which can omit other valid supporting text. No `correct` field, alias fitting,
refit, or rejection/session carryover is used.

| Mode | Evidence hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|
| Baseline | 51.95% | 83.74% | 90.24% | 0.6558 |
| Stigmergy | 52.60% | 84.11% | 90.33% | 0.6608 |
| Reservoir | 52.14% | 83.64% | 90.24% | 0.6567 |
| Both | 52.70% | 83.83% | 90.33% | 0.6609 |

Both additions produce **eight net additional top-1 hits** (+0.74 percentage
points). Most of this comes from stigmergy (+0.65 points); reservoir alone adds
two net hits (+0.19 points). Top-10 changes by only one net hit. Maximum NONE
probability drift is zero in every mode and phase.

Paired bootstrap intervals resample the ten conversations, rather than treating
all questions as independent. The combined top-1 gain has a 95% interval of
+0.27 to +1.31 percentage points; stigmergy +0.09 to +1.16; reservoir 0.00 to +0.44.
These are descriptive intervals from one fixed split and only ten clusters.
The combined top-10 and reservoir MRR intervals include zero. No parameter sweep
or tuning on these test questions was performed.

This is **within-vault personalization**: 690 test questions share at least one
transcript chunk with training support. Test questions and labels are held out,
but it is not an unseen-evidence or unseen-conversation transfer test. QA questions
have no timestamps, so the split is not described as chronological. The one-question
LoCoMo query supplies no preceding conversational history; this cannot demonstrate
the reservoir's temporal benefit. Timings in the JSON are single local measurements
in fixed mode order, useful for debugging rather than a stable performance claim.

No LLM extraction, answer generation or judging was run. The environment has no
DeepSeek API credential; the repository's published 84.7% answer accuracy is a
different metric and protocol.

## Tests specific to the added mechanisms

[adaptive_mechanisms.rs](../examples/adaptive_mechanisms.rs) constructs two memories
with controlled unit-vector embeddings. Cosine-z and inverse-rank feature weights
are zeroed in the test configuration to create equal baseline evidence. Ties earn
fractional top-1 credit, preventing random hash-map ordering from masquerading as
an improvement. These settings are not changes to production defaults.
Scores measure ordering among returned candidates, including when the baseline
would abstain; they do not measure correct answers injected into a conversation.

| Probe | Baseline | Stigmergy | Reservoir | Both |
|---|---:|---:|---:|---:|
| Opposite feedback choices in two query contexts | 50% | 100% | 50% | 100% |
| New feedback reverses a stale choice | 50% | 100% | 50% | 100% |
| Reversed cue order, five intervening turns | 50% | 50% | 50% | 50% |

The first two probes use standalone `recall` and therefore specifically exercise
stigmergy. Held-out phrasings deliberately map to the same controlled vectors;
the results do not demonstrate natural-language paraphrase generalization.

The temporal probe reverses two cues with an identical bag of words, followed by
an identical suffix. Five intervening turns put both cues outside the baseline
five-turn blend. After 1,200 labelled examples, the reservoir changes the signed
candidate margin by about 0.000014 across cue orders, but it **fails the retrieval
task**, remaining at chance. Sweeps at 10, 20, 31 and 40 intervening turns also
score 50%. With zero intervening turns, the baseline already scores 100%.
The current readout detects order weakly without turning it into a useful choice
on this task. A fading activation alone is insufficient evidence of working
temporal retrieval.

The probes also verify that 50 unlabelled reads do not reinforce a choice, year-old
traces decay back to a tie, correction preserves NONE, and histories differing
only outside the reservoir's 32-turn window yield identical scores. Their output
is recorded in [adaptive_mechanisms.json](results/adaptive_mechanisms.json).

The regression test asserts the positive feedback behavior and causal/window
invariants. It intentionally does not assert a failed reservoir accuracy as a
required behavior: a better readout should improve that score without breaking
the test. Evaluator tests separately check duplicate grouping, evidence-to-chunk
mapping, all-support versus any-support scoring, paired bootstrap matching, and
that held-out questions never receive training feedback.

The evidence currently favors stigmergy as a small personalization signal. The
reservoir should stay experimental until it passes a meaningful temporal retrieval
task and adds value beyond stigmergy on held-out conversations.

## Reproduce

```bash
# Build the Python package in a virtualenv, then use that environment's python.
cd python
maturin develop --release --locked
cd ..

mkdir -p datasets/locomo
curl -fL https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json \
  -o datasets/locomo/locomo10.json
python eval/locomo_adaptive.py --model models/potion-base-8M \
  --build-profile release --out eval/results/locomo_adaptive.json
cargo run --release --no-default-features --example adaptive_mechanisms \
  > eval/results/adaptive_mechanisms.json
cargo test --locked --no-default-features
pytest python/tests -q
```

Downloaded data stays in the git-ignored dataset directory. Both evaluators run
locally without an API key. They leave the core implementation unchanged.
