# Historical reader results

See the [current workflow](BENCHMARKS.md) and [research questions](RESEARCH.md).
These experiments used specific models, prompts and question distributions.

## Timeline reader

Compared with d59be7c on LoCoMo-10, SHA-256
`79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.
All 1,536 category 1–4 questions with evidence were retained. Two unknown
source IDs were excluded from evidence sets. Any/all counts use valid IDs.

| Stage | Any evidence | All evidence |
|---|---:|---:|
| Top 10 | 1,324 | 1,122 |
| Top 50 | 1,497 | 1,352 |
| Full retrieval | 1,507 | 1,373 |
| Reader input, either mode | 1,466 | 1,303 |

201 prompts changed and 47 turns were added across the dataset. No
baseline source was lost. The direct resolver returned one correct answer
and abstained 1,535 times. It was excluded from the paired reader test.

The fixed panel used four unique “When did” questions per conversation
outside the seed-7 sample of 300. Questions were new to this comparison,
but the conversations were familiar. AtomicChat Qwen4 35B A3B AD-IQ2_XS
ran locally in lazy 32K mode, temperature zero, seed 44, thinking off,
one line, 96 output tokens, no retries. Identical prompts were cached.
76 reader calls and 45 local judgments completed without truncation.
Normalized string matches were accepted directly, with the same model
judging other answers against the reference. External API cost was $0.

| 40 paired questions | Baseline | Timeline |
|---|---:|---:|
| All evidence present | 36 | 36 |
| Normalized exact matches | 10 | 10 |
| Accepted including model judgments | 30 | 32 |
| Abstentions | 4 | 3 |
| Mean input tokens | 2,122 | 2,384 |
| Reader request median / p95 | 3.12 / 4.25 s | 3.50 / 4.66 s |

The judge flipped three losses to wins and one win to a loss. Review
found one clear date correction on the hike question. Two wins restated
similar weeks. Neither sale answer established the reference year. One
wrong guess replaced an abstention on the game question. Both readers
correctly calculated 9 January 2024 from a message on 10 January 2024,
while the label says 2023. Scores above retain the original labels.
This small self-judged test cannot establish a general accuracy gain.

Only three of 500 LongMemEval-S cleaned questions started with “When did I ”.
With user speaker “I” and a fixed top ten by shared terms, both readers
included some labeled session evidence in 3/3. All labeled sessions
appeared in 1/3 versus 2/3. No direct answers or model calls. This is
a weak independent check of session coverage. Separately, 100 generated
dated visits with varying speakers and offsets resolved correctly and
500 conflicting, denied, future, uncertain or invalid controls abstained.
These template checks measure rule behavior only.

| Offline preparation | Baseline | Timeline |
|---|---:|---:|
| All questions, median / p95 | 25 / 339 µs | 23 / 69 µs |
| When did, median / p95 | 242 / 358 µs | 55 / 107 µs |
| Build for 5,882 turns | 29 ms | 173 ms |
| Retained Python allocations | 1.57 MB | 7.08 MB |

Timings use medians over six alternating warm passes and three builds.
Python tracemalloc measures reader allocations separately. These timings
exclude retrieval and generation. Longer inputs cost more model time.
Keep the index optional for memory-constrained applications.

For repeatability, the evaluation cached ranked IDs once per dataset
and cached exact requests in a dedicated run directory. A missing-cache
audit failed before inference. The final replay rebuilt ranks, compared
all panel prompts and reproduced both score files offline. This avoids
repeating GPU work when only the checks change. Use a fresh cache when
the model, decoding options, dataset or grading protocol changes.


## Matched LoCoMo speaker test


| Measure | Default d59be7c | Person check |
|---|---:|---:|
| Correct on supported questions | 28/30 | 26/30 |
| Correct on switched names | 17/30 | 29/30 |
| Combined, equal weighting | 45/60 | 55/60 |
| All annotated turns present | 57/60 | 57/60 |
| Explicit insufficient-information replies | 14 | 32 |
| Median prompt tokens | 2,036.5 | 1,327.5 |
| Median prompt preparation | 18 µs | 125 µs |
| Estimated median total response | 6.76 s | 4.46 s |
| Estimated p95 total response | 9.79 s | 5.59 s |

The gain came from rejecting unsupported premises. For example, Sam
suggested swimming to Evan. The default attributed the injured knee to
Sam. The new reader declined to answer. Two supported answers regressed.
It missed the description of a classic film and omitted a friend's
advice about painting. Both readers missed a question about lighting
colors absent from the source caption.

Before trying the new prompts, we selected three pairs per conversation.
Each category 4 question has a category 5 counterpart with one participant
name swapped and identical evidence IDs. Exclude the earlier 300 questions
and the 40-question timeline panel by normalized text. Conversations
remain familiar. Category 5 IDs point to the source of the misleading
premise. We counted a clear correction of the premise or an abstention
as correct. Unfinished analysis did not qualify. This deliberately
balanced panel is much richer in false premises than ordinary traffic.
It cannot establish overall accuracy or a 95% answer rate.

We reused the local model and decoding settings above, alternating arm
order and making 120 requests. One default reply hit the length limit.
One reviewer compared the replies with version labels hidden and checked
differences against the source. Wording can reveal the version. The
result is exploratory after multiple experiments. Twelve wins and two
losses give +16.7 percentage points. A percentile bootstrap resampling
30 matched pairs gave +6.7 to +26.7 points (95%, 20,000 draws, seed 44).
Resampling ten conversations gave +8.3 to +25.0 points. Few independent
conversations limit precision. Treating every ambiguous difference as
a tie still gave six net corrections. Charging both regressions and
counting only the seven clearest wins gives five net corrections.

For audit, use `timeline_replay(dataset, model, on_person=callback)`
from `eval/locomo_replay.py`. The callback receives a stable question key
and two prompt tuples. It never invokes a model automatically. The zero-
based positions below follow sorted key order.

- Person wins were 6, 15, 17, 22, 26, 33, 35, 38, 40, 42, 49 and 53.
- Default wins were 9 and 44. Both missed 36, 45 and 55.
- Sensitivity analysis treated 6, 9, 17, 35, 40 and 53 as debatable.

Both arms used identical Synapse retrieval with compression off. Timings
add per-question median retrieval (three passes) and preparation (ten
passes) to measured local request time. They exclude model loading
and initial ingestion. Median retrieval was 1.10 ms. Rebuilding the
panel verified all 120 cached requests. The ordinary 1,536-question
offline replay retained 1,303 complete reader inputs. Forcing the person
method on all 1,368 questions naming one participant reduced complete
inputs from 1,190 to 1,100. Keep the narrower reader opt-in.

## Local reader experiments on LongMemEval-S

We compared candidate pipelines with the default ConversationReader
at d59be7c. The baseline uses ten BM25 hits from the same authorized
history, followed by the normal prepare step, which can add related
messages. These are targeted local comparisons, not official LongMemEval
scores or a LoCoMo answer rerun. No external API calls or compression.

| Held-out task | Baseline correct | Candidate correct | Wins / losses | Median input tokens | Median reader seconds |
|---|---:|---:|---:|---:|---:|
| Time arithmetic | 26/50 | 27/50 | 8 / 7 | 969 → 780 | 2.19 → 2.15 |
| Changing facts | 41/50 | 39/50 | 3 / 5 | 903 → 650 | 1.98 → 2.25 |
| Combining personal reports | 33/50 | 33/50 | 3 / 3 | 898 → 741 | 1.81 → 2.07 |
| Earlier replies | 41/44 | 40/44 | 0 / 1 | 2,612 → 1,113 | 3.51 → 2.66 |

All four stayed experimental. Arithmetic added calendar intervals to
eight reports. Shorter inputs lost evidence. The changing-facts variant
emphasized the latest matching values. Its longer answers outweighed
prompt savings. The third ranked eight reports using sentence-level
overlap and cues for completed events. On 83 development questions it
found all labeled user messages in 44 cases versus 35, but its answer
score tied on new questions. On 282 LoCoMo multi-hop questions it also
lost evidence at eight hits (50 complete versus 67). These three tests
used user messages through the question day, inclusive. For applications
with precise access times, filter before indexing. Three multi-session
questions had no labeled user message. Never count an empty evidence
set as a coverage success.

We fixed splits before tuning each variant. For temporal reasoning,
exclude the three previously inspected “When did I” examples. Use the
first 50 by SHA-256 over JSON encoding of ["synapse-interval-1", question_id]
with Python default separators. For knowledge updates and multi-session
questions use the last 50 in source order. Other items were development
data. The earlier-reply test used the last 44 of 56 single-session-assistant questions and both speakers. It linked three relevant replies to their preceding requests within sessions. Splits are by question. Some histories and topics recur.

The local AtomicChat Qwen4 35B A3B AD-IQ2_XS lazy 32K reader used seed
44, temperature zero, reasoning disabled, a newline stop and a 96-token
output cap. Alternate arm order by question. Evaluate returned answers
against the reference with version labels hidden and check differences
against original messages. Require the requested result even when a
partial response lists the operands. Count contradictory conclusions
as failures. This is a single review, not independent human grading.
No capped answer was silently skipped. Elapsed reader time includes the
local HTTP request and generation. A timing estimate for the full query
adds separately measured preparation to that request.

For efficiency, cache exact prompt pairs per run and verify every result
against its input after generation. The first interval run stopped on a
capped response. Preserving that response and reporting the cap allowed
a restart from cache. One earlier request was superseded after a grammar
fix. A launcher exit race was handled by checking the recorded process
IDs and listener after shutdown. Replays ran offline.

## Attribution and routing validation

AtomicChat lazy 32K, temperature zero, seed 44, thinking off, no compression.
Two separate sets of 20 supported facts and 20 switched names, each using
all ten familiar conversations. Neither panel overlaps the seed-7 sample,
archive or screens. Answers were reviewed against sources with arm labels
hidden by the runner. This was a single assistant review. Corrected premises
count and unfinished responses fail. Paired 95% intervals resample 20 pairs.
They do not account for conversation clustering or repeated development.

| Separate panels | Correct | Supported | Switched | Wins/losses | Gain (95% interval) | Median input tokens | Median seconds |
|---|---|---|---|---|---|---|---|
| Named speaker | 30 → 36 | 20 → 18 | 10 → 18 | 8/2 | +15 pp (2.5 to 27.5) | 2,044.5 → 1,312.5 | 3.00 → 1.79 |
| Adaptive | 27 → 35 | 20 → 20 | 7 → 15 | 8/0 | +20 pp (10 to 30) | 2,079.5 → 1,756 | 6.36 → 5.59 |

Compare only within rows. Time includes retrieval, preparation and local
requests, excluding startup and review. All answers finished without hitting
the cap. The named reader missed a clipboard use and dessert ingredients.
Both answers about Deborah's new routine credited jogging from D7:18
despite a conflicting reference. Using that reference instead subtracts
one from both named-reader scores. Explicitly naming the correct person
was credited even when the response only implied the correction.

The first adaptive screen scored 9/10 against 10/10. Grouping by speaker
restored 10/10. On the separate 40, all eight corrections were wrong-name
questions, including who swam during knee recovery and who walked Buddy.
All five remaining errors were on unchanged prompts. For 28 changed prompts
the median estimate was 6.59 → 5.51 seconds. Reusing the first timing for
both arms on 12 identical prompts gives 6.82 → 6.06 seconds overall.
Median additional preparation was 0.65 ms. Complete evidence held at
38/40. The earlier named reader had 39/40 on its own panel.

Across all 1,536 offline questions, any/all evidence fell from 1,466/1,303
to 1,458/1,285. Two invalid evidence IDs were ignored as before. No overall
answer score was measured. Do not extrapolate to ordinary traffic.

After inspection, a separate 24-request pilot regrouped the full selected
messages on all 12 unchanged questions. It added a reminder to check the
exact action, date and requested items. Results moved from 7 to 10 correct,
fixing four false premises but losing Tim's piano duration. Median request
time was 8.31 → 7.42 seconds. This unblinded development check reuses cases
and is excluded from validation. The broader rule remains experimental.

## Same-input Claude comparison

Reused the 40 adaptive milestone inputs and AtomicChat answers above.
Each Claude 5.6 model received the same system text, question and selected
messages in an isolated Claude Code 2.1.346 print invocation at low effort.
Tools and session persistence were disabled. Model IDs and finish status
were checked for every response. Desktop attempts were excluded. The runner
cached verified results and stopped on incomplete pairs. This required 80
subscription requests and no additional model judging. The single reviewer
saw randomized response order but knew the earlier results.

| Reader | Valid | Switched | Total | Median elapsed |
|---|---:|---:|---:|---:|
| AtomicChat | 20/20 | 15/20 | 35/40 | 5.59 s |
| Sonnet 5.6 | 20/20 | 19/20 | 39/40 | 1.79 s |
| Opus 5.6 | 20/20 | 19/20 | 39/40 | 1.82 s |

Both corrected team growth, piano duration, tournament organizer and
game attribution. Four wins, no losses each. Paired bootstrap over 20
pairs gives +2.5 to +20 percentage points at 95%. Exact two-sided
McNemar p = 0.125. The only shared miss is ambiguous. Joanna says she
watched Little Women too, but only Nate specifies recency. Accepting
the title adds one to all three totals. These are targeted scores.
The 300-question DeepSeek development run used different inputs and grading.

Elapsed estimates include saved retrieval/preparation plus local request
or fresh CLI process wall time. Different dates, caching, network, CLI
overhead and decoding settings limit speed comparisons. The CLI reports
additional input tokens beyond the supplied text. These are not isolated
inference times. For future comparisons freeze prompts first and cache by
model, flags and input digest to avoid repeated generation and UI work.

## Synapse adaptive with Sonnet 5.6 on the 300-question sample

Used the LoCoMo-10 dataset above and the same sample_questions(data, 300)
selection as the historical DeepSeek reasoning run. The seed-7 sample
includes two entries for Jolene's favorite books (145 and 264, both
correct). Keeping only the first gives 256/299. This is a development set.

Synapse adaptive with compression disabled selected 113 questions for
speaker grouping. Each question used a fresh Sonnet 5.6 invocation at low
effort with tools disabled through the Claude Pro CLI. All 300 returned
one completed answer, with no tool use or skips. The assessor compared
answers to the references, accepting equivalent wording and calendar
periods, checking disputed examples against transcripts and requiring
complete lists unless the question asked for examples. This was a single
assistant review. The previous run used DeepSeek Flash as its own judge
and different evidence. The two columns do not isolate model quality.

| Task | Synapse + Sonnet | Earlier reasoning + DeepSeek |
|---|---:|---:|
| Multi-hop | 39/55 | 44/55 |
| Temporal | 52/63 | 56/63 |
| Open-domain | 13/18 | 14/18 |
| Single-hop | 153/164 | 159/164 |
| Overall | 257/300 (85.67%) | 273/300 (91.00%) |

A separate source adjustment gives 259/300 (86.33%). Row 92 uses the
game date of December 8, not the December 11 report date. On row 152
John reports the injury and Tim expresses concern. Sonnet correctly
challenged the premise. Even accepting all 11 flagged borderline misses
would yield 268/300. The 95% threshold requires 285 correct.

Of the 43 reference misses, 24 had incomplete labeled evidence and 19
had all labeled IDs. Two dataset IDs could not be resolved. Label coverage
does not establish causality. Median search took 1.07 ms and preparation
including search took 1.61 ms. Median elapsed time including CLI startup
and preparation was 1.79 seconds. Sequential generation took 608 seconds.

To reduce repeat work, cache by dataset row identity, prompt, source IDs,
model and settings. Question text alone collides on the repeated entry.
Verify every checkpoint before grading. The export keeps reference and
adjusted decisions separate. No extra model judging calls were used.

## Local Qwen3.5 4B reader selection

Exploratory Windows Vulkan test on an RX 9060 XT. No reader defaults
changed. The 80 questions combine 20 supported and 20 switched-name
questions from the adaptive milestone with 40 previously used LoCoMo
questions (seed 220, category counts 7/9/2/22). Identical frozen Synapse
inputs, no evidence compression, temperature zero, thinking off, one
request at a time. Manual semantic review with model identities visible.
Incomplete lists, unsupported attribution and unfinished reasoning failed.
Ambiguous references include the film, parade and injury questions.
These are regression counts, not full LoCoMo accuracy.

| Reader | Speaker /40 | Mixed /40 | Median response | p95 | Decode tok/s | Dedicated MiB |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5 4B Q5_K_M | 30 | 27 | 794 ms | 1118 ms | 77.0 | 3472 |
| Qwen3.5 4B Q4_0 MTP | 32 | 27 | 776 ms | 1102 ms | 128.6 | 3168 |
| AtomicChat Qwen4 35B IQ2_XS | 33 | 29 | 5980 ms | 9481 ms | 27.9 | 9148 |

Timing includes warm local HTTP requests with prompt caching disabled.
Decode is the median of five fixed 40-token generations. No capped or
empty answers in the 240 primary responses. Dedicated memory is the
largest of nine samples. The 35B used 4181 MiB shared GPU memory under
desktop pressure with its 32K launcher. Both 4B runs used 8K.
Retest on an idle machine before generalizing the speed ratio.

Across 29 tuning runs including repeats, three MTP drafts with backend
sampling reached 134.8 tok/s at selection and 113.9 over five longer
128-token generations. Four concurrent streams delivered 164 combined
tok/s during decoding but took 66.7 s for 80 short questions versus
62.6 s summed single-request time. Seven responses changed, one more
correct. Keep one slot for short answers. The shorter prompt reduced
median latency to 687 ms but introduced attribution errors. On another
40 questions from the same 300 it lost five previously correct temporal
answers. One original answer hit the cap. Neither prompt rewrite adopted.

For repeat tests, use stored responses keyed by the exact input and
validate their digests before comparing changed text. The scratch export
checks matching prompts, grade consistency and CSV round trips. Missing
grades and incomplete checkpoints failed validation as intended. Separate
fixed decode, long streams and short-answer replay early, since selecting
on aggregate throughput alone led to a slower configuration.
