# Local benchmark workflow

Run from the Synapse root with this checkout's Python binding installed.
Use the same Python environment for all steps. The offline checks do not
start a server. Live comparisons use only the local AtomicChat server.
Compression stays disabled. See [past results](READER-RESULTS.md) for what
the original scores measure.

## 1. Check the code

~~~sh
python -m pytest python/tests -q -rs
python eval/benchmark.py report --archive
~~~

CI runs these checks without a dataset or GPU. The archived ledger stores
per-question decisions, timings, group IDs and digests of the prompts and
answers. It reproduces the earlier review. The original weights were not
fingerprinted. The archive cannot verify them or regenerate missing answer
text. The historical default regression is intentional. Add
~~~
python eval/benchmark.py report --archive --require-default
~~~
to confirm that a subgroup loss fails the stricter gate with exit code 2.

## 2. Run offline retrieval

~~~sh
python eval/benchmark.py offline
~~~

Place LoCoMo-10 at datasets/locomo/locomo10.json and the local embedding
files under models/potion-base-8M, or pass --dataset and --model to offline,
compare and resume. The runner checks coverage floors, all 1,536 questions,
panel uniqueness and every prompt and source ID in the historical speaker
comparison. Two unknown LoCoMo evidence IDs are reported. Missing or extra
questions, duplicate samples, lower coverage or a changed archive fail.
An intentional prompt change requires reviewing the historical diff.
Keep the original ledger for comparison.

## 3. Screen a change

Install psutil for live runs on Windows. Set ATOMICCHAT_LAUNCHER to the
absolute path of run-qwen4-iq2xs-turbo-32k.bat (or use --launcher). The
runner fingerprints both model shards, executable, launcher, decoding
settings, repository revision, source files, native extension and embedding
files. It starts the launcher hidden on loopback port 8080 and refuses
an occupied port. One GPU job at a time. Avoid competing workloads while
measuring latency.

~~~sh
python eval/benchmark.py compare --mode person
python eval/benchmark.py report --mode person
~~~

Between these commands, review .benchmarks/person/screen/review.json.
For each entry fill in correct with two booleans in displayed order,
ambiguous with a boolean and reason with the evidence for any difference.
Use the question, reference and authorized messages to decide. A valid
correction of a false premise counts. Unfinished analysis does not.
A capped answer remains in the denominator. Set ambiguous when two readings
are plausible. Review fields are validated against the original answers.
The order is randomized per question and retained across restarts.

Use --mode timeline for dates. Each mode screens ten development questions
in alternating arm order with up to 20 local calls. Both arms use the
same ranks and the same checkout. The baseline uses normal prepare,
the candidate uses prepare_person or the timeline option. Screen passage
requires no loss in overall correct answers, median input tokens or
estimated median response time. Everything under .benchmarks is local
and ignored. It includes raw public messages and model output. Keep it
out of commits. Use a fresh --out directory for each experiment.

### Recover an interrupted run

~~~sh
python eval/benchmark.py resume --mode person
~~~

Repeat the same --stage, --out, model, launcher and dataset arguments.
Only missing requests run. A mismatch fails rather than mixing checkpoints.
Each response is written atomically. Inspect server.log in the run folder
if launch fails. After a hard crash verify that the process recorded in
active.pid has exited and the benchmark server is gone before removing
that stale lock. Leave unrelated listeners alone. Normal failures and
interrupts release the lock and stop only the captured processes.

## 4. Validate a milestone

~~~sh
python eval/benchmark.py compare --mode person --stage milestone
python eval/benchmark.py report --mode person --stage milestone
~~~

Use the same output root as the reviewed screen. Review the new file in
the milestone folder before reporting. Forty separate questions use up
to 80 calls. Speaker pairs stay together. The original archived questions
and the older 300-question sample are excluded. These are fixed panels,
so repeated use is regression testing. Reserve the 300-question reader
test for a major release.

Reports show matched wins and losses, differences by question type,
coverage, truncation, and a 95% percentile bootstrap over matched pairs
or individual date questions. The milestone requires +5 percentage points,
three net corrections after discounting ambiguous wins, and no increase
in median prompt tokens or estimated median response time. The estimate
adds offline retrieval and prompt preparation to measured local requests.
It excludes ingestion, model loading and human review. Timing varies
with system load. Repeated trials and related conversations limit inference.
Use report --require-default to reject subgroup and evidence losses too.
Exit code 1 means an invalid or incomplete run. Exit code 2 means a failed
performance gate. No command changes defaults or publishes scores.

## Adaptive routing

Use --mode adaptive for compare, resume and report. Use a fresh output
root, screen first, then milestone with the same build. The adaptive panel
takes unused pairs after the six original slots per conversation, excluding
reserved questions and normalized duplicates. In round-robin order the
first 20 pairs are reserved for the milestone and the next five for the
screen. The reader receives only the question and ranks, never a target
speaker or reference. These panels have now been used. Further comparisons
on them measure regression. Inspect changed_prompts and changed_median_seconds
alongside all-case medians to check for repeated-prompt caching effects.
The panel gate cannot establish safety across the full dataset.
