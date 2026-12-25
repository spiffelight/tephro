# Synapse reader research

Keep the general reader as the default. Choose a specialized reader only
when its tradeoff fits the caller. [Reproduce the measurements](BENCHMARKS.md)
or inspect [past results](READER-RESULTS.md).

## Current questions

1. Can attribution checks retain the supporting turns for valid questions?
   Compare supported and switched-name accuracy separately.
2. Can time reasoning reduce model work while preserving complete evidence?
   Measure total query time alongside prompt preparation and model tokens.
3. Before changing defaults, test on new conversations and the actual mix
   of valid and false premises. The balanced panel cannot estimate that mix.

## Optional timeline reader

Use `ConversationReader(rows, timeline=True)` for a chronological conversation
with one access scope. Each row is an ID, ISO day, speaker and text. Supply
only messages the caller may see, including any date cutoff. Rebuild on
permission or content changes. Every row may be used, even outside the ranks.

`prepare(question, ranked_ids)` returns chronological IDs and two prompts.
It caches relative calendar hints. For English “When did <speaker> …”
questions it can highlight up to four reports by a single-token speaker
name, including nearby time references. The short previews may omit
qualifiers. Verify them against the complete selected messages below.
Compression stays off. The baseline remains the default.

`resolve_date(question)` separately returns a literal first-person report
with its source IDs or None. It requires a supported verb, matching object
and one calendar value. It preserves month or year precision. It declines
recognized conflicts, future dates and speakers with partially indexed
messages over 512 characters. It cannot reliably detect paraphrases,
indirect corrections or disputes by other speakers. Treat this as a
sourced candidate. Never infer an event date solely from the posting date.

## Checking who did what


Use `reader.prepare_person(question, ranked_ids, person="Sam")` for questions
about a named participant in a two-person conversation when attributing
someone else's experience to them would be costly. The caller supplies
the name as it appears in the question. Use the normal `prepare` method
for general questions, lists, and broader context. The default never switches automatically. The new method adds no index or model call.

Construct the reader with only authorized messages through the permitted
cutoff. The method inspects up to 48 distinct known ranked IDs. It groups
six messages from other people and fourteen from the named person at
most. It keeps whole messages, adds calendar hints and returns source
IDs in prompt order. Those IDs identify the input, not a guarantee of
support. A missing statement does not prove that an event never happened.


## Evaluation maintenance

The earlier trials copied and modified temporary runners, so a change to
one panel could leave another with the wrong sample size or scoring
logic. The shared runner now owns selection, checkpoints and paired
reporting. The archive checks prompt identity without spending GPU time.
The small CI suite tests failure paths before a development run.

## Optional adaptive reader

Call `prepare_adaptive(question, ranked_ids)` for a mix of personal
facts and general questions in a two-person conversation. Pass only rows in
the caller's scope and cutoff. Rebuild after access changes. The return
value contains IDs in prompt order, system text and user text. Only one
model call is needed. The ordinary prepare method is unchanged.

For eligible single-person English questions, look for first-person clauses
that share a topic word. Keep the top 20 messages, then matching messages
and explicit corrections through rank 32. Group by speaker in chronological
order within each group. Ask the reader to check ownership, action and object,
with extra cues for possible disputes or competing claims. These are hints.
Only the reader decides whether the evidence is sufficient. Pronouns,
sarcasm and corrections without explicit markers can still fool it.

Use prepare when preserving the complete baseline evidence is important.
Dates, collections and broad questions generally follow that path. On the
full offline set, adaptive routed 642 of 1,536 questions and lost complete
evidence on 18. Keep it opt-in. Test preserving more replies before expanding
the route. See [measurements](READER-RESULTS.md).

### Evaluation efficiency

The initial chronological screen lost one answer. A short screen caught
it before the 80-request validation. The runner now reports changed prompts
separately because repeated identical prompts sometimes completed in under
a second on a warm server. Offline reports warn when adaptive selection
loses labeled sources. Use the same frozen inputs for both checks.

## Optional Reasoning reader

Call reader.prepare_reasoning(question, ranked_ids) with authorized ranked
turn IDs. The result gives chronological IDs, system text and user text.
It shares the Reflex answer guide, preserves whole messages and annotates
relative dates. The default asks the reader to acknowledge missing evidence.
The benchmark explicitly enables allow_guess for supported estimates.
The reader accepts up to 128 distinct messages. Passing chunks=128 to
cortex_context alone disables automatic expansion and the native search
then caps results at 50. Explicit expand_evidence can raise that ceiling
to 96 on eligible routes. Check actual returned counts before any trial.

The Synapse offline preparation returned 46 to 50 messages per question,
covering every labeled ID on 265/300. No live Synapse Reasoning answers
were generated. Two dataset IDs were unresolved.

The Reflex Reasoning pilot with Sonnet 5.6 stopped at the subscription
limit after 82 verified answers. The first 55 multi-hop and 27 temporal
questions scored 46 and 24 correct versus 39 and 22 with the prior
Synapse Adaptive run. The same reviewer assessed both. There were no
open-domain or single-hop cases. Never extrapolate this prefix to 300.
Session usage rose from 56 to 100 percent, weekly from 48 to 51 percent.
Per-question checkpoints preserve completed answers. Use cached outputs
and offline coverage for development. No automatic resume or reset.
