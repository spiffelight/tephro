# Mneme showcase video

`mneme-showcase.mp4`: 1920x1080, 30 fps, no audio. The current source is 3 min 43 s; the MP4 on disk
is from the earlier 2 min 14 s cut until it is re-rendered.

## Files

- `mneme-showcase.html`: the whole animation (canvas 2D, no external libraries). Its timeline is fixed:
  `renderFrame(t)` draws time `t` in seconds. Open it in a browser to preview it in real time.
  Add `?t=70` to the URL to start at 70 s, `?mock=<id>` to view a mockup.
- `review.html`: opens the same file in review mode (see below).
- `render.mjs`: steps the timeline frame by frame in headless Chrome (puppeteer-core) and pipes
  PNG frames to ffmpeg (H.264, CRF 16, yuv420p).
- `mockups/`: stills of design variations for the owner to choose from (see below).

## Review mode

Double-click `review.html` (it opens `mneme-showcase.html?review=1`; no server needed). It plays the
same timeline as the MP4 with controls on top:

| Key | Action |
|---|---|
| Space | play / pause (when held at a scene end, continues into the next scene) |
| → / ← | next / previous scene (← restarts the current scene if you are more than 1 s into it) |
| Home | restart from the beginning |
| 1 / 2 / 3 | speed 0.25× / 0.5× / 1× |
| S | "Stop at scene end" (on by default): hold on the last frame of each scene until → |
| L | loop the current scene |
| H | hide or show all controls for a clean frame |

The top-left label names the scene, e.g. "Scene 5 / 11 · Search latency vs competitors (0:55.9–1:15.9)",
so feedback can say "scene 5: make the bars bigger". The six "How it works" beats are separate entries
(7.1–7.6), so stop-at-scene-end holds after each idea. The list on the right jumps to a scene on click;
the bar at the bottom is a scrubber with numbered scene markers. Scenes cross-fade for 0.5 s, so the
first half second of a scene still shows the end of the previous one. Add `&t=70` to the URL to open
at 70 s.

## Re-render

Needs Node 18+, ffmpeg on PATH, and Chrome or Edge installed.

```
cd showcase
npm install                      # puppeteer-core only; it uses your installed Chrome
node render.mjs                  # -> mneme-showcase.mp4 (about 20-25 min)
node render.mjs --fps 60 --out mneme-60fps.mp4
node render.mjs --from 69 --to 82 --out clip.mp4        # one section
node render.mjs --stills 20,52,75 --dir frames          # PNG stills to check a layout
node render.mjs --query mock=dc-a --stills 1,3.5 --dir mockups --prefix dc-a   # mockup stills
```

Set `CHROME_PATH` or pass `--chrome <path>` if Chrome is somewhere else.

## Scenes and pacing

Each scene is authored on its own clock (`DS`, seconds) and played `F` times slower; both tables are
at the top of the script, and the start times (`S`) are computed from them. To slow down or speed up
one scene, change its `F`. The current source runs 3:43.

Every comparison shows "The norm" first (grey, amber for competitors, red for error rates), then drops a
copy of its bar into the "Mneme" row and morphs it to our value (`normBar` in the script). Comparison
numbers still being measured are constants at the top of the script: `MEM0_LOCAL_SEARCH_MS` (103,
provisional), `MEM0_ADD_S` (4.6 s per save, provisional), `MEM0_SAME_SETUP_ACC` and
`MEM0_SAME_SETUP_TOKENS` (0 shows "pending" on screen).

| # | Time | Scene | The norm used |
|---|---|---|---|
| 1 | 0:00–0:09 | Hook: the companion forgets the user and invents a brother; "Mneme fixes that." | none |
| 2 | 0:09–0:25 | Speed: the mascot zips through THE GALAXY; "Finds the right memory in 3.6 ms" across 100,000 memories; then the norm's 103 ms bar shrinks to Mneme's 0.18 ms (≈ 570×) | Mem0 run locally on this PC (`MEM0_LOCAL_SEARCH_MS`) |
| 3 | 0:25–0:40 | Live test: a regular LLM searching on its own → Mneme's memory block → red "missed" bar 58% shrinks to 20–25%; right memory 42% → 75–80% | regular LLM searching on its own |
| 4 | 0:40–0:56 | Same answers, 8× less reading (our run): reading 21,183 → 2,572 / 639; wrong answers 21.7% → 20.3% (top 10) / 19.0% (top 20); Mem0 same-setup rows show "pending" | reading the whole chat; Mem0 same setup (pending) |
| 5 | 0:56–1:16 | Latency: camera follows LangMem to 59.8 s, zooms out (Zep 632 ms, Mem0 200 ms, Mem0 on this PC 103 ms), the norm's bar drops into Mneme's row and shrinks, dive ×700 to 0.18 ms; "UNDER 1 ms", 3.6 ms at 100k, ≈ 570× ticker | Mem0 on this PC; hosted figures as published |
| 6 | 1:16–1:27 | Wrong answers, each setup vs its own whole chat: dashed red norm bar, then the memory bar morphs (Zep 27.10 → 24.86, Mem0 graph → 31.56, Mem0 → 33.12, Mneme 21.7 → 20.3 / 19.0) | each setup's own whole-chat run (published) |
| 7 | 1:27–2:42 | **How it works**, six beats; each is a title card with one plain sentence, an explanation visual, then the result (technical name in small print): | |
| 7.1 | 1:27–1:37 | Coordinates: a sentence splits into words, each picks up its vector, they average into one point that flies into the galaxy. Result 44 ms → µs | a transformer model |
| 7.2 | 1:37–1:48 | Three ways to find: cyan (meaning), violet (exact words), magenta (names and dates) lanes converge on one memory. Result: right part of the chat in the top 10, 86.2% → 89.2% | keyword search |
| 7.3 | 1:48–2:00 | Compression: 32-bit points squeeze to 8-bit and pack tighter, "4× smaller". Result: search time at 10k–100k with the pan up to competitors' height | hosted search, published p95 |
| 7.4 | 2:00–2:09 | Saying "none": candidate bars compete with a NONE bar; one case where a memory wins, one where NONE wins ("I don't remember that"). No graph (the misses result is in scene 3) | none |
| 7.5 | 2:09–2:22 | One log (MFT): 50,000 file icons collapse into one log strip read in a single sweep. Results: startup 4.6 s → 1.6 s, edits 135 → 6 ms, delete ~1 ms | earlier Mneme |
| 7.6 | 2:22–2:42 | Saving a memory: do I already know this? Mem0's LLM decides new / update / duplicate (spinner, clock to `MEM0_ADD_S` = 4.6 s per save plus an API call); that bar shrinks to Mneme's ≈ 7 ms incl. the write to disk ("≈ 650× faster per save, no API call"; Mem0 can also merge and rewrite, Mneme flags look-alikes and lets your model decide). Then how Mneme checks locally (subtract the average note), then 109 → 36 false alarms and corrections 90% → 95% | Mem0 run on this PC; plain similarity check |
| 8 | 2:42–3:07 | Trust: "none"; superseded facts on the time axis (past "Bergen" → present "Oslo", answer pops; 95% caught); forget (3 memories, ~6 ms); `anna.md`; runs on your PC | none (no honest baseline) |
| 9 | 3:07–3:19 | What it takes to run: one checklist morphing Mem0 (4 items) → Zep/Graphiti (2) → Mneme (1, DONE) | open-source setups as documented |
| 10 | 3:19–3:28 | "Two lines. That's the integration." | none |
| 11 | 3:28–3:43 | Ending: zoom out from Mneme to THE galaxy, "What was that memory thing called?", path back, title, `CTA_LINE`, wink | none |

The published seven-system table from earlier rounds was dropped; scenes 4 and 6 cover the comparison.

`CTA_LINE` (top of the script) sets the end card's call-to-action line. Default: "MIT licensed · Runs on your PC".

## Mockups

`mockups/<item>-<variation>-<n>.png` are stills of variations for the owner to choose from. Open any
of them live with `mneme-showcase.html?mock=<id>` (for example `?mock=dc-a`; it loops 5 s).

- `dc-a/b/c`: scene 8 "double-checks" as false alarms vs real alarms, vanishing pop-ups, or a signal-vs-noise equalizer.
- `sf-a/b/c`: a new "superseded facts" scene as a was → now link, a timeline stack, or a search path that skips the old fact.
- `fp-a/b/c`: an honest "what it takes to run" as a setup checklist, a what-has-to-be-running diagram, or the hops to save one memory.

Applied in the main cut: dc-a as a side-by-side norm vs Mneme (scene 8), sf-b's timeline with sf-c's
search logic (scene 9, frame 2), and fp-a as a single 4 → 2 → 1 checklist morph (scene 10).

## Numbers and sources

All Mneme numbers come from the project's own measurements, as supplied for this video. Competitor
figures: Mem0 paper (arxiv.org/abs/2504.19413) and the Zep blog post "Is Mem0 Really SOTA in Agent
Memory?" (blog.getzep.com). Search latencies are hosted services as published (network and embedding
API included); Mneme runs in-process on a PC. The accuracy comparison shows each setup against its
own whole-chat baseline. Setup requirements for Mem0 and Graphiti are from their open-source
documentation as supplied for this video.

The example memories (Sam, Anna, Oslo, Nova) are made up. The mascot is an original design: a glowing
hypercube (two nested node-and-edge cubes) with a visor face and one orbiting node.
