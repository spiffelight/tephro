# Mneme showcase video

`mneme-showcase.mp4`: 1920x1080, 30 fps, no audio. The current source is 2 min 30 s; the MP4 on disk
is from the earlier 2 min 14 s cut until it is re-rendered.

## Files

- `mneme-showcase.html`: the whole animation (canvas 2D, no external libraries). Its timeline is fixed:
  `renderFrame(t)` draws time `t` in seconds. Open it in a browser to preview it in real time.
  Add `?t=70` to the URL to start at 70 s.
- `review.html`: opens the same file in review mode (see below).
- `render.mjs`: steps the timeline frame by frame in headless Chrome (puppeteer-core) and pipes
  PNG frames to ffmpeg (H.264, CRF 16, yuv420p).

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

The top-left label names the scene, e.g. "Scene 6 / 12: Search latency vs competitors (1:00.0–1:14.0)",
so feedback can say "scene 6: make the bars bigger". The list on the right jumps to a scene on click;
the bar at the bottom is a scrubber with numbered scene markers. Scenes cross-fade for 0.5 s, so the
first half second of a scene still shows the end of the previous one. Add `&t=70` to the URL to open
at 70 s.

## Re-render

Needs Node 18+, ffmpeg on PATH, and Chrome or Edge installed.

```
cd showcase
npm install                      # puppeteer-core only; it uses your installed Chrome
node render.mjs                  # -> mneme-showcase.mp4 (about 15-20 min)
node render.mjs --fps 60 --out mneme-60fps.mp4
node render.mjs --from 69 --to 82 --out clip.mp4        # one section
node render.mjs --stills 20,52,75 --dir frames          # PNG stills to check a layout
```

Set `CHROME_PATH` or pass `--chrome <path>` if Chrome is somewhere else.

## Scenes (start times; edit `S` at the top of the script to retime)

The source was revised after the first MP4 render, so `mneme-showcase.mp4` is the old 2:14 cut until
it is re-rendered. The current source runs 2:30:

| # | Time | Scene |
|---|---|---|
| 1 | 0:00–0:09 | Hook: the companion forgets the user and invents a brother; "Mneme fixes that." |
| 2 | 0:09–0:21 | Speed: the mascot zips through a 3-layer index of 100,000 memories; "Finds the right memory in 3.6 ms", ≈ 25 searches in one blink; 4.8 ms / 0.85 ms in small print |
| 3 | 0:21–0:35 | Live companion test: the model searching on its own (mostly misses) → Mneme's memory block slides in → rings 42% vs 75–80% → 2–7 of 100 turns with a wrong memory |
| 4 | 0:35–0:46 | Accuracy: grey "Read the whole chat" 78.3% + dashed level, Mneme 79.7% grows past it; then "finds the right part" 86.2% vs 89.2% (+3 pts); then "in 0.18 ms" |
| 5 | 0:46–1:00 | Reading per question: our three rows plus seven published competitor rows (Mem0 paper, Table 2), each with an accuracy chip; the mascot streak shrinks Mneme to 2,572 (≈8×) and 639 (≈33×) |
| 6 | 1:00–1:14 | Search latency: linear 0–700 ms (Zep 632, Mem0 200, LangMem 59.8 s off-chart), zoom ×700 into the zero line, Mneme 0.28 ms, "UNDER 1 ms" stamp, 4.8 ms at 100k, ≈700× ticker |
| 7 | 1:14–1:24 | Accuracy vs own whole-chat baseline: ±4.6 pt noise band; Mneme top 10 +1.4, top 20 +2.7; Zep +2.2; Mem0 graph −4.5; Mem0 −6.0 |
| 8 | 1:24–1:41 | Faster every release, five beats: text → vector (44 ms → µs); opening 50,000 notes (4.6 s → 1.6 s; first index ~22 s once); outside edits (135 ms → 6 ms, delete ~1 ms); search as memory grows (0.66 / 0.96 / 1.7 / 3.6 ms vs competitor p95 arrows); double-checks 109 → 36 of 122, corrections 90% → 95% |
| 9 | 1:41–2:01 | Trust, five frames of 4 s: says "none"; correction replaces the old fact (95%); forget with the villain mascot (10 places, ~2 ms); plain text files (`anna.md`); runs on your PC (loads 50,000 notes in 1.6 s) |
| 10 | 2:01–2:09 | Footprint: a hosted stack (server, database, API key, LLM calls, network) drops in and collapses; Mneme is one package |
| 11 | 2:09–2:16 | "Two lines. That's the integration.": code with everything but `mem.context(...)` and `mem.after_turn(...)` dimmed |
| 12 | 2:16–2:30 | Galaxy ending: zoom out to a galaxy of memory clusters; "What was that memory thing called?"; the path lights up, the mascot and title fly out; tagline, `CTA_LINE`, sources; mascot winks |

`CTA_LINE` (top of the script) sets the end card's call-to-action line. Default: "MIT licensed · Runs on your PC".

## Numbers and sources

All Mneme numbers come from the project's own measurements, as supplied for this video. Competitor
figures: Mem0 paper (arxiv.org/abs/2504.19413) and the Zep blog post "Is Mem0 Really SOTA in Agent
Memory?" (blog.getzep.com). They are hosted services measured as published (network and embedding
API included); Mneme runs in-process on a PC. The accuracy comparison shows each setup against its
own full-conversation baseline, because reader and judge models differ between papers. Both caveats
are on screen as footnotes.

The example memories (Sam, Anna, Oslo, Nova) are made up. The mascot is an original design: a glowing
hypercube (two nested node-and-edge cubes) with a visor face and one orbiting node.
