# Mneme showcase video

`mneme-showcase.mp4`: 1920x1080, 30 fps, about 2 min 14 s, no audio.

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

The top-left label names the scene, e.g. "Scene 7 / 12: Competitors: search latency (1:09.5–1:22.0)",
so feedback can say "scene 7: make the bars bigger". The list on the right jumps to a scene on click;
the bar at the bottom is a scrubber with numbered scene markers. Scenes cross-fade for 0.5 s, so the
first half second of a scene still shows the end of the previous one. Add `&t=70` to the URL to open
at 70 s.

## Re-render

Needs Node 18+, ffmpeg on PATH, and Chrome or Edge installed.

```
cd showcase
npm install                      # puppeteer-core only; it uses your installed Chrome
node render.mjs                  # -> mneme-showcase.mp4 (about 10 min)
node render.mjs --fps 60 --out mneme-60fps.mp4
node render.mjs --from 69 --to 82 --out clip.mp4        # one section
node render.mjs --stills 20,52,75 --dir frames          # PNG stills to check a layout
```

Set `CHROME_PATH` or pass `--chrome <path>` if Chrome is somewhere else.

## Scenes (start times; edit `S` at the top of the script to retime)

| Time | Scene |
|---|---|
| 0:00 | Hook: companion forgets the user and invents a brother; "Mneme fixes that." |
| 0:09 | Speed: mascot zips through a 3-layer index (vector space, keyword threads, time axis) of 100,000 memories; 3.6 ms p50, 4.8 ms p95, 0.85 ms write |
| 0:22 | LoCoMo accuracy (79.7 / 78.3 / 78.0 / BM25 77.3%), top-20 note (81.0% at 5,087 tokens), retrieval top-10 89.2% vs 86.2%, 0.18 ms |
| 0:33 | Tokens per question: 21,183 vs 2,572 (8x fewer) vs 639 (33x fewer) |
| 0:44.5 | Before/after gains from Mneme's development history (six tiles) |
| 0:58 | Live companion test: 42% vs 75-80%, wrong memory 2-7% |
| 1:09.5 | Competitors: search latency, log scale (LangMem, full context, Zep, Mem0, Mneme) |
| 1:22 | Competitors: accuracy relative to each setup's own full-conversation baseline |
| 1:32.5 | Footprint: Mneme vs Mem0 / Zep; tokens per question |
| 1:41 | Trust: "none", corrections (95%), forget (10 places, ~2 ms), Markdown, 100% local, 1.6 s reopen, 62 tests |
| 1:55 | Two calls per turn: `mem.context(...)` and `mem.after_turn(...)` |
| 2:04 | Title card: "Mneme. Memory your companion can trust. Local. Instant." with sources line |

## Numbers and sources

All Mneme numbers come from the project's own measurements, as supplied for this video. Competitor
figures: Mem0 paper (arxiv.org/abs/2504.19413) and the Zep blog post "Is Mem0 Really SOTA in Agent
Memory?" (blog.getzep.com). They are hosted services measured as published (network and embedding
API included); Mneme runs in-process on a PC. The accuracy comparison shows each setup against its
own full-conversation baseline, because reader and judge models differ between papers. Both caveats
are on screen as footnotes.

The example memories (Sam, Anna, Oslo, Nova) are made up. The mascot is an original design: a glowing
hypercube (two nested node-and-edge cubes) with a visor face and one orbiting node.
