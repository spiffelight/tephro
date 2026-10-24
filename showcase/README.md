# Mneme showcase video

`mneme-showcase.mp4`: 1920x1080, 30 fps, no audio. The current source is 3 min 15 s; the MP4 on disk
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

The top-left label names the scene, e.g. "Scene 6 / 12: Search latency vs competitors (1:09.7–1:29.5)",
so feedback can say "scene 6: make the bars bigger". The list on the right jumps to a scene on click;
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
one scene, change its `F`. The current source runs 3:15:

| # | Time | Scene |
|---|---|---|
| 1 | 0:00–0:09 | Hook: the companion forgets the user and invents a brother; "Mneme fixes that." |
| 2 | 0:09–0:23 | Speed: the mascot zips through THE GALAXY (vector space, keyword threads, time axis) of 100,000 memories; "Finds the right memory in 3.6 ms", ≈ 25 searches in one blink; 4.8 ms / 0.85 ms in small print |
| 3 | 0:23–0:37 | Live test: a regular LLM searching on its own (mostly misses) → Mneme's memory block slides in → one gauge: grey 42%, cyan fills to 75–80%, red slice "wrong memory: only 2–7%" |
| 4 | 0:37–0:51 | "8× less reading. No accuracy lost.": Mneme vs whole chat (21,183 → 2,572 words, 78.3% → 79.7%) next to Mem0 vs full context from the Mem0 paper (26,031 → 1,764, 72.9% → 66.9%) |
| 5 | 0:51–1:10 | % right first (whole chat, then the seven published systems), then their reading, then our % right, then our reading (mascot streak to 2,572 ≈ 8× and 639 ≈ 33×) |
| 6 | 1:10–1:30 | Latency: the camera follows LangMem's bar out to 59.8 s, zooms out to show Zep 632 ms and Mem0 200 ms, settles on 0–700 ms, dives ×700 to Mneme 0.28 ms; "UNDER 1 ms", 4.8 ms at 100k, ≈ 700× ticker |
| 7 | 1:30–1:42 | Accuracy vs each setup's own whole-chat baseline, with a "measurement range (±4.6 pts)" band |
| 8 | 1:42–2:13 | Faster every release: text → point in the galaxy (44 ms → µs); opening 50,000 notes (scrolling file tree, 4.6 s → 1.6 s, then lightning searches); outside edits (135 → 6 ms, delete ~1 ms); growing memory (our bars, then the camera pans up to the competitors' height); double-checks (interim, see mockups dc-*) |
| 9 | 2:13–2:40 | Trust, five frames in the galaxy: a wave of searches finds "none"; a correction replaces the old fact (95%); forget (targets marked red and removed, "3 memories deleted in about 6 ms"); a slow trip to one dot that opens `anna.md`; runs on your PC |
| 10 | 2:40–2:51 | What it takes to run (interim, see mockups fp-*): LLM API key, embedding API key (Mem0), vector or graph database, LLM calls vs. one package |
| 11 | 2:51–3:00 | "Two lines. That's the integration." |
| 12 | 3:00–3:15 | Ending: starts on the mascot and title, zooms out to reveal THE galaxy as a map, "What was that memory thing called?", a precise path back to Mneme, the title pops up again; tagline, `CTA_LINE`, sources, wink |

`CTA_LINE` (top of the script) sets the end card's call-to-action line. Default: "MIT licensed · Runs on your PC".

## Mockups

`mockups/<item>-<variation>-<n>.png` are stills of variations for the owner to choose from. Open any
of them live with `mneme-showcase.html?mock=<id>` (for example `?mock=dc-a`; it loops 5 s).

- `dc-a/b/c`: scene 8 "double-checks" as false alarms vs real alarms, vanishing pop-ups, or a signal-vs-noise equalizer.
- `sf-a/b/c`: a new "superseded facts" scene as a was → now link, a timeline stack, or a search path that skips the old fact.
- `fp-a/b/c`: an honest "what it takes to run" as a setup checklist, a what-has-to-be-running diagram, or the hops to save one memory.

## Numbers and sources

All Mneme numbers come from the project's own measurements, as supplied for this video. Competitor
figures: Mem0 paper (arxiv.org/abs/2504.19413) and the Zep blog post "Is Mem0 Really SOTA in Agent
Memory?" (blog.getzep.com). Search latencies are hosted services as published (network and embedding
API included); Mneme runs in-process on a PC. The accuracy comparison shows each setup against its
own whole-chat baseline. Setup requirements for Mem0 and Graphiti are from their open-source
documentation as supplied for this video.

The example memories (Sam, Anna, Oslo, Nova) are made up. The mascot is an original design: a glowing
hypercube (two nested node-and-edge cubes) with a visor face and one orbiting node.
