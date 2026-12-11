# HybridFrame Video Demo

`hybridframe-demo.mp4` — a 56-second general overview of HybridFrame:
one DataFrame API over pandas ergonomics, parallel Rust kernels, and
DuckDB scale. Deliberately not version-specific; it describes the
product, not a release.

## Direction & storyboard

Warm editorial slide-film (bone paper, ink smudge type in Georgia serif,
clay/olive/brass accents, film grain + vignette, cross-dissolves) —
intentionally unlike the dark-navy/neon-gradient template look.

| # | Scene | Beat |
|---|---|---|
| 1 | Hook (dark) | Typewriter frustration — "…still waiting on one thread." — resolves into the serif title on a slow zoom |
| 2 | Problem | Single-thread bars tick by; DuckDB setup friction listed with ✗ marks |
| 3 | Architecture | Diagram draws itself: your code → selector → Rust kernels / DuckDB / pandas |
| 4 | Everyday ops | Code types itself in a terminal window; result bars grow |
| 5 | File I/O | ".parquet, written in Rust" — codec/type chips pop in, writing progress completes, dual-reader checks |
| 6 | Interlude (dark) | "Fast is easy. Parity is the work." held on a slow zoom — the emotional beat |
| 7 | Performance | Animated bar races with counting milliseconds (indicative local medians) |
| 8 | CTA | `pip install hybrid-frame` types in; end card settles |

## Re-render

Requirements: Python 3 with Pillow + numpy, and `ffmpeg` on PATH
(macOS: `brew install ffmpeg`).

```bash
python3 video/render_video.py
# or
./video/render.sh
```

The renderer draws every frame with PIL (1920×1080 @ 24fps, eased motion,
grain/vignette post), pipes raw frames to ffmpeg (libx264, CRF 23,
yuv420p, silent AAC track, faststart) and writes
`video/hybridframe-demo.mp4`. Scene timings and copy live in the
`SCENES` table / scene functions at the top of `render_video.py` —
edit text there and re-run.

Narration: `python3 video/add_voice.py` regenerates the EmmaNeural
(Edge TTS) narration — per-scene lines tempo-fitted and hard-trimmed
to their slots, per-segment loudnorm with fades, final loudnorm +
limiter — and muxes it into the MP4. Requires `edge-tts` on PATH
(`pip install edge-tts`); falls back to the best macOS system voice
when unavailable. Re-render the silent cut first, then re-run it.

QA: extract frames and look at them before shipping —

```bash
ffmpeg -ss 26 -i video/hybridframe-demo.mp4 -frames:v 1 frame.jpg
```
