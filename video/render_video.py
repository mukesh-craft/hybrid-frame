#!/usr/bin/env python3
"""HybridFrame overview video — animated editorial cut (PIL frames -> ffmpeg).

Direction: warm print-editorial style (bone paper, ink, clay, olive, brass),
Georgia serif headlines, film grain + vignette, real motion (typewriter
code, drawing diagrams, growing bars, slow zooms, cross-dissolves).
Deliberately avoids the dark-navy/neon-gradient "AI template" look.
General overview — no version-specific claims.

Storyboard (56s @24fps):
  1 HOOK        dark, typewriter frustration -> serif release, slow zoom
  2 PROBLEM     two panels: single-thread bars vs setup friction
  3 ARCHITECTURE diagram draws itself: code -> selector -> engines
  4 EVERYDAY OPS   code types itself, output bars grow
  5 PARQUET     big type, chips pop in, writing progress completes
  6 INTERLUDE   dark, italic serif held on a slow zoom (the emotional beat)
  7 PERFORMANCE animated bar races with counting milliseconds
  8 CTA         install line types in, end card settles

Usage: python3 video/render_video.py  (needs ffmpeg + Pillow)
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FPS = 24
PAPER = (243, 237, 226)
INK = (28, 25, 23)
CLAY = (180, 85, 45)
OLIVE = (107, 114, 80)
BRASS = (169, 126, 47)
TAUPE = (111, 101, 87)
ESPRESSO = (32, 25, 20)
CREAM = (243, 237, 226)
LINE = (201, 191, 171)
PANEL_DARK = (38, 31, 24)

F_SERIF = "/System/Library/Fonts/Supplemental/Georgia.ttf"
F_SERIF_I = "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"
F_SERIF_B = "/System/Library/Fonts/Supplemental/Georgia Bold.ttf"
F_SANS = "/System/Library/Fonts/Supplemental/Arial.ttf"
F_SANS_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
F_MONO = "/System/Library/Fonts/Supplemental/Andale Mono.ttf"

_fonts = {}


def font(path, size):
    key = (path, size)
    if key not in _fonts:
        try:
            _fonts[key] = ImageFont.truetype(path, size)
        except Exception:
            _fonts[key] = ImageFont.load_default(size=size)
    return _fonts[key]


def clamp01(x):
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def ease(t):
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def seg(p, a, b):
    return ease((p - a) / (b - a)) if b > a else 1.0


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def mix(bg, fg, t):
    return lerp(bg, fg, t)


def draw_spaced(d, x, y, text, fnt, fill, spacing=6):
    cx = x
    for ch in text:
        d.text((cx, y), ch, font=fnt, fill=fill)
        cx += d.textlength(ch, font=fnt) + spacing
    return cx


def text_w(d, text, fnt):
    return d.textlength(text, font=fnt)


def wrap(d, text, fnt, max_w):
    lines, cur = [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if d.textlength(trial, font=fnt) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def base_frame(dark=False):
    img = Image.new("RGB", (W, H), ESPRESSO if dark else PAPER)
    d = ImageDraw.Draw(img)
    col = (180, 168, 150) if dark else TAUPE
    d.line([(0, 92), (W, 92)], fill=(58, 48, 38) if dark else LINE, width=2)
    draw_spaced(d, 72, 34, "HYBRIDFRAME", font(F_SANS_B, 24), col, 5)
    return img, d


def progress_bar(d, gp):
    y = H - 34
    d.line([(72, y), (W - 72, y)], fill=LINE, width=3)
    x2 = 72 + (W - 144) * clamp01(gp)
    d.line([(72, y), (x2, y)], fill=CLAY, width=3)


def heading(d, x, y, kicker, lines, dark=False, size=88, accent_word=None):
    draw_spaced(d, x, y, kicker, font(F_SANS_B, 26), CLAY if not dark else (217, 164, 107), 7)
    y += 52
    main = CREAM if dark else INK
    for line in lines:
        if accent_word and accent_word in line:
            _i = line.index(accent_word)
            segs = [
                (line[:_i], False),
                (accent_word, True),
                (line[_i + len(accent_word):], False),
            ]
        else:
            segs = [(line, False)]
        cx = x
        for part, is_acc in segs:
            if part:
                fnt = font(F_SERIF_I, size) if is_acc else font(F_SERIF, size)
                fill = ((217, 164, 107) if dark else CLAY) if is_acc else main
                d.text((cx, y), part, font=fnt, fill=fill)
                cx += d.textlength(part, font=fnt)
        y += int(size * 1.18)
    return y


def bullets(d, x, y, items, dark=False, size=34, gap=16, prog=1.0, stagger=0.18):
    fnt = font(F_SANS, size)
    for i, item in enumerate(items):
        a = seg(prog, i * stagger, i * stagger + 0.35)
        if a <= 0:
            continue
        col = mix(ESPRESSO if dark else PAPER, CREAM if dark else INK, a)
        for j, line in enumerate(wrap(d, item, fnt, W - 2 * x - 70)):
            xo = x + int((1 - a) * 26)
            d.text((xo, y), ("•  " if j == 0 else "    ") + line, font=fnt, fill=col)
            y += size + 14
        y += gap
    return y


# ---------------- scenes (each returns Image at progress p) ----------------

def scene_hook(p):
    img, d = base_frame(dark=True)
    # slow zoom handled by caller via crop factor on this scene
    mono = font(F_MONO, 34)
    typed = "…still waiting on one thread."
    n = int(seg(p, 0.02, 0.38) * len(typed))
    d.text((150, 300), typed[:n], font=mono, fill=(168, 152, 130))
    if p < 0.62 and int(p * 40) % 2 == 0:
        cx = 150 + d.textlength(typed[:n], font=mono) + 4
        d.rectangle([cx, 300, cx + 16, 338], fill=(217, 164, 107))
    a = seg(p, 0.42, 0.72)
    y = 430 + int((1 - a) * 30)
    f1 = font(F_SERIF, 104)
    col1 = mix(ESPRESSO, CREAM, a)
    d.text((148, y), "Your dataframe,", font=f1, fill=col1)
    col2 = mix(ESPRESSO, (217, 164, 107), seg(p, 0.55, 0.85))
    d.text((148, y + 126), "set free.", font=font(F_SERIF_I, 104), fill=col2)
    return img


def scene_problem(p):
    img, d = base_frame()
    y = heading(d, 130, 140, "THE PROBLEM", ["Two worlds,", "one copy tax"], accent_word="copy tax")
    y += 30
    # left panel: pandas single-thread bar
    px, py, pw, ph = 130, y + 10, 760, 250
    d.rounded_rectangle([px, py, px + pw, py + ph], radius=14, outline=LINE, width=2)
    d.text((px + 30, py + 22), "pandas", font=font(F_SERIF_B, 40), fill=INK)
    d.text((px + 30, py + 78), "one core at a time", font=font(F_SANS, 27), fill=TAUPE)
    segs = 8
    bw = (pw - 60) // segs
    for i in range(segs):
        a = seg(p, 0.1 + i * 0.07, 0.22 + i * 0.07)
        x0 = px + 30 + i * bw
        col = mix(PAPER, TAUPE, a)
        d.rectangle([x0 + 3, py + 145, x0 + bw - 3, py + 185], fill=col)
    d.text((px + 30, py + 200), "…", font=font(F_SERIF, 34), fill=TAUPE)
    # right panel: DuckDB friction steps
    px2 = px + pw + 60
    pw2 = W - px2 - 130
    d.rounded_rectangle([px2, py, px2 + pw2, py + ph], radius=14, outline=LINE, width=2)
    d.text((px2 + 30, py + 22), "DuckDB", font=font(F_SERIF_B, 40), fill=INK)
    steps = ["register a connection", "write the query in SQL", "convert the result back"]
    sy = py + 92
    for i, s in enumerate(steps):
        a = seg(p, 0.15 + i * 0.18, 0.35 + i * 0.18)
        col = mix(PAPER, TAUPE, a)
        d.text((px2 + 30, sy), s, font=font(F_SANS, 29), fill=col)
        x0 = px2 + 30 + d.textlength(s, font=font(F_SANS, 29)) + 18
        if a > 0.5:
            d.line([(x0, sy + 6), (x0 + 20, sy + 26)], fill=CLAY, width=4)
            d.line([(x0, sy + 26), (x0 + 20, sy + 6)], fill=CLAY, width=4)
        sy += 58
    d.text((130, H - 130), "Every hop costs a copy. HybridFrame removes the hop.",
           font=font(F_SERIF_I, 36), fill=INK)
    return img


def scene_architecture(p):
    img, d = base_frame()
    y = heading(d, 130, 140, "HOW IT WORKS", ["A selector,", "not a rewrite"], accent_word="selector")
    # diagram
    by = y + 60
    boxes = [
        (130, by, 430, 150, "your code", 'hf.filter("age > 28")', CLAY),
    ]
    # left box
    bx, bw_, bh = 130, 430, 150
    a0 = seg(p, 0.05, 0.2)
    if a0 > 0:
        d.rounded_rectangle([bx, by, bx + bw_, by + bh], radius=14, outline=mix(PAPER, INK, a0), width=3)
        d.text((bx + 28, by + 24), "your code", font=font(F_SERIF_B, 36), fill=mix(PAPER, INK, a0))
        d.text((bx + 28, by + 84), 'hf.filter("age > 28")', font=font(F_MONO, 27), fill=mix(PAPER, TAUPE, a0))
    # selector center
    sx, sy, sw, sh = 700, by + 18, 360, 114
    a1 = seg(p, 0.22, 0.4)
    if a1 > 0:
        d.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=14, fill=mix(PAPER, ESPRESSO, a1))
        d.text((sx + 28, sy + 36), "selector", font=font(F_SERIF_B, 38), fill=mix(PAPER, CREAM, a1))
    # connector code -> selector
    if a1 > 0:
        x0, x1 = bx + bw_, sx
        yy = by + bh // 2
        d.line([(x0, yy), (x0 + (x1 - x0) * a1, yy)], fill=INK, width=3)
        d.polygon([(x1, yy), (x1 - 14, yy - 7), (x1 - 14, yy + 7)], fill=INK)
    # right engine boxes
    engines = [
        ("Rust kernels", "bulk work, in place", CLAY),
        ("DuckDB", "lazy, out-of-core", OLIVE),
        ("pandas", "tiny ops, zero tax", BRASS),
    ]
    ex = 1220
    ew = W - ex - 130
    ey = by - 6
    for i, (t1, t2, acc) in enumerate(engines):
        a = seg(p, 0.42 + i * 0.16, 0.58 + i * 0.16)
        if a <= 0:
            continue
        y0 = ey + i * 118
        d.rounded_rectangle([ex, y0, ex + ew * a, y0 + 96], radius=12, outline=mix(PAPER, acc, a), width=3)
        if a > 0.4:
            d.text((ex + 24, y0 + 14), t1, font=font(F_SERIF_B, 34), fill=mix(PAPER, INK, a))
            d.text((ex + 24, y0 + 58), t2, font=font(F_SANS, 25), fill=mix(PAPER, TAUPE, a))
        # connector selector -> engine
        yy = y0 + 48
        x0, x1 = sx + sw, ex
        aa = seg(p, 0.36 + i * 0.16, 0.52 + i * 0.16)
        if aa > 0:
            d.line([(x0, sy + sh // 2), (x0 + (x1 - x0) * aa, sy + sh // 2)], fill=TAUPE, width=2)
            d.line([(x0 + (x1 - x0) * aa, sy + sh // 2), (x1, yy)], fill=TAUPE, width=2)
            d.polygon([(x1, yy), (x1 - 12, yy - 6), (x1 - 12, yy + 6)], fill=TAUPE)
    d.text((130, H - 130), "Same semantics everywhere — the engine choice is invisible.",
           font=font(F_SERIF_I, 36), fill=INK)
    return img


def scene_ops(p):
    img, d = base_frame()
    y = heading(d, 130, 140, "EVERYDAY OPS", ["The API you", "already know"], accent_word="already know")
    # code window — direct API demo (larger type for readability)
    wx, wy, ww, wh = 130, y + 36, 1060, 372
    d.rounded_rectangle([wx, wy, wx + ww, wy + wh], radius=16, fill=PANEL_DARK)
    for i in range(3):
        d.ellipse([wx + 24 + i * 34, wy + 20, wx + 44 + i * 34, wy + 40], fill=(90, 76, 60))
    cream, brass = CREAM, (217, 164, 107)
    lines = [
        [("from hybrid_frame import ", cream), ("HybridFrame", brass)],
        [("hf = HybridFrame.", cream), ("from_pandas", brass), ("(df)", cream)],
        [("result = (hf", cream)],
        [('            .filter(', cream), ('"age > 28"', brass), (")", cream)],
        [('            .sort_values(', cream), ('"salary"', brass), (", ascending=", cream), ("False", brass), (")", cream)],
        [("            .head(", cream), ("10", brass), ("))", cream)],
        [("X, y = result.", cream), ("to_ml_ready", brass), ('("salary")', cream)],
    ]
    mono = font(F_MONO, 31)
    total_chars = sum(sum(len(t) for t, _ in ln) for ln in lines)
    budget = seg(p, 0.06, 0.5) * total_chars
    cy = wy + 70
    for ln in lines:
        cx = wx + 34
        for txt, col in ln:
            take = max(0, min(len(txt), int(budget)))
            if take:
                d.text((cx, cy), txt[:take], font=mono, fill=col)
                cx += d.textlength(txt[:take], font=mono)
            budget = max(0, budget - len(txt))
        cy += 40
    # output bars right
    ox = wx + ww + 70
    ow = W - ox - 130
    d.text((ox, wy + 8), "salary sum by dept", font=font(F_SERIF_B, 34), fill=INK)
    rows = [("Engineering", 135000), ("Marketing", 125000), ("Sales", 65000)]
    mx = float(max(v for _, v in rows))
    byy = wy + 84
    for i, (name, val) in enumerate(rows):
        a = seg(p, 0.52 + i * 0.13, 0.7 + i * 0.13)
        if a <= 0:
            continue
        d.text((ox, byy), name, font=font(F_SANS, 28), fill=mix(PAPER, INK, a))
        d.text((ox, byy + 36), f"{int(val * a):,}", font=font(F_MONO, 26), fill=mix(PAPER, CLAY, a))
        d.rectangle([ox, byy + 76, ox + int((ow - 10) * (val / mx) * a), byy + 96], fill=mix(PAPER, CLAY, a))
        byy += 128
    bullets(d, 130, wy + wh + 36, ["zero-copy wrap, pandas-shaped calls",
                                   "merges and resamples match pandas — order and all"], prog=p, stagger=0.3)
    return img



def scene_parquet(p):
    img, d = base_frame()
    y = heading(d, 130, 140, "FILE I/O", [".parquet,", "written in Rust"], accent_word="Rust")
    # chips
    groups = [
        ("codecs", ["uncompressed", "snappy", "gzip", "zstd", "brotli", "lz4"]),
        ("types", ["timestamps · tz", "decimal", "struct", "binary", "float16", "nested lists"]),
    ]
    cy = y + 30
    for gi, (label, chips) in enumerate(groups):
        d.text((130, cy), label, font=font(F_SANS_B, 26), fill=TAUPE)
        cx = 130
        cy += 52
        for ci, chip in enumerate(chips):
            a = seg(p, 0.12 + gi * 0.22 + ci * 0.06, 0.3 + gi * 0.22 + ci * 0.06)
            if a <= 0:
                continue
            fnt = font(F_MONO, 27)
            cw = int(d.textlength(chip, font=fnt) + 44)
            col = mix(PAPER, CLAY if gi == 0 else OLIVE, a)
            d.rounded_rectangle([cx, cy, cx + cw, cy + 54], radius=27, outline=col, width=3)
            d.text((cx + 22, cy + 12), chip, font=fnt, fill=mix(PAPER, INK, a))
            cx += cw + 18
            if cx > W - 400:
                cx = 130
                cy += 76
        cy += 92
    # writing progress
    a = seg(p, 0.55, 0.92)
    d.text((130, cy + 6), "writing…", font=font(F_MONO, 28), fill=TAUPE)
    d.rectangle([330, cy + 2, W - 130, cy + 30], outline=LINE, width=2)
    d.rectangle([330, cy + 2, 330 + int((W - 460) * a), cy + 30], fill=CLAY)
    if a > 0.75:
        aa = seg(p, 0.8, 1.0)
        msg = "pyarrow  ✓     fastparquet  ✓"
        d.text((130, cy + 58), msg, font=font(F_MONO, 30), fill=mix(PAPER, OLIVE, aa))
    return img


def scene_interlude(p):
    img, d = base_frame(dark=True)
    a1 = seg(p, 0.05, 0.4)
    a2 = seg(p, 0.45, 0.8)
    x = 330
    y = 430
    d.text((x, y), "Fast is easy.", font=font(F_SERIF_I, 96), fill=mix(ESPRESSO, CREAM, a1))
    if a2 > 0:
        d.text((x, y + 130), "Parity is the work.", font=font(F_SERIF, 96), fill=mix(ESPRESSO, (217, 164, 107), a2))
        rw = int(320 * a2)
        d.rectangle([x, y + 272, x + rw, y + 278], fill=mix(ESPRESSO, CLAY, a2))
    return img


def scene_perf(p):
    img, d = base_frame()
    y = heading(d, 130, 140, "PERFORMANCE", ["The right engine", "for each job"], accent_word="right")
    rows = [
        ("clip — 1M rows", 7.2, 3.7),
        ("cumsum — 1M rows", 13.7, 3.1),
        ("groupby — 1M rows", 30.4, 15.9),
    ]
    scale = 34.0
    byy = y + 56
    for i, (label, pandas_ms, hf_ms) in enumerate(rows):
        a = seg(p, 0.12 + i * 0.16, 0.55 + i * 0.16)
        d.text((130, byy), label, font=font(F_SERIF_B, 36), fill=INK)
        track_w = 980
        # pandas bar
        d.rectangle([130, byy + 54, 130 + track_w, byy + 80], fill=(232, 224, 208))
        d.rectangle([130, byy + 54, 130 + int(track_w * (pandas_ms / scale) * a), byy + 80], fill=TAUPE)
        d.text((130 + track_w + 24, byy + 52), f"pandas {pandas_ms * a:.1f} ms", font=font(F_MONO, 26), fill=TAUPE)
        # hybrid bar
        d.rectangle([130, byy + 92, 130 + track_w, byy + 118], fill=(232, 224, 208))
        d.rectangle([130, byy + 92, 130 + int(track_w * (hf_ms / scale) * a), byy + 118], fill=CLAY)
        d.text((130 + track_w + 24, byy + 90), f"HybridFrame {hf_ms * a:.1f} ms", font=font(F_MONO, 26), fill=CLAY)
        byy += 176
    d.text((130, byy + 10), "Local medians @1M rows • Apple Silicon • benchmarks/bench.py",
           font=font(F_SANS, 30), fill=TAUPE)
    return img


def scene_cta(p):
    img, d = base_frame()
    y = heading(d, 130, 170, "GET STARTED", ["Start with", "one line."], accent_word="one line")
    # terminal bar with typing install
    ty = y + 40
    d.rounded_rectangle([130, ty, 1150, ty + 110], radius=14, fill=PANEL_DARK)
    cmd = "pip install hybrid-frame"
    n = int(seg(p, 0.1, 0.5) * len(cmd))
    d.text((170, ty + 34), "$ " + cmd[:n], font=font(F_MONO, 36), fill=CREAM)
    if int(p * 30) % 2 == 0 and p < 0.85:
        cx = 170 + d.textlength("$ " + cmd[:n], font=font(F_MONO, 36)) + 6
        d.rectangle([cx, ty + 36, cx + 18, ty + 78], fill=(217, 164, 107))
    a = seg(p, 0.55, 0.85)
    col = mix(PAPER, INK, a)
    d.text((130, ty + 160), "github.com/mukesh-craft/hybrid-frame", font=font(F_MONO, 32), fill=col)
    d.text((130, ty + 216), "One API. Every engine underneath.",
           font=font(F_SERIF_I, 36), fill=mix(PAPER, TAUPE, a))
    return img


SCENES = [
    ("hook", 7, scene_hook, 1.06),
    ("problem", 6, scene_problem, 1.0),
    ("architecture", 7, scene_architecture, 1.0),
    ("ops", 8, scene_ops, 1.0),
    ("parquet", 6, scene_parquet, 1.0),
    ("interlude", 4, scene_interlude, 1.05),
    ("perf", 8, scene_perf, 1.0),
    ("cta", 6, scene_cta, 1.0),

]


def zoom_crop(img, factor):
    if factor <= 1.001:
        return img
    w, h = img.size
    nw, nh = int(w / factor), int(h / factor)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    return img.crop((x0, y0, x0 + nw, y0 + nh)).resize((w, h), Image.LANCZOS)


def main():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg not found on PATH (brew install ffmpeg)")
    # vignette + grain
    yy, xx = np.mgrid[0:H, 0:W]
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    vig = np.clip(1.0 - 0.22 * np.maximum(r2 - 0.55, 0), 0, 1).astype(np.float32)
    total_frames = sum(d * FPS for _, d, _, _ in SCENES)
    tmp = Path(tempfile.mkdtemp(prefix="hf-video-"))
    raw = tmp / "raw.mp4"
    proc = subprocess.Popen(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "23",
            "-pix_fmt", "yuv420p", str(raw),
        ],
        stdin=subprocess.PIPE,
    )
    frame_no = 0
    prev_last = None
    rng = np.random.default_rng(7)
    for name, dur, fn, zoom in SCENES:
        nframes = dur * FPS
        for i in range(nframes):
            p = i / max(nframes - 1, 1)
            img = fn(p)
            if zoom > 1.0:
                img = zoom_crop(img, 1.0 + (zoom - 1.0) * (1.0 - p))
            arr = np.asarray(img).astype(np.float32)
            arr *= vig[:, :, None]
            arr += rng.integers(-3, 4, size=arr.shape).astype(np.float32)
            frame = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            # cross-dissolve from previous scene's last frame (10 frames)
            if prev_last is not None and i < 10:
                alpha = (i + 1) / 10.0
                frame = Image.blend(prev_last, frame, alpha)
            if i == nframes - 1:
                prev_last = frame.copy()
            proc.stdin.write(frame.tobytes())
            frame_no += 1
        print(f"scene {name} done ({frame_no}/{total_frames})", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        sys.exit(f"ffmpeg encode failed ({proc.returncode})")
    here = Path(__file__).resolve().parent
    out = here / "hybridframe-demo.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw),
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest",
            "-movflags", "+faststart", str(out),
        ],
        check=True,
    )
    print(f"wrote {out} ({total_frames / FPS:.0f}s @{FPS}fps, {W}x{H})")


if __name__ == "__main__":
    main()
