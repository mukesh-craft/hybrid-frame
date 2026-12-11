#!/usr/bin/env python3
"""Add per-scene narration (macOS `say`, Daniel voice) to the demo video.

Each scene's line is generated, measured, time-fitted into its slot
(atempo, pitch-preserving), delayed to the scene start, mixed and
loudness-normalized, then muxed into video/hybridframe-demo.mp4.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIDEO = HERE / "hybridframe-demo.mp4"
VOICE = "Daniel"
BASE_RATE = 178

# (scene_start_s, scene_dur_s, line, rate)
LINES = [
    (0, 7, "Your dataframe is waiting on a single thread. That ends today.", 165),
    (7, 7, "Pandas lives in memory. DuckDB lives on disk. Moving between them costs you a copy, every single time.", 182),
    (14, 8, "HybridFrame gives you one familiar API. Underneath, a selector routes every operation to the fastest engine for the job.", 182),
    (22, 8, "Filter, group by, join, resample — the calls feel like pandas. The heavy lifting runs on parallel Rust kernels.", 182),
    (30, 7, "And files? Parquet written by the kernel itself — every codec, every type, verified against both major readers.", 182),
    (37, 6, "Fast is easy. Parity is the work.", 135),
    (43, 7, "The right engine for each job: Rust for bulk work, DuckDB for scale, pandas for the tiny stuff.", 182),
    (50, 6, "Start with one line. pip install hybrid-frame.", 175),
]
TOTAL = 56.0


def dur_of(path):
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def main():
    for tool in ("ffmpeg", "ffprobe", "say"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found on PATH")
    tmp = Path(tempfile.mkdtemp(prefix="hf-voice-"))
    inputs = []
    filters = []
    for i, (start, slot, line, rate) in enumerate(LINES):
        aiff = tmp / f"line{i}.aiff"
        subprocess.run(["say", "-v", VOICE, "-r", str(rate), "-o", str(aiff), line], check=True)
        raw = dur_of(aiff)
        target = min(slot - 0.7, max(raw, slot * 0.55))
        tempo = raw / target if target > 0 else 1.0
        tempo = max(0.75, min(1.3, tempo))
        wav = tmp / f"line{i}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(aiff),
             "-ar", "44100", "-ac", "1", str(wav)],
            check=True,
        )
        print(f"scene {i}: raw {raw:.2f}s -> fit tempo {tempo:.2f} into slot {slot}s @start {start}s")
        inputs += ["-i", str(wav)]
        ms = int(start * 1000)
        filters.append(f"[{i}:a]atempo={tempo:.3f},aresample=44100,adelay={ms}|{ms}[a{i}]")
    mix = "".join(f"[a{i}]" for i in range(len(LINES)))
    filters.append(
        f"{mix}amix=inputs={len(LINES)}:normalize=0:duration=longest,"
        f"loudnorm=I=-16:TP=-1.5:LRA=11,apad=whole_dur={TOTAL}[aout]"
    )
    narration = tmp / "narration.wav"
    cmd = (
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        + inputs
        + ["-filter_complex", ";".join(filters), "-map", "[aout]",
           "-t", str(TOTAL), "-ar", "44100", "-ac", "2", str(narration)]
    )
    subprocess.run(cmd, check=True)
    print("narration duration:", round(dur_of(narration), 2))
    out = tmp / "final.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(VIDEO), "-i", str(narration),
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
         "-movflags", "+faststart", "-t", str(TOTAL), str(out)],
        check=True,
    )
    shutil.copyfile(out, VIDEO)
    print(f"wrote narrated {VIDEO} ({dur_of(VIDEO):.1f}s)")


if __name__ == "__main__":
    main()