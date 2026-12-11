#!/usr/bin/env python3
"""Narration for the HybridFrame demo video (per-scene TTS -> timed mix).

Voice: the most natural macOS system voice available on this machine
(preference order below; Eddy/Flo are Apple's newer-generation voices,
far less robotic than the legacy Daniel/Alex). Each line is generated
separately, tempo-fitted into its scene slot, loudness-normalized
individually, hard-trimmed to the slot, faded in/out, delayed to the
scene start, and mixed. Any non-silent audio already in the video is
kept underneath at low volume. Final mix is loudness-normalized
(the loudnorm pass is the last step before the limiter).

Usage: python3 video/add_voice.py   (run after video/render_video.py)
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIDEO = HERE / "hybridframe-demo.mp4"

# (scene_start_s, scene_dur_s, line, speaking_rate)
LINES = [
    (0, 7, "Your dataframe is waiting on a single thread. That ends today.", 160),
    (7, 6, "Pandas lives in memory. DuckDB lives at scale. Moving between them costs a copy — every time.", 172),
    (13, 7, "One familiar API. A selector underneath routes every operation to the fastest engine for the job.", 172),
    (20, 8, "The API feels like pandas. Filter, sort, group by, export — every call routed to the fastest engine underneath.", 170),
    (28, 6, "And files? Parquet written by the kernel — every codec, every type, both readers verified.", 172),
    (34, 4, "Fast is easy. Parity is the work.", 125),
    (38, 8, "At one million rows: Rust wins bulk work, DuckDB wins scale, pandas keeps the tiny stuff instant.", 172),
    (46, 6, "Start with one line. pip install hybrid-frame.", 165),
]
TOTAL = max(start + slot for start, slot, _, _ in LINES)
def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def dur_of(path):
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


EDGE_VOICE = "en-US-EmmaNeural"
SAY_PREFS = ["Eddy (English (US))", "Flo (English (US))", "Daniel"]


def pick_engine():
    """Prefer Microsoft Edge neural TTS (natural, energetic voices);
    fall back to the newest macOS system voice available."""
    if shutil.which("edge-tts"):
        return "edge", EDGE_VOICE
    listing = subprocess.run(
        ["say", "-v", "?"], capture_output=True, text=True, check=True
    ).stdout
    for name in SAY_PREFS:
        if name in listing:
            return "say", name
    return "say", SAY_PREFS[-1]


def gen_line(engine, voice, text, rate_wpm, out_wav, tmp):
    """Generate one narration line as a 44.1kHz mono WAV."""
    if engine == "edge":
        pct = int(round((rate_wpm - 175) / 175 * 100))
        mp3 = str(tmp / (out_wav.stem + ".mp3"))
        run(["edge-tts", "--voice", voice, f"--rate={pct:+d}%", "--text", text,
             "--write-media", mp3])
        src = mp3
    else:
        aiff = str(tmp / (out_wav.stem + ".aiff"))
        run(["say", "-v", voice, "-r", str(int(rate_wpm)), "-o", aiff, text])
        src = aiff
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src,
         "-ar", "44100", "-ac", "1", str(out_wav)])


def original_audio_is_silent(path):
    """True if the video has no audio stream or it is (near-)silent."""
    streams = subprocess.run(
        ["ffprobe", "-v", "quiet", "-select_streams", "a",
         "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if not streams:
        return True
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-map", "0:a",
         "-af", "volumedetect", "-f", "null", "/dev/null"],
        capture_output=True, text=True,
    ).stderr
    for line in out.splitlines():
        if "mean_volume" in line:
            try:
                return float(line.rsplit(" ", 1)[-1].replace("dB", "")) <= -70.0
            except ValueError:
                return True
    return True


def main():
    for tool in ("ffmpeg", "ffprobe", "say"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found on PATH")
    engine, voice = pick_engine()
    print(f"voice: {voice} (engine: {engine})")
    import os as _os
    keep_original = not original_audio_is_silent(VIDEO)
    if keep_original and not _os.environ.get("HF_FORCE_VOICE"):
        sys.exit("video already has audible audio; re-render the silent cut "
                 "(python3 video/render_video.py) first, or set HF_FORCE_VOICE=1")
    print(f"original audio present: {keep_original}")
    tmp = Path(tempfile.mkdtemp(prefix="hf-voice-"))
    inputs, filters = [], []
    next_input = 0
    for i, (start, slot, line, rate) in enumerate(LINES):
        wav = tmp / f"line{i}.wav"
        gen_line(engine, voice, line, rate, wav, tmp)
        raw = dur_of(wav)
        target = slot - 0.6  # breathing room at the end of each scene
        tempo = max(0.8, min(1.45, raw / target))
        fitted = raw / tempo
        trim = min(fitted, target)
        fade_out_st = max(0.0, trim - 0.35)
        print(f"scene {i}: raw {raw:.2f}s tempo {tempo:.2f} -> {trim:.2f}s in {slot}s slot")
        inputs += ["-i", str(wav)]
        ms = int(start * 1000)
        filters.append(
            f"[{next_input}:a]atempo={tempo:.3f},aresample=44100,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11,atrim=0:{trim:.3f},"
            f"afade=t=in:st=0:d=0.08,afade=t=out:st={fade_out_st:.3f}:d=0.35,"
            f"adelay={ms}|{ms}[a{i}]"
        )
        next_input += 1
    labels = [f"[a{i}]" for i in range(len(LINES))]
    if keep_original:
        inputs += ["-i", str(VIDEO)]
        filters.append(f"[{next_input}:a]aresample=44100,volume=0.18,atrim=0:{TOTAL}[orig]")
        labels.append("[orig]")
    mix = "".join(labels)
    filters.append(
        f"{mix}amix=inputs={len(labels)}:normalize=0:duration=longest,"
        f"loudnorm=I=-16:TP=-1.5:LRA=11,alimiter=limit=0.84,"
        f"apad=whole_dur={TOTAL}[aout]"
    )
    narration = tmp / "narration.wav"
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + inputs
        + ["-filter_complex", ";".join(filters), "-map", "[aout]",
           "-t", str(TOTAL), "-ar", "44100", "-ac", "2", str(narration)])
    print("narration duration:", round(dur_of(narration), 2))
    out = tmp / "final.mp4"
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(VIDEO), "-i", str(narration),
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
         "-movflags", "+faststart", "-t", str(TOTAL), str(out)])
    shutil.copyfile(out, VIDEO)
    print(f"wrote narrated {VIDEO} ({dur_of(VIDEO):.1f}s)")


if __name__ == "__main__":
    main()