"""Thin, argument-list-only wrappers over ffmpeg / ffprobe. No shell strings, no model-provided paths."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from gym_sensei.config import get_settings
from gym_sensei.domain.errors import FatalError, PipelineError

AUDIO_RATE = 48000


class MediaError(PipelineError):
    code = "media_error"


def _bin(name: str) -> str:
    p = get_settings().tool(name)
    if not p:
        raise FatalError(f"{name} not found. Run `gym-sensei setup` or install FFmpeg and add it to PATH.",
                         code="ffmpeg_missing")
    return p


def run(args: list[str], timeout: float = 1800) -> subprocess.CompletedProcess:
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout)
    if proc.returncode != 0:
        raise MediaError(f"{Path(args[0]).name} failed ({proc.returncode}): {proc.stderr[-1500:]}")
    return proc


def ffmpeg(*args: str, timeout: float = 1800) -> subprocess.CompletedProcess:
    return run([_bin("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-loglevel", "error", *args], timeout=timeout)


def probe(path: Path) -> dict:
    out = run([_bin("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
               str(path)]).stdout
    return json.loads(out)


def duration(path: Path) -> float:
    return float(probe(path)["format"]["duration"])


def stream_durations(path: Path) -> dict[str, float]:
    info = probe(path)
    out: dict[str, float] = {}
    for st in info["streams"]:
        if "duration" in st:
            out.setdefault(st["codec_type"], float(st["duration"]))
    return out


def to_wav(src: Path, dst: Path, pad_s: float = 0.0) -> None:
    af = f"apad=pad_dur={pad_s:.3f}" if pad_s > 0 else "anull"
    ffmpeg("-i", str(src), "-ac", "1", "-ar", str(AUDIO_RATE), "-af", af, "-c:a", "pcm_s16le", str(dst))


def concat_wavs(parts: list[Path], dst: Path) -> None:
    lst = dst.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-c:a", "pcm_s16le", str(dst))
    lst.unlink(missing_ok=True)


def audio_stats(path: Path) -> dict[str, float]:
    p = subprocess.run([_bin("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(path), "-af", "volumedetect",
                        "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    mean = re.search(r"mean_volume:\s*(-?[\d.]+|-inf) dB", p.stderr)
    peak = re.search(r"max_volume:\s*(-?[\d.]+|-inf) dB", p.stderr)
    f = lambda m: -120.0 if (m is None or m.group(1) == "-inf") else float(m.group(1))  # noqa: E731
    return {"mean_db": f(mean), "max_db": f(peak)}


def full_decode(path: Path) -> None:
    """Decode every frame and sample; any error fails verification (a file can exist yet be corrupt)."""
    p = subprocess.run([_bin("ffmpeg"), "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                        "-map", "0:v", "-map", "0:a", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
    if p.returncode != 0 or p.stderr.strip():
        raise MediaError(f"full decode failed: {p.stderr[-800:]}")
