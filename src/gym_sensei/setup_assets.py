"""`gym-sensei setup`: download FFmpeg on Windows from a fixed URL into its own empty directory under ./tools."""
from __future__ import annotations

import platform
import shutil
import sys
import zipfile
from pathlib import Path

import httpx

from gym_sensei.config import get_settings

FFMPEG_WIN = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
    tmp.replace(dst)


def _extract(zip_path: Path, into: Path) -> None:
    if into.exists():
        shutil.rmtree(into)
    into.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():  # refuse path traversal
            target = (into / m.filename).resolve()
            if not target.is_relative_to(into.resolve()):
                raise RuntimeError(f"unsafe path in archive: {m.filename}")
        z.extractall(into)
    zip_path.unlink()


def setup(log=print) -> None:  # noqa: ANN001
    s = get_settings()
    osname = {"win32": "Windows", "darwin": "macOS"}.get(sys.platform, "Linux")
    if not (s.tool("ffmpeg") and s.tool("ffprobe")):
        if osname == "Windows" and platform.machine().lower() in ("amd64", "x86_64"):
            log("ffmpeg (BtbN GPL build) ~150 MB")
            z = s.tools_dir / "ffmpeg.zip"
            _download(FFMPEG_WIN, z)
            _extract(z, s.tools_dir / "ffmpeg")
        else:
            log("ffmpeg: install it with your package manager (apt install ffmpeg / brew install ffmpeg)")
    log("setup complete")
