"""Find the installed Chrome or Edge used to draw reel frames."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def chrome_path() -> str | None:
    roots = [Path(os.environ.get(key, "")) for key in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    for root in roots:
        for relative in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
            candidate = root / relative
            if candidate.is_file():
                return str(candidate.resolve())
    for name in ("google-chrome", "chromium", "chromium-browser", "msedge"):
        if path := shutil.which(name):
            return path
    mac = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    return str(mac) if mac.exists() else None
