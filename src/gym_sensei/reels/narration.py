"""Creator-supplied narration for reels (e.g. a voice generated in the ElevenLabs web app), stored per owner.

Jobs reference a narration by its content id, never by a path, so an API request cannot read files outside the
owner's own folder.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

from gym_sensei.config import get_settings

ALLOWED = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
MAX_BYTES = 60 * 1024 * 1024


class NarrationError(ValueError):
    pass


def _root(owner_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", owner_id):
        raise NarrationError("bad owner")
    p = get_settings().data_dir / "reel_audio" / owner_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def save(owner_id: str, src: Path) -> str:
    """Copy an audio file into the owner's narration folder; returns its id (sha256 of the bytes)."""
    if src.suffix.lower() not in ALLOWED:
        raise NarrationError(f"Use one of: {', '.join(sorted(ALLOWED))}")
    if src.stat().st_size > MAX_BYTES:
        raise NarrationError("The narration file is larger than 60 MB.")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    dst = _root(owner_id) / f"{digest}{src.suffix.lower()}"
    if not dst.exists():
        shutil.copyfile(src, dst)
    return digest


def save_bytes(owner_id: str, name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED:
        raise NarrationError(f"Use one of: {', '.join(sorted(ALLOWED))}")
    if len(data) > MAX_BYTES:
        raise NarrationError("The narration file is larger than 60 MB.")
    digest = hashlib.sha256(data).hexdigest()
    dst = _root(owner_id) / f"{digest}{suffix}"
    if not dst.exists():
        dst.write_bytes(data)
    return digest


def path(owner_id: str, narration_id: str) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{64}", narration_id or ""):
        return None
    for p in _root(owner_id).glob(f"{narration_id}.*"):
        return p
    return None
