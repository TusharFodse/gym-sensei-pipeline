"""Caption cues and the checks run on them before a reel is delivered."""
from __future__ import annotations

import textwrap
from dataclasses import dataclass

MAX_LINE = 42
MAX_LINES = 2


@dataclass
class Cue:
    start: float
    end: float
    text: str


def _wrap(text: str) -> list[str]:
    return textwrap.wrap(text, MAX_LINE, break_long_words=False, break_on_hyphens=False) or [text]


def validate(cues: list[Cue], duration: float) -> list[str]:
    problems = []
    for i, c in enumerate(cues):
        if c.end <= c.start:
            problems.append(f"cue {i + 1} has non-positive duration")
        if c.start < 0 or c.end > duration + 0.05:
            problems.append(f"cue {i + 1} [{c.start:.2f},{c.end:.2f}] is outside 0..{duration:.2f}")
        if len(_wrap(c.text)) > MAX_LINES:
            problems.append(f"cue {i + 1} needs more than {MAX_LINES} lines")
        if i and c.start < cues[i - 1].end - 1e-3:
            problems.append(f"cue {i + 1} overlaps cue {i}")
    return problems
