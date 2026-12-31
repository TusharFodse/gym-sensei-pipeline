"""Free Microsoft Edge neural voices with word timings (needs internet; unofficial endpoint)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from gym_sensei.domain.errors import RetryableError


@dataclass
class Timed:
    text: str
    start: float
    end: float


class EdgeTTS:
    name = "edge"

    def __init__(self, rate: str, pitch: str = "+0Hz"):
        self.rate = rate
        self.pitch = pitch

    def synth_sentence(self, text: str, language: str, voice: str, out: Path) -> list[Timed]:
        import edge_tts

        async def run() -> list[Timed]:
            words: list[Timed] = []
            com = edge_tts.Communicate(text, voice, rate=self.rate, pitch=self.pitch, boundary="WordBoundary")
            with open(out, "wb") as f:
                async for ch in com.stream():
                    if ch["type"] == "audio":
                        f.write(ch["data"])
                    elif ch["type"] == "WordBoundary":
                        s = ch["offset"] / 1e7
                        words.append(Timed(ch["text"], s, s + ch["duration"] / 1e7))
            return words

        try:
            return asyncio.run(run())
        except Exception as e:  # noqa: BLE001 - network errors surface in many forms
            raise RetryableError(f"edge-tts failed for voice {voice}: {e}", code="tts_unavailable") from e
