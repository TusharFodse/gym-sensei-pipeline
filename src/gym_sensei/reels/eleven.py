"""ElevenLabs text-to-speech with word timings (opt-in: spec "tts": "elevenlabs", key in ATS_ELEVENLABS_API_KEY).

Uses the /with-timestamps endpoint, which returns the audio plus per-character start/end times; those are folded into
word timings so animation cues stay on the spoken word. Every call spends ElevenLabs credits, so reels cache each
beat by its exact text and voice settings (gym_sensei.reels.voice) and never re-request a cached line.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

import httpx

from gym_sensei.domain.errors import FatalError, RetryableError
from gym_sensei.providers.tts import Timed

API = "https://api.elevenlabs.io/v1/text-to-speech/{voice}/with-timestamps"


class ElevenLabsTTS:
    name = "elevenlabs"

    def __init__(self, api_key: str, voice_id: str, model: str = "eleven_multilingual_v2", *, stability: float = 0.4,
                 similarity: float = 0.8, style: float = 0.35, speed: float = 1.0):
        if not api_key:
            raise FatalError("Set ATS_ELEVENLABS_API_KEY in .env to use the ElevenLabs voice.", code="tts_missing")
        if not voice_id:
            raise FatalError("Set ATS_ELEVENLABS_VOICE_ID in .env (or \"eleven_voice\" in the spec).", code="tts_missing")
        self.key, self.voice, self.model = api_key, voice_id, model
        self.settings = {"stability": stability, "similarity_boost": similarity, "style": style,
                         "use_speaker_boost": True, "speed": speed}
        self.rate, self.pitch = f"eleven:{model}", f"{voice_id}:{stability}:{similarity}:{style}:{speed}"  # cache key

    def synth_sentence(self, text: str, language: str, voice: str, out: Path) -> list[Timed]:
        body = {"text": text, "model_id": self.model, "voice_settings": self.settings}
        if self.model.startswith(("eleven_flash_v2_5", "eleven_turbo_v2_5")):
            body["language_code"] = "hi"
        try:
            r = httpx.post(API.format(voice=self.voice), json=body, timeout=120,
                           headers={"xi-api-key": self.key, "accept": "application/json"})
        except httpx.HTTPError as e:
            raise RetryableError(f"ElevenLabs unreachable: {e}", code="tts_unavailable") from e
        if r.status_code in (401, 403):
            raise FatalError("ElevenLabs rejected the API key (check ATS_ELEVENLABS_API_KEY).", code="tts_auth")
        if r.status_code == 429 or r.status_code >= 500:
            raise RetryableError(f"ElevenLabs busy ({r.status_code})", code="tts_unavailable")
        if r.status_code != 200:
            raise FatalError(f"ElevenLabs error {r.status_code}: {r.text[:300]}", code="tts_error")
        data = r.json()
        out.write_bytes(base64.b64decode(data["audio_base64"]))
        al = data.get("alignment") or data.get("normalized_alignment") or {}
        return words_from_alignment(al.get("characters", []), al.get("character_start_times_seconds", []),
                                    al.get("character_end_times_seconds", []))


def words_from_alignment(chars: list[str], starts: list[float], ends: list[float]) -> list[Timed]:
    """Characters with times -> words with times (whitespace separates words)."""
    words: list[Timed] = []
    buf, t0, t1 = "", None, None
    for ch, s, e in zip(chars, starts, ends):
        if ch.isspace():
            if buf.strip():
                words.append(Timed(buf, t0, t1))
            buf, t0 = "", None
            continue
        if t0 is None:
            t0 = s
        buf, t1 = buf + ch, e
    if buf.strip():
        words.append(Timed(buf, t0, t1))
    return [Timed(re.sub(r"^\W+|\W+$", "", w.text) or w.text, w.start, w.end) for w in words]
