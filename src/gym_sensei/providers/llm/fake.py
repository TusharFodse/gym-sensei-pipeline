"""Offline provider for tests. The reel writer and checker are stubbed per test, so any other call is a mistake."""
from __future__ import annotations

from gym_sensei.providers.llm.base import LLMResult


class FakeLLM:
    provider = "fake"

    def __init__(self, model: str = "fake-1"):
        self.model = model

    def estimate_cost(self, prompt_chars: int, max_tokens: int) -> float:
        return 0.0

    def complete(self, *, system: str, user: str, schema: dict | None, max_tokens: int,
                 hints: dict | None = None) -> LLMResult:
        raise NotImplementedError("Stub gym_sensei.reels.writer.draft / review in this test.")
