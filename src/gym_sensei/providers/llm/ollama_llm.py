"""Local models through Ollama's HTTP API. Free; quality depends on the pulled model."""
from __future__ import annotations

import httpx

from gym_sensei.domain.errors import FatalError, RetryableError
from gym_sensei.providers.llm.base import LLMResult, simplify_schema


def ollama_available(base_url: str, model: str | None = None) -> bool:
    try:
        r = httpx.get(f"{base_url}/api/tags", timeout=2.0)
        r.raise_for_status()
        if model is None:
            return True
        names = {m["name"] for m in r.json().get("models", [])}
        return model in names or f"{model}:latest" in names
    except Exception:  # noqa: BLE001
        return False


class OllamaLLM:
    provider = "ollama"

    def __init__(self, base_url: str, model: str, timeout_s: float):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def estimate_cost(self, prompt_chars: int, max_tokens: int) -> float:
        return 0.0

    def complete(self, *, system: str, user: str, schema: dict | None, max_tokens: int,
                 hints: dict | None = None) -> LLMResult:
        body = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": simplify_schema(schema) if schema else "json",
            "options": {"temperature": 0.3, "num_ctx": 16384, "num_predict": min(max_tokens, 8192)},
            "keep_alive": "10m",
        }
        try:
            r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout_s)
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:
            raise RetryableError(f"Ollama unreachable at {self.base_url}: {e}", code="llm_unavailable") from e
        if r.status_code == 404:
            raise FatalError(f"Ollama model '{self.model}' is not pulled. Run: ollama pull {self.model}",
                             code="llm_model")
        if r.status_code >= 500:
            raise RetryableError(f"Ollama error {r.status_code}: {r.text[:300]}", code="llm_unavailable")
        r.raise_for_status()
        data = r.json()
        return LLMResult(text=data["message"]["content"], input_tokens=data.get("prompt_eval_count", 0),
                         output_tokens=data.get("eval_count", 0), cost_usd=0.0, model=self.model)
