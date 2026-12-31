"""Claude via the official Anthropic SDK (streaming + adaptive thinking + effort + server-side refusal fallback)."""
from __future__ import annotations

import logging
import os
from pathlib import Path

try:
    import anthropic
except ImportError:  # optional extra: uv pip install -e .[anthropic]
    anthropic = None  # type: ignore[assignment]

from gym_sensei.domain.errors import FatalError, RetryableError
from gym_sensei.providers.llm.base import LLMResult, simplify_schema

log = logging.getLogger(__name__)

# USD per 1M tokens (input, output). Keep in sync with https://platform.claude.com pricing.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.00, 40.00),
}
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}


def anthropic_credentials_present() -> bool:
    if anthropic is None:
        return False
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` stores a profile the SDK reads automatically.
    return (Path.home() / ".config" / "anthropic").exists()


class AnthropicLLM:
    provider = "anthropic"

    def __init__(self, model: str, effort: str, use_fallbacks: bool = True):
        if anthropic is None:
            raise FatalError("Install the Anthropic extra first: uv pip install -e .[anthropic]", code="llm_unavailable")
        self.model = model
        self.effort = effort
        self.use_fallbacks = use_fallbacks and model in _FALLBACK_MODELS
        self.client = anthropic.Anthropic(max_retries=3)
        self._schema_ok = True

    def estimate_cost(self, prompt_chars: int, max_tokens: int) -> float:
        pin, pout = PRICES.get(self.model, (5.0, 25.0))
        return (prompt_chars / 3.0) * pin / 1e6 + max_tokens * pout / 1e6

    def _cost(self, usage) -> float:  # noqa: ANN001
        pin, pout = PRICES.get(self.model, (5.0, 25.0))
        inp = (usage.input_tokens or 0) + (getattr(usage, "cache_creation_input_tokens", 0) or 0) * 1.25
        cached = getattr(usage, "cache_read_input_tokens", 0) or 0
        return inp * pin / 1e6 + cached * pin * 0.1 / 1e6 + (usage.output_tokens or 0) * pout / 1e6

    def complete(self, *, system: str, user: str, schema: dict | None, max_tokens: int,
                 hints: dict | None = None) -> LLMResult:
        output_config: dict = {"effort": self.effort}
        if schema is not None and self._schema_ok:
            output_config["format"] = {"type": "json_schema", "schema": simplify_schema(schema)}
        kwargs: dict = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            thinking={"type": "adaptive"},
            output_config=output_config,
        )
        if self.use_fallbacks:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        try:
            with self.client.beta.messages.stream(**kwargs) as stream:
                msg = stream.get_final_message()
        except anthropic.BadRequestError as e:
            if "format" in output_config and "schema" in str(e).lower():
                log.warning("structured-output schema rejected; falling back to prompt-only JSON: %s", e)
                self._schema_ok = False
                return self.complete(system=system, user=user, schema=schema, max_tokens=max_tokens)
            raise FatalError(f"Claude rejected the request: {e}", code="llm_bad_request") from e
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise FatalError(f"Claude credentials rejected: {e}", code="llm_auth") from e
        except anthropic.NotFoundError as e:
            raise FatalError(f"Claude model not found: {self.model}", code="llm_model") from e
        except anthropic.RateLimitError as e:
            raise RetryableError(f"Claude rate limited: {e}", code="llm_rate_limited") from e
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                raise RetryableError(f"Claude server error {e.status_code}", code="llm_unavailable") from e
            raise FatalError(f"Claude error {e.status_code}: {e}", code="llm_error") from e
        except anthropic.APIConnectionError as e:
            raise RetryableError(f"Claude connection failed: {e}", code="llm_unavailable") from e

        if msg.stop_reason == "refusal":
            cat = getattr(getattr(msg, "stop_details", None), "category", None)
            raise FatalError(f"Claude declined this request (category={cat})", code="llm_refusal")
        if msg.stop_reason == "max_tokens":
            raise RetryableError("Claude output hit max_tokens", code="llm_truncated")
        text = "".join(b.text for b in msg.content if b.type == "text")
        return LLMResult(text=text, input_tokens=msg.usage.input_tokens or 0,
                         output_tokens=msg.usage.output_tokens or 0, cost_usd=self._cost(msg.usage),
                         request_id=getattr(msg, "id", None), model=msg.model)
