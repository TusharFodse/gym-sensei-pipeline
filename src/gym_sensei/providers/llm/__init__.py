"""LLM gateway: provider selection, owner-scoped response cache, hard budget, usage ledger, JSON parsing.

Roles:
  writer  - drafts the beat spec
  checker - reviews its facts and safety
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Literal

from sqlalchemy import func, select

from gym_sensei.config import Settings, get_settings
from gym_sensei.db.models import Job, LLMCache, Usage
from gym_sensei.db.session import session_scope
from gym_sensei.domain.errors import BudgetExceeded, FatalError, ValidationFailed
from gym_sensei.providers.llm.base import LLMProvider, extract_json

log = logging.getLogger(__name__)
Role = Literal["writer", "checker"]


def _build(kind: str, role: Role, s: Settings) -> LLMProvider:
    if kind == "anthropic":
        from gym_sensei.providers.llm.anthropic_llm import AnthropicLLM
        if role == "writer":
            return AnthropicLLM(s.anthropic_writer_model, s.anthropic_writer_effort, s.anthropic_use_fallbacks)
        return AnthropicLLM(s.anthropic_checker_model, s.anthropic_checker_effort, s.anthropic_use_fallbacks)
    if kind == "claude_cli":
        from gym_sensei.providers.llm.cli_llm import ClaudeCLI, find_claude
        binary = find_claude(s.claude_cli_path)
        if not binary:
            raise FatalError("Claude CLI not found. Install it (npm i -g @anthropic-ai/claude-code), run `claude` "
                             "once to sign in with your Claude plan, or set ATS_CLAUDE_CLI_PATH.",
                             code="llm_unavailable")
        model = s.claude_cli_writer_model if role == "writer" else s.claude_cli_checker_model
        return ClaudeCLI(binary, model, s.claude_cli_effort, s.cli_timeout_s)
    if kind == "codex_cli":
        from gym_sensei.providers.llm.cli_llm import CodexCLI, find_codex
        binary = find_codex(s.codex_cli_path)
        if not binary:
            raise FatalError("Codex CLI not found. Install it (npm i -g @openai/codex), run `codex login` with "
                             "your ChatGPT plan, or set ATS_CODEX_CLI_PATH.", code="llm_unavailable")
        return CodexCLI(binary, s.codex_cli_model, s.cli_timeout_s)
    if kind == "ollama":
        from gym_sensei.providers.llm.ollama_llm import OllamaLLM
        model = s.ollama_writer_model if role == "writer" else s.ollama_checker_model
        return OllamaLLM(s.ollama_base_url, model, s.ollama_timeout_s)
    if kind == "fake":
        from gym_sensei.providers.llm.fake import FakeLLM
        return FakeLLM(f"fake-{role}")
    raise FatalError(f"unknown LLM provider {kind}")


def available_providers(s: Settings) -> list[str]:
    from gym_sensei.providers.llm.anthropic_llm import anthropic_credentials_present
    from gym_sensei.providers.llm.ollama_llm import ollama_available
    out = []
    if anthropic_credentials_present():
        out.append("anthropic")
    from gym_sensei.providers.llm.cli_llm import find_claude, find_codex
    if find_claude(s.claude_cli_path):
        out.append("claude_cli")
    if find_codex(s.codex_cli_path):
        out.append("codex_cli")
    if ollama_available(s.ollama_base_url):
        out.append("ollama")
    return out


@lru_cache
def resolve_provider_kinds() -> tuple[str, str]:
    s = get_settings()
    avail = None
    writer = s.llm_provider
    if writer == "auto":
        avail = available_providers(s)
        if not avail:
            raise FatalError("No LLM available. Install the Claude or Codex CLI and sign in with your plan, set "
                             "ANTHROPIC_API_KEY (or run `ant auth login`), or start Ollama "
                             "(`ollama serve` and `ollama pull " + s.ollama_writer_model + "`).",
                             code="llm_unavailable")
        writer = avail[0]
    checker = s.checker_provider
    if checker == "auto":
        checker = writer
    return writer, checker


@dataclass
class CallContext:
    job_id: str
    owner_id: str
    budget_usd: float


def _note_retry(ctx: CallContext, purpose: str, attempt: int, attempts: int, problems: list[str]) -> None:
    """Make automatic retries visible in the job's events (informational, never fails the call)."""
    try:
        from gym_sensei.queue.tasks import EventSpec, emit
        with session_scope() as s:
            job = s.get(Job, ctx.job_id)
            if job is None or job.deleted:
                return
            reason = problems[0] if problems else "rejected"
            emit(s, job, EventSpec("retry", f"{purpose.replace('_', ' ')} draft {attempt} sent back: {reason[:220]}",
                                   phase=purpose, data={"attempt": attempt, "of": attempts, "problems": problems[:4]}))
    except Exception:  # noqa: BLE001
        log.debug("could not record retry event", exc_info=True)


class LLMGateway:
    def __init__(self, writer: LLMProvider, checker: LLMProvider):
        self.providers = {"writer": writer, "checker": checker}

    @classmethod
    def from_settings(cls) -> "LLMGateway":
        w, c = resolve_provider_kinds()
        s = get_settings()
        return cls(_build(w, "writer", s), _build(c, "checker", s))

    def describe(self) -> dict:
        return {r: f"{p.provider}:{p.model}" for r, p in self.providers.items()}

    # ------------------------------------------------------------------
    def call_json(self, ctx: CallContext, *, role: Role, purpose: str, system: str, user: str,
                  schema: dict | None = None, max_tokens: int = 16000, hints: dict | None = None,
                  validate: Callable[[Any], list[str]] | None = None, attempts: int = 3) -> Any:
        """Call a model, parse JSON, run `validate`. Re-prompt with the problems up to `attempts` times total."""
        prov = self.providers[role]
        feedback = ""
        problems: list[str] = []
        for attempt in range(1, attempts + 1):
            prompt = user + (f"\n\n## Your previous answer was rejected\nFix every problem:\n{feedback}"
                             if feedback else "")
            text = self._cached_call(ctx, prov, purpose, system, prompt, schema, max_tokens,
                                     {**(hints or {}), "purpose": purpose, "attempt": attempt})
            try:
                data = extract_json(text)
            except json.JSONDecodeError as e:
                problems = [f"output was not valid JSON: {e}"]
            else:
                problems = validate(data) if validate else []
                if not problems:
                    return data
            feedback = "\n".join(f"- {p}" for p in problems)
            log.info("%s attempt %d rejected: %s", purpose, attempt, problems[:3])
            _note_retry(ctx, purpose, attempt, attempts, problems)
        raise ValidationFailed(f"{purpose}: model output failed checks after {attempts} attempts", problems)

    def _cached_call(self, ctx: CallContext, prov: LLMProvider, purpose: str, system: str, user: str,
                     schema: dict | None, max_tokens: int, hints: dict) -> str:
        key = hashlib.sha256(json.dumps(
            [prov.provider, prov.model, system, user, schema, max_tokens,
             hints if prov.provider == "fake" else None],
            sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
        with session_scope() as s:
            hit = s.scalar(select(LLMCache.response).where(LLMCache.key == key, LLMCache.owner_id == ctx.owner_id))
            if hit is not None:
                s.add(Usage(job_id=ctx.job_id, provider=prov.provider, model=prov.model, purpose=purpose,
                            cached=True))
                return hit
            spent = s.scalar(select(func.coalesce(func.sum(Usage.cost_usd), 0.0)).where(
                Usage.job_id == ctx.job_id)) or 0.0
        estimate = prov.estimate_cost(len(system) + len(user), max_tokens)
        if spent + estimate > ctx.budget_usd:
            raise BudgetExceeded(f"Stopping before a call that could exceed the job budget "
                                 f"(spent ${spent:.2f}, next call up to ${estimate:.2f}, cap ${ctx.budget_usd:.2f})")
        res = prov.complete(system=system, user=user, schema=schema, max_tokens=max_tokens, hints=hints)
        with session_scope() as s:
            s.add(Usage(job_id=ctx.job_id, provider=prov.provider, model=res.model or prov.model, purpose=purpose,
                        input_units=res.input_tokens, output_units=res.output_tokens, cost_usd=res.cost_usd,
                        request_id=res.request_id))
            job = s.get(Job, ctx.job_id)
            if job is not None:
                job.spent_usd = (job.spent_usd or 0.0) + res.cost_usd
            s.merge(LLMCache(key=key, owner_id=ctx.owner_id, response=res.text))
        return res.text
