"""Subscription-backed LLMs through their official CLIs: free for anyone with Claude Pro / ChatGPT Plus or Pro.

* claude_cli - Claude Code in print mode (`claude -p`), signed in with your Claude subscription.
* codex_cli  - OpenAI Codex CLI (`codex exec`), signed in with your ChatGPT subscription.

API-key variables are removed from the child environment so a stray key can never turn a free call into a billed
one. Calls run with no tools, no MCP servers, no settings and no saved session, in a scratch directory. Cost is
recorded as 0 (the subscription covers it); usage limits still apply and surface as `llm_limit`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from gym_sensei.domain.errors import FatalError, RetryableError
from gym_sensei.providers.llm.base import LLMResult

_LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "hit your limit", "quota")
_AUTH_WORDS = ("not logged in", "login", "log in", "authenticate", "unauthorized", "invalid api key")


def find_claude(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    found = shutil.which("claude")
    if found:
        return found
    # The VS Code / Cursor extension bundles the CLI; use the newest one.
    for root in (Path.home() / ".vscode" / "extensions", Path.home() / ".cursor" / "extensions"):
        hits = sorted(root.glob("anthropic.claude-code-*/resources/native-binary/claude*"),
                      key=lambda p: p.stat().st_mtime, reverse=True) if root.exists() else []
        for h in hits:
            if h.is_file():
                return str(h)
    return None


def find_codex(explicit: str | None = None) -> str | None:
    return explicit or shutil.which("codex")


def _clean_env(drop: tuple[str, ...]) -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in drop}


def _with_schema(user: str, schema: dict | None) -> str:
    """The schema travels as prompt text, so send it whole: length/count limits (maxLength, maxItems, ...) that
    simplify_schema strips for API structured output are exactly what the model needs to pass validation first
    time instead of being rejected and re-prompted."""
    if not schema:
        return user + "\n\nReturn only JSON. No prose, no code fences."
    return (user + "\n\nReturn only JSON matching this JSON Schema, respecting every limit in it (maxLength, "
            "maxItems, minItems, enum, required). No prose, no code fences.\n"
            + json.dumps(schema, ensure_ascii=False, separators=(",", ":")))


def _classify(message: str, provider: str) -> Exception:
    low = message.lower()
    if any(w in low for w in _LIMIT_WORDS):
        return FatalError(f"{provider}: subscription usage limit reached - wait for the reset, then retry the job. "
                          f"({message[:300]})", code="llm_limit")
    if any(w in low for w in _AUTH_WORDS):
        return FatalError(f"{provider}: not signed in. {message[:300]}", code="llm_auth")
    return RetryableError(f"{provider} failed: {message[:500]}", code="llm_unavailable")


class ClaudeCLI:
    provider = "claude_cli"

    def __init__(self, binary: str, model: str, effort: str | None, timeout_s: float):
        self.binary, self.model, self.effort, self.timeout_s = binary, model, effort, timeout_s

    def estimate_cost(self, prompt_chars: int, max_tokens: int) -> float:
        return 0.0

    def complete(self, *, system: str, user: str, schema: dict | None, max_tokens: int,
                 hints: dict | None = None) -> LLMResult:
        cmd = [self.binary, "-p", "--output-format", "json", "--model", self.model, "--tools", "",
               "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "",
               "--system-prompt", system]
        if self.effort:
            cmd += ["--effort", self.effort]
        with tempfile.TemporaryDirectory(prefix="ats-claude-") as cwd:
            try:
                p = subprocess.run(cmd, input=_with_schema(user, schema), capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=self.timeout_s, cwd=cwd,
                                   env=_clean_env(("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")))
            except subprocess.TimeoutExpired as e:
                raise RetryableError(f"claude CLI timed out after {self.timeout_s:.0f}s",
                                     code="llm_unavailable") from e
            except OSError as e:
                raise FatalError(f"cannot run claude CLI at {self.binary}: {e}", code="llm_unavailable") from e
        try:
            data = json.loads(p.stdout)
        except json.JSONDecodeError:
            raise _classify((p.stderr or p.stdout or f"exit {p.returncode}").strip(), "claude_cli") from None
        if data.get("is_error") or data.get("subtype") != "success":
            raise _classify(str(data.get("result") or data.get("subtype") or data), "claude_cli")
        usage = data.get("usage") or {}
        model = next(iter(data.get("modelUsage") or {}), self.model)
        return LLMResult(text=data.get("result", ""), input_tokens=usage.get("input_tokens", 0),
                         output_tokens=usage.get("output_tokens", 0), cost_usd=0.0,
                         request_id=data.get("session_id"), model=model)


class CodexCLI:
    provider = "codex_cli"

    def __init__(self, binary: str, model: str | None, timeout_s: float):
        self.binary, self.timeout_s = binary, timeout_s
        self.model = model or "codex-default"
        self._model_arg = model

    def estimate_cost(self, prompt_chars: int, max_tokens: int) -> float:
        return 0.0

    def complete(self, *, system: str, user: str, schema: dict | None, max_tokens: int,
                 hints: dict | None = None) -> LLMResult:
        prompt = f"{system}\n\n---\n\n{_with_schema(user, schema)}"
        with tempfile.TemporaryDirectory(prefix="ats-codex-") as cwd:
            out = Path(cwd) / "last.txt"
            cmd = [self.binary, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--color", "never",
                   "--output-last-message", str(out)]
            if self._model_arg:
                cmd += ["-m", self._model_arg]
            cmd.append("-")  # prompt from stdin
            try:
                p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=self.timeout_s, cwd=cwd,
                                   env=_clean_env(("OPENAI_API_KEY",)))
            except subprocess.TimeoutExpired as e:
                raise RetryableError(f"codex CLI timed out after {self.timeout_s:.0f}s",
                                     code="llm_unavailable") from e
            except OSError as e:
                raise FatalError(f"cannot run codex CLI at {self.binary}: {e}", code="llm_unavailable") from e
            text = out.read_text(encoding="utf-8", errors="replace").strip() if out.exists() else ""
        if p.returncode != 0 or not text:
            raise _classify((p.stderr or p.stdout or f"exit {p.returncode}").strip()[-800:], "codex_cli")
        return LLMResult(text=text, cost_usd=0.0, model=self.model)
