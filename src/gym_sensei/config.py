"""Central configuration. Every value can be overridden with an ATS_* environment variable or .env file."""
from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ATS_", env_file=str(PROJECT_ROOT / ".env"), extra="ignore")

    # ---- runtime -------------------------------------------------------
    env: Literal["dev", "test", "prod"] = "dev"
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'gym_sensei.db').as_posix()}"
    data_dir: Path = PROJECT_ROOT / "data"
    log_level: str = "INFO"

    # ---- storage -------------------------------------------------------
    storage_backend: Literal["local", "s3"] = "local"
    storage_root: Path = PROJECT_ROOT / "data" / "storage"
    s3_bucket: str = "gym-sensei"
    s3_endpoint_url: str | None = None
    s3_region: str = "us-east-1"

    # ---- LLM -------------------------------------------------------------
    # auto = Claude when an Anthropic credential exists, otherwise Ollama when reachable.
    # claude_cli / codex_cli use your Claude or ChatGPT *subscription* through the official CLI: no API bill.
    llm_provider: Literal["auto", "anthropic", "claude_cli", "codex_cli", "ollama", "fake"] = "auto"
    # The checker should be a *separate* evaluator (design V2 §B.5). auto = the other available provider,
    # else the same provider with the checker model.
    checker_provider: Literal["auto", "anthropic", "claude_cli", "codex_cli", "ollama", "fake"] = "auto"
    anthropic_writer_model: str = "claude-opus-5-5"
    anthropic_checker_model: str = "claude-sonnet-5-5"
    anthropic_writer_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    anthropic_checker_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    anthropic_use_fallbacks: bool = True
    ollama_base_url: str = "http://localhost:11434"
    ollama_writer_model: str = "qwen2.5:7b"
    ollama_checker_model: str = "gemma3:4b"
    ollama_timeout_s: float = 600.0
    claude_cli_path: str | None = None          # default: `claude` on PATH, else the VS Code extension's copy
    claude_cli_writer_model: str = "opus"
    claude_cli_checker_model: str = "sonnet"
    claude_cli_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    codex_cli_path: str | None = None           # default: `codex` on PATH
    codex_cli_model: str | None = None          # None = your ChatGPT plan's default model
    cli_timeout_s: float = 900.0

    # ---- render ----------------------------------------------------------------
    fps: int = 30                               # final check: must match the reel spec's fps
    # x264 speed preset for the export. CRF fixes the visual quality; faster presets only trade file size.
    video_preset: Literal["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"] = "medium"
    # Encoder threads per clip (0 = FFmpeg decides, i.e. all cores). Lower = less RAM and heat; same quality.
    ffmpeg_threads: int = 0
    # Reels (gym-sensei reel): optional ElevenLabs voice. Spends ElevenLabs credits; every beat is cached by text + settings.
    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str | None = None
    elevenlabs_model: str = "eleven_multilingual_v2"

    # ---- tools ------------------------------------------------------------------
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    tools_dir: Path = PROJECT_ROOT / "tools"

    # ---- limits / budgets ---------------------------------------------------------
    budget_usd_per_job: float = 0.0             # 0 = never make a paid Claude API call
    lease_seconds: int = 180
    max_task_attempts: int = 3
    worker_poll_s: float = 1.0

    # ---- derived -------------------------------------------------------------------
    def tool(self, name: str) -> str | None:
        """Resolve ffmpeg / ffprobe: explicit setting -> ./tools -> PATH."""
        explicit = {"ffmpeg": self.ffmpeg_path, "ffprobe": self.ffprobe_path}.get(name)
        if explicit:
            return explicit
        for cand in self.tools_dir.rglob(f"{name}*"):
            if cand.is_file() and cand.stem.lower() == name and cand.suffix.lower() in ("", ".exe"):
                return str(cand)
        return shutil.which(name)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.storage_root.mkdir(parents=True, exist_ok=True)
    return s
