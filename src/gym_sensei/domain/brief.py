"""What a reel job accepts."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ReelOptions(BaseModel):
    """Vertical motion-graphics reel (opt-in). With a beat spec the script is the creator's; without one the
    character's brand guide and the writer model draft it from the prompt."""
    model_config = {"extra": "forbid"}
    character: str = Field("gym_sensei", pattern=r"^[a-z0-9_]{2,40}$")
    spec: dict | None = None
    seconds: int = Field(60, ge=15, le=180)
    day: int | None = Field(default=None, ge=1, le=365)
    total: int | None = Field(default=None, ge=1, le=365)
    narration_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class JobRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=2000)
    reel: ReelOptions = Field(default_factory=ReelOptions)


class ResolvedSettings(BaseModel):
    language: str = "hi"
    target_minutes: float
