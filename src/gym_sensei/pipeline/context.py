"""What a stage receives and returns.

A stage does its slow work (LLM, TTS, rendering) *outside* any DB transaction and returns a StageResult. The worker
then opens one transaction, re-checks the lease/revision/cancel fence, and only then calls `persist` and enqueues
successors. A stage must therefore never write durable job state directly.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from gym_sensei.config import get_settings
from gym_sensei.db.models import Job, Revision
from gym_sensei.db.session import session_scope
from gym_sensei.providers.llm import CallContext, LLMGateway
from gym_sensei.queue.tasks import EventSpec, TaskSpec, emit

Persist = Callable[[Session, Job], "list[TaskSpec] | None"]


@dataclass
class StageResult:
    persist: Persist | None = None
    next: list[TaskSpec] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    final_state: str | None = None  # e.g. ready_for_review, awaiting_approval


@dataclass
class StageContext:
    job_id: str
    owner_id: str
    revision: int
    stage: str
    scene_key: str
    attempt: int
    request: dict
    settings: dict
    budget_usd: float
    profile: dict
    clarification: str | None
    brief: dict | None
    outline: dict | None
    _llm: LLMGateway | None = None

    @classmethod
    def load(cls, job_id: str, revision: int, stage: str, scene_key: str, attempt: int,
             llm: LLMGateway | None = None) -> "StageContext":
        with session_scope() as s:
            job = s.get(Job, job_id)
            rev = s.scalar(select(Revision).where(Revision.job_id == job_id, Revision.number == revision))
            assert job is not None and rev is not None
            return cls(job_id, job.owner_id, revision, stage, scene_key, attempt, dict(job.request),
                       dict(job.settings), job.budget_usd, dict(rev.profile), rev.clarification,
                       rev.brief, rev.outline, llm)

    # ---- helpers -----------------------------------------------------------------------------------
    @property
    def language(self) -> str:
        return self.settings["language"]

    @property
    def llm(self) -> LLMGateway:
        if self._llm is None:
            self._llm = LLMGateway.from_settings()
        return self._llm

    def call_ctx(self) -> CallContext:
        return CallContext(self.job_id, self.owner_id, self.budget_usd)

    @cached_property
    def workdir(self) -> Path:
        p = get_settings().data_dir / "work" / self.job_id / f"r{self.revision}" / \
            f"{self.stage}-{self.scene_key or 'job'}-a{self.attempt}"
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def storage_key(self, name: str, final: bool = False) -> str:
        """Attempt-specific keys for intermediate media; `final` keys for the delivered bundle."""
        part = "final" if final else f"{self.stage}/{self.scene_key or 'job'}/a{self.attempt}"
        return f"{self.owner_id}/{self.job_id}/r{self.revision}/{part}/{name}"

    def progress(self, message: str, **data) -> None:  # noqa: ANN003
        """Progress events are informational and committed immediately (not fenced)."""
        with session_scope() as s:
            job = s.get(Job, self.job_id)
            if job is not None and not job.deleted:
                emit(s, job, EventSpec("progress", message, phase=self.stage,
                                       data={"scene": self.scene_key, **data}))

    def cleanup(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)
