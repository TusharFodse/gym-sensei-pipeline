"""Job lifecycle (Operations.md §2). Transitions are enforced in one place."""
from __future__ import annotations

from enum import StrEnum


class JobState(StrEnum):
    queued = "queued"
    planning = "planning"
    writing = "writing"
    rendering = "rendering"
    assembling = "assembling"
    verifying = "verifying"
    needs_input = "needs_input"
    failed = "failed"
    cancelling = "cancelling"
    cancelled = "cancelled"
    ready_for_review = "ready_for_review"
    approved = "approved"


ACTIVE = {
    JobState.queued, JobState.planning, JobState.writing, JobState.rendering, JobState.assembling, JobState.verifying,
}
WAITING = {JobState.needs_input}
TERMINAL = {JobState.cancelled, JobState.ready_for_review, JobState.approved, JobState.failed}

_ALLOWED: dict[JobState, set[JobState]] = {
    JobState.queued: {JobState.planning, JobState.writing, JobState.rendering, JobState.assembling,
                      JobState.verifying},
    JobState.planning: {JobState.writing},
    JobState.writing: {JobState.rendering, JobState.needs_input},
    JobState.rendering: {JobState.assembling},
    JobState.assembling: {JobState.verifying},
    JobState.verifying: {JobState.ready_for_review},
    JobState.needs_input: {JobState.queued},
    JobState.failed: {JobState.queued},
    JobState.cancelling: {JobState.cancelled},
    JobState.cancelled: set(),
    JobState.ready_for_review: {JobState.approved},
    JobState.approved: set(),
}


class IllegalTransition(Exception):
    pass


def check_transition(src: str, dst: str) -> None:
    s, d = JobState(src), JobState(dst)
    if s == d:
        return
    if d == JobState.cancelling and (s in ACTIVE or s in WAITING):
        return
    if d == JobState.failed and s in ACTIVE:
        return
    if d not in _ALLOWED[s]:
        raise IllegalTransition(f"{s} -> {d} is not allowed")


# Pipeline stage -> job state shown while that stage runs.
STAGE_STATE = {
    # reels: planning -> writing (check; may pause) -> rendering (poses, frames) -> assembling (render) -> verifying
    "reel_script": JobState.planning,
    "reel_check": JobState.writing,
    "reel_assets": JobState.rendering,
    "reel_render": JobState.assembling,
    "verify_output": JobState.verifying,
}
