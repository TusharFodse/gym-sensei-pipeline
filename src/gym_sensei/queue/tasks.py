"""Database-backed work queue with leases and fencing tokens (Operations.md §4 'Crash recovery').

* enqueue() is idempotent thanks to the (job, revision, stage, scene_key) unique constraint.
* claim() takes one eligible task (ready, or running with an expired lease) and issues a new attempt token.
* complete()/fail() succeed only while the caller still holds the lease with the same token, the job is not
  cancelled/deleted and the revision is still active. A stale worker therefore cannot finalize anything.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from gym_sensei.db.models import Event, Job, Task, utcnow
from gym_sensei.db.session import is_postgres
from gym_sensei.domain.states import ACTIVE, JobState, check_transition


@dataclass
class TaskSpec:
    stage: str
    scene_key: str = ""
    delay_s: float = 0.0


@dataclass
class Claimed:
    task_id: int
    job_id: str
    revision: int
    stage: str
    scene_key: str
    attempt: int
    token: int


@dataclass
class EventSpec:
    type: str
    message: str
    phase: str | None = None
    data: dict = field(default_factory=dict)


def _aware(dt: datetime | None) -> datetime | None:
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def emit(s: Session, job: Job, ev: EventSpec) -> None:
    job.event_seq = (job.event_seq or 0) + 1
    s.add(Event(job_id=job.id, seq=job.event_seq, type=ev.type, phase=ev.phase, message=ev.message, data=ev.data))


def set_state(s: Session, job: Job, state: JobState | str, message: str | None = None) -> None:
    state = JobState(state)
    if job.state == state:
        return
    check_transition(job.state, state)
    job.state = state
    emit(s, job, EventSpec("state", message or f"Job is {state.value}", phase=state.value, data={"state": state}))


def enqueue(s: Session, job: Job, specs: list[TaskSpec], max_attempts: int) -> None:
    for sp in specs:
        exists = s.scalar(select(Task.id).where(
            Task.job_id == job.id, Task.revision == job.active_revision, Task.stage == sp.stage,
            Task.scene_key == sp.scene_key))
        if exists:
            continue
        try:
            with s.begin_nested():
                s.add(Task(job_id=job.id, revision=job.active_revision, stage=sp.stage, scene_key=sp.scene_key,
                           max_attempts=max_attempts, run_after=utcnow() + timedelta(seconds=sp.delay_s)))
        except IntegrityError:
            pass  # concurrent enqueue of the same logical task: exactly one wins


def claim(s: Session, worker_id: str, lease_s: int) -> Claimed | None:
    now = utcnow()
    eligible = or_(
        and_(Task.status == "ready", Task.run_after <= now),
        and_(Task.status == "running", Task.lease_until < now),  # abandoned by a dead worker
    )
    q = select(Task).join(Job, Job.id == Task.job_id).where(
        eligible, Job.cancel_requested.is_(False), Job.deleted.is_(False),
        Task.revision == Job.active_revision, Job.state.in_([st.value for st in ACTIVE]),
    ).order_by(Task.run_after, Task.id).limit(1)
    if is_postgres():
        q = q.with_for_update(skip_locked=True, of=Task)
    task = s.scalars(q).first()
    if task is None:
        return None
    if task.status == "running" and task.attempt >= task.max_attempts:
        # The lease expired on the final attempt; do not loop forever.
        task.status = "failed"
        task.last_error = "lease expired on final attempt"
        return None
    # Conditional update = the claim. On SQLite this is the compare-and-set that replaces SKIP LOCKED.
    res = s.execute(update(Task).where(
        Task.id == task.id, Task.attempt_token == task.attempt_token, Task.status == task.status,
    ).values(status="running", lease_owner=worker_id, lease_until=now + timedelta(seconds=lease_s),
             attempt=Task.attempt + 1, attempt_token=Task.attempt_token + 1))
    if res.rowcount != 1:
        return None
    s.flush()
    s.refresh(task)
    return Claimed(task.id, task.job_id, task.revision, task.stage, task.scene_key, task.attempt, task.attempt_token)


def heartbeat(s: Session, c: Claimed, lease_s: int) -> bool:
    res = s.execute(update(Task).where(
        Task.id == c.task_id, Task.attempt_token == c.token, Task.status == "running",
    ).values(lease_until=utcnow() + timedelta(seconds=lease_s)))
    return res.rowcount == 1


def lock_job(s: Session, job_id: str) -> Job | None:
    q = select(Job).where(Job.id == job_id)
    if is_postgres():
        q = q.with_for_update()
    return s.scalars(q).first()


def fence(s: Session, c: Claimed) -> tuple[Task, Job] | None:
    """Return (task, job) only if this attempt may still commit results."""
    task = s.get(Task, c.task_id)
    job = lock_job(s, c.job_id)
    if task is None or job is None:
        return None
    if task.status != "running" or task.attempt_token != c.token:
        return None
    if job.cancel_requested or job.deleted or job.active_revision != c.revision:
        return None
    if _aware(task.lease_until) and _aware(task.lease_until) < utcnow() - timedelta(seconds=1):
        # Our lease expired; another worker may already hold it.
        return None
    return task, job


def complete(s: Session, task: Task) -> None:
    task.status = "succeeded"
    task.finished_at = utcnow()
    task.lease_owner = None
    task.lease_until = None


def retry_later(s: Session, task: Task, error: str, delay_s: float) -> None:
    task.status = "ready"
    task.last_error = error[:4000]
    task.lease_owner = None
    task.lease_until = None
    task.run_after = utcnow() + timedelta(seconds=delay_s)


def fail(s: Session, task: Task, error: str) -> None:
    task.status = "failed"
    task.last_error = error[:4000]
    task.finished_at = utcnow()
    task.lease_owner = None
    task.lease_until = None


def cancel_open_tasks(s: Session, job: Job) -> int:
    res = s.execute(update(Task).where(Task.job_id == job.id, Task.status.in_(["ready", "running"]))
                    .values(status="cancelled", finished_at=utcnow()))
    return res.rowcount or 0


def finish_cancellation(s: Session) -> None:
    """Move cancelling jobs to cancelled once no task can still commit."""
    for job in s.scalars(select(Job).where(Job.state == JobState.cancelling)).all():
        live = s.scalar(select(Task.id).where(
            Task.job_id == job.id, Task.status == "running", Task.lease_until > utcnow()))
        if not live:
            cancel_open_tasks(s, job)
            set_state(s, job, JobState.cancelled, "Cancelled. No output from this run will be published.")
