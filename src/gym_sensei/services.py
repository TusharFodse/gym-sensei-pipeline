"""Use-cases behind the CLI. Every function takes the authenticated owner and checks it."""
from __future__ import annotations

import hashlib
import json
import secrets

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from gym_sensei.config import PROJECT_ROOT, get_settings
from gym_sensei.db.models import ApiKey, Asset, Job, Revision, Task, User
from gym_sensei.domain.brief import JobRequest, ResolvedSettings
from gym_sensei.domain.errors import FatalError
from gym_sensei.domain.states import ACTIVE, WAITING, JobState
from gym_sensei.queue.tasks import EventSpec, TaskSpec, cancel_open_tasks, emit, enqueue, set_state
from gym_sensei.storage import get_storage


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str, next_action: str | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.next_action = status, code, message, next_action


def _not_found() -> ServiceError:
    return ServiceError(404, "not_found", "No such job.")


# ------------------------------------------------------------------------------------------- users / keys
def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def create_user(s: Session, name: str, admin: bool = False) -> tuple[User, str]:
    u = User(name=name, is_admin=admin)
    s.add(u)
    s.flush()
    raw = "ats_" + secrets.token_urlsafe(32)
    s.add(ApiKey(user_id=u.id, prefix=raw[:10], key_hash=hash_key(raw)))
    return u, raw


def user_for_key(s: Session, raw: str) -> User | None:
    k = s.scalar(select(ApiKey).where(ApiKey.key_hash == hash_key(raw), ApiKey.revoked.is_(False)))
    return s.get(User, k.user_id) if k else None


def get_or_create_local_user(s: Session) -> User:
    u = s.scalar(select(User).where(User.name == "local"))
    if u:
        return u
    u, _ = create_user(s, "local", admin=True)
    return u


# ------------------------------------------------------------------------------------------- jobs
def owned_job(s: Session, owner: User, job_id: str, lock: bool = False) -> Job:
    q = select(Job).where(Job.id == job_id, Job.owner_id == owner.id, Job.deleted.is_(False))
    job = s.scalars(q.with_for_update() if lock and s.bind.dialect.name == "postgresql" else q).first()
    if job is None:
        raise _not_found()  # hidden and absent look the same (no cross-owner probing)
    return job


def _fingerprint(req: JobRequest) -> str:
    return hashlib.sha256(json.dumps(req.model_dump(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _prompt_version(character: str) -> str:
    """Hash of what steers the writer and checker: the character's brand guide and the prompts in writer.py."""
    h = hashlib.sha256()
    for p in (PROJECT_ROOT / "assets" / "reels" / character / "brand.md",
              PROJECT_ROOT / "src" / "gym_sensei" / "reels" / "writer.py"):
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def frozen_profile(req: JobRequest) -> dict:
    """Pin everything that affects output on the revision."""
    from gym_sensei.providers.llm import resolve_provider_kinds

    st = get_settings()
    try:
        writer, checker = resolve_provider_kinds()
    except FatalError as e:
        raise ServiceError(503, "llm_unavailable", str(e), "Configure Claude or start Ollama, then retry.") from e
    models = {"anthropic": (st.anthropic_writer_model, st.anthropic_checker_model),
              "ollama": (st.ollama_writer_model, st.ollama_checker_model), "fake": ("fake-writer", "fake-checker"),
              "claude_cli": (st.claude_cli_writer_model, st.claude_cli_checker_model),
              "codex_cli": (st.codex_cli_model or "codex-default",) * 2}
    return {
        "writer": f"{writer}:{models[writer][0]}", "checker": f"{checker}:{models[checker][1]}",
        "reel": True, "frame_size": [1080, 1920], "reel_character": req.reel.character,
        "tts_provider": "narration" if req.reel.narration_id else "edge",
        "prompt_version": _prompt_version(req.reel.character),
    }


def create_job(s: Session, owner: User, req: JobRequest, idempotency_key: str) -> tuple[Job, bool]:
    if not idempotency_key or len(idempotency_key) > 128:
        raise ServiceError(422, "idempotency_key_required", "Send an Idempotency-Key header (1-128 chars).")
    fp = _fingerprint(req)
    existing = s.scalar(select(Job).where(Job.owner_id == owner.id, Job.idempotency_key == idempotency_key))
    if existing:
        if existing.request_fingerprint != fp:
            raise ServiceError(409, "idempotency_conflict", "This Idempotency-Key was used with a different request.",
                               "Use a new key for a new request.")
        return existing, False
    from gym_sensei.reels import ASSETS as REEL_ASSETS
    from gym_sensei.reels import narration as reel_narration

    st, reel = get_settings(), req.reel

    if not (REEL_ASSETS / reel.character / "hero.png").is_file():
        raise ServiceError(422, "unknown_character", f"No reel character named {reel.character}.")
    if not reel.spec and not (REEL_ASSETS / reel.character / "brand.md").is_file():
        raise ServiceError(422, "brand_guide_missing", "Add the character's brand.md or send a beat spec.")
    if reel.narration_id and reel_narration.path(owner.id, reel.narration_id) is None:
        raise ServiceError(422, "unknown_narration", "That narration file was not found.",
                           "Upload the narration again (gym-sensei reel-narration).")
    if reel.spec and not isinstance(reel.spec.get("beats"), list):
        raise ServiceError(422, "bad_reel_spec", "A reel spec needs a list of beats.")
    resolved = ResolvedSettings(target_minutes=round(reel.seconds / 60, 2))
    job = Job(owner_id=owner.id, idempotency_key=idempotency_key, request_fingerprint=fp, request=req.model_dump(),
              settings=resolved.model_dump(), state=JobState.queued, budget_usd=st.budget_usd_per_job)
    s.add(job)
    s.flush()
    s.add(Revision(job_id=job.id, number=1, profile=frozen_profile(req)))
    enqueue(s, job, [TaskSpec("reel_script")], st.max_task_attempts)
    emit(s, job, EventSpec("state", "Accepted. Your reel is queued.", phase="queued",
                           data={"state": "queued", "settings": resolved.model_dump()}))
    s.flush()
    return job, True


def snapshot(s: Session, job: Job) -> dict:
    rev = s.scalar(select(Revision).where(Revision.job_id == job.id, Revision.number == job.active_revision))
    failed = s.scalar(select(Task).where(Task.job_id == job.id, Task.revision == job.active_revision,
                                         Task.status == "failed").order_by(Task.id.desc()))
    counts: dict[str, int] = {}
    for t in s.scalars(select(Task).where(Task.job_id == job.id, Task.revision == job.active_revision)):
        counts[t.status] = counts.get(t.status, 0) + 1
    return {
        "id": job.id, "state": job.state, "revision": job.active_revision, "prompt": job.request["prompt"],
        "settings": job.settings, "profile": rev.profile if rev else None,
        "title": ((rev.outline or {}).get("reel") or {}).get("title") if rev else None,
        "tasks": counts, "warnings": job.warnings, "spent_usd": round(job.spent_usd or 0, 4),
        "budget_usd": job.budget_usd, "needs_input": job.needs_input,
        "error": {"code": job.error_code, "message": job.error_message,
                  "failed_stage": failed.stage if failed else None,
                  "retryable": job.state == JobState.failed and job.error_code not in _NON_RESUMABLE}
        if job.error_code else None,
        "ready": bool(rev and rev.manifest_key and job.state in (JobState.ready_for_review, JobState.approved)),
        "accepted_at": rev.accepted_at.isoformat() if rev and rev.accepted_at else None,
        "created_at": job.created_at.isoformat(), "updated_at": job.updated_at.isoformat(),
    }


_NON_RESUMABLE = {"unsuitable_topic", "llm_refusal", "budget_exceeded", "unknown_paid_outcome"}


def cancel(s: Session, owner: User, job_id: str) -> Job:
    job = owned_job(s, owner, job_id, lock=True)
    if job.state in (JobState.cancelled, JobState.cancelling):
        return job  # repeated cancel is safe
    if JobState(job.state) not in ACTIVE | WAITING:
        raise ServiceError(409, "not_cancellable", f"Job is {job.state}.")
    job.cancel_requested = True
    s.execute(update(Task).where(Task.job_id == job.id, Task.status == "ready").values(status="cancelled"))
    set_state(s, job, JobState.cancelling, "Cancelling. Running work is being stopped.")
    running = s.scalar(select(Task.id).where(Task.job_id == job.id, Task.status == "running"))
    if not running:
        cancel_open_tasks(s, job)
        set_state(s, job, JobState.cancelled, "Cancelled.")
    return job


def resume(s: Session, owner: User, job_id: str) -> Job:
    job = owned_job(s, owner, job_id, lock=True)
    if job.state != JobState.failed:
        raise ServiceError(409, "not_failed", f"Job is {job.state}; only failed jobs can be resumed.")
    if job.error_code in _NON_RESUMABLE:
        raise ServiceError(409, "not_resumable", f"Failure '{job.error_code}' cannot be resumed.",
                           "Create a new job with a corrected request.")
    tasks = s.scalars(select(Task).where(Task.job_id == job.id, Task.revision == job.active_revision,
                                         Task.status == "failed")).all()
    if not tasks:
        raise ServiceError(409, "nothing_to_resume", "No failed task in the current revision.")
    if job.error_code == "export_invalid" and any(t.stage == "verify_output" for t in tasks):
        # a reel bundle that failed its final check is rebuilt, not re-checked: render again, then verify fresh
        render = s.scalar(select(Task).where(Task.job_id == job.id, Task.revision == job.active_revision,
                                             Task.stage == "reel_render"))
        if render is not None:
            for t in tasks:
                if t.stage == "verify_output":
                    s.delete(t)
            render.status, render.lease_owner, render.lease_until = "ready", None, None
            render.max_attempts = render.attempt + get_settings().max_task_attempts
            tasks = []
    for t in tasks:
        t.status, t.max_attempts, t.lease_owner, t.lease_until = "ready", t.attempt + get_settings().max_task_attempts, \
            None, None
    job.error_code, job.error_message = None, None
    set_state(s, job, JobState.queued, "Resuming from the failed stage.")
    return job


def reel_review(s: Session, owner: User, job_id: str, revision: int, *, accept: bool = False,
                spec: dict | None = None) -> Job:
    """A reel paused for review: accept the checker's notes, or replace the script (checked again)."""
    job = owned_job(s, owner, job_id, lock=True)
    if job.state != JobState.needs_input or (job.needs_input or {}).get("code") != "reel_review":
        raise ServiceError(409, "not_waiting_for_review", f"Job is {job.state}.")
    if job.active_revision != revision:
        raise ServiceError(412, "stale_revision", "This reel changed. Reload before continuing.")
    rev = s.scalar(select(Revision).where(Revision.job_id == job.id, Revision.number == job.active_revision))
    outline = dict(rev.outline or {})
    if spec is not None:
        if not isinstance(spec.get("beats"), list) or not spec["beats"]:
            raise ServiceError(422, "bad_reel_spec", "A reel spec needs a list of beats.")
        from gym_sensei.reels import ASSETS as REEL_ASSETS
        from gym_sensei.reels.writer import validate

        if problems := validate(json.loads(json.dumps(spec)), REEL_ASSETS / job.request["reel"]["character"]):
            raise ServiceError(422, "bad_reel_spec", "; ".join(problems[:5]))
        outline["reel"] = {**spec, "character": job.request["reel"]["character"]}
        outline["reel"].pop("review_accepted", None)
        # its own key: the first check already finished on this revision, and enqueue() skips a task that exists
        nxt = TaskSpec("reel_check", f"v{outline.get('version', 0) + 1}")
    elif accept:
        outline["reel"] = {**outline["reel"], "review_accepted": True}
        nxt = TaskSpec("reel_assets")
    else:
        raise ServiceError(422, "choose_action", "Accept the notes or send an edited script.")
    outline["version"] = outline.get("version", 0) + 1
    rev.outline = outline
    job.needs_input, job.error_code, job.error_message = None, None, None
    set_state(s, job, JobState.queued, "Review received. Continuing the reel.")
    enqueue(s, job, [nxt], get_settings().max_task_attempts)
    return job


def accept(s: Session, owner: User, job_id: str, revision: int) -> Job:
    from gym_sensei.db.models import utcnow
    job = owned_job(s, owner, job_id, lock=True)
    if job.state != JobState.ready_for_review:
        raise ServiceError(409, "not_ready", f"Job is {job.state}.")
    if revision != job.active_revision:
        raise ServiceError(412, "stale_revision", "Review the current revision before accepting it.")
    rev = s.scalar(select(Revision).where(Revision.job_id == job.id, Revision.number == revision))
    rev.accepted_by, rev.accepted_at = owner.id, utcnow()
    set_state(s, job, JobState.approved, "Accepted by the creator. Publishing stays manual.")
    return job


def delete(s: Session, owner: User, job_id: str) -> None:
    job = owned_job(s, owner, job_id, lock=True)
    job.deleted = True
    job.cancel_requested = True
    cancel_open_tasks(s, job)
    get_storage().delete_prefix(f"{owner.id}/{job.id}")


def output(s: Session, owner: User, job_id: str) -> dict:
    job = owned_job(s, owner, job_id)
    rev = s.scalar(select(Revision).where(Revision.job_id == job.id, Revision.number == job.active_revision))
    if job.state not in (JobState.ready_for_review, JobState.approved) or not rev.manifest_key:
        raise ServiceError(409, "not_ready", f"No verified output yet (state: {job.state}).",
                           "Wait for ready_for_review, or check the job's error and next action.")
    files = {a.kind: a for a in s.scalars(select(Asset).where(Asset.job_id == job.id,
                                                              Asset.revision == job.active_revision,
                                                              Asset.scene_key == ""))}
    return {"job_id": job.id, "revision": rev.number, "metadata": rev.metadata_, "warnings": job.warnings,
            "files": {k: {"sha256": a.digest, "bytes": a.size, "storage_key": a.storage_key}
                      for k, a in files.items()}}
