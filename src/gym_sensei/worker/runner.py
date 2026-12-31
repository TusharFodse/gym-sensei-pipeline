"""Worker: claim -> heartbeat -> run stage (no transaction held) -> fenced commit of results + successors."""
from __future__ import annotations

import logging
import os
import random
import socket
import threading
import time
import traceback

from gym_sensei.config import get_settings
from gym_sensei.db.session import session_scope
from gym_sensei.domain.errors import FatalError, NeedsInput, RetryableError
from gym_sensei.domain.states import STAGE_STATE, IllegalTransition, JobState
from gym_sensei.pipeline.context import StageContext
from gym_sensei.pipeline.registry import resolve
from gym_sensei.providers.llm import LLMGateway
from gym_sensei.queue import tasks as q

log = logging.getLogger("gym_sensei.worker")


class Worker:
    def __init__(self, worker_id: str | None = None, llm: LLMGateway | None = None):
        self.id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{random.randint(1000, 9999)}"
        self.llm = llm
        self.settings = get_settings()

    # ------------------------------------------------------------------------------------------------
    def run_forever(self, stop: threading.Event | None = None, until_idle_for: float | None = None) -> None:
        stop = stop or threading.Event()
        idle_since = time.monotonic()
        log.info("worker %s started", self.id)
        while not stop.is_set():
            ran = self.run_once()
            with session_scope() as s:
                q.finish_cancellation(s)
            if ran:
                idle_since = time.monotonic()
                continue
            if until_idle_for is not None and time.monotonic() - idle_since > until_idle_for:
                return
            stop.wait(self.settings.worker_poll_s)

    def run_once(self) -> bool:
        with session_scope() as s:
            c = q.claim(s, self.id, self.settings.lease_seconds)
            if c is None:
                return False
            job = q.lock_job(s, c.job_id)
            target = STAGE_STATE.get(c.stage)
            if job is not None and target is not None:
                try:
                    q.set_state(s, job, target)
                except IllegalTransition:
                    pass
        log.info("claimed %s/%s %s %s attempt %d", c.job_id, c.revision, c.stage, c.scene_key, c.attempt)
        self._execute(c)
        return True

    # ------------------------------------------------------------------------------------------------
    def _heartbeat(self, c: q.Claimed, done: threading.Event) -> None:
        interval = max(5.0, self.settings.lease_seconds / 3)
        while not done.wait(interval):
            with session_scope() as s:
                if not q.heartbeat(s, c, self.settings.lease_seconds):
                    log.warning("lost lease on task %s; results will be discarded", c.task_id)
                    return

    def _execute(self, c: q.Claimed) -> None:
        done = threading.Event()
        hb = threading.Thread(target=self._heartbeat, args=(c, done), daemon=True)
        hb.start()
        ctx: StageContext | None = None
        try:
            ctx = StageContext.load(c.job_id, c.revision, c.stage, c.scene_key, c.attempt, self.llm)
            result = resolve(c.stage)(ctx)
        except NeedsInput as e:
            self._finish_error(c, e, kind="needs_input")
        except RetryableError as e:
            self._finish_error(c, e, kind="retry")
        except FatalError as e:
            self._finish_error(c, e, kind="fatal")
        except Exception as e:  # noqa: BLE001 - unexpected bugs: bounded retries, then fail loudly
            log.exception("unexpected error in %s", c.stage)
            err = RetryableError(f"{type(e).__name__}: {e}", code="internal_error",
                                 data={"trace": traceback.format_exc()[-2000:]})
            self._finish_error(c, err, kind="retry")
        else:
            self._finish_ok(c, result)
            if ctx:
                ctx.cleanup()
        finally:
            done.set()

    def _finish_ok(self, c: q.Claimed, result) -> None:  # noqa: ANN001
        with session_scope() as s:
            fenced = q.fence(s, c)
            if fenced is None:
                log.warning("stale attempt %s/%s token %d discarded", c.stage, c.scene_key, c.token)
                return
            task, job = fenced
            extra = result.persist(s, job) if result.persist else None
            q.complete(s, task)
            if result.warnings:
                job.warnings = list(dict.fromkeys([*(job.warnings or []), *result.warnings]))
                for w in result.warnings:
                    q.emit(s, job, q.EventSpec("warning", w, phase=c.stage))
            nxt = [*result.next, *(extra or [])]
            q.enqueue(s, job, nxt, self.settings.max_task_attempts)
            q.emit(s, job, q.EventSpec("progress", f"{c.stage} done", phase=c.stage,
                                       data={"scene": c.scene_key, "stage_done": c.stage}))
            if result.final_state:
                q.set_state(s, job, result.final_state,
                            "Ready for your review. Nothing is published automatically."
                            if result.final_state == JobState.ready_for_review else None)
            elif nxt and (target := STAGE_STATE.get(nxt[0].stage)):
                try:
                    q.set_state(s, job, target)
                except IllegalTransition:
                    pass

    def _finish_error(self, c: q.Claimed, e: Exception, kind: str) -> None:
        code = getattr(e, "code", "error")
        msg = str(e)
        log.warning("%s %s/%s: %s (%s)", kind, c.stage, c.scene_key, msg, code)
        with session_scope() as s:
            fenced = q.fence(s, c)
            if fenced is None:
                return
            task, job = fenced
            if kind == "retry" and task.attempt < task.max_attempts:
                delay = min(300.0, 5 * 2 ** (task.attempt - 1)) * random.uniform(0.8, 1.2)
                q.retry_later(s, task, f"{code}: {msg}", delay)
                q.emit(s, job, q.EventSpec("warning", f"{c.stage} will retry in {delay:.0f}s: {msg[:200]}",
                                           phase=c.stage, data={"code": code, "attempt": task.attempt}))
                return
            q.fail(s, task, f"{code}: {msg}")
            job.error_code, job.error_message = code, msg[:2000]
            if kind == "needs_input":
                job.needs_input = {"code": code, "message": msg, **getattr(e, "data", {})}
                try:
                    q.set_state(s, job, JobState.needs_input, msg)
                    return
                except IllegalTransition:
                    pass
            q.set_state(s, job, JobState.failed, f"Failed at {c.stage}: {msg[:300]}")
            q.emit(s, job, q.EventSpec("error", msg[:1000], phase=c.stage,
                                       data={"code": code, **{k: v for k, v in getattr(e, 'data', {}).items()
                                                              if k != 'trace'}}))
