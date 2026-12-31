"""Reel jobs through the real queue: services -> worker stages -> verify_output, with stubbed LLM calls.

The browser render is replaced by a tiny real MP4, so the delivery checks (streams, size, captions, full decode,
manifest) still run for real.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select

from gym_sensei import services as svc
from gym_sensei.db.models import Task, User
from gym_sensei.db.session import session_scope
from gym_sensei.domain.brief import JobRequest
from gym_sensei.worker.runner import Worker
from tests.conftest import has_ffmpeg

SPEC = Path(__file__).resolve().parents[1] / "assets" / "reels" / "gym_sensei" / "day01.json"
PROMPT = "Gym Sensei Day 1"


def day1_spec() -> dict:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    spec.pop("narration", None)
    return spec


@pytest.fixture
def owner() -> User:
    with session_scope() as s:
        return svc.create_user(s, "reel-" + uuid.uuid4().hex[:10])[0]


def create(owner: User, key: str | None = None, prompt: str = PROMPT, **reel) -> tuple[str, bool]:
    req = JobRequest(prompt=prompt, reel={"character": "gym_sensei", "spec": day1_spec(), **reel})
    with session_scope() as s:
        job, created = svc.create_job(s, owner, req, key or uuid.uuid4().hex)
        return job.id, created


def snap(owner: User, job_id: str) -> dict:
    with session_scope() as s:
        return svc.snapshot(s, svc.owned_job(s, owner, job_id))


def run(owner: User, job_id: str, until: set[str], steps: int = 10) -> dict:
    w = Worker()
    for _ in range(steps):
        if (job := snap(owner, job_id))["state"] in until:
            return job
        assert w.run_once(), f"nothing to claim, but the job is still {job['state']}"
    return snap(owner, job_id)


def review(owner: User, job_id: str, **kw) -> None:
    with session_scope() as s:
        svc.reel_review(s, owner, job_id, 1, **kw)


def ready(job_id: str) -> list[str]:
    with session_scope() as s:
        return list(s.scalars(select(Task.stage).where(Task.job_id == job_id, Task.status == "ready")))


@pytest.fixture(autouse=True)
def _leave_no_work():
    """The queue is shared by the whole session: cancel what a test leaves behind."""
    yield
    with session_scope() as s:
        for t in s.scalars(select(Task).where(Task.status == "ready")):
            t.status = "cancelled"


def fake_render(spec_path, out_dir, progress=print, preview=None):
    from gym_sensei.media import ffmpeg

    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg.ffmpeg("-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30:d=2", "-f", "lavfi",
                  "-i", "sine=f=220:d=2", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                  "-c:a", "aac", str(out_dir / "reel.mp4"))
    (out_dir / "captions.srt").write_text("1\n00:00:00,100 --> 00:00:01,500\nGym membership le li?\n\n",
                                          encoding="utf-8")
    ffmpeg.ffmpeg("-i", str(out_dir / "reel.mp4"), "-frames:v", "1", str(out_dir / "thumbnail.png"))
    return {"resolution": "1080x1920", "voice": "test", "music": "test", "graphics": "test"}


def test_request_is_validated(owner):
    with pytest.raises(svc.ServiceError) as e:
        create(owner, character="nobody")
    assert e.value.code == "unknown_character"
    with pytest.raises(svc.ServiceError) as e:
        create(owner, narration_id="0" * 64)
    assert e.value.code == "unknown_narration"
    job_id, _ = create(owner)
    profile = snap(owner, job_id)["profile"]
    assert profile["frame_size"] == [1080, 1920] and profile["reel_character"] == "gym_sensei"


def test_create_is_idempotent(owner):
    first, created = create(owner, key="same")
    again, created_again = create(owner, key="same")
    assert first == again and created and not created_again
    with pytest.raises(svc.ServiceError) as e:
        create(owner, key="same", prompt="something else")
    assert e.value.code == "idempotency_conflict"


def test_jobs_are_private_to_their_owner(owner):
    job_id, _ = create(owner)
    with session_scope() as s:
        other = svc.create_user(s, "other")[0]
    with pytest.raises(svc.ServiceError) as e:
        snap(other, job_id)
    assert e.value.status == 404


def test_review_pause_then_accept(owner, monkeypatch):
    from gym_sensei.reels import writer

    monkeypatch.setattr(writer, "review", lambda spec, char: ["Line 18: joke could read as a delivery claim"])
    job_id, _ = create(owner)
    job = run(owner, job_id, {"needs_input"})
    assert job["needs_input"]["code"] == "reel_review" and job["needs_input"]["issues"]
    review(owner, job_id, accept=True)
    assert snap(owner, job_id)["state"] == "queued" and ready(job_id) == ["reel_assets"]


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg required")
def test_edited_script_is_checked_again_and_finishes(owner, monkeypatch):
    """Regression: an edited reel stayed queued forever, because its second reel_check was never enqueued."""
    from gym_sensei import reels
    from gym_sensei.reels import writer

    seen: list[str] = []

    def checker(spec, char):
        seen.append(spec["title"])
        return [] if spec["title"] == "second edit" else ["Line 1: not accurate"]

    monkeypatch.setattr(writer, "review", checker)
    monkeypatch.setattr(reels, "render", fake_render)
    job_id, _ = create(owner)
    for title in ("first edit", "second edit"):  # the first edit is still wrong, so the reel pauses twice
        assert run(owner, job_id, {"needs_input", "failed"})["state"] == "needs_input"
        review(owner, job_id, spec={**day1_spec(), "title": title})
        assert ready(job_id) == ["reel_check"]
    job = run(owner, job_id, {"ready_for_review", "needs_input", "failed"})
    assert job["state"] == "ready_for_review", job
    assert seen[1:] == ["first edit", "second edit"] and job["title"] == "second edit"


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg required")
def test_reel_runs_to_review_and_is_accepted(owner, monkeypatch):
    from gym_sensei import reels
    from gym_sensei.reels import writer

    monkeypatch.setattr(writer, "review", lambda spec, char: [])
    monkeypatch.setattr(reels, "render", fake_render)
    job_id, _ = create(owner)
    job = run(owner, job_id, {"ready_for_review", "failed"})
    assert job["state"] == "ready_for_review" and job["ready"], job
    with session_scope() as s:
        files = svc.output(s, owner, job_id)["files"]
        assert set(files) == {"video", "subtitles", "thumbnail", "metadata", "sources", "manifest"}
        assert svc.accept(s, owner, job_id, 1).state == "approved"


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg required")
def test_failed_export_check_renders_again_on_resume(owner, monkeypatch):
    from gym_sensei import reels
    from gym_sensei.reels import writer

    def broken(*a, **kw):
        meta = fake_render(*a, **kw)
        (a[1] / "captions.srt").write_text("1\n00:00:00,100 --> 00:00:09,000\nPast the end\n\n", encoding="utf-8")
        return meta

    monkeypatch.setattr(writer, "review", lambda spec, char: [])
    monkeypatch.setattr(reels, "render", broken)
    job_id, _ = create(owner)
    job = run(owner, job_id, {"ready_for_review", "failed"})
    assert job["state"] == "failed" and job["error"]["code"] == "export_invalid", job
    monkeypatch.setattr(reels, "render", fake_render)
    with session_scope() as s:
        svc.resume(s, owner, job_id)
    assert run(owner, job_id, {"ready_for_review", "failed"})["state"] == "ready_for_review"


def test_cancel_stops_queued_work(owner):
    job_id, _ = create(owner)
    with session_scope() as s:
        assert svc.cancel(s, owner, job_id).state == "cancelled"
    assert ready(job_id) == []
