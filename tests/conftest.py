"""Isolated settings per test session: temp DB + storage, fake LLM."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_TMP = Path(tempfile.mkdtemp(prefix="gym-test-"))
os.environ.update({
    "ATS_ENV": "test",
    "ATS_DATABASE_URL": f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    "ATS_DATA_DIR": str(_TMP / "data"),
    "ATS_STORAGE_ROOT": str(_TMP / "storage"),
    "ATS_LLM_PROVIDER": "fake",
    "ATS_CHECKER_PROVIDER": "fake",
    "ATS_ELEVENLABS_API_KEY": "",
    "ATS_TOOLS_DIR": str(ROOT / "tools"),
    "ATS_FPS": "30",
})


@pytest.fixture(scope="session", autouse=True)
def _db():
    from gym_sensei.db.session import init_db
    init_db()
    yield
    shutil.rmtree(_TMP, ignore_errors=True)


@pytest.fixture
def session():
    from gym_sensei.db.session import session_scope
    with session_scope() as s:
        yield s


@pytest.fixture
def user(session):
    from gym_sensei import services as svc
    u, key = svc.create_user(session, "tester")
    session.flush()
    u.raw_key = key  # type: ignore[attr-defined]
    return u


def has_ffmpeg() -> bool:
    from gym_sensei.config import get_settings
    s = get_settings()
    return bool(s.tool("ffmpeg") and s.tool("ffprobe"))
