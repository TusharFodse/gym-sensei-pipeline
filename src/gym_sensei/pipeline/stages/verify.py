"""verify_output: decode the whole bundle, check it, then swap in the manifest. Acceptance stays with the creator."""
from __future__ import annotations

import json
import re

from sqlalchemy import select

from gym_sensei.config import get_settings
from gym_sensei.db.models import Asset, Revision
from gym_sensei.db.session import session_scope
from gym_sensei.domain.errors import FatalError, RetryableError
from gym_sensei.media import captions, ffmpeg
from gym_sensei.pipeline.context import StageContext, StageResult
from gym_sensei.storage import get_storage, sha256_file

FINAL_KINDS = ("video", "subtitles", "thumbnail", "metadata", "sources")


def _assets(job_id: str, revision: int) -> dict[tuple[str, str], Asset]:
    with session_scope() as s:
        rows = s.scalars(select(Asset).where(Asset.job_id == job_id, Asset.revision == revision)).all()
        return {(a.scene_key, a.kind): a for a in rows}


def run_verify_output(ctx: StageContext) -> StageResult:
    s = get_settings()
    assets = _assets(ctx.job_id, ctx.revision)
    missing = [k for k in FINAL_KINDS if ("", k) not in assets]
    if missing:
        raise FatalError(f"bundle incomplete: {missing}", code="bundle_incomplete")
    store, wd = get_storage(), ctx.workdir
    video = store.get_to_path(assets[("", "video")].storage_key, wd / "reel.mp4")
    srt = store.get_to_path(assets[("", "subtitles")].storage_key, wd / "captions.srt")
    for kind in FINAL_KINDS:
        p = video if kind == "video" else srt if kind == "subtitles" else \
            store.get_to_path(assets[("", kind)].storage_key, wd / kind)
        if sha256_file(p) != assets[("", kind)].digest:
            raise RetryableError(f"{kind} failed its integrity check", code="bundle_corrupt")

    ctx.progress("Decoding the full export")
    info = ffmpeg.probe(video)
    types = [st["codec_type"] for st in info["streams"]]
    problems = []
    if types.count("video") != 1 or types.count("audio") != 1 or types.count("subtitle") != 1:
        problems.append(f"streams {types}")
    v = next(st for st in info["streams"] if st["codec_type"] == "video")
    expect_w, expect_h = ctx.profile["frame_size"]
    if (v["width"], v["height"]) != (expect_w, expect_h):
        problems.append(f"size {v['width']}x{v['height']}")
    num, den = map(int, v["r_frame_rate"].split("/"))
    if abs(num / den - s.fps) > 0.01:
        problems.append(f"fps {num}/{den}")
    sd = ffmpeg.stream_durations(video)
    if abs(sd.get("video", 0) - sd.get("audio", 0)) > 0.1:
        problems.append(f"A/V duration differs by {abs(sd.get('video', 0) - sd.get('audio', 0)):.2f}s")
    total = float(info["format"]["duration"])
    expected = assets[("", "video")].duration_s or total
    if abs(total - expected) > 0.15:
        problems.append(f"duration {total:.2f}s vs timeline {expected:.2f}s")
    ffmpeg.full_decode(video)

    cues = []
    for block in srt.read_text(encoding="utf-8").strip().split("\n\n"):
        m = re.search(r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)\n(.*)", block, re.S)
        if m:
            g = list(map(int, m.groups()[:8]))
            cues.append(captions.Cue(g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000, g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000,
                                     m.group(9).replace("\n", " ")))
    problems += [f"captions: {p}" for p in captions.validate(cues, total)[:5]]
    if not cues:
        problems.append("captions are empty")
    if problems:
        raise FatalError("final export failed verification: " + "; ".join(problems), code="export_invalid",
                         data={"problems": problems})

    manifest = {
        "job_id": ctx.job_id, "revision": ctx.revision, "duration_s": round(total, 3),
        "target_s": ctx.settings["target_minutes"] * 60, "profile": ctx.profile,
        "files": {k: {"key": assets[("", k)].storage_key, "sha256": assets[("", k)].digest,
                      "bytes": assets[("", k)].size} for k in FINAL_KINDS},
        "checks": {"full_decode": "pass", "streams": types, "av_diff_s": round(abs(sd.get("video", 0) -
                                                                                  sd.get("audio", 0)), 3),
                   "caption_cues": len(cues)},
        "warnings": [],
    }
    mp = wd / "manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    key = ctx.storage_key("manifest.json", final=True)
    digest, size = store.put_file(key, mp)

    def persist(sess, job):  # noqa: ANN001, ANN202
        sess.add(Asset(owner_id=job.owner_id, job_id=job.id, revision=job.active_revision, kind="manifest",
                       storage_key=key, digest=digest, size=size))
        rev = sess.scalar(select(Revision).where(Revision.job_id == job.id, Revision.number == job.active_revision))
        rev.manifest_key = key  # the atomic pointer swap that makes this revision the current result
    return StageResult(persist=persist, final_state="ready_for_review")
