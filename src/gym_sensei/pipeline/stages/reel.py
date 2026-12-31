"""Reel jobs (request.reel): a vertical motion-graphics video for one character, run as pipeline stages.

reel_script  -> the creator's beat spec, or a draft written from the character's brand guide
reel_check   -> checker model reviews every line against the guide's accuracy and safety rules; open issues pause
                the job (needs_input "reel_review") until the creator edits the spec or accepts it
reel_assets  -> missing poses drawn by the Codex image tool, movement sheets smoothed with RIFE (local GPU)
reel_render  -> voice (creator's narration or TTS), music, frame-by-frame render, full-export check, bundle
verify_output (shared) -> decodes the bundle and swaps in the manifest; acceptance stays with the creator

Every stage does its slow work in the attempt workdir and returns a StageResult; durable state changes only in persist.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from sqlalchemy import select

from gym_sensei.db.models import Asset, Revision
from gym_sensei.domain.errors import FatalError
from gym_sensei.domain.states import JobState
from gym_sensei.media import ffmpeg
from gym_sensei.pipeline.context import StageContext, StageResult
from gym_sensei.queue.tasks import TaskSpec, set_state
from gym_sensei.storage import get_storage

AI_NOTE = "Animated with AI-generated character art. Voice and visuals are synthetic."


def _char(ctx: StageContext) -> Path:
    from gym_sensei.reels import ASSETS

    char = ASSETS / ctx.request["reel"]["character"]
    if not (char / "hero.png").is_file():
        raise FatalError(f"Character art missing: {char.name}", code="reel_assets")
    return char


def _spec(ctx: StageContext) -> dict:
    spec = (ctx.outline or {}).get("reel")
    if not spec:
        raise FatalError("The reel has no script yet.", code="reel_missing_spec")
    return spec


def _set_outline(spec: dict, **extra):  # noqa: ANN003
    def persist(s, job):  # noqa: ANN001, ANN202
        rev = s.scalar(select(Revision).where(Revision.job_id == job.id, Revision.number == job.active_revision))
        version = (rev.outline or {}).get("version", 0) + 1
        rev.outline = {"reel": spec, "version": version, **extra}
    return persist


def run_script(ctx: StageContext) -> StageResult:
    from gym_sensei.reels.writer import draft, validate

    opts, char = ctx.request["reel"], _char(ctx)
    if opts.get("spec"):
        spec = json.loads(json.dumps(opts["spec"]))
        spec["character"] = char.name
        problems = validate(spec, char)
        if problems:
            raise FatalError("The reel script has problems:\n- " + "\n- ".join(problems[:12]), code="reel_spec_invalid")
        ctx.progress(f"Using the creator's script: {len(spec['beats'])} beats")
    else:
        ctx.progress("Writing the reel from the brand guide")
        try:
            spec = draft(ctx.request["prompt"], char, seconds=opts.get("seconds", 60), day=opts.get("day"),
                         total=opts.get("total") or (25 if opts.get("day") else None), progress=ctx.progress)
        except ValueError as e:
            raise FatalError(str(e)[:1500], code="reel_write_failed") from e
    spec.pop("review", None)
    return StageResult(persist=_set_outline(spec), next=[TaskSpec("reel_check")])


def run_check(ctx: StageContext) -> StageResult:
    from gym_sensei.reels.writer import review

    spec, char = _spec(ctx), _char(ctx)
    if spec.get("review_accepted"):
        issues: list[str] = []
        ctx.progress("Fact notes were accepted by the creator")
    else:
        ctx.progress(f"Checking {len(spec['beats'])} lines against the accuracy and safety rules")
        try:
            issues = review(spec, char)
        except ValueError as e:  # an unreadable checker reply is an open question, not a pass
            issues = [f"The fact checker's reply could not be read ({str(e)[:120]}). Review the script yourself."]

    def persist(s, job):  # noqa: ANN001, ANN202
        rev = s.scalar(select(Revision).where(Revision.job_id == job.id, Revision.number == job.active_revision))
        rev.outline = {**(rev.outline or {}), "issues": issues}
        if issues:
            msg = (f"{len(issues)} line{'s' if len(issues) > 1 else ''} need your decision before the reel is made. "
                   "Edit the script or accept the notes.")
            job.needs_input = {"code": "reel_review", "message": msg, "issues": issues}
            set_state(s, job, JobState.needs_input, msg)
            return []
        job.needs_input = None
        return [TaskSpec("reel_assets")]

    return StageResult(persist=persist)


def _actor_names(spec: dict) -> set[str]:
    names: set[str] = set()
    for b in spec["beats"]:
        a = b.get("actor") or []
        names.update([a] if isinstance(a, str) else a)
    names.discard("hero")
    return names


def run_assets(ctx: StageContext) -> StageResult:
    from gym_sensei.reels import poses

    spec, char = _spec(ctx), _char(ctx)
    gen = char / "gen"
    if spec.get("new_poses"):
        poses.add_poses(char, spec["new_poses"])
    missing = sorted(n for n in _actor_names(spec) if not (gen / f"{n}.png").is_file())
    if missing:
        ctx.progress(f"Drawing {len(missing)} new pose(s) with the Codex image tool: {', '.join(missing)}")
        poses.main(char, missing, progress=ctx.progress)
    still = sorted(n for n in _actor_names(spec) if not (gen / f"{n}.png").is_file())
    if still:
        raise FatalError(f"These poses could not be drawn: {', '.join(still)}", code="reel_poses_missing")
    sheets_file = gen / "sheets.json"
    sheets = json.loads(sheets_file.read_text(encoding="utf-8")) if sheets_file.is_file() else {}
    used = [[b["actor"]] if isinstance(b.get("actor"), str) else list(b.get("actor") or []) for b in spec["beats"]]
    has_rig = (char / "rig" / "rig.json").is_file()
    for name, d in sheets.items():
        if d["frames"] in used and has_rig and name.startswith("walk") and not d.get("rig"):
            from gym_sensei.reels import walk_rig

            ctx.progress(f"Generating articulated IK walk cycle for {name}")
            ctx.progress(walk_rig.render_cycle(char, name))
        elif d["frames"] in used and not d.get("dense"):
            ctx.progress(f"Smoothing the {name} movement with RIFE")
            ctx.progress(poses.interpolate(char, name, between=3 if d.get("loop") else 8, tta=True))
    return StageResult(next=[TaskSpec("reel_render")])


def run_render(ctx: StageContext) -> StageResult:
    from gym_sensei.reels import narration, render

    spec, opts = dict(_spec(ctx)), ctx.request["reel"]
    wd = ctx.workdir
    if opts.get("narration_id"):
        audio = narration.path(ctx.owner_id, opts["narration_id"])
        if audio is None:
            raise FatalError("The narration file for this reel is missing.", code="narration_missing")
        spec["narration"] = str(audio)
    spec.pop("review", None)
    spec_path = wd / "spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    out = wd / "reel"
    meta = render(spec_path, out, progress=ctx.progress)  # measured voice -> timeline -> frames -> verified mp4
    srt = out / "captions.srt"
    final = wd / "reel.mp4"
    ffmpeg.ffmpeg("-i", str(out / "reel.mp4"), "-i", str(srt), "-map", "0:v", "-map", "0:a", "-map", "1:s",
                  "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=hin",
                  "-metadata:s:a:0", "language=hin", "-movflags", "+faststart", str(final))
    total = ffmpeg.duration(final)
    publish = spec.get("publish") or {}
    metadata = {
        "title": (publish.get("title") or spec.get("title") or ctx.request["prompt"])[:100],
        "short_title": publish.get("short_title", ""), "thumbnail_text": publish.get("thumbnail_text", ""),
        "description": "\n\n".join(x for x in [publish.get("caption", ""), " ".join(publish.get("hashtags", [])),
                                               publish.get("cta", ""), AI_NOTE] if x)[:5000],
        "hashtags": publish.get("hashtags", []), "language": "hi", "duration_s": round(total, 2),
        "format": "reel_9x16", "resolution": meta.get("resolution"), "voice": meta.get("voice"),
        "voice_credit": spec.get("voice_credit", ""), "music": meta.get("music"),
        "made_for_kids": False, "contains_synthetic_media": True, "ai_disclosure": AI_NOTE,
    }
    meta_p = wd / "metadata.json"
    meta_p.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = spec.get("fact_check") or []
    src_p = wd / "sources.md"
    src_p.write_text(f"# {metadata['title']}\n\nFact notes for this reel (general fitness guidance, reviewed by the "
                     "checker model against the brand guide's accuracy and safety rules).\n\n"
                     + ("\n".join(f"- {n.get('claim')}: {n.get('basis')} ({n.get('confidence', '')})" for n in notes)
                        or "- No specific scientific claims were listed.") + "\n", encoding="utf-8")
    thumb = out / "thumbnail.png"
    store = get_storage()
    files = {"video": (final, "reel.mp4"), "subtitles": (srt, "captions.srt"), "thumbnail": (thumb, "thumbnail.png"),
             "metadata": (meta_p, "metadata.json"), "sources": (src_p, "sources.md")}
    stored = {}
    for kind, (p, name) in files.items():
        key = ctx.storage_key(name, final=False)
        digest, size = store.put_file(key, p)
        stored[kind] = (key, digest, size)
    shutil.rmtree(out / "work", ignore_errors=True)

    def persist(sess, job):  # noqa: ANN001, ANN202
        for kind, (key, digest, size) in stored.items():
            old = sess.scalar(select(Asset).where(Asset.job_id == job.id, Asset.revision == job.active_revision,
                                                  Asset.scene_key == "", Asset.kind == kind))
            if old:
                sess.delete(old)
                sess.flush()
            sess.add(Asset(owner_id=job.owner_id, job_id=job.id, revision=job.active_revision, kind=kind,
                           storage_key=key, digest=digest, size=size,
                           duration_s=total if kind == "video" else None,
                           meta={"renderer": "reel", "graphics": meta.get("graphics")} if kind == "video" else {}))
        rev = sess.scalar(select(Revision).where(Revision.job_id == job.id, Revision.number == job.active_revision))
        rev.metadata_ = metadata

    return StageResult(persist=persist, next=[TaskSpec("verify_output")])
