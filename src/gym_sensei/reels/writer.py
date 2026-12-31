"""Topic -> reel spec, written by the configured writer LLM from the character's brand guide (<char>/brand.md).

The writer only chooses from scenes and poses the renderer can draw. The spec is validated locally, the checker
LLM reviews every claim against the guide's accuracy and safety rules, and unresolved issues pause the reel
(`review` in the spec) until the creator edits or accepts it. Missing poses can be requested and are drawn later by
gym_sensei.reels.poses.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from gym_sensei.config import get_settings
from gym_sensei.providers.llm import _build, resolve_provider_kinds
from gym_sensei.providers.llm.base import extract_json

from . import _tokens
from .poses import POSES

SCENES = {
    "checklist": 'items: 1-3 of {"text": UPPERCASE <=14 chars, "ok": true, "cue": word from say}; optional "title"',
    "checklist_fail": 'items: repeat the previous checklist items WITHOUT cue, then one {"text", "ok": false, "cue"}; optional "title"',
    "punch": '"text": UPPERCASE punchline <=24 chars, optional "emoji"',
    "logo": "character introduction with the GS logo (no fields)",
    "day": '"day": int, "total": int, "cue" (series only), optional "header", "sub"',
    "cross": '"text": one UPPERCASE word <=8 chars that gets struck out, "sub": <=18 chars, "cue"',
    "versus": '"left"/"right": {"text" <=14 chars, "ok": bool, "cue", "emoji" or "icon": "dumbbell"|"bill"}',
    "swap": '"from": wrong idea <=16 chars (struck out), "to": right idea <=12 chars, "cue"',
    "exercise": '"step": n, "steps": total steps (2-6), "value": number string, "unit": REPS|SEC|MIN|SETS, "label": <=12 chars, optional "timer": seconds',
    "wall": '"text" <=16 chars, "cue" (wall push-up only)',
    "mirror": '"text" <=10 chars stamp, "cue"',
    "delivery": '"header" <=14 chars, "text": label on a parcel box <=8 chars, "sub": stamp <=20 chars, "cue"',
    "words": '"words": exactly 3 of {"text": UPPERCASE <=11 chars, "cue"}',
    "comment": '"text": comment the viewer should type <=18 chars, optional "header", "cue"',
    "outro": '"text" <=16 chars, "sub" <=12 chars, optional "chip" <=18 chars',
}
NEEDS_CUE = {"day", "cross", "swap", "wall", "mirror", "delivery", "comment"}


def _llm(role: str):
    writer, checker = resolve_provider_kinds()
    return _build(writer if role == "writer" else checker, role, get_settings())


def available_poses(char: Path) -> dict[str, str]:
    have = {p.stem for p in (char / "gen").glob("*.png") if not p.stem.endswith("_raw")}
    extra = json.loads((char / "gen" / "poses.json").read_text(encoding="utf-8")) if (char / "gen" / "poses.json").is_file() else {}
    return {n: (extra.get(n) or POSES.get(n, n)) for n in sorted(have)}


def _prompt(topic: str, char: Path, seconds: int, day: int | None, total: int | None) -> tuple[str, str]:
    brand = (char / "brand.md").read_text(encoding="utf-8")
    poses = available_poses(char)
    scene_lines = "\n".join(f"- {k}: {v}" for k, v in SCENES.items())
    pose_lines = "\n".join(f"- {k}: {v}" for k, v in poses.items())
    words = (110, 140) if seconds <= 75 else (int(seconds * 1.9), int(seconds * 2.3))
    series = f"This is Day {day} of the {total}-day challenge." if day else "This is NOT part of a series: no day numbers."
    system = brand + "\n\nYou now act as the writer for an automated 9:16 animation renderer. Reply with JSON only."
    user = f"""Write a {seconds}-second Gym Sensie reel about: {topic}
{series}

Spoken script: {words[0]}-{words[1]} words in total, 14-24 beats, one or two short spoken sentences per beat.
For each beat give:
- "roman": the line in Roman-script Hinglish (as the guide asks; used for captions and the creator's copy).
- "say": the SAME line for the Hindi text-to-speech voice: Hindi words in Devanagari, English fitness words in
  Latin letters, numbers as Hindi words (e.g. "पाँच push-ups"). No emojis, no brackets.
- "scene": one of the scene types below, with its fields. On-screen text is short, punchy, UPPERCASE Roman.
- "actor": the pose the character performs - one pose name, or a two-pose list for a repeating movement
  (e.g. ["squat_stand","squat_down"]). Use "hero" only for the "logo" scene and for one power moment.
- "cue": where required, ONE word copied exactly from "say" at which the graphic appears.
Scene types:
{scene_lines}
Poses that already exist:
{pose_lines}
If the topic needs a pose that does not exist (for example a specific exercise), you may request up to 4 new poses
in "new_poses": {{"name": "snake_case", "description": "SIDE VIEW facing right, ... / FRONT VIEW facing the viewer, ..."}}
and use those names as actors. Prefer existing poses.
Open with a funny relatable hook, teach one useful concept correctly, give a practical action, end with a memorable
line and a CTA. 2-3 natural jokes. Follow the accuracy and safety rules exactly.

Return JSON:
{{"title": "...", "beats": [ ... ], "new_poses": [ ... ],
 "publish": {{"title": "searchable title", "short_title": "...", "thumbnail_text": "2-5 words",
             "caption": "...", "hashtags": ["#..."], "cta": "..."}},
 "fact_check": [{{"claim": "...", "basis": "why this is accurate / reputable source type", "confidence": "high|medium|low"}}]}}"""
    return system, user


def normalize(spec: dict) -> dict:
    """Accept {"scene": {"type": "punch", "text": ...}} as well as flat beats."""
    for b in spec.get("beats") or []:
        sc = b.get("scene")
        if isinstance(sc, dict):
            fields = dict(sc)
            name = fields.pop("type", None) or fields.pop("name", None) or fields.pop("scene", None)
            for k, v in fields.items():
                b.setdefault(k, v)
            b["scene"] = name
    return spec


def validate(spec: dict, char: Path) -> list[str]:
    normalize(spec)
    problems = []
    poses = set(available_poses(char)) | {p["name"] for p in spec.get("new_poses", [])} | {"hero"}
    beats = spec.get("beats") or []
    if not 6 <= len(beats) <= 40:
        problems.append(f"Use 6-40 beats (got {len(beats)}).")
    for i, b in enumerate(beats, 1):
        sc = b.get("scene")
        if not isinstance(sc, str) or sc not in SCENES:
            problems.append(f"Beat {i}: unknown scene {sc!r}.")
            continue
        if not b.get("say") or re.search(r"[\[\]{}<>]", b["say"]):
            problems.append(f"Beat {i}: 'say' must be clean spoken text.")
            continue
        spoken = set(_tokens(b["say"]))
        cues = [b.get("cue")] + [x.get("cue") for x in b.get("items", []) + b.get("words", []) if isinstance(x, dict)]
        cues += [b[s].get("cue") for s in ("left", "right") if isinstance(b.get(s), dict)]
        for c in filter(None, cues):
            t = _tokens(c)
            if len(t) != 1 or t[0] not in spoken:
                problems.append(f"Beat {i}: cue {c!r} must be one word that appears in 'say'.")
        if sc in NEEDS_CUE and not b.get("cue"):
            problems.append(f"Beat {i}: scene {sc} needs a cue.")
        if sc == "words" and len(b.get("words", [])) != 3:
            problems.append(f"Beat {i}: 'words' needs exactly 3 words.")
        if sc in ("checklist", "checklist_fail") and not b.get("items"):
            problems.append(f"Beat {i}: {sc} needs items.")
        if sc == "versus" and not (isinstance(b.get("left"), dict) and isinstance(b.get("right"), dict)):
            problems.append(f"Beat {i}: versus needs left and right.")
        acts = b.get("actor") or []
        acts = [acts] if isinstance(acts, str) else acts
        for a in acts:
            if a not in poses:
                problems.append(f"Beat {i}: pose {a!r} does not exist and was not requested in new_poses.")
        if sc == "exercise" and not acts:
            problems.append(f"Beat {i}: an exercise beat needs an actor pose.")
        if sc == "exercise" and len(acts) == 1 and acts[0] == "hero":
            problems.append(f"Beat {i}: show the exercise, not the hero.")
    hindi = sum(1 for b in beats if re.search(r"[ऀ-ॿ]", b.get("say", "")))
    if beats and hindi < 0.6 * len(beats):
        problems.append("Write the Hindi words of 'say' in Devanagari (most beats have none).")
    for p in spec.get("new_poses", []):
        if not re.fullmatch(r"[a-z][a-z0-9_]{2,30}", p.get("name", "")) or not p.get("description"):
            problems.append(f"new_poses: bad entry {p!r}.")
    if len(spec.get("new_poses", [])) > 4:
        problems.append("Request at most 4 new poses.")
    return problems


def review(spec: dict, char: Path) -> list[str]:
    """Checker LLM: accuracy and safety against the brand guide. Returns unresolved issues."""
    brand = (char / "brand.md").read_text(encoding="utf-8")
    rules = brand[brand.find("### Accuracy and safety"):brand.find("## Optional 25-day")]
    lines = "\n".join(f"{i + 1}. {b.get('roman') or b['say']}" for i, b in enumerate(spec["beats"]))
    res = _llm("checker").complete(
        system="You are a strict sports-science and safety fact-checker. Reply with JSON only.",
        user=f"""Rules:\n{rules}\n\nNarration of a fitness reel:\n{lines}\n\nWriter's fact notes:
{json.dumps(spec.get('fact_check', []), ensure_ascii=False)}

List every statement that is inaccurate, misleading, unsafe, a guaranteed-result claim, spot reduction, a diet
prescription, or a specific scientific claim that is not well-established general knowledge. Jokes that are
clearly jokes are fine. Return {{"issues": [{{"line": n, "problem": "...", "fix": "..."}}]}} (empty list if none).""",
        schema=None, max_tokens=3000)
    data = extract_json(res.text)
    return [f"Line {x.get('line')}: {x.get('problem')} -> fix: {x.get('fix')}" for x in data.get("issues", [])]


def draft(topic: str, char: Path, *, seconds: int = 60, day: int | None = None, total: int | None = None,
          progress=print) -> dict:
    """Writer model + local validation (up to 3 rounds). No fact check: that is a separate step (review)."""
    system, user = _prompt(topic, char, seconds, day, total)
    llm = _llm("writer")
    progress(f"Writing with {llm.provider}:{llm.model}")
    spec, problems = None, []
    for attempt in range(3):
        ask = user if not problems else (user + "\n\nYour previous JSON had these problems, fix all of them:\n- "
                                         + "\n- ".join(problems) + "\n\nPrevious JSON:\n"
                                         + json.dumps(spec, ensure_ascii=False))
        res = llm.complete(system=system, user=ask, schema=None, max_tokens=12000)
        try:
            spec = extract_json(res.text)
        except ValueError as e:
            problems = [f"Reply was not valid JSON: {e}"]
            continue
        problems = validate(spec, char)
        if not problems:
            break
        progress(f"Revision {attempt + 1}: {len(problems)} problem(s)")
    if problems:
        raise ValueError("The writer could not produce a valid reel:\n- " + "\n- ".join(problems))
    spec.update({"character": char.name, "voice": "hi-IN-MadhurNeural", "rate": "+15%", "pitch": "-6Hz", "gap": 0.12,
                 "handle": "@GYM.SENSIE", "topic": topic, "chip": f"DAY {day} / {total}" if day else ""})
    return spec


def write(topic: str, char: Path, out: Path, *, seconds: int = 60, day: int | None = None, total: int | None = None,
          progress=print) -> dict:
    spec = draft(topic, char, seconds=seconds, day=day, total=total, progress=progress)
    progress(f"Fact-checking {len(spec['beats'])} beats")
    issues = review(spec, char)
    if issues:
        spec["review"] = issues
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    words = sum(len(b.get("roman", b["say"]).split()) for b in spec["beats"])
    return {"spec": str(out), "beats": len(spec["beats"]), "words": words, "new_poses": [p["name"] for p in spec.get("new_poses", [])],
            "review": issues}
