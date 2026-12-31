"""Generate a character's pose set with the Codex CLI's image tool (ChatGPT plan, no API bill), then key the green.

    python -m gym_sensei.reels.poses assets/reels/gym_sensei [name ...]

Each pose is drawn from the character's own art as reference, on flat #00FF00, then keyed to a transparent PNG in
<char>/gen/<name>.png. Existing poses are skipped, so a rerun only fills gaps.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

STYLE = (
    'the exact same "Gym Sensei" anime character from the attached images - spiky white/grey hair, faceless head '
    "with only glowing white eyes, very muscular bare torso, black wristbands, black jogger pants with red side "
    "stripes and the small GS logo, white sneakers, black-and-white manga line art with grey shading"
)
SIDE = "SIDE VIEW facing right"
FRONT = "FRONT VIEW facing the viewer"
POSES = {
    "squat_stand": f"{SIDE}, standing tall at the top of a bodyweight squat, arms stretched straight forward at shoulder height",
    "pushup_up": f"{SIDE}, top of a push-up on the floor: arms straight, hands under shoulders, body in one straight line",
    "pushup_down": f"{SIDE}, bottom of a push-up: elbows bent, chest just above the floor, body in one straight line",
    "plank": f"{SIDE}, forearm plank: forearms on the floor, body perfectly straight from head to heels",
    "wall_up": f"{SIDE}, wall push-up start: body leaning forward in a straight line, arms straight, palms flat on a plain grey vertical wall at the right edge of the image",
    "wall_down": f"{SIDE}, wall push-up bottom: body leaning in a straight line, elbows bent, chest close to a plain grey vertical wall at the right edge of the image",
    "walk_a": f"{SIDE}, brisk walking stride: left leg forward, right arm swinging forward",
    "walk_b": f"{SIDE}, brisk walking stride: right leg forward, left arm swinging forward",
    "warmup_a": f"{FRONT}, warm-up arm circles: both arms stretched straight out to the sides at shoulder height",
    "warmup_b": f"{FRONT}, jumping jack: arms straight overhead, feet wide apart",
    "explain": f"{FRONT}, standing and explaining: right hand raised to chest height with open palm, left hand relaxed",
    "point": f"{FRONT}, standing and pointing straight at the viewer with the right index finger, confident",
    "laugh": f"{FRONT}, standing and laughing hard: one hand on the stomach, head tilted back slightly",
    "stop": f"{FRONT}, standing with the right arm stretched forward, palm out in a firm stop gesture",
    "shrug": f"{FRONT}, standing and shrugging: both palms up, shoulders raised",
    "thumbs_up": f"{FRONT}, standing with a big thumbs up from the right hand, left hand on the hip",
    "flex": f"{FRONT}, standing doing a double biceps flex, both arms raised",
    "arms_crossed": f"{FRONT}, standing with arms crossed, confident",
    "wave": f"{FRONT}, standing and waving goodbye with the raised right hand",
    # in-betweens: the halfway point of each movement, so reps flow through three poses instead of two
    "squat_mid": f"{SIDE}, halfway down into a bodyweight squat: knees bent about 45 degrees, hips pushed back, arms stretched straight forward at shoulder height",
    "pushup_mid": f"{SIDE}, halfway down in a push-up on the floor: elbows bent about 45 degrees, body in one straight line",
    "wall_mid": f"{SIDE}, wall push-up halfway: body leaning in a straight line, elbows half bent, palms flat on a plain grey vertical wall at the right edge of the image",
    "warmup_mid": f"{FRONT}, jumping jack halfway: arms raised diagonally up at 45 degrees, feet half apart",
    "walk_mid": f"{SIDE}, walking passing position: standing tall mid-step, legs together under the body, arms by the sides",
}


def codex_path() -> str:
    found = shutil.which("codex")
    if found:
        return found
    ext = sorted((Path.home() / ".vscode" / "extensions").glob("openai.chatgpt-*/bin/windows-x86_64/codex.exe"))
    if not ext:
        raise SystemExit("Codex CLI not found")
    return str(ext[-1])


def key(src: Path, dst: Path, crop: bool = True) -> None:
    """#00FF00 -> alpha, with spill removal; crop to the figure plus a small margin (unless crop=False)."""
    a = np.asarray(Image.open(src).convert("RGB")).astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    green = g - np.maximum(r, b)
    alpha = 1 - np.clip((green - 30) / 90, 0, 1)
    g2 = np.where(green > 0, np.minimum(g, np.maximum(r, b) + 4), g)
    rgba = np.dstack([r, g2, b, alpha * 255]).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(rgba, "RGBA")
    box = Image.fromarray((alpha > 0.1).astype(np.uint8) * 255).getbbox()
    if box and crop:
        m = 12
        im = im.crop((max(0, box[0] - m), max(0, box[1] - m), min(im.width, box[2] + m), min(im.height, box[3] + m)))
    im.save(dst)


def key_soft(src: Path, dst: Path) -> None:
    """Green-screen removal for interpolated frames: un-mix instead of cut.

    An in-between frame blends the figure with the green background where a limb moves. A hard key throws those
    pixels away (hands and heads vanish); here alpha is the share of non-green in each pixel and the green share
    is subtracted from the colour, so moving limbs stay visible with natural motion softness.
    """
    a = np.asarray(Image.open(src).convert("RGB")).astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    green = np.clip(g - np.maximum(r, b), 0, 255)
    alpha = np.clip(1 - green / 255.0, 0, 1)  # exact share of non-green in a blended pixel
    # firm up: mostly-solid becomes solid (no see-through body in motion), faint ghosts are dropped
    alpha = np.clip((alpha - 0.12) / (0.55 - 0.12), 0, 1)
    alpha = alpha * alpha * (3 - 2 * alpha)
    safe = np.maximum(alpha, 1e-3)
    g2 = np.clip((g - (1 - alpha) * 255) / safe, 0, 255)
    r2, b2 = np.clip(r / safe, 0, 255), np.clip(b / safe, 0, 255)
    g2 = np.minimum(g2, np.maximum(r2, b2))  # the character has no green at all: remove every trace of spill
    # keep only the body: drop loose fragments the interpolation leaves behind (a floating shoe, stray dots)
    small = np.asarray(Image.fromarray((alpha > 0.3).astype(np.uint8) * 255).resize((a.shape[1] // 4, a.shape[0] // 4), Image.BOX)) > 60
    lab = _components(small)
    if lab.max():
        ids, counts = np.unique(lab[lab > 0], return_counts=True)
        keep = np.isin(lab, ids[counts >= 0.04 * counts.max()])
        keep = np.asarray(Image.fromarray(keep.astype(np.uint8) * 255).resize((a.shape[1], a.shape[0]), Image.NEAREST)
                          .filter(ImageFilter.MaxFilter(9))) > 0
        alpha = np.where(keep, alpha, 0)
    Image.fromarray(np.dstack([r2, g2, b2, alpha * 255]).astype(np.uint8), "RGBA").save(dst)


def describe(char: Path, name: str) -> str:
    extra = char / "gen" / "poses.json"
    custom = json.loads(extra.read_text(encoding="utf-8")) if extra.is_file() else {}
    return custom.get(name) or POSES[name]


def add_poses(char: Path, poses: list[dict]) -> None:
    extra = char / "gen" / "poses.json"
    custom = json.loads(extra.read_text(encoding="utf-8")) if extra.is_file() else {}
    custom.update({p["name"]: p["description"] for p in poses})
    (char / "gen").mkdir(exist_ok=True)
    extra.write_text(json.dumps(custom, ensure_ascii=False, indent=1), encoding="utf-8")


def generate(char: Path, name: str, refs: list[Path]) -> str:
    out = char / "gen" / f"{name}.png"
    if out.is_file():
        return f"{name}: kept"
    prompt = (f"Use your image generation tool to create exactly ONE new image. Character: {STYLE}. Pose: {describe(char, name)}. "
              "Full body visible from hair to sneakers, centered, with generous margin. Portrait 2:3 aspect. "
              "Background: perfectly flat solid pure green (#00FF00), no floor line, no shadow, no gradient, no text, "
              "no extra objects. Keep the exact same art style and proportions as the reference. Reply only with the image.")
    args = [codex_path(), "exec", "--skip-git-repo-check", "-s", "read-only", "-c", 'model_reasoning_effort="low"']
    for r in refs:
        args += ["-i", str(r)]
    p = subprocess.run(args, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=900)
    sid = re.search(r"session id:\s*([0-9a-f-]{20,})", p.stdout + p.stderr)
    folder = Path.home() / ".codex" / "generated_images" / sid.group(1) if sid else None
    pngs = sorted(folder.glob("*.png"), key=lambda q: q.stat().st_mtime) if folder and folder.is_dir() else []
    if pngs:
        shutil.copy(pngs[-1], char / "gen" / f"{name}_raw.png")
        key(pngs[-1], out)
        return f"{name}: ok"
    return f"{name}: FAILED {(p.stdout + p.stderr)[-300:]}"


# Movement sheets: every key pose of one movement drawn together on one canvas, so all frames share the same body
# size and ground line (separately drawn poses come out at slightly different scales and make the body "pump").
# layout "row" = poses left to right (upright movements), "column" = top to bottom (lying movements).
SEQS = {
    "walk": ("row", True, [f"{SIDE}, walking: left leg forward heel touching down, right arm forward",
                           f"{SIDE}, walking: weight moving onto the left leg, right foot lifting behind",
                           f"{SIDE}, walking passing position: right leg swinging past the left, arms by the sides",
                           f"{SIDE}, walking: right leg forward heel touching down, left arm forward",
                           f"{SIDE}, walking: weight moving onto the right leg, left foot lifting behind",
                           f"{SIDE}, walking passing position: left leg swinging past the right, arms by the sides"]),
    "squat": ("row", False, [f"{SIDE}, standing tall, arms stretched straight forward at shoulder height",
                             f"{SIDE}, quarter squat, knees slightly bent, arms stretched forward",
                             f"{SIDE}, half squat, knees bent 60 degrees, hips back, arms stretched forward",
                             f"{SIDE}, bottom of the squat, thighs parallel to the floor, back straight, arms stretched forward"]),
    "jack": ("row", False, [f"{FRONT}, standing, arms by the sides, feet together",
                            f"{FRONT}, jumping jack start: arms out to the sides at 45 degrees down, feet slightly apart",
                            f"{FRONT}, jumping jack: arms out to the sides at shoulder height, feet apart",
                            f"{FRONT}, jumping jack top: arms straight overhead, feet wide apart"]),
    "pushup": ("column", False, [f"{SIDE}, top of a push-up on the floor: arms straight, body in one straight line, head in line with the spine looking at the floor ahead",
                                 f"{SIDE}, push-up 20% down: elbows slightly bent, body straight, same head position",
                                 f"{SIDE}, push-up 40% down: elbows bent, body straight, same head position",
                                 f"{SIDE}, push-up 60% down: elbows bent more, body straight, same head position",
                                 f"{SIDE}, push-up 80% down: chest low, body straight, same head position",
                                 f"{SIDE}, bottom of a push-up: chest just above the floor, body straight, same head position"]),
    "wall": ("row", False, [f"{SIDE}, wall push-up start: body leaning forward in a straight line, arms straight, palms pressed on an invisible vertical wall just in front",
                            f"{SIDE}, wall push-up: elbows slightly bent, body leaning straight, palms on the invisible wall",
                            f"{SIDE}, wall push-up: elbows bent 90 degrees, chest closer to the invisible wall, body straight",
                            f"{SIDE}, wall push-up bottom: chest almost touching the invisible wall, body straight"]),
}


def _components(mask: np.ndarray) -> np.ndarray:
    """4-connected labels of a boolean mask (small two-pass union-find; no SciPy needed)."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    parent = [0]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for y in range(h):
        row, up = mask[y], (lab[y - 1] if y else None)
        for x in np.nonzero(row)[0]:
            l = lab[y, x - 1] if x and row[x - 1] else 0
            u = up[x] if y and mask[y - 1, x] else 0
            if l and u:
                a, b = find(l), find(u)
                lab[y, x] = min(a, b)
                parent[max(a, b)] = min(a, b)
            elif l or u:
                lab[y, x] = l or u
            else:
                parent.append(len(parent))
                lab[y, x] = len(parent) - 1
    roots = np.array([find(i) for i in range(len(parent))], np.int32)
    return roots[lab]


# Denser key poses for movements with long limb travel (hands, feet): small steps keep in-betweens clean.
SEQS["jack7"] = ("grid", False, [f"{FRONT}, standing tall, arms straight down by the sides, feet together"] + [
    f"{FRONT}, arm raise warm-up: both straight arms raised out to the sides {d} degrees from the body, palms down, "
    f"feet {'together' if d < 30 else 'slightly apart' if d < 60 else 'shoulder width apart'}" for d in (15, 30, 45, 60, 75)] + [
    f"{FRONT}, arm raise warm-up: both straight arms out to the sides at shoulder height (90 degrees), palms down, feet shoulder width apart"])
SEQS["walk8"] = ("grid", True, [
    f"{SIDE}, walk cycle CONTACT: left heel touching the ground in front, right toes behind, right arm forward",
    f"{SIDE}, walk cycle DOWN: weight on the bent left leg, right foot lifting off behind",
    f"{SIDE}, walk cycle PASSING: standing on the straight left leg, right knee passing it",
    f"{SIDE}, walk cycle UP: rising on the left toes, right leg swinging forward",
    f"{SIDE}, walk cycle CONTACT: right heel touching the ground in front, left toes behind, left arm forward",
    f"{SIDE}, walk cycle DOWN: weight on the bent right leg, left foot lifting off behind",
    f"{SIDE}, walk cycle PASSING: standing on the straight right leg, left knee passing it",
    f"{SIDE}, walk cycle UP: rising on the right toes, left leg swinging forward"])


def slice_sheet(sheet: Path, layout: str, count: int) -> list[Image.Image]:
    """Cut a keyed sheet into its figures as separate shapes (arms may overlap a neighbour's column)."""
    im = Image.open(sheet).convert("RGBA")
    k = 3
    small = np.asarray(im.getchannel("A").resize((im.width // k, im.height // k), Image.BOX)) > 40
    lab = _components(small)
    ids, sizes = np.unique(lab[lab > 0], return_counts=True)
    order = ids[np.argsort(-sizes)]
    big = order[:count]
    if len(big) < count or sizes[np.argsort(-sizes)][count - 1] < 0.15 * sizes.max():
        raise ValueError(f"expected {count} figures, found {int((sizes >= 0.15 * sizes.max()).sum())}")
    cent = {i: np.argwhere(lab == i).mean(axis=0) for i in big}
    owner = {i: i for i in big}
    for i in order[count:]:  # detached bits (a hand, a hair tip) go to the nearest figure
        c = np.argwhere(lab == i).mean(axis=0)
        owner[i] = min(big, key=lambda b: float(np.hypot(*(cent[b] - c))))
    if layout == "grid":  # rows top to bottom, then left to right inside each row
        ys = sorted(cent[b][0] for b in big)
        gap = max(np.diff(ys)) if len(ys) > 1 else 0
        split = ys[int(np.argmax(np.diff(ys)))] if gap > 0.15 * small.shape[0] else None
        row = lambda b: 0 if split is None or cent[b][0] <= split else 1  # noqa: E731
        big = sorted(big, key=lambda b: (row(b), cent[b][1]))
    else:
        axis = 1 if layout == "row" else 0
        big = sorted(big, key=lambda b: cent[b][axis])
    full = np.asarray(im)
    out = []
    for b in big:
        m_small = np.isin(lab, [i for i, o in owner.items() if o == b])
        m = np.asarray(Image.fromarray((m_small * 255).astype(np.uint8)).resize(im.size, Image.NEAREST)) > 0
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 0
        rgba = full.copy()
        rgba[..., 3] = np.where(m, rgba[..., 3], 0)
        fig = Image.fromarray(rgba, "RGBA")
        box = fig.getchannel("A").point(lambda v: 255 if v > 40 else 0).getbbox()
        out.append(fig.crop((max(0, box[0] - 10), max(0, box[1] - 10), min(im.width, box[2] + 10), min(im.height, box[3] + 10))))
    return out


def reslice(char: Path, name: str) -> str:
    layout, loop, steps = SEQS[name]
    keyed = char / "gen" / f"{name}_sheet.png"
    frames = slice_sheet(keyed, layout, len(steps))
    for i, f in enumerate(frames):
        f.save(char / "gen" / f"{name}_{i}.png")
    meta = char / "gen" / "sheets.json"
    data = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    data[name] = {"frames": [f"{name}_{i}" for i in range(len(frames))], "loop": loop, "side": "SIDE VIEW" in steps[0]}
    meta.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return f"{name}: {len(frames)} frames"


def generate_seq(char: Path, name: str, refs: list[Path]) -> str:
    layout, loop, steps = SEQS[name]
    if (char / "gen" / f"{name}_0.png").is_file():
        return f"{name}: kept"
    where = ("in ONE horizontal row from left to right" if layout == "row" else
             f"in TWO rows ({(len(steps) + 1) // 2} on the top row, the rest on the bottom row), read left to right, top row first"
             if layout == "grid" else "stacked in rows from top to bottom")
    poses = " ".join(f"({i + 1}) {d}." for i, d in enumerate(steps))
    prompt = (f"Use your image generation tool to create exactly ONE new image: an animation key-frame sheet. "
              f"Character: {STYLE}. Draw the SAME character {len(steps)} times {where}, as consecutive frames of one "
              f"movement: {poses} Every figure exactly the same size and scale, all on the same invisible ground line, "
              f"evenly spaced with wide empty gaps between them, no overlap, nothing cropped. "
              f"{'Landscape 3:2 aspect.' if layout in ('row', 'grid') else 'Portrait 2:3 aspect.'} Background: perfectly flat solid "
              "pure green (#00FF00), no floor line, no shadow, no text, no numbers, no extra objects. Keep the exact same "
              "art style as the reference. Reply only with the image.")
    args = [codex_path(), "exec", "--skip-git-repo-check", "-s", "read-only", "-c", 'model_reasoning_effort="low"']
    for r in refs:
        args += ["-i", str(r)]
    for _ in range(2):
        p = subprocess.run(args, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=900)
        sid = re.search(r"session id:\s*([0-9a-f-]{20,})", p.stdout + p.stderr)
        folder = Path.home() / ".codex" / "generated_images" / sid.group(1) if sid else None
        pngs = sorted(folder.glob("*.png"), key=lambda q: q.stat().st_mtime) if folder and folder.is_dir() else []
        if not pngs:
            continue
        raw, keyed = char / "gen" / f"{name}_sheet_raw.png", char / "gen" / f"{name}_sheet.png"
        shutil.copy(pngs[-1], raw)
        key(raw, keyed)
        try:
            frames = slice_sheet(keyed, layout, len(steps))
        except ValueError as e:
            last = str(e)
            continue
        for i, f in enumerate(frames):
            f.save(char / "gen" / f"{name}_{i}.png")
        meta = char / "gen" / "sheets.json"
        data = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
        data[name] = {"frames": [f"{name}_{i}" for i in range(len(frames))], "loop": loop, "side": "SIDE VIEW" in steps[0]}
        meta.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return f"{name}: ok ({len(frames)} frames)"
    return f"{name}: FAILED {locals().get('last', (p.stdout + p.stderr)[-200:])}"


def _foot(im: Image.Image) -> float:
    al = np.asarray(im.getchannel("A")) > 128
    band = al[-max(4, al.shape[0] // 30):]
    cols = np.nonzero(band)[1]
    return float(cols.mean()) if cols.size else im.width / 2


def _hip(im: Image.Image) -> float:
    """x of the hips: centre of the top of the joggers (the largest solid black shape)."""
    a = np.asarray(im.convert("RGBA")).astype(np.int16)
    black = (((a[..., 3] > 200) & (a[..., :3].max(axis=-1) < 70)) * 255).astype(np.uint8)
    h, w = black.shape
    solid = np.asarray(Image.fromarray(black).resize((max(1, w // 8), max(1, h // 8)), Image.BOX)) > 200
    lab = _components(solid)
    if not lab.max():
        return _foot(im)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    jog = lab == ids[np.argmax(counts)]
    rows = np.nonzero(jog.any(axis=1))[0]
    top = jog[rows[0]: rows[0] + max(2, (rows[-1] - rows[0]) // 8)]
    return float(np.nonzero(top)[1].mean() * 8 + 4)


def _contacts(im_alpha: np.ndarray) -> list[tuple[int, int]]:
    """Floor contacts (column runs) in the bottom 3% of a figure."""
    rows = np.nonzero(im_alpha.any(axis=1))[0]
    band = im_alpha[rows[-1] - max(3, int(0.03 * (rows[-1] - rows[0]))): rows[-1] + 1]
    cols = np.nonzero(band.any(axis=0))[0]
    if not cols.size:
        return []
    runs, st, pv = [], cols[0], cols[0]
    for x in cols[1:]:
        if x - pv > 15:
            runs.append((int(st), int(pv)))
            st = x
        pv = x
    runs.append((int(st), int(pv)))
    return runs


def foot_lock(frames: list[Path], loop: bool) -> tuple[list[float], float]:
    """Walking: how far the body travels per frame so the standing foot stays planted on the floor.

    Frames are hip-anchored, so the standing foot slides back across frames; its backward shift is the forward
    travel. Returns cumulative travel per frame and the travel per full cycle (used to scroll the scenery)."""
    cont = [_contacts(np.asarray(Image.open(f))[..., 3] > 128) for f in frames]
    n = len(frames)
    step = []
    for i in range(n if loop else n - 1):
        a, b = cont[i], cont[(i + 1) % n]
        best = None
        for (a0, a1) in a:
            for (b0, b1) in b:
                d = ((b0 + b1) - (a0 + a1)) / 2
                if -160 < d <= 4 and (best is None or abs(d) < abs(best)):  # the planted foot moves back
                    best = d
        step.append(-best if best is not None else None)
    known = [x for x in step if x is not None]
    fill = float(np.median(known)) if known else 0.0
    step = [x if x is not None else fill for x in step]
    cum = [0.0]
    for x in step[: n - 1]:
        cum.append(cum[-1] + x)
    total = sum(step) if loop else cum[-1]
    return cum, float(total)


def _toes(im: Image.Image) -> float:
    """x of the toes for a figure lying face down, head to the right: the left-most opaque pixel near the floor.
    (The centre of the lowest rows drifts toward the hands and chest as the body lowers.)"""
    al = np.asarray(im.getchannel("A")) > 128
    rows = np.nonzero(al.any(axis=1))[0]
    band = al[rows[-1] - max(3, int(0.05 * (rows[-1] - rows[0]))): rows[-1] + 1]  # the floor contact itself
    cols = np.nonzero(band.any(axis=0))[0]
    return float(cols[0]) if cols.size else 0.0


def _hands(im: Image.Image) -> float:
    """x where the hands touch the floor (face down, head right): start of the right-hand floor contact."""
    al = np.asarray(im.getchannel("A")) > 128
    rows = np.nonzero(al.any(axis=1))[0]
    band = al[rows[-1] - max(3, int(0.05 * (rows[-1] - rows[0]))): rows[-1] + 1]
    cols = np.nonzero(band.any(axis=0))[0]
    if not cols.size:
        return float(im.width)
    gaps = np.nonzero(np.diff(cols) > 20)[0]
    return float(cols[gaps[-1] + 1]) if gaps.size else float(cols[-1])


def _front(im: Image.Image) -> float:
    """x of the hands for a figure facing right: the right-most opaque pixel in the upper 60% of the figure."""
    al = np.asarray(im.getchannel("A")) > 128
    rows = np.nonzero(al.any(axis=1))[0]
    top = al[rows[0]: rows[0] + int(0.6 * (rows[-1] - rows[0]))]
    cols = np.nonzero(top.any(axis=0))[0]
    return float(cols[-1]) if cols.size else im.width


def _interpolate_pair(exe: Path, model_dir: Path, a_path: Path, b_path: Path, t: float, out_path: Path,
                      tta: bool = False) -> subprocess.CompletedProcess:
    """Run RIFE for one exact frame pair and fractional timestamp t in (0, 1)."""
    tta_args = ["-x", "-z"] if tta else []
    return subprocess.run(
        [str(exe), "-0", str(a_path), "-1", str(b_path), "-o", str(out_path), "-s", f"{t:.6f}",
         "-m", str(model_dir)] + tta_args,
        capture_output=True, text=True, timeout=300,
    )


def interpolate(char: Path, name: str, between: int = 8, model: str = "rife-v4.6", tta: bool = False) -> str:
    """AI in-betweens (RIFE, local GPU) between a movement's key poses -> smooth frame-by-frame motion.

    Key poses are placed on one shared canvas with their feet (or hands/hips) anchored on the same spot, so every
    in-between keeps the body size and ground line. RIFE v4 runs pair-by-pair with exact timestamps (-0/-1 -s t)
    so every key pose lands at its exact index with zero trailing duplicates or phase-snap jumps.
    Output: <char>/gen/<name>_dNNN.png (uncropped, same canvas) + sheets.json "dense".
    """
    import tempfile

    from gym_sensei.config import get_settings

    exe = get_settings().tools_dir / "rife" / "rife-ncnn-vulkan.exe"
    if not exe.is_file():
        raise SystemExit("RIFE not found in tools/rife")
    meta = char / "gen" / "sheets.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    sheet = data[name]
    use_frames = sheet.get("use_frames") or sheet["frames"]
    keys = [Image.open(char / "gen" / f"{f}.png").convert("RGBA") for f in use_frames]
    # wall push-ups stay in contact with the wall: line the frames up by the hands, not the feet
    by_hands = name == "wall"
    lying = all(k.width > 1.3 * k.height for k in keys)  # push-ups: hands and chest touch the floor too
    if lying:
        # toes AND hands stay planted: scale each drawn pose (a few %) so the toe-to-hand distance never changes
        spans = [_hands(k) - _toes(k) for k in keys]
        ref = spans[0]
        keys = [k if abs(sp - ref) < 1 or sp <= 0 else
                k.resize((max(1, round(k.width * ref / sp)), max(1, round(k.height * ref / sp))), Image.LANCZOS)
                for k, sp in zip(keys, spans)]
    walking = name.startswith("walk")  # the body stays steady and the legs swing: anchor at the hips
    feet = [_front(k) if by_hands else _toes(k) if lying else _hip(k) if walking else _foot(k) for k in keys]
    left = max(feet)
    right = max(k.width - f for k, f in zip(keys, feet))
    m = 24
    W, H = int(left + right) + 2 * m, max(k.height for k in keys) + 2 * m
    W += W % 2
    H += H % 2
    anchor = left + m
    order = list(range(len(keys))) + ([0] if sheet.get("loop") else [])
    model_dir = exe.parent / model

    def blank(path: Path) -> bool:  # RIFE can return an all-black frame when the GPU runs short of memory
        return float(np.asarray(Image.open(path).convert("L")).mean()) < 8

    for old in (char / "gen").glob(f"{name}_d[0-9][0-9][0-9].png"):  # only interpolated frames, never e.g. squat_down
        old.unlink()

    dense: list[str] = []
    exact: set[int] = set()
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "in", Path(td) / "out"
        src.mkdir()
        dst.mkdir()
        key_rgbs: dict[int, Path] = {}
        for i in range(len(keys)):
            canvas = Image.new("RGBA", (W, H), (0, 255, 0, 255))
            canvas.alpha_composite(keys[i], (int(round(anchor - feet[i])), H - m - keys[i].height))
            kp = src / f"k_{i:04d}.png"
            canvas.convert("RGB").save(kp)
            key_rgbs[i] = kp

        if model.startswith("rife-v4"):
            # Pair-wise exact interpolation: key poses sit at exact multiples of (between + 1), never shifted.
            k_out = 0
            for p_idx in range(len(order) - 1):
                i_a, i_b = order[p_idx], order[p_idx + 1]
                # Emit the exact original key drawing at the start of the segment
                out = char / "gen" / f"{name}_d{k_out:03d}.png"
                canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                canvas.alpha_composite(keys[i_a], (int(round(anchor - feet[i_a])), H - m - keys[i_a].height))
                canvas.save(out)
                dense.append(out.stem)
                exact.add(k_out)
                k_out += 1
                # Emit exactly `between` evenly spaced in-between frames in (0, 1)
                for s_idx in range(1, between + 1):
                    t = s_idx / (between + 1)
                    raw_out = dst / f"p{p_idx:02d}_s{s_idx:02d}.png"
                    res = _interpolate_pair(exe, model_dir, key_rgbs[i_a], key_rgbs[i_b], t, raw_out, tta=tta)
                    if (res.returncode or not raw_out.is_file() or blank(raw_out)) and tta:
                        res = _interpolate_pair(exe, model_dir, key_rgbs[i_a], key_rgbs[i_b], t, raw_out, tta=False)
                    if res.returncode or not raw_out.is_file():
                        return f"{name}: RIFE failed {res.stderr[-300:]}"
                    out = char / "gen" / f"{name}_d{k_out:03d}.png"
                    key_soft(raw_out, out)
                    dense.append(out.stem)
                    k_out += 1
            if not sheet.get("loop"):
                i_last = order[-1]
                out = char / "gen" / f"{name}_d{k_out:03d}.png"
                canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                canvas.alpha_composite(keys[i_last], (int(round(anchor - feet[i_last])), H - m - keys[i_last].height))
                canvas.save(out)
                dense.append(out.stem)
                exact.add(k_out)
        else:  # older models only double the frame count: run 2x passes until dense enough
            for n, i in enumerate(order):
                shutil.copyfile(key_rgbs[i], src / f"{n:04d}.png")
            cur = src
            p = None
            for k in range(max(1, int(np.ceil(np.log2(between + 1))))):
                nxt = Path(td) / f"pass{k}"
                nxt.mkdir()
                p = subprocess.run([str(exe), "-i", str(cur), "-o", str(nxt), "-m", str(model_dir), "-f", "%04d.png"]
                                   + (["-x", "-z"] if tta else []), capture_output=True, text=True, timeout=1800)
                if p.returncode:
                    break
                cur = nxt
            outs = sorted(cur.glob("*.png"))
            if (p and p.returncode) or not outs:
                return f"{name}: RIFE failed {(p.stderr if p else '')[-300:]}"
            if sheet.get("loop"):
                outs = outs[:-1]
            step = (len(outs) - (0 if sheet.get("loop") else 1)) / max(1, len(order) - 1)
            exact_map = {int(round(n * step)): order[n] for n in range(len(order)) if int(round(n * step)) < len(outs)}
            for k, o in enumerate(outs):
                out = char / "gen" / f"{name}_d{k:03d}.png"
                if k in exact_map:
                    i = exact_map[k]
                    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                    canvas.alpha_composite(keys[i], (int(round(anchor - feet[i])), H - m - keys[i].height))
                    canvas.save(out)
                    exact.add(k)
                else:
                    key_soft(o, out)
                dense.append(out.stem)

        # Reject only catastrophically broken in-betweens (lost a large limb or blank/black frame);
        # avoid replacing valid passing-stride frames with frozen duplicates.
        key_idx = sorted(exact)
        area = {k: float((np.asarray(Image.open(char / "gen" / f"{nm}.png"))[..., 3] > 128).sum())
                for k, nm in enumerate(dense)}
        rejected = 0
        for k in range(len(dense)):
            if k in exact:
                continue
            lo = max([i for i in key_idx if i < k], default=key_idx[0])
            hi = min([i for i in key_idx if i > k], default=key_idx[-1] if not sheet.get("loop") else key_idx[0])
            ref = min(area[lo], area[hi])
            full = float(W * H)
            if area[k] < 0.88 * ref or area[k] > 0.85 * full:  # lost a major limb, or a blank/black frame
                near = lo if (k - lo) <= ((hi - k) if hi > k else len(dense)) else hi
                shutil.copyfile(char / "gen" / f"{dense[near]}.png", char / "gen" / f"{dense[k]}.png")
                rejected += 1
    sheet.update({"dense": dense, "anchor": anchor, "by_hands": by_hands})
    if walking:
        # one cycle = two steps; the step is the heel-to-heel distance in the drawn contact poses (robust), so the
        # scenery can scroll at exactly the walking speed and the standing foot stays planted
        steps = []
        for d in (dense[0], dense[len(dense) // 2]):
            r = _contacts(np.asarray(Image.open(char / "gen" / f"{d}.png"))[..., 3] > 128)
            if len(r) > 1:
                steps.append((r[-1][0] + r[-1][1]) / 2 - (r[0][0] + r[0][1]) / 2)
        if steps:
            sheet["travel_cycle"] = round(2 * float(np.mean(steps)), 1)
        else:
            sheet["travel_cycle"] = round(foot_lock([char / "gen" / f"{d}.png" for d in dense], True)[1], 1)
    meta.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return f"{name}: {len(dense)} smooth frames ({rejected} in-betweens replaced by the nearest drawn pose)"


def upscale_sheet(char: Path, name: str, factor: int = 2) -> str:
    """Real-ESRGAN (anime model, local GPU) on a movement sheet: 4x, then down to `factor`x -> crisp line art.

    The whole sheet is upscaled at once so every frame keeps the same scale; it is then keyed and sliced again.
    """
    import tempfile

    from gym_sensei.config import get_settings

    exe = get_settings().tools_dir / "realesrgan" / "realesrgan-ncnn-vulkan.exe"
    if not exe.is_file():
        raise SystemExit("Real-ESRGAN not found in tools/realesrgan")
    raw = char / "gen" / f"{name}_sheet_raw.png"
    big = char / "gen" / f"{name}_sheet_raw_hd.png"
    with tempfile.TemporaryDirectory() as td:
        src, out = Path(td) / "in.png", Path(td) / "out.png"
        Image.open(raw).convert("RGB").save(src)
        p = subprocess.run([str(exe), "-i", str(src), "-o", str(out), "-n", "realesrgan-x4plus-anime", "-s", "4"],
                           capture_output=True, text=True, timeout=1800)
        if p.returncode or not out.is_file():
            return f"{name}: Real-ESRGAN failed {p.stderr[-300:]}"
        im = Image.open(out).convert("RGB")
        w, h = Image.open(raw).size
        im.resize((w * factor, h * factor), Image.LANCZOS).save(big)
    key(big, char / "gen" / f"{name}_sheet.png")
    layout, loop, steps = SEQS[name]
    frames = slice_sheet(char / "gen" / f"{name}_sheet.png", layout, len(steps))
    for i, f in enumerate(frames):
        f.save(char / "gen" / f"{name}_{i}.png")
    meta = char / "gen" / "sheets.json"
    data = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    data[name] = {"frames": [f"{name}_{i}" for i in range(len(frames))], "loop": loop, "side": "SIDE VIEW" in steps[0],
                  "hd": factor}
    meta.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return f"{name}: {len(frames)} HD frames ({frames[0].size[0]}x{frames[0].size[1]})"


def main_seq(char: Path, names: list[str], progress=print) -> None:
    refs = [char / "hero.png", char / "sheet.png"]
    side_ref = char / "gen" / "squat_down_raw.png"
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j in [pool.submit(generate_seq, char, n, refs + ([side_ref] if side_ref.is_file() else [])) for n in names]:
            progress(j.result())


def main(char: Path, names: list[str], progress=print) -> None:
    (char / "gen").mkdir(exist_ok=True)
    refs = [char / "hero.png", char / "sheet.png"]
    side_ref = char / "gen" / "squat_down_raw.png"
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(generate, char, n, refs + ([side_ref] if side_ref.is_file() else [])) for n in names]
        for j in jobs:
            progress(j.result())


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2:3] == ["--seq"]:
        main_seq(folder, sys.argv[3:] or list(SEQS))
    else:
        main(folder, sys.argv[2:] or list(POSES))
