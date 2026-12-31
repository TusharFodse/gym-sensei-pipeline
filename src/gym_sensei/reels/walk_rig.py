"""Articulated 2D cutout walk-cycle renderer (Spine2D-style) from a character's modular rig parts.

Eliminates AI sprite-sheet arm-bias glitches, flickering red stripes, RIFE limb morphing, and foot sliding.
Uses analytical 2-bone IK for both legs with exact linear stance-foot velocity so the planted sneaker stays
mathematically locked to the scrolling floor (`travel_cycle = 2 * stride`).

Opt-in per character: triggered when `<char>/rig/rig.json` and the 6 part PNGs exist.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def _despill_edge(im: Image.Image) -> Image.Image:
    """Remove any remaining bright green fringe pixels on dark edges from JPEG-sourced part sheets."""
    a = np.asarray(im.convert("RGBA")).astype(np.float32)
    r, g, b, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    green = g - np.maximum(r, b)
    # Trim pure-green specks on the outermost contour
    al = np.where(green > 70, 0.0, al)
    g2 = np.where(green > 0, np.minimum(g, np.maximum(r, b) + 2), g)
    return Image.fromarray(np.dstack([r, g2, b, al]).clip(0, 255).astype(np.uint8), "RGBA")


def _shade(im: Image.Image, factor: float) -> Image.Image:
    """Darken a far-side limb for clear 2D depth separation while preserving alpha."""
    a = np.asarray(im.convert("RGBA")).astype(np.float32)
    a[..., :3] = np.clip(a[..., :3] * factor, 0, 255)
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def _make_far_leg(im: Image.Image, factor: float = 0.68) -> Image.Image:
    """Remove the red side stripe and bright white GS logo from a jogger leg for the far (inner) leg."""
    a = np.asarray(im.convert("RGBA")).astype(np.float32)
    r, g, b, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    # Dark neutral jogger fabric colour to replace stripe & logo pixels
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    is_red = (r - np.maximum(g, b) > 35) & (al > 40)
    is_logo = (luma > 95) & (al > 40) & (np.arange(a.shape[0])[:, None] < a.shape[0] * 0.48)
    # Only erase logo/stripe in the upper thigh/jogger fabric (preserve bare grey ankle stub at bottom of shin)
    mask = is_red | is_logo
    # Replace red/white accents smoothly with shaded charcoal jogger tone matching neighbouring folds
    dark_tone = np.clip(luma * 0.26, 18, 42)
    r = np.where(mask, dark_tone, r)
    g = np.where(mask, dark_tone, g)
    b = np.where(mask, dark_tone + 2, b)
    # Also remove tiny blue dumbbell highlight near GS logo
    is_blue = (b - np.maximum(r, g) > 15) & (al > 40) & (np.arange(a.shape[0])[:, None] < a.shape[0] * 0.48)
    r = np.where(is_blue, dark_tone, r)
    g = np.where(is_blue, dark_tone, g)
    b = np.where(is_blue, dark_tone + 2, b)
    a[..., 0], a[..., 1], a[..., 2] = r * factor, g * factor, b * factor
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")


def _solve_2bone_ik(hip_xy: tuple[float, float], ankle_xy: tuple[float, float],
                    len1: float, len2: float) -> tuple[tuple[float, float], float, float]:
    """Analytical 2-bone IK for a right-facing human leg (knee bends forward = +X).

    Returns (knee_xy, thigh_deg, shin_deg) where 0 deg points straight down (+Y) and positive rotates forward
    (+X, counter-clockwise in standard screen coords where Y points down).
    """
    dx = ankle_xy[0] - hip_xy[0]
    dy = ankle_xy[1] - hip_xy[1]
    d = math.hypot(dx, dy)
    max_d = (len1 + len2) * 0.996
    min_d = abs(len1 - len2) + 1.0
    d = max(min_d, min(max_d, d))
    base = math.atan2(dx, dy)  # angle from straight down (+Y) toward forward (+X)
    cos_a = max(-1.0, min(1.0, (len1 * len1 + d * d - len2 * len2) / (2.0 * len1 * d)))
    a = math.acos(cos_a)
    # Right-facing leg: knee always swings forward (+X), so add angle `a`
    thigh_rad = base + a
    knee_x = hip_xy[0] + len1 * math.sin(thigh_rad)
    knee_y = hip_xy[1] + len1 * math.cos(thigh_rad)
    shin_rad = math.atan2(ankle_xy[0] - knee_x, ankle_xy[1] - knee_y)
    return (knee_x, knee_y), math.degrees(thigh_rad), math.degrees(shin_rad)


def _paste_pivoted(canvas: Image.Image, part: Image.Image, pivot: tuple[float, float],
                   target: tuple[float, float], angle_deg: float, scale: float = 1.0) -> None:
    """Paste `part` onto `canvas` so `pivot` lands exactly at `target`, rotated by `angle_deg` (+ = forward/CCW)."""
    if scale != 1.0:
        nw = max(1, round(part.width * scale))
        nh = max(1, round(part.height * scale))
        part = part.resize((nw, nh), Image.BICUBIC)
        px, py = pivot[0] * scale, pivot[1] * scale
    else:
        px, py = pivot
    # PIL rotate is counter-clockwise in screen space (positive angle moves bottom (+Y) toward right (+X))
    # Compute padded square large enough around the PIVOT so no corner is ever clipped at any angle.
    max_r = max(
        math.hypot(px, py),
        math.hypot(part.width - px, py),
        math.hypot(px, part.height - py),
        math.hypot(part.width - px, part.height - py),
    )
    pad = int(math.ceil(max_r * 2.0)) + 16
    cx, cy = pad // 2, pad // 2
    box = Image.new("RGBA", (pad, pad), (0, 0, 0, 0))
    box.paste(part, (int(round(cx - px)), int(round(cy - py))))
    rot = box.rotate(angle_deg, resample=Image.BICUBIC, center=(cx, cy))
    tx = int(round(target[0] - cx))
    ty = int(round(target[1] - cy))
    # Crop source if destination offset extends outside canvas bounds
    sx0 = max(0, -tx)
    sy0 = max(0, -ty)
    sx1 = min(rot.width, canvas.width - tx)
    sy1 = min(rot.height, canvas.height - ty)
    if sx1 > sx0 and sy1 > sy0:
        canvas.alpha_composite(rot.crop((sx0, sy0, sx1, sy1)), (max(0, tx), max(0, ty)))


def _foot_pose(phi: float, stride: float, ground_y: float, ankle_h: float,
               lift: float) -> tuple[float, float, float]:
    """Compute (ankle_x, ankle_y, foot_deg) relative to hip_x=0 for normalized gait phase `phi` in [0, 1).

    0.00 -> 0.50: stance phase (planted foot sweeps backward at exact constant velocity so floor never slides!)
    0.50 -> 1.00: swing phase (foot lifts low and swings forward smoothly for heel-strike at phi=1.0).
    """
    half = stride / 2.0
    if phi < 0.5:
        u = phi / 0.5  # 0 (heel contact) -> 0.5 (mid-stance) -> 1.0 (toe push-off)
        x = half - stride * u
        # Subtle heel-strike pitch (+16 deg toes up) -> flat (0 deg) -> toe-off pitch (-22 deg heel up)
        if u < 0.16:
            t = u / 0.16
            foot_deg = 16.0 * (1.0 - t)
            y = ground_y - ankle_h - 10.0 * (1.0 - t)
        elif u > 0.78:
            t = (u - 0.78) / 0.22
            s = t * t * (3.0 - 2.0 * t)
            foot_deg = -22.0 * s
            # Heel lifts about the ball of the foot so the toe stays planted on ground_y
            y = ground_y - ankle_h - 26.0 * s
        else:
            foot_deg = 0.0
            y = ground_y - ankle_h
        return x, y, foot_deg
    else:
        u = (phi - 0.5) / 0.5  # 0 (toe-off) -> 1 (heel contact)
        # Smooth ease-in-out horizontal swing back to +half
        s = u * u * (3.0 - 2.0 * u)
        x = -half + stride * s
        # Low, natural athletic foot clearance (never a high-knee march!)
        arc = math.sin(u * math.pi) ** 1.15
        y = ground_y - ankle_h - lift * arc
        # Smooth ankle pitch transition from toe-off (-22 deg) through neutral to heel-strike (+16 deg)
        foot_deg = -22.0 * (1.0 - u) + 16.0 * u - 8.0 * math.sin(u * math.pi)
        return x, y, foot_deg


def default_gym_sensei_rig() -> dict:
    """Calibrated pivots & proportions for assets/reels/gym_sensei/rig."""
    return {
        "torso": {"file": "torso.png", "shoulder_near": [96, 306], "shoulder_far": [126, 304],
                  "hip_near": [112, 608], "hip_far": [128, 606], "scale": 0.90},
        "upper_arm": {"file": "upper_arm.png", "top": [70, 56], "elbow": [66, 224], "scale": 0.95},
        "forearm": {"file": "forearm.png", "elbow": [50, 48], "scale": 0.92},
        "thigh": {"file": "thigh.png", "hip": [90, 56], "knee": [84, 342], "scale": 0.92},
        "shin": {"file": "shin.png", "knee": [76, 56], "ankle": [72, 326], "scale": 0.92},
        "shoe": {"file": "shoe.png", "ankle": [70, 44], "sole_y": 124, "scale": 0.92},
        "gait": {
            "frames": 40,
            "stride": 350.0,       # distance of 1 step in rig-canvas pixels; travel_cycle = 2 * stride
            "lift": 46.0,          # peak ankle clearance during swing (low brisk walk)
            "bob_amp": 26.0,       # pelvis vertical bounce (2x per cycle)
            "torso_lean": -2.5,    # subtle athletic forward lean (negative leans head toward +X in PIL)
            "arm_swing": 24.0,     # shoulder swing amplitude (degrees)
            "elbow_min": 0.0,      # relaxed backswing (forearm art already has natural slight bend)
            "elbow_max": 20.0,     # natural athletic forward bend (never stiff/horizontal)
            "far_arm_shade": 0.72,
            "far_leg_shade": 0.74,
            "canvas_w": 1060,
            "canvas_h": 1480,
            "output_scale": 0.76,  # scales cleanly to ~910px tall matching walk8/jack7/squat sheets
        },
    }


def _arm_angles(phi_leg: float, swing_deg: float, elbow_min: float, elbow_max: float) -> tuple[float, float]:
    """Opposite-phase arm angles for the same-side leg phase `phi_leg`.

    When the leg is at heel-strike FORWARD (`phi=0`), the same-side arm is at peak BACKSWING (-swing_deg).
    When the leg is at toe-off BACK (`phi=0.5`), the same-side arm is at peak FORWARDSWING (+swing_deg).
    """
    c = math.cos(phi_leg * 2.0 * math.pi)  # +1 at leg forward, -1 at leg back
    upper = -swing_deg * c
    # Elbow bends forward more as the arm swings forward (0..1 factor)
    fwd = 0.5 * (1.0 - c)
    elbow_rel = elbow_min + (elbow_max - elbow_min) * (fwd ** 1.2)
    return upper, upper + elbow_rel


def render_cycle(char: Path, sheet_name: str = "walk8", frames_count: int | None = None) -> str:
    """Render a seamless foot-locked articulated walk cycle into `<char>/gen/<sheet_name>_dNNN.png`."""
    rig_dir = char / "rig"
    cfg_path = rig_dir / "rig.json"
    if not cfg_path.is_file():
        cfg = default_gym_sensei_rig()
        cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    else:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    g = cfg["gait"]
    n_frames = int(frames_count or g.get("frames", 40))
    cw, ch = int(g["canvas_w"]), int(g["canvas_h"])
    out_scale = float(g.get("output_scale", 0.78))
    ground_y = ch - 48.0
    anchor_x = cw / 2.0

    # Load and prepare parts
    torso = _despill_edge(Image.open(rig_dir / cfg["torso"]["file"]))
    uarm_n = _despill_edge(Image.open(rig_dir / cfg["upper_arm"]["file"]))
    farm_n = _despill_edge(Image.open(rig_dir / cfg["forearm"]["file"]))
    thigh_n = _despill_edge(Image.open(rig_dir / cfg["thigh"]["file"]))
    shin_n = _despill_edge(Image.open(rig_dir / cfg["shin"]["file"]))
    shoe_n = _despill_edge(Image.open(rig_dir / cfg["shoe"]["file"]))

    uarm_f = _shade(uarm_n, float(g.get("far_arm_shade", 0.70)))
    farm_f = _shade(farm_n, float(g.get("far_arm_shade", 0.70)))
    thigh_f = _make_far_leg(thigh_n, float(g.get("far_leg_shade", 0.72)))
    shin_f = _make_far_leg(shin_n, float(g.get("far_leg_shade", 0.72)))
    shoe_f = _shade(shoe_n, float(g.get("far_leg_shade", 0.78)))

    t_cfg, ua_cfg, fa_cfg = cfg["torso"], cfg["upper_arm"], cfg["forearm"]
    th_cfg, sh_cfg, so_cfg = cfg["thigh"], cfg["shin"], cfg["shoe"]

    s_t = float(t_cfg["scale"])
    s_ua = float(ua_cfg["scale"])
    s_fa = float(fa_cfg["scale"])
    s_th = float(th_cfg["scale"])
    s_sh = float(sh_cfg["scale"])
    s_so = float(so_cfg["scale"])

    len_thigh = math.hypot(th_cfg["knee"][0] - th_cfg["hip"][0], th_cfg["knee"][1] - th_cfg["hip"][1]) * s_th
    len_shin = math.hypot(sh_cfg["ankle"][0] - sh_cfg["knee"][0], sh_cfg["ankle"][1] - sh_cfg["knee"][1]) * s_sh
    len_uarm = math.hypot(ua_cfg["elbow"][0] - ua_cfg["top"][0], ua_cfg["elbow"][1] - ua_cfg["top"][1]) * s_ua
    ankle_h = (so_cfg["sole_y"] - so_cfg["ankle"][1]) * s_so
    stride = float(g["stride"])
    lift = float(g["lift"])
    bob_amp = float(g["bob_amp"])
    # Place hip so at peak extension (contact A/B) distance to ankle is ~98% of max reach (upright, confident gait)
    half = stride / 2.0
    max_reach = len_thigh + len_shin
    contact_hip_y = ground_y - ankle_h - math.sqrt(max(1.0, (max_reach * 0.98) ** 2 - half * half))
    # Ensure at mid-stance hip rises tall and upright without snapping hyper-extended
    highest_hip_y = max(ground_y - ankle_h - max_reach * 0.996, contact_hip_y - bob_amp * 2.0)
    hip_base_y = 0.5 * (contact_hip_y + highest_hip_y)
    real_bob = 0.5 * (contact_hip_y - highest_hip_y)

    # Clear old dense walk frames
    gen_dir = char / "gen"
    gen_dir.mkdir(exist_ok=True)
    for old in gen_dir.glob(f"{sheet_name}_d[0-9][0-9][0-9].png"):
        old.unlink()

    def shoulder_world(hip_xy: tuple[float, float], local_hip: list[float], local_sh: list[float],
                       lean_deg: float) -> tuple[float, float]:
        dx = (local_sh[0] - local_hip[0]) * s_t
        dy = (local_sh[1] - local_hip[1]) * s_t
        r = math.radians(lean_deg)
        # Matching PIL rotate(lean_deg) where positive CCW moves +Y -> +X and +X -> -Y
        rx = dx * math.cos(r) + dy * math.sin(r)
        ry = -dx * math.sin(r) + dy * math.cos(r)
        return hip_xy[0] + rx, hip_xy[1] + ry

    dense: list[str] = []
    # Crop bounds computed consistently across all frames so every output PNG has identical dimensions
    raw_frames: list[Image.Image] = []
    union_box: list[int] | None = None
    for i in range(n_frames):
        phi_near = i / n_frames            # near (right, red-stripe) leg phase
        phi_far = (phi_near + 0.5) % 1.0   # far (left, plain dark) leg phase (exact 180 deg offset)

        # Pelvis bob: lowest around contact/down (phi=0.05/0.55), highest tall stance around passing (phi=0.30/0.80)
        bob = real_bob * math.cos((phi_near - 0.05) * 4.0 * math.pi)
        hip_near = (anchor_x, hip_base_y + bob)
        # Slight horizontal separation for far hip so both legs read cleanly
        hip_far = (anchor_x + (t_cfg["hip_far"][0] - t_cfg["hip_near"][0]) * s_t * 0.4, hip_base_y + bob)
        # Subtle athletic forward lean breathing slightly with each step
        lean_deg = float(g["torso_lean"]) - 0.9 * math.cos(phi_near * 4.0 * math.pi)

        # Foot targets locked in hip-centered coordinates
        ax_n, ay_n, fdeg_n = _foot_pose(phi_near, stride, ground_y, ankle_h, lift)
        ax_f, ay_f, fdeg_f = _foot_pose(phi_far, stride, ground_y, ankle_h, lift)
        ankle_n = (anchor_x + ax_n, ay_n)
        ankle_f = (anchor_x + ax_f, ay_f)

        knee_n, th_deg_n, sh_deg_n = _solve_2bone_ik(hip_near, ankle_n, len_thigh, len_shin)
        knee_f, th_deg_f, sh_deg_f = _solve_2bone_ik(hip_far, ankle_f, len_thigh, len_shin)

        # Opposite arm swing!
        ua_deg_n, fa_deg_n = _arm_angles(phi_near, g["arm_swing"], g["elbow_min"], g["elbow_max"])
        ua_deg_f, fa_deg_f = _arm_angles(phi_far, g["arm_swing"], g["elbow_min"], g["elbow_max"])
        sh_near = shoulder_world(hip_near, t_cfg["hip_near"], t_cfg["shoulder_near"], lean_deg)
        sh_far = shoulder_world(hip_near, t_cfg["hip_near"], t_cfg["shoulder_far"], lean_deg)
        el_near = (sh_near[0] + len_uarm * math.sin(math.radians(ua_deg_n)),
                   sh_near[1] + len_uarm * math.cos(math.radians(ua_deg_n)))
        el_far = (sh_far[0] + len_uarm * math.sin(math.radians(ua_deg_f)),
                  sh_far[1] + len_uarm * math.cos(math.radians(ua_deg_f)))

        # Painter's order (back to front):
        #   1. Far arm (upper + forearm)
        #   2. Far leg (shin + shoe + thigh)
        #   3. Head + Torso + Pelvis
        #   4. Near leg (shin + shoe + thigh — so thigh knee cap overlaps shin cleanly)
        #   5. Near arm (upper + forearm — clearly swings across in front of abs/hip!)
        canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        _paste_pivoted(canvas, uarm_f, ua_cfg["top"], sh_far, ua_deg_f, s_ua)
        _paste_pivoted(canvas, farm_f, fa_cfg["elbow"], el_far, fa_deg_f, s_fa)

        _paste_pivoted(canvas, shin_f, sh_cfg["knee"], knee_f, sh_deg_f, s_sh)
        _paste_pivoted(canvas, shoe_f, so_cfg["ankle"], ankle_f, fdeg_f, s_so)
        _paste_pivoted(canvas, thigh_f, th_cfg["hip"], hip_far, th_deg_f, s_th)

        _paste_pivoted(canvas, torso, t_cfg["hip_near"], hip_near, lean_deg, s_t)

        _paste_pivoted(canvas, shin_n, sh_cfg["knee"], knee_n, sh_deg_n, s_sh)
        _paste_pivoted(canvas, shoe_n, so_cfg["ankle"], ankle_n, fdeg_n, s_so)
        _paste_pivoted(canvas, thigh_n, th_cfg["hip"], hip_near, th_deg_n, s_th)

        _paste_pivoted(canvas, uarm_n, ua_cfg["top"], sh_near, ua_deg_n, s_ua)
        _paste_pivoted(canvas, farm_n, fa_cfg["elbow"], el_near, fa_deg_n, s_fa)

        box = canvas.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox()
        if box:
            union_box = [min(union_box[0], box[0]), min(union_box[1], box[1]),
                         max(union_box[2], box[2]), max(union_box[3], box[3])] if union_box else list(box)
        raw_frames.append(canvas)

    # Consistent tight crop + margin across all frames, then supersampled downscale
    pad = 24
    x0 = max(0, (union_box[0] if union_box else 0) - pad)
    y0 = max(0, (union_box[1] if union_box else 0) - pad)
    x1 = min(cw, (union_box[2] if union_box else cw) + pad)
    y1 = min(ch, (union_box[3] if union_box else ch) + pad)
    out_w = max(2, round((x1 - x0) * out_scale))
    out_h = max(2, round((y1 - y0) * out_scale))
    out_w += out_w % 2
    out_h += out_h % 2
    out_anchor = round((anchor_x - x0) * out_scale, 2)
    # Exact foot-locked travel per full 2-step cycle in OUTPUT pixels!
    out_travel_cycle = round(2.0 * stride * out_scale, 2)

    for i, rf in enumerate(raw_frames):
        cropped = rf.crop((x0, y0, x1, y1)).resize((out_w, out_h), Image.LANCZOS)
        stem = f"{sheet_name}_d{i:03d}"
        cropped.save(gen_dir / f"{stem}.png")
        dense.append(stem)

    meta_path = gen_dir / "sheets.json"
    data = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    entry = data.get(sheet_name, {"frames": [f"{sheet_name}_{i}" for i in range(8)], "loop": True, "side": True})
    entry.update({
        "dense": dense,
        "anchor": out_anchor,
        "by_hands": False,
        "travel_cycle": out_travel_cycle,
        "rig": True,
        "loop": True,
        "side": True,
    })
    data[sheet_name] = entry
    meta_path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return f"{sheet_name}: {len(dense)} articulated IK frames ({out_w}x{out_h}, travel_cycle={out_travel_cycle})"
