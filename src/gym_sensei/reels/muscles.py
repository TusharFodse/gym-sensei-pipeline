"""Where the working muscle is in a pose image, for the orange "muscle on fire" highlight.

Found from the drawing itself, so it follows every interpolated frame: the black joggers give the hips and thighs,
the opaque pixels beside or above them give the torso. Returns ellipses [cx, cy, rx, ry] in image pixels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

LABELS = {"legs": "QUADS + GLUTES", "chest": "CHEST + TRICEPS", "abs": "CORE", "core": "CORE",
          "shoulders": "SHOULDERS", "cardio": "LEGS + HEART"}


def spots(path: Path, group: str) -> list[list[float]]:
    a = np.asarray(Image.open(path).convert("RGBA")).astype(np.int16)
    h, w = a.shape[:2]
    al = a[..., 3] > 128
    ys, xs = np.nonzero(al)
    if not len(xs):
        return []
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    black = (((a[..., 3] > 200) & (a[..., :3].max(axis=-1) < 70)) * 255).astype(np.uint8)
    solid = np.asarray(Image.fromarray(black).resize((max(1, w // 8), max(1, h // 8)), Image.BOX)) > 200
    # joggers are thick, wristbands thin: keep only the thick black part
    thick = solid & (np.add.reduce(solid, axis=0, keepdims=True) >= 5) & (np.add.reduce(solid, axis=1, keepdims=True) >= 3)
    lying_guess = (x1 - x0) > 1.4 * (y1 - y0)
    if lying_guess:
        thick = solid & (solid.sum(axis=0, keepdims=True) >= 5)
    from .poses import _components

    lab = _components(thick)  # the joggers are the largest black shape; wristbands are separate, small ones
    if lab.max():
        ids, counts = np.unique(lab[lab > 0], return_counts=True)
        thick = lab == ids[np.argmax(counts)]
    jy, jx = np.nonzero(thick)
    if not len(jx):
        return []
    solid = thick
    rows = solid.sum(axis=1)
    big = np.nonzero(rows >= 0.5 * rows.max())[0]
    jy0, jy1 = (big[0] if len(big) else jy.min()) * 8, jy.max() * 8 + 8
    jx0, jx1 = jx.min() * 8, jx.max() * 8 + 8
    lying = (x1 - x0) > 1.4 * (y1 - y0)
    g = "abs" if group == "core" else ("legs" if group == "cardio" else group)
    if g == "legs":
        if lying:
            sel = jx < jx.min() + 0.5 * (jx.max() - jx.min())
            sx, sy = jx[sel] * 8 + 4, jy[sel] * 8 + 4
        else:
            sel = (jy * 8 >= jy0) & (jy * 8 < jy0 + 0.55 * (jy1 - jy0))  # thighs: upper half of the joggers
            sx, sy = jx[sel] * 8 + 4, jy[sel] * 8 + 4
        if not len(sx):
            return []
        return [[float(sx.mean()), float(sy.mean()), float(1.7 * sx.std() + 25), float(1.7 * sy.std() + 25)]]
    if lying:  # side view lying, head to the right: torso is the opaque part right of the joggers
        tx0, tx1 = jx1 - 10, x1
        tmask = al[:, tx0:tx1]
        tr = np.nonzero(tmask.any(axis=1))[0]
        if not len(tr):
            return []
        ty0, ty1 = tr.min(), tr.max()
        if g == "abs":
            return [[float(tx0 + 0.18 * (tx1 - tx0)), float(ty0 + 0.55 * (ty1 - ty0)), float(0.17 * (tx1 - tx0)), float(0.42 * (ty1 - ty0))]]
        return [[float(tx0 + 0.55 * (tx1 - tx0)), float(ty0 + 0.62 * (ty1 - ty0)), float(0.22 * (tx1 - tx0)), float(0.45 * (ty1 - ty0))]]
    legs = jy1 - jy0
    if path.stem.startswith("wall") and g in ("chest", "shoulders"):
        # leaning into a wall: the chest lies on the line from the hips to the hands, a little below it
        upper = al[: int(y0 + 0.6 * (y1 - y0))]
        cols = np.nonzero(upper.any(axis=0))[0]
        hx = float(cols[-1]) if len(cols) else float(x1)
        hrow = np.nonzero(al[:, int(hx) - 3])[0] if len(cols) else np.array([y0])
        hy = float(hrow.mean()) if len(hrow) else float(y0)
        waist_cols = np.nonzero(al[int(jy0)])[0]
        wx = float(waist_cols.mean()) if len(waist_cols) else float((x0 + x1) / 2)
        H = y1 - y0
        ra, rb = int(max(y0, hy - 0.06 * H)), int(jy0 - 0.03 * H)
        torso = al[ra:rb, : int(wx + 0.55 * (hx - wx))]  # body between hips and hands, arms cut off
        ty, tx = np.nonzero(torso)
        if len(tx):
            cx, cy = float(tx.mean()) + 0.04 * H, float(ty.mean() + ra) - 0.05 * H
        else:
            cx, cy = wx + 0.4 * (hx - wx), jy0 + 0.5 * (hy - jy0)
        r = 0.085 * H
        return [[cx, cy, 1.25 * r, r]]
    top = al[int(jy0) - 2: int(jy0) + 16]
    hips = np.nonzero(top.any(axis=0))[0]
    hx = float(hips.mean()) if len(hips) else (x0 + x1) / 2
    hw = float((hips.max() - hips.min()) / 2) if len(hips) else (x1 - x0) / 4
    torso_top = max(y0, jy0 - 0.62 * legs)
    if g == "shoulders":  # shoulders sit ~21% down the figure (hair to soles) whatever the arms do
        sy = y0 + 0.215 * (y1 - y0)
        return [[hx - 1.3 * hw, sy, 0.55 * hw, 0.42 * hw], [hx + 1.3 * hw, sy, 0.55 * hw, 0.42 * hw]]
    band = al[int(torso_top + 0.3 * (jy0 - torso_top)): int(jy0)]
    bx = np.nonzero(band.any(axis=0))[0]
    if len(bx):
        lo, hi = np.percentile(bx, 10), np.percentile(bx, 80)  # ignore arms stretched out in front
    else:
        lo, hi = x0, x1
    if g == "abs":
        return [[float((lo + hi) / 2), float(torso_top + 0.72 * (jy0 - torso_top)), float(0.32 * (hi - lo)), float(0.22 * (jy0 - torso_top))]]
    return [[float(lo + 0.6 * (hi - lo)), float(torso_top + 0.42 * (jy0 - torso_top)), float(0.36 * (hi - lo)), float(0.22 * (jy0 - torso_top))]]
