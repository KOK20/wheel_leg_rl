"""Draw measurements from the current MuJoCo scene and data, in screen space."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import ImageDraw, ImageFont

from poses import centers

INK, GRAY, ACCENT, PALE = "#132E47", "#536A7E", "#006C70", "#E7EFF3"
GOLD = "#FFAD21"
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(str(FONTS / ("msyhbd.ttc" if bold else "msyh.ttc")), size)


def project(scene, point, w, h):
    left, right = scene.camera
    rel = point - (left.pos + right.pos) / 2
    unit = h / (left.frustum_top - left.frustum_bottom)
    if not left.orthographic:
        depth = np.dot(rel, left.forward)
        if depth < left.frustum_near:
            return None
        unit *= left.frustum_near / depth
    return (
        round(w / 2 + unit * np.dot(rel, np.cross(left.forward, left.up))),
        round(h / 2 - unit * np.dot(rel, left.up)),
    )


def mark(im, model, data, scene, scale=1):
    draw = ImageDraw.Draw(im)
    hip, com, left, right = centers(model, data)
    pts = [project(scene, p, *im.size) for p in (hip, com, left, right)]
    if None in pts:
        return
    h, c, a, b = pts

    def point(center, r, color):
        x, y = center
        r *= scale
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

    if np.linalg.norm(np.subtract(a, b)) > 8 * scale:
        draw.line([a, b], fill="white", width=4 * scale)
        draw.line([a, b], fill=INK, width=2 * scale)
        for anchor in (a, b):
            point(anchor, 5, "white")
            point(anchor, 3, INK)
    point(h, 12, "white")
    point(h, 10, INK)
    point(h, 7, "white")
    point(c, 5, GOLD)
