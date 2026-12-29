"""Right-hand instrument panel. Inputs are the live MuJoCo JointLoads values."""

import numpy as np
from PIL import Image, ImageDraw

from markers import font

BG = "#142435"
WHITE = "#F3F8FC"
DIM = "#A8BECE"
SIDE = ("#62E1CD", "#FFBA73")
GROUPS = (
    ("Hip", 2.0, ("Joint Force", "Motor Torque")),
    ("Knee", 2.0, ("Joint Force", "Motor Torque", "Spring Torque")),
    ("Wheel Hub", 0.6, ("Axle Force", "Motor Torque", "Rim Force", "Ground Tangential", "Ground Normal")),
)
TORQUE_ROWS = (1, 3, 4, 6)
UNSIGNED_ROWS = (0, 2, 5, 9)


def curve(draw, x0, y0, x1, y1, data, capacity, limit, torque):
    """Zero-based force or symmetric torque scale with a solid left channel and dashed right channel."""
    if not torque:
        limit = max(50.0, 10 * np.ceil(np.max(data, initial=0.0) / 10))
    mid = (y0 + y1) // 2 if torque else y1 - 4
    draw.rounded_rectangle((x0, y0, x1, y1), 5, fill="#0C1926")
    if y1 - y0 > 29:
        draw.text(
            (x0 + 5, y0 + 2), f"±{limit:g}" if torque else f"{limit:g}", font=font(11), fill=DIM
        )
        x0 += 32
    else:
        x0 += 8
    x1 -= 8
    for k in range(1, 3):
        x = x0 + round((x1 - x0) * k / 3)
        draw.line((x, y0 + 3, x, y1 - 3), fill="#253A4C")
    draw.line((x0, mid, x1, mid), fill="#415568")
    if len(data) < 2:
        return
    xs = np.rint(np.linspace(x0, x1, capacity)[-len(data) :]).astype(int)
    ys = np.rint(mid - data * (mid - y0 - 4) / limit).astype(int)
    for col, color in enumerate(SIDE):
        points = np.column_stack([xs, ys[:, col]]).tolist()
        points = [tuple(pt) for pt in points]
        if col == 0:
            draw.line(points, fill=color, width=2)
        else:
            # Keep both colors visible when left and right traces coincide.
            for i in range(len(points) - 1):
                if points[i][0] % 10 < 5:
                    draw.line([points[i], points[i + 1]], fill=color, width=2)


def panel(meter, w, h, peaks, torque):
    im = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(im)
    small = w < 310 or h < 460
    pad = 12 if small else 18
    size = 13 if small else 15
    left = w - round(w * 0.32)
    right = w - pad
    charts = h >= 525
    head = 62 if h >= 400 else 38
    foot = 29 if h >= 440 else 4
    row = min(31, (h - head - foot - 6) // (17 if charts else 13))
    row = max(16, row)
    slot = (h - head - foot - 13 * row) // 3

    def label(x, y, s, n=size, c=WHITE, b=False, anchor="lm"):
        draw.text((x, y), s, font=font(n, b), fill=c, anchor=anchor)

    label(pad, 19, "Joint Loads", 18, WHITE, True)
    rect = (w - pad - 96, 6, w - pad, 34)
    draw.rounded_rectangle(rect, 5, fill="#704321" if peaks else "#234158")
    label(
        w - pad - 48,
        19,
        "Peak  K" if peaks else "Live  K",
        14,
        SIDE[1] if peaks else SIDE[0],
        True,
        "mm",
    )
    if head > 40:
        label(pad, 45, "Abs peak over segment" if peaks else f"Live readout    /    {meter.sample_hz} Hz sampling", 13, DIM)
    values = meter.peak if peaks else meter.values
    history = meter.curves(torque) if charts else None
    y = head
    i = 0
    for j, (title, limit, names) in enumerate(GROUPS):
        draw.line((pad, y, right, y), fill="#385064")
        label(pad, y + row // 2, title, size + 1, WHITE, True)
        for x, side, color in ((left, "Left", SIDE[0]), (right, "Right", SIDE[1])):
            label(x, y + row // 2, side, size - 1, color, True, "rm")
        y += row
        for name in names:
            cy = y + row // 2
            is_torque = i in TORQUE_ROWS
            label(pad, cy, name, size, DIM)
            label(pad + size * 5 + 10, cy, "N·m" if is_torque else "N", size - 2, DIM)
            for x, n in ((left, 0), (right, 1)):
                val = values[i, n]
                sign = "" if peaks or i in UNSIGNED_ROWS else "+"
                fmt = sign + ("z.3f" if is_torque else "z.2f")
                label(x, cy, format(val, fmt), size, WHITE, True, "rm")
            i += 1
            y += row
        if charts:
            curve(
                draw,
                pad,
                y + 3,
                right,
                y + slot - 9,
                history[:, j],
                len(meter.history),
                limit,
                torque,
            )
        y += slot
    if foot > 5:
        caption = "Motor Torque N·m" if torque else "Joint Force N"
        label(
            pad,
            h - 16,
            f"J Toggle   /   {caption}   ·   3 s" if charts else "K  Live / Peak",
            13,
            DIM,
        )
        if w >= 310 or not charts:
            label(right, h - 16, "P  Pause", 13, DIM, False, "rm")
    return im, rect
