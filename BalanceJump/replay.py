"""Render the nominal run with two synchronized MuJoCo cameras."""

import sys
from math import degrees
from pathlib import Path

import imageio_ffmpeg as video
import mujoco as mj
from PIL import Image, ImageDraw

from control import ROOT, Robot
from markers import font, project
from view import LABELS

WHITE = "#F1F7F9"
MUTED = "#B0C5D3"
CYAN = "#6BE5D5"
BG = "#101C28"
W, H = 1280, 720
START, STOP = 237, 1038


def text(draw, x, y, label, size=20, color=WHITE, bold=False, align="lm"):
    draw.text((x, y), label, font=font(size, bold), anchor=align, fill=color)


def camera(m, az, el, distance, ortho):
    c = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m, c)
    c.lookat[:] = [0.018, 0, 0.133]
    c.azimuth, c.elevation, c.distance = az, el, distance
    c.orthographic = ortho
    return c


def frame(r, rend, views, opt):
    screen = Image.new("RGB", (W, H), BG)
    # Both views use the same simulated state and a stationary camera.
    rend.update_scene(r.d, camera=views[0], scene_option=opt)
    screen.paste(Image.fromarray(rend.render()), (0, 76))
    rend.update_scene(r.d, camera=views[1], scene_option=opt)
    front = Image.fromarray(rend.render())
    guide = ImageDraw.Draw(front)
    y = project(rend.scene, [0.0, 0.0, 0.0], *front.size)[1]
    guide.line([(84, y), (front.width - 84, y)], "#7491A6", 2)
    for side in ("left", "right"):
        p = r.d.joint(side + "_hip").xanchor
        x = project(rend.scene, p, *front.size)[0]
        for yg in range(64, y, 17):
            guide.line([(x, yg), (x, yg + 7)], "#82D7CC", 2)
    screen.paste(front.resize((480, 348), Image.Resampling.LANCZOS), (800, 76))

    draw = ImageDraw.Draw(screen)
    draw.line([(798, 76), (798, 655)], "#354756", 2)
    text(draw, 30, 36, "Wheel-Leg Jump", 31, WHITE, True)
    text(draw, 204, 38, "MuJoCo    /    LQR + VMC    /    300 Hz", 20, MUTED)
    text(draw, 845, 37, LABELS[r.state], 27, CYAN, True)
    text(draw, 1248, 37, f"Sim {r.d.time:.2f} s      0.25× Slow-Mo", 21, WHITE, False, "rm")
    text(draw, 26, 105, "3D View", 18, MUTED)
    text(draw, 823, 105, "Front   /   Dashed line through hip center", 17, MUTED)
    cells = [
        ("Eff. Leg Len", f"{r.L * 1000:.1f} mm"),
        ("Clearance", f"{max(0.0, r.gap) * 1000:.1f} mm"),
        ("Body Pitch", f"{degrees(r.pitch):+.2f}°"),
        ("Wheel Load", f"{r.load:.1f} N"),
        ("Peak Clear", f"{r.peak * 1000:.1f} mm"),
        ("Hip Height", f"{r.d.qpos[2] * 1000:.1f} mm"),
    ]
    for i, (label, value) in enumerate(cells):
        x, y = 827 + (i % 2) * 225, 449 + (i // 2) * 74
        text(draw, x, y, label, 17, MUTED)
        text(draw, x, y + 30, value, 25, CYAN if i in (1, 4) else WHITE, True)
    for i, key in enumerate(
        ("stand", "compress", "extend", "retract", "deploy", "land", "recover")
    ):
        x = 24 + i * 177
        active = r.state == key
        draw.rectangle((x, 662, x + 165, 666), fill=CYAN if active else "#3B5061")
        text(draw, x + 82, 691, LABELS[key], 20, CYAN if active else MUTED, active, "mm")
    return screen


def render(test=False):
    r = Robot()
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    views = [camera(r.m, 124, -10, 0.735, 0), camera(r.m, 180, 0, 0.598, 1)]
    frames = []
    if not test:
        writer = video.write_frames(
            str(ROOT / "jump.mp4"),
            (W, H),
            fps=25,
            codec="libx264",
            pix_fmt_out="yuv420p",
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
    try:
        with mj.Renderer(r.m, 580, 800) as rend:
            for i in range(1, STOP + 1):
                if i == 301 and not r.jump():
                    raise RuntimeError("Jump rejected")
                r.step()
                if i < START or (i - START) % 3:
                    continue
                if test and i not in (240, 360, 435, 495):
                    continue
                im = frame(r, rend, views, opt)
                if test:
                    im.save(Path(sys.argv[2]) / f"replay{i}.png")
                else:
                    writer.send(im.tobytes())
                    if (i - START) % 6 == 0:
                        frames.append(
                            im.resize((768, 432), Image.Resampling.LANCZOS).quantize(
                                256, dither=Image.Dither.NONE
                            )
                        )
    finally:
        if not test:
            writer.close()
    if not test:
        frames[0].save(
            ROOT / "jump.gif",
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=80,
            optimize=False,
            disposal=1,
        )
    assert r.peak > 0.10 and r.last_flight > 0.18 and not r.bad_touch and r.state == "stand"
    print(f"Peak {r.peak * 1000:.2f} mm, final pitch {degrees(r.pitch):.5f} deg")


if __name__ == "__main__":
    render(len(sys.argv) == 3 and sys.argv[1] == "--test")
