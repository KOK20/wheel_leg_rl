"""Render both ends of the supported step range on the same simulation clock."""

from math import degrees

import imageio_ffmpeg as video
import mujoco as mj
from PIL import Image, ImageDraw

from control import ROOT, Robot
from markers import project
from replay import BG, CYAN, MUTED, WHITE, camera, text
from view import climb_label

GOLD = "#FFCA79"
WIDTH, HEIGHT = 632, 452


def side(r, renderer, cam, opt, path):
    center = r.d.qpos[0]
    cam.lookat[:] = [center + 0.39 * (r.edge - center), 0, 0.128]
    renderer.update_scene(r.d, camera=cam, scene_option=opt)
    panel = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(panel)

    def xy(x, z):
        return project(renderer.scene, [x, 0, z], WIDTH, HEIGHT)

    edge, base = xy(r.edge, 0)
    top = xy(r.edge, r.deck)[1]
    draw.rectangle((0, base, WIDTH, HEIGHT), "#243648")
    if edge > 0:
        draw.line((0, base, min(WIDTH, edge), base), "#839BAC", 2)
    if edge < WIDTH:
        draw.line((max(0, edge), top, WIDTH, top), GOLD, 3)
        if 0 < edge < WIDTH - 110:
            draw.line((edge + 16, top, edge + 16, base), GOLD, 2)
            for y in (base, top):
                draw.line((edge + 2, y, edge + 22, y), GOLD, 2)
            text(draw, edge + 26, (top + base) // 2, f"{r.step_mm} mm", 17, WHITE, True, "lm")

    # The trace is the wheel axle, not the tire contact point.
    wheel = r.d.geom_xpos[r.wheel_ids[0]]
    path.append((wheel[0], wheel[2]))
    if len(path) > 1:
        draw.line([xy(*point) for point in path[-72:]], CYAN, 3)
    x, y = xy(*path[-1])
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=CYAN, outline=BG, width=2)
    text(draw, 24, 32, f"{r.step_mm} mm", 28, GOLD, True)
    text(draw, WIDTH - 24, 32, climb_label(r), 22, CYAN, True, "rm")
    return panel


def render():
    runs = [Robot(25), Robot(60)]
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    cam = camera(runs[0].m, 90, 0, 0.646, 1)
    paths = [[], []]
    writer = video.write_frames(
        str(ROOT / "climb.mp4"),
        (1280, 720),
        fps=25,
        codec="libx264",
        pix_fmt_out="yuv420p",
        quality=8,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        # Geometry is identical. Each run has independent data and a fixed deck height.
        with mj.Renderer(runs[0].m, HEIGHT, WIDTH) as renderer:
            previous = 0
            for start, end, stride in (
                (0, 252, 12),
                (252, 342, 2),
                (342, 486, 3),
                (486, 636, 2),
                (636, 696, 1),
                (696, 816, 6),
                (816, 1212, 12),
            ):
                for tick in range(start, end, stride):
                    im = Image.new("RGB", (1280, 720), BG)
                    draw = ImageDraw.Draw(im)
                    text(draw, 25, 39, "Support Climb", 30, WHITE, True)
                    text(draw, 187, 41, "MuJoCo   /   Motor & IMU trigger · Body-bottom support", 20, MUTED)
                    speed = {1: "1/12×", 2: "1/6×", 3: "1/4×", 6: "0.5×", 12: "1×"}[stride]
                    text(
                        draw,
                        1252,
                        40,
                        f"Sim Time  {tick / 300:.2f} s      Speed  {speed}",
                        21,
                        WHITE,
                        False,
                        "rm",
                    )
                    for i, r in enumerate(runs):
                        for _ in range(tick - previous):
                            r.target_v = r.speed_limit if not r.climb.hit_time else 0.0
                            r.step()
                        x = 4 + i * 640
                        im.paste(side(r, renderer, cam, opt, paths[i]), (x, 80))
                        cells = (
                            ("Leg Length", f"{1000 * r.L:.1f} mm"),
                            ("Leg Swing", f"{-degrees(r.theta):+z.1f}°"),
                            ("Body Load", f"{r.support:.1f} N"),
                            ("Wheel Load", f"{r.load:.1f} N"),
                        )
                        for j, (label, value) in enumerate(cells):
                            left = x + 21 + 156 * j
                            text(draw, left, 566, label, 17, MUTED)
                            text(draw, left, 601, value, 22, CYAN if j == 1 else WHITE, True)
                    previous = tick
                    draw.line((24, 644, 1256, 644), "#344B5F", 2)
                    draw.line((25, 680, 58, 680), CYAN, 3)
                    text(draw, 73, 679, "Axle Trajectory", 17, MUTED)
                    text(
                        draw,
                        630,
                        679,
                        "Leg swing angle measured from vertical (hip-to-axle line)",
                        17,
                        MUTED,
                        False,
                        "mm",
                    )
                    text(draw, 1255, 679, "Normal Drive   /   Key released on trigger", 17, WHITE, False, "rm")
                    if tick == 570:
                        im.save(ROOT / "climb.png")
                    writer.send(im.tobytes())
        assert all(r.climb.phase == "done" for r in runs)
    finally:
        writer.close()


if __name__ == "__main__":
    render()
