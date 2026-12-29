"""Drive the same simulator with a reproducible sequence of steering inputs."""

import math
import sys
from pathlib import Path

import imageio_ffmpeg as video
import mujoco as mj
from PIL import Image, ImageDraw

from control import MAX_TURN, ROOT, Robot
from markers import project
from poses import TRACK
from replay import BG, CYAN, MUTED, WHITE, H, W, camera, text


def command(i):
    drive = 1080 <= i < 1750
    left = 90 <= i < 880
    right = 1350 <= i < 1660
    return drive, left, right


def render(test_dir=None):
    r = Robot()
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    cam = camera(r.m, 133, -17, 0.612, 0)
    cam.lookat[:] = [0.0, 0.0, 0.1]
    plan = camera(r.m, 90, -90, 1.015, 1)
    plan.lookat[:] = [0.08, 0.125, 0.1]
    points = []
    frames = []
    if not test_dir:
        writer = video.write_frames(
            str(ROOT / "turn.mp4"),
            (W, H),
            fps=30,
            codec="libx264",
            pix_fmt_out="yuv420p",
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
    try:
        with mj.Renderer(r.m, 580, 800) as rend:
            for i in range(2400):
                drive, left, right = command(i)
                r.target_v = r.speed_limit * drive
                r.target_turn = MAX_TURN * (left - right)
                r.step()
                cam.lookat[:2] += 0.10 * (r.d.qpos[:2] - cam.lookat[:2])
                if i % 10 != 9:
                    continue
                if test_dir and i not in (149, 329, 619, 1139, 1709):
                    continue
                im = Image.new("RGB", (W, H), BG)
                rend.update_scene(r.d, camera=cam, scene_option=opt)
                im.paste(Image.fromarray(rend.render()), (0, 76))
                plan.lookat[:2] = r.d.qpos[:2]
                rend.update_scene(r.d, camera=plan, scene_option=opt)
                overhead = Image.fromarray(rend.render())
                guide = ImageDraw.Draw(overhead)
                a = r.yaw
                c, s = math.cos(a), math.sin(a)

                def point(dx, dy, c=c, s=s, size=overhead.size):
                    x, y = r.d.qpos[:2]
                    return project(rend.scene, [x + c * dx - s * dy, y + s * dx + c * dy, 0], *size)

                points.append([*r.d.qpos[:2], 0.0])
                if len(points) > 1:
                    guide.line(
                        [project(rend.scene, p, *overhead.size) for p in points[-50:]], "#FFBC5D", 5
                    )
                guide.polygon(
                    [point(0.065, 0), point(0.006, 0.028), point(0.020, 0), point(0.006, -0.028)],
                    fill=CYAN,
                    outline=BG,
                    width=2,
                )
                im.paste(
                    overhead.crop((60, 0, 740, 580)).resize((480, 409), Image.Resampling.LANCZOS),
                    (800, 76),
                )
                draw = ImageDraw.Draw(im)
                text(draw, 28, 36, "Wheel-Leg Steering", 31, WHITE, True)
                text(draw, 214, 38, f"Track {TRACK * 1000:.1f} mm     /     Differential Drive", 20, MUTED)
                phase = (
                    "Pivot Left"
                    if left
                    else "Turn Right"
                    if right
                    else "Straight"
                    if drive
                    else "Release Settle"
                    if i >= 880
                    else "Balance"
                )
                text(draw, 835, 37, phase, 26, CYAN, True)
                text(draw, 1246, 37, f"{r.d.time:.2f} s     1×", 20, WHITE, False, "rm")
                text(draw, 28, 104, "3D View", 18, MUTED)
                text(draw, 823, 104, "Top   /   Arrow points forward", 18, WHITE)
                draw.line([(799, 76), (799, 656)], "#384F61", 2)
                for k, (label, value) in enumerate(
                    [
                        ("Yaw Angle", f"{math.degrees(r.yaw):+.1f}°"),
                        ("Yaw Rate", f"{r.yaw_rate:+.2f} rad/s"),
                        ("Fwd Speed", f"{r.speed:+.3f} m/s"),
                        ("Body Roll", f"{math.degrees(r.roll):+.2f}°"),
                    ]
                ):
                    x, y = 828 + 220 * (k % 2), 513 + 79 * (k // 2)
                    text(draw, x, y, label, 18, MUTED)
                    text(draw, x, y + 32, value, 26, CYAN if k == 0 else WHITE, True)
                text(draw, 30, 687, "Active Keys", 19, MUTED)
                for k, (name, active) in enumerate(
                    [("←  Left", left), ("↑  Fwd", drive), ("→  Right", right)]
                ):
                    x = 154 + k * 148
                    draw.rounded_rectangle(
                        (x, 668, x + 130, 708), 7, fill=CYAN if active else "#263C4F"
                    )
                    text(draw, x + 65, 687, name, 19, BG if active else WHITE, True, "mm")
                text(
                    draw,
                    1245,
                    687,
                    "MuJoCo    /    LQR + VMC    /    300 Hz",
                    18,
                    MUTED,
                    False,
                    "rm",
                )
                if test_dir:
                    im.save(test_dir / f"steer{i}.png")
                else:
                    writer.send(im.tobytes())
                    if i % 20 == 9:
                        frames.append(
                            im.resize((768, 432), Image.Resampling.LANCZOS).quantize(
                                256, dither=Image.Dither.NONE
                            )
                        )
    finally:
        if not test_dir:
            writer.close()
    if not test_dir:
        frames[0].save(
            ROOT / "turn.gif",
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=[70, 70, 60] * (len(frames) // 3),
            optimize=False,
            disposal=1,
        )
    assert not r.bad_touch and r.can_jump()
    print("Stopped after turning", r.d.qpos[:2])


if __name__ == "__main__":
    render(Path(sys.argv[2]) if len(sys.argv) == 3 and sys.argv[1] == "--test" else None)
