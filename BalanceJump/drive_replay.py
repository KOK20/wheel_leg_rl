"""Replay one held forward command, starting 2.10 m before the curb."""

import imageio_ffmpeg as video
import mujoco as mj
from PIL import Image, ImageDraw

from control import ROOT, Robot
from poses import RADIUS
from replay import BG, CYAN, MUTED, WHITE, camera, text
from view import climb_label

GOLD = "#FFCA79"
W, H = 1280, 720
PRESS, RELEASE, END = 90, 1641, 2394


def render():
    r = Robot(60)
    r.reset(length=65)
    # Set the start line before the first step. Subsequent motion is torque-driven.
    r.d.qpos[0] = r.edge - RADIUS - 2.10
    r.last_xy[:] = r.d.qpos[:2]
    mj.mj_forward(r.m, r.d)
    r.observe()
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    cam = camera(r.m, 79, -9, 0.82, 1)
    history = []
    writer = video.write_frames(
        str(ROOT / "drive.mp4"),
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
        with mj.Renderer(r.m, 438, W) as renderer:
            for tick in range(END):
                held = PRESS <= tick < RELEASE
                r.target_v = r.speed_limit if held else 0.0
                r.step()
                history.append((675 + tick * 570 / END, 673 - 66 * r.speed))
                stride = 3 if 648 <= tick < 1296 else 12
                if tick % stride:
                    continue
                im = Image.new("RGB", (W, H), BG)
                x = r.d.qpos[0]
                cam.lookat[:] = [x + min(0.16, max(-0.06, (r.edge - x) * 0.4)), 0, 0.132]
                renderer.update_scene(r.d, camera=cam, scene_option=opt)
                im.paste(Image.fromarray(renderer.render()), (0, 78))
                draw = ImageDraw.Draw(im)
                text(draw, 30, 38, "Auto Curb Climb", 30, WHITE, True)
                text(
                    draw,
                    195,
                    39,
                    "MuJoCo    /    60 mm Step    /    Motor Feedback & IMU Trigger",
                    20,
                    MUTED,
                )
                text(
                    draw,
                    1248,
                    39,
                    f"Sim Time  {r.d.time:.2f} s       Speed  {stride / 12:g}×",
                    21,
                    WHITE,
                    False,
                    "rm",
                )
                draw.rounded_rectangle(
                    (30, 105, 182, 151), radius=9, fill=CYAN if held else "#293D50"
                )
                text(
                    draw,
                    106,
                    128,
                    "W   Held" if held else "W   Released",
                    21,
                    BG if held else WHITE,
                    True,
                    "mm",
                )
                phase = climb_label(r)
                if r.climb.phase == "idle":
                    phase = ("Cruising" if r.speed > 1.46 else "Accelerating") if held else "Ready at Start"
                elif r.climb.phase == "done":
                    phase = (
                        "Keep Driving" if held else ("Coasting Down" if abs(r.speed) > 0.01 else "Hold Balance")
                    )
                text(draw, 207, 128, phase, 23, WHITE, True)
                text(draw, 1247, 128, f"{r.speed:+z.2f} m/s", 30, CYAN, True, "rm")
                for j, (label, value) in enumerate(
                    [
                        ("Eff. Leg Len", f"{r.L * 1000:.1f} mm"),
                        ("Trig Wheel Drop", f"{r.climb.loss:.3f} m/s")
                        if r.climb.hit_time
                        else ("Rim Speed", f"{sum(r.feedback.wheels) * 0.5:.2f} m/s"),
                        ("Trig IMU", f"{-r.climb.shock:.1f} m/s²")
                        if r.climb.hit_time
                        else ("IMU Fwd Accel", f"{r.feedback.ax:+.1f} m/s²"),
                    ]
                ):
                    text(draw, 32 + 192 * j, 565, label, 18, MUTED)
                    text(draw, 32 + 192 * j, 603, value, 25, WHITE, True)
                text(draw, 32, 673, "Hold W    /    65 mm Leg    /    1.50 m/s Cruise", 18, MUTED)
                text(draw, 650, 545, "Forward Speed  (m/s)", 17, MUTED)
                for value in (0, 0.75, 1.5):
                    y = 673 - 66 * value
                    text(draw, 661, y, f"{value:g}", 15, MUTED, False, "rm")
                    draw.line((675, y, 1245, y), "#35495B", 1)
                if len(history) > 1:
                    draw.line(history, CYAN, 3)
                px, py = history[-1]
                draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=GOLD)
                if tick == 993:
                    im.save(ROOT / "drive.png")
                writer.send(im.tobytes())
        assert r.climb.phase == "done" and all(r.top)
        assert abs(r.speed) < 0.01 and not r.bad_touch and r.last_flight == 0
        print(r.climb.events)
    finally:
        writer.close()


if __name__ == "__main__":
    render()
