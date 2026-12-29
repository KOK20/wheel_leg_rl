"""Compare two travelling jumps, time-aligned at lift-off for playback."""

import sys
from pathlib import Path

import imageio_ffmpeg as video
import mujoco as mj
from PIL import Image, ImageDraw

from control import Robot
from replay import BG, CYAN, MUTED, ROOT, WHITE, camera, text
from view import LABELS


def render(test=None):
    # Both trials start from rest and use the real throttle and jump APIs.
    # Each jump request occurs after 870 samples, like verify.moving_trials.
    r = Robot()
    cam = camera(r.m, 104, -11, 0.70, 0)
    cam.lookat[2] = 0.131
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    images = []
    with mj.Renderer(r.m, 420, 640) as renderer:
        for leg, direction, delay in [(65, 1, 111), (140, -1, 0)]:
            r.reset(length=leg)
            r.target_v = direction * r.speed_limit
            for _ in range(810 - delay):
                r.step()
            for tick in range(540):
                if tick == 60 + delay and not r.jump():
                    raise RuntimeError("Rejected")
                r.step()
                if tick % 3:
                    continue
                if test and tick not in (30, 237, 399):
                    continue
                cam.lookat[0] = r.d.qpos[0]
                renderer.update_scene(r.d, camera=cam, scene_option=opt)
                im = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(im)
                phase = (
                    ("Forward" if direction > 0 else "Reverse") if r.state == "stand" else LABELS[r.state]
                )
                text(draw, 27, 30, phase, 20, CYAN, True)
                text(draw, 610, 30, f"{r.speed:+.2f} m/s", 22, WHITE, True, "rm")
                images.append((im, max(0, r.gap) * 1000, r.peak * 1000, r.L * 1000))
            assert r.state == "stand" and r.peak > 0.10 and not r.bad_touch
    half = len(images) // 2
    if not test:
        writer = video.write_frames(
            str(ROOT / "travel.mp4"),
            (1280, 608),
            fps=25,
            codec="libx264",
            pix_fmt_out="yuv420p",
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
    frames = []
    try:
        for i, (left, right) in enumerate(zip(images[:half], images[half:])):
            im = Image.new("RGB", (1280, 608), BG)
            draw = ImageDraw.Draw(im)
            for x, traj, title, desc in [
                (0, left, "Forward Jump", "W + Space     /     Low Leg 65 mm"),
                (640, right, "Reverse Jump", "S + Space     /     High Leg 140 mm"),
            ]:
                text(draw, x + 26, 36, title, 27, WHITE, True)
                text(draw, x + 188, 37, desc, 20, MUTED)
                pic, gap, peak, length = traj
                im.paste(pic, (x, 70))
                for j, (label, value) in enumerate(
                    [("Eff. Leg Len", length), ("Clearance", gap), ("Peak Clear", peak)]
                ):
                    text(draw, x + 27 + j * 200, 517, label, 17, MUTED)
                    text(
                        draw,
                        x + 27 + j * 200,
                        550,
                        f"{value:.1f} mm",
                        24,
                        CYAN if j == 1 else WHITE,
                        True,
                    )
            draw.line([(640, 16), (640, 561)], "#426074", 2)
            text(
                draw,
                640,
                587,
                "MuJoCo     /     0.25× Slow-Mo     /     Aligned at Takeoff",
                16,
                MUTED,
                False,
                "mm",
            )
            if test:
                im.save(test / f"travel{i}.png")
            else:
                writer.send(im.tobytes())
                if i % 2 == 0:
                    frames.append(
                        im.resize((800, 380), Image.Resampling.LANCZOS).quantize(
                            256, dither=Image.Dither.NONE
                        )
                    )
    finally:
        if not test:
            writer.close()
    if not test:
        frames[0].save(
            ROOT / "travel.gif",
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=80,
            optimize=False,
            disposal=1,
        )


if __name__ == "__main__":
    render(Path(sys.argv[2]) if len(sys.argv) == 3 and sys.argv[1] == "--test" else None)
