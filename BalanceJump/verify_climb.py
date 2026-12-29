"""Check load transfer at every physical substep for three housing friction settings."""

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from typing import NamedTuple

import mujoco as mj
import numpy as np

from climb import ImpactDetector
from control import DT, ROOT, STEP_MAX, STEP_MIN, Robot
from poses import RADIUS
from verify import check_step

PHASES = ["brace", "sweep", "fold", "place", "rise", "brake", "done"]


class DriveCase(NamedTuple):
    name: str
    length: int
    gap: float
    heading: float
    release: bool = False


DRIVES = (
    DriveCase("default", 100, 0.40245, 0),
    DriveCase("short_run", 65, 0.15, -6),
    DriveCase("tall", 140, 0.6173, 12),
    DriveCase("cruise", 65, 2.10, 0),
    DriveCase("release", 100, 0.75, -10, True),
)


def trial(height, body_mu=0.24, drive=None):
    r = Robot(height)
    if drive is None:
        drive = DriveCase("friction", 100, 0.40245, 0, True)
    r.set_step(height, gap=drive.gap)
    r.reset(length=drive.length)
    angle = math.radians(drive.heading)
    r.d.qpos[3:7] = [math.cos(angle / 2), 0, 0, math.sin(angle / 2)]
    r.yaw_ref = r.yaw = angle
    mj.mj_forward(r.m, r.d)
    r.observe()
    m, d, c = r.m, r.d, r.climb
    m.geom_friction[r.block, 0] = body_mu
    platform_pose = d.mocap_pos.copy()
    assert math.isclose(d.geom("step").xpos[2] + m.geom("step").size[2], height / 1000)
    for _ in range(90):
        r.step()
    assert c.phase == "idle"
    start_time = d.time
    peak_speed = pre_speed = 0.0
    released = False
    speed_limit = r.speed_limit
    joints = np.flatnonzero(m.jnt_limited)
    adr = m.jnt_qposadr[joints]
    low, high = m.jnt_range[joints].T
    contact = first_support = None
    nose = False
    penetration = max_roll = rear_angle = peak_support = 0.0
    body_only = streak = longest = 0
    for _ in range(round(10 / DT)):
        if contact is None:
            pre_speed = r.speed
            peak_speed = max(peak_speed, pre_speed)
        if c.phase == "sweep" and drive.release:
            released = True
        r.target_v = 0 if released else speed_limit
        before = d.time
        r.control()
        assert r.d is d and r.climb is c and d.time == before
        if c.active:
            assert not r.can_jump()
        if not c.hit_time:
            assert r.stand_target == drive.length * 0.001
        assert r.state in ("stand", "crawl", "rise")
        if r.state == "crawl":
            if c.phase == "fold":
                assert not d.ctrl[2::3].any()
            assert max(abs(d.ctrl[2::3])) <= 0.45
        for _ in range(r.substeps):
            mj.mj_step(m, d)
            q = d.qpos[adr]
            assert (q >= low).all() and (q <= high).all(), ("limit", height, drive, d.time, q)
            body = wheels = 0.0
            for con in d.contact:
                a, b = con.geom
                if a in (r.platform, r.ground):
                    a, b = b, a
                assert b in (r.platform, r.ground)
                if b == r.platform and contact is None:
                    contact = d.time - m.opt.timestep
                    nose = a == r.block
                normal = d.efc_force[con.efc_address]
                if a == r.block:
                    assert b == r.platform
                    if abs(con.frame[2]) > 0.85:
                        body += normal
                else:
                    assert a in r.wheel_ids, (height, drive, m.geom(a).name)
                    wheels += normal
                penetration = max(penetration, -con.dist)
            if body > 3 and first_support is None:
                first_support = d.time
            if body > 8 and wheels < 0.1:
                body_only += 1
            if d.time > 0.05:
                streak = streak + 1 if body + wheels < 0.1 else 0
                longest = max(longest, streak)
            peak_support = max(peak_support, body)
        mj.mj_forward(m, d)
        r.observe()
        check_step(r)
        max_roll = max(max_roll, abs(r.roll))
        rear_angle = max(rear_angle, -r.theta)
        if c.phase in ("done", "failed"):
            break
    assert c.phase == "done" and all(r.top), (height, drive, c.reason, c.events, r.top)
    # The underside may graze the top before a wheel actually meets the riser.
    assert contact is not None and c.hit_time >= contact - 1e-9
    assert c.hit_time - contact <= (0.15 if nose else 0.015), (height, drive, c.hit_time, contact)
    assert released == drive.release
    expected = PHASES if released else [p for p in PHASES if p != "brake"]
    steps = [phase for _, phase in c.events]
    assert steps[steps.index("brace") :] == expected and steps[: steps.index("brace")] in (
        [],
        ["unload"],
        ["unload", "return"],
    )
    assert [s for _, s in r.events] == ["crawl", "rise", "stand"]
    assert first_support is not None and first_support < {s: t for t, s in c.events}["fold"]
    assert rear_angle > 1.50 and body_only * m.opt.timestep > 0.18
    assert r.max_angle < 0.78 and max_roll < 0.24 and penetration < 0.012
    assert np.array_equal(platform_pose, d.mocap_pos)
    if drive.name == "cruise":
        assert peak_speed > 1.47 and pre_speed > 1.25
    if drive.name == "default":
        assert pre_speed > 0.95
    resume_speed = 0.0
    if not released:
        for _ in range(405):
            r.target_v = r.speed_limit
            r.step()
            check_step(r)
            assert all(r.top) and c.phase == "done", (height, drive, r.top, c.events, d.time)
        resume_speed = r.speed
        assert abs(resume_speed - r.speed_limit) < 0.05
        r.target_v = 0.0
        for _ in range(540):
            r.step()
            check_step(r)
            assert all(r.top)
    for _ in range(150):
        r.step()
        check_step(r)
        assert all(r.top) and min(r.loads) > 5 and r.support == 0
        assert abs(r.speed) < 0.015 and abs(r.pitch) < 0.02
        assert abs(r.gap) < 0.001 and r.can_jump()
    final = min(d.geom_xpos[j, 0] for j in r.wheel_ids) - r.edge
    assert final > 0.18 and abs(r.L - drive.length / 1000) < 0.001
    return {
        "case": drive.name,
        "height_mm": height,
        "initial_length_mm": drive.length,
        "initial_gap_m": drive.gap,
        "heading_deg": drive.heading,
        "housing_mu": body_mu,
        "speed_limit_m_s": round(speed_limit, 3),
        "pre_contact_m_s": round(pre_speed, 4),
        "approach_peak_m_s": round(peak_speed, 4),
        "resume_m_s": round(resume_speed, 4),
        "first_contact": "housing" if nose else "wheel",
        "contact_s": round(contact - start_time, 6),
        "trigger_s": round(c.hit_time - start_time, 6),
        "contact_to_trigger_ms": round((c.hit_time - contact) * 1000, 3),
        "wheel_residual_m_s": round(c.loss, 4),
        "imu_decel_m_s2": round(c.shock, 3),
        "body_only_ms": round(body_only * 1000 * m.opt.timestep, 2),
        "longest_unloaded_ms": round(longest * 1000 * m.opt.timestep, 3),
        "peak_support_N": round(peak_support, 2),
        "stopped_inside_mm": round(final * 1000, 2),
        "max_pitch_deg": round(math.degrees(r.max_angle), 2),
        "max_roll_deg": round(math.degrees(max_roll), 2),
        "max_contact_depth_mm": round(penetration * 1000, 2),
        "max_hip_Nm": round(max(r.meter.peak[1]), 3),
        "max_knee_Nm": round(max(r.meter.peak[3]), 3),
        "max_hub_Nm": round(max(r.meter.peak[6]), 3),
        "sequence": " ".join(steps),
        "result": "PASS",
    }


class IsolatedRobot(Robot):
    """Remove the simulator and diagnostics from the controller for this test."""

    def control(self):
        hidden = (
            "m",
            "d",
            "step_mm",
            "scene_gap",
            "deck",
            "edge",
            "far_edge",
            "half_width",
            "nose_touch",
            "edge_hits",
            "top",
            "support",
            "load",
            "loads",
            "speed",
            "distance",
            "gap",
            "meter",
            "bad_touch",
            "flight",
            "last_flight",
            "contact_ok",
            "wheel_ids",
            "block",
            "platform",
            "ground",
        )
        saved = {key: vars(self).pop(key) for key in hidden}
        data = saved["d"]
        self.d = SimpleNamespace(time=data.time, ctrl=data.ctrl)
        try:
            super().control()
        finally:
            vars(self).update(saved)


def test_modes():
    # Same commands and deliberately identical flat metadata. Only the physics
    # engine receives the unseen obstacle, with different positions and heights.
    for height, gap in ((0.025, 0.267), (0.0468, 0.816), (0.060, 1.457)):
        flat, r = Robot(), IsolatedRobot()
        r.d.mocap_pos[0] = [
            gap + RADIUS + r.m.geom_size[r.platform, 0],
            0,
            height - r.m.geom_size[r.platform, 2],
        ]
        mj.mj_forward(r.m, r.d)
        r.observe()
        for _ in range(round(7 / DT)):
            flat.target_v = r.target_v = 1.0
            assert not flat.climb.hit_time
            if any(r.edge_hits):
                assert not r.climb.hit_time
                break
            flat.step()
            r.step()
            assert flat.climb.phase == r.climb.phase and np.array_equal(flat.d.ctrl, r.d.ctrl)
        else:
            raise AssertionError("No impact")
        for _ in range(round(4 / DT)):
            if r.climb.hit_time:
                r.target_v = 0.0
            r.step()
            if r.climb.phase == "done":
                break
        assert r.step_mm == 0 and r.climb.phase == "done" and all(r.top) and not r.bad_touch
    # A long flat drive, braking and steering cannot trigger a climb.
    r = Robot()
    r.target_v = 1.0
    for _ in range(round(14 / DT)):
        r.step()
    assert r.climb.phase == "idle" and not r.events and r.speed > 0.96
    r.target_v = 0.0
    for _ in range(600):
        r.step()
    assert r.climb.phase == "idle" and not r.events and abs(r.speed) < 0.01
    # Synthetic isolated spikes, braking and sensor coincidence.
    from dataclasses import replace

    base = replace(r.feedback, wheels=(0.45, 0.45), ax=0.0, pdot=0.0, tau=(0.0,) * 6)
    for drop, ax, pdot, brake, hit in [
        (0.3, 0.0, 0.0, 0.0, False),
        (0.0, -18.0, 0.6, 0.0, False),
        (0.1, -18.0, 0.6, 0.10, False),
        (0.1, -18.0, 0.6, 0.0, True),
    ]:
        detector = ImpactDetector()
        assert not detector.update(base)
        sample = replace(
            base, wheels=(0.45 - drop, 0.45), ax=ax, pdot=pdot, tau=(0.0, 0.0, brake, 0.0, 0.0, 0.0)
        )
        assert detector.update(sample) == hit
    # Reverse and active steering must retain manual control. A short forward
    # tap must leave the stance and jump command available.
    for speed, turn in [(-0.5, 0.0), (0.6, 0.4)]:
        r.set_step(60)
        r.target_v, r.target_turn = speed, turn
        for _ in range(45):
            r.step()
        assert r.climb.phase == "idle"
    r.set_step(60)
    r.target_v = r.speed_limit
    for _ in range(90):
        r.step()
    assert r.climb.phase == "idle" and r.can_jump()
    r.target_v = 0.0
    for _ in range(420):
        r.step()
    assert r.climb.phase == "idle" and not r.events and not r.bad_touch
    assert abs(r.speed) < 0.01 and abs(r.L - 0.1) < 0.001
    r.set_step(60)
    r.target_v = r.speed_limit
    for _ in range(round(3 / DT)):
        r.step()
        if r.climb.phase == "sweep" and r.support > 15 and abs(r.load) < 0.1:
            break
    else:
        raise AssertionError("Did not observe trunk-only support before reset")
    r.reset()
    assert r.step_mm == 60 and r.climb.phase == "idle" and not r.events
    r.set_step(0)
    assert r.climb.phase == "idle"
    for h in (24, 61):
        try:
            r.set_step(h)
        except ValueError:
            continue
        raise AssertionError(h)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--drive", action="store_true", help="Run from the ordinary forward key at all leg settings"
    )
    mode.add_argument(
        "--random", action="store_true", help="Seeded variation of terrain and initial pose"
    )
    args = parser.parse_args()
    test_modes()
    heights = range(STEP_MIN, STEP_MAX + 1)
    friction = (0.24, 0.32, 0.40)
    if args.random:
        cases = []
        filename = "random_results.csv"
        for seed in range(500, 752):
            rng = np.random.default_rng(seed)
            height = round(rng.uniform(STEP_MIN, STEP_MAX), 3)
            length = int(rng.integers(65, 141))
            gap = round(rng.uniform(0.06, 1.76), 4)
            mu = round(rng.uniform(0.24, 0.40), 3)
            heading = round(rng.uniform(-13, 13), 2)
            cases.append((height, mu, DriveCase(f"seed_{seed}", length, gap, heading, True)))
    elif args.drive:
        filename = "drive_results.csv"
        cases = [
            (height, friction[(height - STEP_MIN + i) % 3] if i else 0.24, drive)
            for i, drive in enumerate(DRIVES)
            for height in heights
        ]
    else:
        filename = "climb_results.csv"
        cases = [(height, mu) for mu in friction for height in heights]
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(trial, *zip(*cases)))
    with (ROOT / filename).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for key in tuple(rows[0])[1:-1]:
        values = [a[key] for a in rows]
        print(key, min(values), max(values))
    count = len({row["height_mm"] for row in rows})
    print(f"PASS: {len(rows)} runs at {count} heights in {STEP_MIN} to {STEP_MAX} mm.")


if __name__ == "__main__":
    main()
