"""Headless regression. Invoke from any working directory with python verify.py."""

import csv
import json
import math

import mujoco as mj
import numpy as np

from control import DT, LEG_SPEED_MM_S, MAX_TURN, ROOT, Robot, wrap
from loads import CHANNELS, SIDES
from poses import DEFAULT, HIP_Y, PRESETS, TRACK, centers

SEQUENCE = ["compress", "extend", "retract", "deploy", "land", "recover", "stand"]
FIELDS = [
    "t_s",
    "phase",
    "leg_ref_mm",
    "left_mm",
    "right_mm",
    "clearance_mm",
    "left_N",
    "right_N",
    "hip_z_mm",
    "x_mm",
    "vx_m_s",
    "vz_m_s",
    "pitch_deg",
    "roll_deg",
    "leg_angle_deg",
    "left_hip_Nm",
    "left_knee_Nm",
    "left_wheel_Nm",
    "right_hip_Nm",
    "right_knee_Nm",
    "right_wheel_Nm",
] + [f"{side}_{channel}" for channel in CHANNELS for side in SIDES]


def geometry(r):
    m, d = r.m, r.d
    assert m.nu == 6 and m.nmesh == 0 and m.nbody == 9
    assert m.nmocap == 1 and m.body("platform").mocapid[0] == 0
    assert d.geom("step").xpos[2] + m.geom("step").size[2] < 0  # flat preset
    assert m.opt.gravity[2] < -9 and abs(mj.mj_getTotalmass(m) - 3.442) < 1e-10
    assert math.isclose(TRACK, 0.184)
    assert math.isclose(m.geom("block").size[1] + m.geom("left_thigh").size[0], HIP_Y)
    # Only the original box can support the trunk, including hidden geometry.
    assert m.body("trunk").geomnum[0] == 2
    assert m.ngeom == 17 and m.njnt == 7
    visual = m.geom("block").id
    for geom in (visual, r.block):
        assert m.geom_bodyid[geom] == m.body("trunk").id
        assert m.geom_type[geom] == mj.mjtGeom.mjGEOM_BOX
        np.testing.assert_allclose(m.geom_size[geom], [0.08075, 0.06545, 0.04360])
        np.testing.assert_allclose(m.geom_pos[geom], 0.0)
        np.testing.assert_allclose(m.geom_quat[geom], [1.0, 0.0, 0.0, 0.0])
    assert m.geom_contype[visual] == 0 and m.geom_contype[r.block] != 0
    assert math.isclose(m.geom_friction[r.block, 0], 0.24)
    assert m.joint("left_knee").stiffness[0] > 0
    for name, sign in [("left", 1), ("right", -1)]:
        y = [d.joint(name + "_" + j).xanchor[1] for j in ("hip", "knee")]
        y += [d.geom(name + "_" + j).xpos[1] for j in ("thigh", "shin")]
        np.testing.assert_allclose(y, sign * HIP_Y, atol=1e-12)
        assert abs(d.geom(name + "_tire").xpos[1] - sign * TRACK / 2) < 1e-10
    assert r.substeps == 6 and r.table.shape == (25, 13)
    np.testing.assert_allclose(r.table[:, 0], np.linspace(*PRESETS[::2], 25) * 0.001)
    assert not r.jump()


def record(r):
    d = r.d
    return (
        d.time,
        r.state,
        1e3 * r.ref,
        1e3 * r.legs[0][0],
        1e3 * r.legs[1][0],
        1e3 * r.gap,
        *r.loads,
        1e3 * d.qpos[2],
        1e3 * d.qpos[0],
        d.qvel[0],
        d.qvel[2],
        *np.rad2deg([r.pitch, r.roll, r.theta]),
        *d.ctrl,
        *r.meter.values.ravel(),
    )


def check_step(r):
    m, d = r.m, r.d
    assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
    assert not d.warning.number.any() and not r.bad_touch and not r.reason
    hip, com, *_ = centers(m, d)
    assert np.linalg.norm(hip - com) < 1e-11
    assert np.all(np.abs(d.actuator_force) <= m.actuator_forcerange[:, 1] + 1e-10)
    if r.state == "stand":
        assert max(abs(d.ctrl[0::3])) <= 0.800001
        knee_cap = 0.8 + min(0.3, max(0.0, 8 * (r.ref - 0.1)))
        # A collision can change yaw rate substantially between command and sample.
        knee_cap += 0.45 * min(1.0, max(abs(r.turn_ref), abs(r.control_yaw_rate)) / 1.1)
        if r.climb.phase == "unload":
            knee_cap = 2.0
        assert max(abs(d.ctrl[1::3])) <= knee_cap + 1e-6
    if r.state in ("retract", "deploy"):
        assert np.all(d.ctrl[2::3] == 0)


def jump_trial(r):
    m, d = r.m, r.d
    initial_z = d.qpos[2]
    initial_xy = d.qpos[:2].copy()
    first_event = len(r.events)
    accepted = r.jump()
    assert accepted and not r.jump()
    # Inspect physical substeps as well as the 300 Hz controller telemetry.
    limits = np.flatnonzero(m.jnt_limited)
    qadr = m.jnt_qposadr[limits]
    low, high = m.jnt_range[limits].T
    rows = []
    flight = []
    for _ in range(900):
        r.control()
        for _ in range(r.substeps):
            mj.mj_step(m, d)
            q = d.qpos[qadr]
            assert np.all(q >= low) and np.all(q <= high), (d.time, q)
            for contact in d.contact:
                assert r.ground in contact.geom and any(g in r.wheel_ids for g in contact.geom)
            # mj_step contact set and xpos refer to the beginning of the step.
            if d.ncon == 0:
                flight.append((d.time - m.opt.timestep, d.subtree_com[1, 2]))
        mj.mj_forward(m, d)
        r.observe()
        check_step(r)
        rows.append(record(r))
    assert [s for t, s in r.events[first_event:]] == SEQUENCE
    assert len(flight) > 1
    # Ignore brief unloads when torque reverses. Do not add disjoint intervals.
    flight = np.array(flight)
    breaks = np.flatnonzero(np.diff(flight[:, 0]) > 1.01 * m.opt.timestep) + 1
    times, z = max(np.split(flight, breaks), key=len).T
    flight_s = times[-1] - times[0] + m.opt.timestep
    assert abs(flight_s - r.last_flight) < 2 * DT
    # Free flight of the model's COM must follow a ballistic trajectory.
    accel = 2 * np.polyfit(times - times[0], z, 2)[0]
    assert abs(accel - m.opt.gravity[2]) < 0.005
    by_field = dict(zip(FIELDS, zip(*rows)))

    def peak(name):
        return max(map(abs, by_field[name]))

    legs = by_field["left_mm"] + by_field["right_mm"]
    result = {
        "airtime_ms": flight_s * 1000,
        "wheel_clearance_mm": r.peak * 1e3,
        "com_rise_from_stand_mm": (max(z) - initial_z) * 1e3,
        "com_rise_from_liftoff_mm": (max(z) - z[0]) * 1e3,
        "flight_accel_m_s2": accel,
        "min_leg_mm": min(legs),
        "max_leg_mm": max(legs),
        "max_abs_pitch_deg": peak("pitch_deg"),
        "max_abs_roll_deg": peak("roll_deg"),
        "max_x_excursion_mm": max(abs(np.array(by_field["x_mm"]) - initial_xy[0] * 1000)),
        "final_pitch_deg": math.degrees(r.pitch),
        "final_leg_mm": r.L * 1000,
        "final_path_error_mm": 1000 * (r.distance - r.sref),
        "final_xy_displacement_mm": 1000 * np.linalg.norm(d.qpos[:2] - initial_xy),
    }
    assert 0.15 < flight_s < 0.3 and r.peak > 0.08
    assert min(legs) >= PRESETS[0] and max(legs) <= PRESETS[-1]
    assert peak("pitch_deg") < 8 and peak("roll_deg") < 2
    assert abs(r.pitch) < 0.002 and abs(r.L - r.stand_target) < 0.0005
    assert min(r.loads) > 10
    if abs(r.target_v) < 1e-6:
        assert abs(result["final_path_error_mm"]) < 1
    else:
        # The velocity loop has no fixed positional goal during travel.
        assert abs(r.speed - r.target_v) < 0.01
    return {k: round(float(v), 5) for k, v in result.items()}, rows


def steering_trials(r):
    test_rate = math.pi / 2
    cases = []
    for name, speed, turn, ticks in [
        ("pivot_left", 0, 1, 300),
        ("pivot_right", 0, -1, 300),
        ("full_turn", 0, 1, 1200),
        ("forward_right", 0.15, -1, 300),
        ("reverse_left", -0.15, 1, 300),
    ]:
        r.reset()
        for _ in range(150):
            r.step()
        xy = r.d.qpos[:2].copy()
        motion = []
        for i in range(ticks + 720):
            r.target_turn = test_rate * turn if i < ticks else 0.0
            r.target_v = speed if i < ticks else 0.0
            r.step()
            check_step(r)
            if i == 120:
                assert not r.jump()
            motion.append(
                [
                    r.yaw,
                    r.roll,
                    r.pitch,
                    r.speed,
                    r.yaw_rate,
                    *r.d.qpos[:2],
                    min(r.loads),
                    r.legs[0][2] - r.legs[1][2],
                ]
            )
        yaw, roll, pitch, speed_log, rate, x, y, load, split = np.array(motion).T
        actual = math.degrees(np.unwrap(yaw)[-1])
        target = math.degrees(ticks * DT * turn * test_rate)
        excursion = 1000 * np.max(np.hypot(x - xy[0], y - xy[1]))
        assert abs(actual - target) < 0.5 and min(load) > 5
        assert abs(np.mean(rate[160:ticks]) - turn * test_rate) < 0.12
        assert max(abs(roll)) < 0.025 and max(abs(pitch)) < 0.025
        assert max(abs(split)) < 0.04 and abs(r.yaw_rate) < 0.01 and r.can_jump()
        if speed:
            assert x[-1] * np.sign(speed) > 0.04 and y[-1] * np.sign(speed) * turn > 0.06
            assert np.mean(speed_log[200:ticks]) * np.sign(speed) > 0.08
        else:
            assert excursion < 7 and max(abs(speed_log)) < 0.01
        case = {
            "maneuver": name,
            "target_deg": round(target, 4),
            "measured_deg": round(actual, 4),
            "max_xy_excursion_mm": round(float(excursion), 3),
            "max_roll_deg": round(math.degrees(max(abs(roll))), 4),
            "max_leg_angle_difference_deg": round(math.degrees(max(abs(split))), 4),
        }
        if name == "pivot_left":
            # Following a quarter turn, forward is now along world +Y.
            origin = r.d.qpos[:2].copy()
            for i in range(1200):
                r.target_v = 0.15 if i < 450 else 0.0
                r.step()
                check_step(r)
            dx, dy = r.d.qpos[:2] - origin
            assert abs(dx) < 0.003 and abs(dy - 0.225) < 0.003
            case["forward_after_turn_mm"] = [round(float(dx * 1000), 3), round(float(dy * 1000), 3)]
            result, _ = jump_trial(r)
            assert (
                abs(wrap(r.yaw - math.pi / 2)) < 0.01 and result["final_xy_displacement_mm"] < 1.0
            )
            case["jump_after_turn_clearance_mm"] = result["wheel_clearance_mm"]
        print(name, round(actual, 3), "deg,", round(float(excursion), 2), "mm")
        cases.append(case)
    return cases


def length_trials(r):
    r.reset()
    trials = []
    # Sweep both stops, including a full extension while driving in an arc.
    for target, direction, steps in [(65, -1, 360), (140, 1, 660), (100, 0, 360)]:
        if not direction:
            r.set_leg_mm(DEFAULT)
        peak_roll = 0.0
        peak_knee = 0.0
        for i in range(steps + 700):
            if direction and i < steps:
                r.adjust_leg_mm(direction * LEG_SPEED_MM_S * DT)
            r.target_v = 0.15 if 65 <= i < steps - 40 else 0.0
            r.target_turn = MAX_TURN * direction if 160 <= i < steps - 60 else 0.0
            r.step()
            check_step(r)
            assert min(r.loads) > 3
            assert all(PRESETS[0] <= leg[0] * 1000 <= PRESETS[-1] for leg in r.legs)
            peak_roll = max(peak_roll, abs(r.roll))
            peak_knee = max(peak_knee, *abs(r.d.ctrl[1::3]))
        assert math.isclose(r.stand_target * 1000, target)
        assert abs(r.L * 1000 - target) < 0.05 and peak_roll < 0.05
        initial = r.stand_target
        jump, _ = jump_trial(r)
        assert r.stand_target == initial and abs(r.L * 1000 - target) < 0.05
        trials.append(
            {
                "target_mm": target,
                "max_roll_deg": round(math.degrees(peak_roll), 3),
                "peak_stance_knee_Nm": round(float(peak_knee), 4),
                "jump_clearance_mm": jump["wheel_clearance_mm"],
                "after_jump_mm": jump["final_leg_mm"],
            }
        )
    print("PASS: change length while turning, hold and jump at 65, 140 and 100 mm.")
    return trials


def moving_trials(r):
    trials = []
    for mm, expected in [(65, 1.5), (100, 1.08), (140, 0.6)]:
        for sign in (1, -1):
            r.reset(length=mm)
            assert abs(r.speed_limit - expected) < 1e-9
            r.target_v = sign * r.speed_limit
            cruise = []
            for j in range(870):
                r.step()
                check_step(r)
                if j >= 750:
                    cruise.append(r.speed)
            measured = float(np.mean(cruise))
            assert abs(measured - sign * expected) < 0.003, measured
            result, rows = jump_trial(r)
            assert min(sign * row[10] for row in rows) > 0.50 * expected
            airborne = [row for row in rows if row[5] > 1.0 and row[6] + row[7] < 0.01]
            assert len(airborne) > 42
            dx = airborne[-1][9] - airborne[0][9]
            assert dx * sign > expected * 140
            assert abs(r.speed - sign * expected) < 0.01
            trials.append(
                {
                    "leg_mm": mm,
                    "command_m_s": sign * expected,
                    "cruise_m_s": round(measured, 5),
                    "flight_dx_mm": round(float(dx), 2),
                    "airtime_ms": result["airtime_ms"],
                    "clearance_mm": result["wheel_clearance_mm"],
                    "after_m_s": round(float(r.speed), 4),
                }
            )
            print("Travelling jump", trials[-1])
    # Request during acceleration, then release the key before touchdown.
    for direction in (1, -1):
        r.reset()
        r.target_v = direction * r.speed_limit
        for _ in range(103):
            r.step()
        assert r.jump() and r.state == "prepare"
        assert not r.jump()
        for i in range(1350):
            if r.flight > 0.02:
                r.target_v = 0.0
            r.step()
            check_step(r)
            if r.flight > 0.03:
                assert r.speed * direction > 0.35
        assert r.peak > 0.08 and r.state == "stand" and abs(r.speed) < 0.01
    return trials


def fast_turn_trials(r):
    out = []
    for mm, direction in [(65, -1), (100, 1), (140, -1)]:
        r.reset(length=mm)
        rate = []
        for j in range(1700):
            r.target_turn = direction * MAX_TURN if 60 <= j < 1100 else 0.0
            r.step()
            check_step(r)
            assert min(r.loads) > 5 and abs(r.turn_ref) <= 9.00001
            if j == 600:
                assert not r.jump()
            rate.append(direction * r.yaw_rate)
        mean = float(np.mean(rate[970:1100]))
        assert abs(mean - 9) < 0.01 and max(rate) < 9.01 and abs(r.yaw_rate) < 0.015
        out.append(
            {
                "leg_mm": mm,
                "steady_rad_s": round(direction * mean, 5),
                "peak_abs_rad_s": round(max(rate), 5),
            }
        )
        # Combine steering and throttle, and switch from cornering to a pivot.
        for drive, turn in [(1, 1), (0, 1), (-1, -1), (0, 0)]:
            for j in range(810):
                r.target_v = drive * r.speed_limit
                r.target_turn = turn * MAX_TURN
                r.step()
                check_step(r)
                assert abs(r.roll) < 0.04 and min(r.loads) > 4
                assert all(PRESETS[0] <= 1000 * leg[0] <= PRESETS[-1] for leg in r.legs)
            if drive:
                assert abs(r.speed - r.target_v) < 0.04 and r.yaw_rate * turn > 1.0
        assert abs(r.speed) < 0.02 and abs(r.yaw_rate) < 0.02
    print("Full speed turns", out)
    return out


def load_trials(r):
    """Check load units, mirrored axes, contact projection and peak reset."""
    r.reset()
    m, d = r.m, r.d
    for _ in range(300):
        r.step()
    meter = r.meter
    static = meter.values.copy()
    # The load at each cut is that side's ground support less the distal weight.
    for j, body in enumerate(("upper", "lower", "wheel")):
        expected = r.weight / 2 + m.opt.gravity[2] * m.body_subtreemass[m.body("left_" + body).id]
        np.testing.assert_allclose(static[(0, 2, 5)[j]], [expected, expected], atol=0.005)
    np.testing.assert_allclose(static[4], r.rest * r.spr, atol=0.0001)
    np.testing.assert_allclose(static[3] + static[4], r.weight * 0.5 * r.legs[0][4], atol=0.0002)
    samples = []
    for index in range(1040):
        r.target_turn = 3.0 if 330 <= index < 750 else 0.0
        r.target_v = 0.45 if index < 800 else 0.0
        r.step()
        x = meter.values
        samples.append(x.copy())
        # These checks are independent of cfrc_int and of the contact frame.
        force = m.body_mass.sum() * d.qacc[:3]
        contact = d.qfrc_constraint[:3]
        fx = contact[0] * math.cos(r.yaw) + contact[1] * math.sin(r.yaw)
        assert abs(x[8].sum() - fx) < 1e-8 and abs(x[9].sum() - contact[2]) < 1e-8
        # Allow 0.2 mN of solver residual in the separate mass × acceleration check.
        assert np.max(abs(contact - force - [0, 0, r.weight])) < 2e-4
        signed = d.actuator_force.reshape(2, 3).T * np.array([[1, -1], [1, -1], [-1, 1]])
        assert np.max(np.abs(x[[1, 3, 6]] - signed)) < 1e-10
    assert meter.count == 900
    np.testing.assert_allclose(meter.curves(False), np.array(samples[-900:])[:, [0, 2, 5]])
    np.testing.assert_allclose(meter.curves(True), np.array(samples[-900:])[:, [1, 3, 6]])
    r.reset()
    assert meter.count == 0 and not meter.peak.any()
    for i in range(300):
        r.step()
    assert r.jump()
    for i in range(440):
        r.step()
        if r.gap > 0.005:
            assert not meter.values[6:].any()
    assert meter.peak[3, 0] > 1.99 and meter.peak[5, 0] > 25
    print("PASS: reaction forces, motor and spring torque, rolling contact, history and peaks.")
    return {
        name: {label: [round(float(v), 5) for v in row] for label, row in zip(CHANNELS, values)}
        for name, values in [("stance_100mm", static), ("jump_abs_peak", meter.peak)]
    }


def main():
    r = Robot()
    geometry(r)
    trials = []
    for angle in (0.0, 5.0, -5.0):
        r.reset(angle)
        rows = [record(r)]
        for i in range(300):
            r.step()
            check_step(r)
            rows.append(record(r))
        assert abs(r.pitch) < 0.001
        residual = math.degrees(r.pitch)
        for j in range(3 if angle == 0 else 1):
            metrics, log = jump_trial(r)
            trials.append(
                dict(initial_pitch_deg=angle, jump_no=j + 1, pitch_at_1s_deg=residual, **metrics)
            )
            if angle == 0 and j == 0:
                with (ROOT / "trace.csv").open("w", encoding="utf8", newline="") as f:
                    out = csv.writer(f)
                    out.writerow(FIELDS)
                    for row in rows + log:
                        out.writerow([x if isinstance(x, str) else f"{x:.8g}" for x in row])
                print(metrics)
    # Independent speed command test, both signs, with a full stop.
    r.reset()
    for j in range(2400):
        r.target_v = 0.15 if 90 <= j < 690 else -0.15 if 900 <= j < 1500 else 0.0
        r.step()
        check_step(r)
        if j in (560, 1340):
            assert abs(r.d.qvel[0] - r.target_v) < 0.02 and r.can_jump()
    assert abs(r.d.qpos[0]) < 0.002 and abs(r.d.qvel[0]) < 0.002
    report = {
        "mujoco": mj.__version__,
        "controller_Hz": round(1 / DT),
        "physics_Hz": round(1 / r.m.opt.timestep),
        "mass_kg": round(mj.mj_getTotalmass(r.m), 4),
        "trials": trials,
        "speed_test": "pass",
        "loads_left_right": load_trials(r),
        "moving_jumps": moving_trials(r),
        "fast_turns": fast_turn_trials(r),
        "track_mm": round(TRACK * 1000, 2),
        "steering": steering_trials(r),
        "leg_adjustment": length_trials(r),
        "unexpected_contacts": 0,
        "joint_limit_violations": 0,
        "warnings": 0,
    }
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(
        "PASS: 3 consecutive jumps, two tilted starts, drive, steering, stop and jump after turning. See results.json and trace.csv."
    )


if __name__ == "__main__":
    main()
