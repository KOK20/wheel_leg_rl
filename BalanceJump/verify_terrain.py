"""Verify generated roads, paired resets, and (optionally) the actual viewer controls."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np

from controllers import DualRobot, MODES
from ppo.pd import JointServo, TargetPolicy
from ppo.level import Level
from terrain import Course, DEFAULT_SEED, TERRAINS
from terrain_test import Trial, compare


def physics():
    base = DualRobot()
    for kind in TERRAINS:
        c = Course(kind, DEFAULT_SEED)
        assert c.xml == Course(kind, c.seed).xml != Course(kind, c.seed+1).xml
        r = DualRobot(course=c)
        m, d = r.m, r.d
        assert (m.nu, m.nsensordata, m.nbody) == (6, 28, base.m.nbody)
        assert np.array_equal(base.m.body_mass, m.body_mass)
        assert np.array_equal(base.m.actuator_ctrlrange, m.actuator_ctrlrange)
        assert [m.actuator(i).name for i in range(6)] == [base.m.actuator(i).name for i in range(6)]
        assert np.array_equal(m.opt.gravity, base.m.opt.gravity)
        for i, (a,b,start,end) in enumerate(c.sections):
            g = m.geom(f"road{i}")
            assert g.contype[0] == 1 and g.conaffinity[0] == 2
            if g.type[0] == mj.mjtGeom.mjGEOM_HFIELD:
                zs = np.array([[c.surface_z(m,d,x,y) for x in np.linspace(a,b,75)]
                               for y in (-.092,.092)])
                assert np.abs(zs[0]-zs[1]).max() > .001
                assert np.max(abs(zs[:,[0,-1]]-start)) < 1e-6
            else:
                for u in (.005,.5,.995):
                    assert abs(c.surface_z(m,d,a+u*(b-a),0)-(start+u*(end-start))) < 1e-7
        for mode in MODES:
            t = Trial(r,mode)
            for _ in range(r.hz//2):
                assert not t.step()
                assert np.all(d.ctrl >= m.actuator_ctrlrange[:,0]-1e-8)
                assert np.all(d.ctrl <= m.actuator_ctrlrange[:,1]+1e-8)
            assert min(r.loads)>5 and abs(r.pitch)<.10
            assert not d.warning.number.any()
        print(kind, "seed, geometry and standing OK")
    expected = compare(("mixed",DEFAULT_SEED,1.))
    # Reverse run order, start with an existing actor, and reproduce both results.
    for mode, row in zip(reversed(MODES), reversed(expected)):
        trial = Trial(r, mode)
        while not trial.step():
            pass
        assert row == trial.row() and row["result"] != "warning"
    print("Reversed controller order matches")


def sensor_replay():
    """A fresh actor receives only sensor packets and the requested speed."""
    seen = set()
    for kind in ("mixed", "curbs"):
        r = DualRobot(controller="ppo_pd", course=Course(kind, DEFAULT_SEED))
        trial = Trial(r, "ppo_pd")
        servo = JointServo(r.m)
        actor = TargetPolicy(Level(), servo.ranges)
        original = r.servo.torque

        def check(sensors, substep):
            if substep == 0:
                ref = actor(sensors.copy(), r.target_v, 0., False)
                servo.latch(ref, sensors)
            u = original(sensors, substep)
            assert np.array_equal(u, servo.torque(sensors, substep))
            return u

        r.servo.torque = check
        while not trial.step():
            seen.add(r.policy.mode)
            if r.policy.straight.timer >= 0:
                seen.add("DESCENT")
        assert trial.result == "pass"
    assert {"DRIVE", "SUPPORT", "TUCK", "RISE", "ROLL", "DESCENT"} <= seen
    print("Sensor-only replay matches all six outputs through both courses")


def viewer(screens):
    import glfw
    from PIL import Image
    from view import Inspector
    assert glfw.init()
    glfw.window_hint(glfw.VISIBLE, False)
    win = glfw.create_window(1380,930,"Terrain verification",None,None)
    assert win
    glfw.make_context_current(win)
    app = Inspector(win)

    def key(k):
        app.key(win,k,0,glfw.PRESS,0)

    def shot(name):
        app.draw()
        if screens:
            screens.mkdir(exist_ok=True, parents=True)
            rgb=np.empty((app.h,app.w,3),dtype=np.uint8)
            mj.mjr_readPixels(rgb, None, mj.MjrRect(0,0,app.w,app.h), app.ctx)
            Image.fromarray(rgb[::-1]).save(screens/(name+".png"))

    try:
        with open(Path(__file__).with_name("terrain_samples.csv"), encoding="utf-8-sig") as f:
            samples = {(row["terrain"],row["controller"]):row for row in csv.DictReader(f)
                       if int(row["seed"]) == DEFAULT_SEED}
        for i,kind in enumerate(TERRAINS):
            key(glfw.KEY_1+i)
            r = app.robot
            assert r.course.kind == kind
            key(glfw.KEY_R)
            assert r.course.seed == DEFAULT_SEED
            key(glfw.KEY_ENTER)
            key(glfw.KEY_P)
            app.tick()
            assert app.paused and r.d.time == 0
            key(glfw.KEY_P)
            key(glfw.KEY_TAB)
            assert r.controller == "lqr"
            snapped = False
            while app.trial:
                app.prev = monotonic() - .1
                app.tick()
                if not snapped and r.d.qpos[0] >= r.course.start + .15:
                    shot(kind)
                    snapped = True
            assert app.paused and set(app.scores)==set(MODES)
            shot(kind+"_finish")
            for mode, score in app.scores.items():
                sample = samples[kind,mode]
                assert score["result"] == sample["result"], score
                assert abs(score["stop_x_m"]-float(sample["stop_x_m"])) < .001, score
            print(kind, "window and reference CSV match")
        key(glfw.KEY_X)
        assert app.test_speed == .6 and not app.scores
        key(glfw.KEY_ENTER)
        key(glfw.KEY_X)
        assert app.test_speed == .6
        while app.trial:
            app.prev = monotonic() - .1
            app.tick()
        with open(Path(__file__).with_name("terrain_samples_06.csv"), encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["terrain"]=="mixed" and int(row["seed"])==DEFAULT_SEED:
                    result = app.scores[row["controller"]]
                    assert result["speed_m_s"] == .6 and result["result"] == row["result"]
                    assert abs(result["stop_x_m"]-float(row["stop_x_m"])) < .001
        shot("mixed_slow")
        print("Second speed and mid-run speed lock OK")
        key(glfw.KEY_ENTER)
        key(glfw.KEY_ENTER)
        assert app.trial is None and not app.scores
        key(glfw.KEY_PERIOD)
        assert app.robot.course.seed == DEFAULT_SEED+1
        key(glfw.KEY_COMMA)
        assert app.robot.course.seed == DEFAULT_SEED
        key(glfw.KEY_G)
        seed = app.seed
        key(glfw.KEY_R)
        assert app.robot.course.seed == seed
        key(glfw.KEY_N)
        assert app.robot.step_mm and not app.robot.course
        key(glfw.KEY_B)
        assert not app.robot.step_mm and not app.robot.course
        app.draw()
        print("Change seed, reset, cancel and return to original scenes OK")
    finally:
        app.ctx.free()
        glfw.destroy_window(win)
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ui", action="store_true")
    parser.add_argument("--screens", type=Path)
    args = parser.parse_args()
    physics()
    sensor_replay()
    if args.ui:
        viewer(args.screens)
