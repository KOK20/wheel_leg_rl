"""Headless handoff tests. Add --ui to exercise the actual buttons and Tab binding."""
import argparse
from itertools import permutations
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from controllers import DualRobot, MODES
from ppo.level import Level
from ppo.pd import JointServo, TargetPolicy


def check(r):
    assert not r.d.warning.number.any()
    assert np.isfinite(r.d.qpos).all() and np.isfinite(r.d.qvel).all()
    assert np.isfinite(r.meter.values).all()
    assert (np.abs(r.d.ctrl) <= r.m.actuator_ctrlrange[:, 1] + 1e-10).all()
    assert len(r.meter.history) == 3 * r.hz == 3 * r.meter.sample_hz


def run_for(r, seconds, drive=0, turn=0):
    until = r.d.time + seconds - 1e-9
    while r.d.time < until:
        dt, start = r.dt, r.d.time
        r.target_v = r.drive_command(drive)
        r.target_turn = r.turn_limit * turn if r.manual else 0
        r.step()
        assert abs(r.d.time - start - dt) < 1e-10
        check(r)


def handoffs():
    assert MODES == ("lqr", "ppo_pd")
    for try_mode in (lambda mode: DualRobot(controller=mode), DualRobot().request_controller):
        try:
            try_mode("ppo")
        except ValueError:
            pass
        else:
            raise AssertionError("Removed controller accepted")
    for speed in (0, 1, -1):
        r = DualRobot()
        run_for(r, 1.7, speed)
        for name in ("ppo_pd", "lqr") * 2:
            q, v, t = r.d.qpos.copy(), r.d.qvel.copy(), r.d.time
            r.request_controller(name)
            assert r.controller == name and r.pending is None and t == r.d.time
            np.testing.assert_array_equal(r.d.qpos, q)
            np.testing.assert_array_equal(r.d.qvel, v)
            assert r.meter.count == 0 and not r.meter.peak.any()
            run_for(r, 1.4, speed)
            assert abs(r.pitch) < .05 and abs(r.speed - speed * r.speed_limit) < .15
        print('handoff, direction',speed,'OK')
    for mode, dest in permutations(MODES, 2):
        r = DualRobot(controller=mode)
        run_for(r, 1.2, turn=1)
        assert r.yaw_rate > 1
        r.request_controller(dest)
        run_for(r, 2.)
        assert r.controller == dest and abs(r.yaw_rate) < .05
        r.reset()
        assert r.controller == dest and r.pending is None
        run_for(r, 1.4)
        assert r.jump()
        run_for(r, .35)
        r.request_controller(mode)
        assert r.pending == mode and r.controller == dest
        r.request_controller(dest)
        assert r.pending is None
        r.request_controller(mode)
        run_for(r, 2.)
        assert r.controller == mode and abs(r.pitch) < .04
        print('turn, queued jump and cancellation',mode,dest,'OK')


def maneuvers():
    for mode in MODES:
        for drive in (0, 1, -1):
            r = DualRobot(controller=mode)
            run_for(r, 1.8, drive)
            assert r.jump()
            run_for(r, 2., drive)
            assert r.peak > (.12 if r.using_pd else .10) and abs(r.pitch) < .05
            print(mode, 'jump',drive,round(r.peak*1000,1),'mm')
        for height in (30, 35, 60):
            r = DualRobot(height, mode)
            run_for(r, 1.)
            for _ in range(2 * r.hz):
                r.target_v = r.drive_command(1)
                r.step()
                if not r.manual:
                    break
            assert not r.manual
            if r.using_pd:
                run_for(r, .04, 1)
                assert r.policy.high == (height >= 35)
            other = 'lqr' if r.using_pd else 'ppo_pd'
            r.request_controller(other)
            assert r.pending == other
            run_for(r, 2.8 if not r.using_pd else 1.95, 1)
            assert r.controller == other and abs(r.pitch) < .075 and all(r.top)
            print(mode, 'step', height, 'and handoff to', other, 'OK')


def replay():
    # A separate policy and PD servo receive only the same sensor samples.
    for height in (0, 30, 60):
        r = DualRobot(height, 'ppo_pd')
        servo = JointServo(r.m)
        policy = TargetPolicy(Level(), servo.ranges)
        torque = r.servo.torque
        def compare(sensors, k):
            actual = torque(sensors, k)
            np.testing.assert_array_equal(actual, servo.torque(sensors.copy(), k))
            return actual
        r.servo.torque = compare
        for i in range(510):
            r.target_v = 1.
            trigger = not height and i == 235
            if trigger:
                assert r.jump()
            s = r.d.sensordata.copy()
            servo.latch(policy(s, r.target_v, 0., trigger), s)
            r.step()
            check(r)
    print('PPO + PD replay matches six motor outputs on every physics step')


def release_on_impact():
    for height in (30, 60):
        for switch in (False, True):
            r = DualRobot(height, 'ppo_pd')
            run_for(r, 1.)
            for _ in range(360):
                if r.impact is not None:
                    break
                r.target_v = r.drive_command(1)
                r.step()
            assert r.impact is not None
            if switch:
                r.request_controller('lqr')
            run_for(r, 3.5, 0)
            assert all(r.top) and abs(r.speed)<.05 and abs(r.pitch)<.05
            assert r.controller == ('lqr' if switch else 'ppo_pd')
    print('Release W on first impact, stop on deck, all controllers OK')


def window(directory):
    from view import Inspector
    from unittest.mock import patch
    assert glfw.init()
    glfw.window_hint(glfw.VISIBLE, False)
    w = glfw.create_window(1380, 930, "Controller test", None, None)
    assert w
    glfw.make_context_current(w)
    app = Inspector(w)
    try:
        def shot(name):
            app.draw()
            if directory:
                from PIL import Image
                directory.mkdir(exist_ok=True, parents=True)
                pixels = np.empty((app.h,app.w,3),dtype=np.uint8)
                mj.mjr_readPixels(pixels,None,mj.MjrRect(0,0,app.w,app.h),app.ctx)
                Image.fromarray(pixels[::-1]).save(directory / (name + '.png'))

        def tab():
            app.key(w,glfw.KEY_TAB,0,glfw.PRESS,0)

        app.course(60)
        r=app.robot
        run_for(r, 1.)
        shot('lqr')
        assert [b[-1] for b in app.buttons if b[-1] in MODES] == list(MODES)
        button=next(b for b in app.buttons if b[-1]=='ppo_pd')
        x0, y0, x1, y1, _ = button
        width, height = glfw.get_window_size(w)
        center = ((x0+x1)*width/(2*app.w), (y0+y1)*height/(2*app.h))
        with patch.object(glfw, 'get_cursor_pos', return_value=center):
            app.mouse(w, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
            app.mouse(w, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
        assert r.using_pd and r.step_mm==60 and r.d.time>.99
        app.action('longer')
        assert r.ppo_speed == 1.1
        app.action('normal')
        run_for(r, 1.0)
        shot('pd_ready')
        app.action('pause')
        tab()
        assert not r.using_pd and app.paused
        tab()
        assert r.using_pd and app.paused
        app.action('pause')
        for _ in range(360):
            r.target_v = r.speed_limit
            r.step()
            if r.policy.mode=='SUPPORT':
                break
        assert r.policy.mode=='SUPPORT'
        tab()
        run_for(r,.13,1)
        assert r.pending=='lqr'
        shot('queued')
        run_for(r,1.4,1)
        assert not r.using_pd and all(r.top)
        app.action('floor')
        tab()
        run_for(r,1.)
        app.action('jump')
        run_for(r,70 / 180)
        assert r.gap>.12
        shot('jump')
        app.action('floor')
        assert r.using_pd
        # Drive the actual keyboard polling path, including Shift and key release.
        from time import monotonic
        def hold(keys, ticks):
            with patch.object(glfw, 'get_key', side_effect=lambda _, key: int(key in keys)):
                for _ in range(ticks):
                    app.prev = monotonic() - .05
                    app.tick()
                    check(r)
        hold([glfw.KEY_A], 30)
        assert abs(r.yaw_rate-3) < .15
        hold([glfw.KEY_LEFT_SHIFT, glfw.KEY_D], 50)
        assert abs(r.yaw_rate+9) < .15 and not r.can_jump()
        shot('turn')
        hold([], 30)
        assert abs(r.yaw_rate)<.05 and r.can_jump()
        assert r.using_pd
        hold([glfw.KEY_W], 40)
        assert abs(r.speed-1.) < .10
        shot('ppo_pd')
        hold([], 36)
        app.action('jump')
        assert r.jump_requested
        run_for(r, 70 / 180)
        shot('pd_jump')
        assert r.peak>.12
        print('GLFW selector, Tab, pause, reset, step, jump and both turn speeds OK')
    finally:
        app.ctx.free()
        glfw.destroy_window(w)
        glfw.terminate()


if __name__ == '__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--ui',action='store_true')
    a.add_argument('--screens',type=Path)
    args=a.parse_args()
    handoffs()
    maneuvers()
    replay()
    release_on_impact()
    if args.ui:
        window(args.screens)
