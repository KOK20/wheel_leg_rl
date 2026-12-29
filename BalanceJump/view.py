"""Native MuJoCo viewer with torque control and interactive jumps."""

import argparse
import math
import random
import time
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw

from control import LEG_SPEED_MM_S, STEP_MAX, STEP_MIN, wrap
from controllers import MODES, NAMES
from trained_2000 import STUDY as CONTINUATION
from reward_policy import STUDY as REWARD
from summit_policy import DualRobot, STUDY as SUMMIT
from pass_policy import STUDY as PASS
from stable_policy import STUDY as STABLE
from load_panel import panel
from markers import ACCENT, GRAY, INK, PALE, font, mark, project
from poses import DEFAULT, TRACK
from terrain import Course, DEFAULT_SEED, TERRAINS
from terrain_test import SPEED, Trial
from arena import ARENAS, Arena, TRAIN_SEED
from arena_ui import minimap
from arena_benchmark import get_map, held_out
from missions import Mission


def build_course(kind, seed):
    if kind not in ARENAS:
        return Course(kind, seed)
    course=get_map(kind, seed)
    xml=SUMMIT/f"{kind}_{seed}.xml"
    if not xml.exists():xml=PASS/xml.name
    if not xml.exists():xml=STABLE/xml.name
    if not xml.exists():xml=REWARD/xml.name
    if not xml.exists():xml=CONTINUATION/xml.name
    if xml.exists():
        course.xml=xml.read_text(encoding="utf8")
    return course

CAMS = ((124, -10, 0.735), (90, 0, 0.62), (180, 0, 0.62), (90, -90, 0.61))
TOP, BOTTOM = 110, 112
LABELS = {
    "stand": "Balance",
    "prepare": "Ready to Jump",
    "compress": "Crouch",
    "extend": "Extend",
    "retract": "Retract",
    "deploy": "Deploy",
    "land": "Absorb",
    "recover": "Stabilize",
    "crawl": "Climb",
    "rise": "Rise",
    "halt": "Reset Needed",
}


def climb_label(r):
    c = r.climb
    return {
        "unload": "Unload Edge",
        "return": "Approach Edge",
        "brace": "Brace Deck",
        "sweep": "Swing Back",
        "fold": "Fold Wheel",
        "place": "Place Wheel",
        "rise": "Push Up",
        "brake": "Brake & Settle",
        "failed": c.reason,
        "done": "Curb Cleared",
        "idle": "Cruising",
    }[c.phase]


def ppo_phase(r):
    p = r.policy
    if p.recovery and p.recovery.age>=0:
        k=p.recovery.age
        if p.recovery.task in (3,6):
            stop,extend=(45,74) if p.recovery.task==6 else (57,89)
            if int(p.recovery.edge.w.get('variant',0))==8:stop,extend=39,64
            return "Impact Brace" if k<stop else "Fold & Mount" if k<extend else "Impact Rise"
        return "Single-Side Cushion"
    if p.mode == "JUMP":
        k = p.jump_tick
        if k < 0 or k >= 73:
            return "Extend & Cushion"
        if k < 24:
            return "Crouch & Charge"
        return "Extend Takeoff" if k < 49 else "Air Retract"
    if p.mode == "DRIVE":
        if p.straight is not None and p.straight.timer >= 0:
            return "Landing Cushion"
        if p.jump_lock or (p.recovery and p.recovery.landing):
            return "Landing Settle"
        if abs(r.yaw_rate) > 0.15:
            if r.policy.steering.active and r.policy.steering.pivot:
                return "Spin in Place" if r.policy.steering.target else "Spin Brake"
            return "Turning"
        return "Driving" if abs(r.speed) > 0.10 else "Balancing"
    return {"DIRECT": "Contact Resp", "ROLL": "Roll Over", "SUPPORT": "Body Support",
            "TUCK": "Tuck & Mount", "RISE": "Rise & Settle"}[p.mode]


class Inspector:
    def __init__(self, window, controller="lqr", terrain=None, seed=DEFAULT_SEED):
        self.win = window
        self.seed = seed
        self.test_speed = SPEED
        self.trial = None
        self.scores = {}
        self.rep = 0
        self.route_task = "route"
        self.finished = None
        self.first_trace = []
        self.robot = DualRobot(controller=controller, course=build_course(terrain, seed) if terrain else None)
        self.height_mm = STEP_MAX
        self.m, self.d = self.robot.m, self.robot.d
        self.paused = self.slow = self.markers = False
        self.show_loads, self.peak_mode, self.plot_torque = True, False, True
        self.credit = 0.0
        self.follow = np.zeros(2)
        self.prev = time.monotonic()
        self.notice = 0.0
        self.cam = mj.MjvCamera()
        self.opt = mj.MjvOption()
        self.scene = mj.MjvScene(self.m, maxgeom=200)
        self.ctx = mj.MjrContext(self.m, mj.mjtFontScale.mjFONTSCALE_100)
        self.buttons = []
        self.opt.geomgroup[3] = 0
        self.drag = None
        self.mouse_leg = self.leg_direction = 0
        self.index = 0
        self.reset_view()
        glfw.set_scroll_callback(window, self.scroll)
        glfw.set_key_callback(window, self.key)
        glfw.set_mouse_button_callback(window, self.mouse)
        glfw.set_cursor_pos_callback(window, self.motion)

    def view(self, index):
        self.index = index
        mj.mjv_defaultFreeCamera(self.m, self.cam)
        self.cam.azimuth, self.cam.elevation, self.cam.distance = CAMS[index]
        self.cam.orthographic = int(index != 0)
        self.cam.lookat[:] = [*self.follow, 0.134]
        if self.robot.course:
            self.cam.lookat[2] = self.follow_z
            if index == 0:
                self.cam.azimuth, self.cam.elevation, self.cam.distance = 61, -17, 1.34
                if isinstance(self.robot.course, Arena):
                    self.cam.azimuth, self.cam.elevation, self.cam.distance = 124, -24, 1.56
            elif index == 1:
                self.cam.distance = 1.12
            elif index == 3:
                self.cam.distance = 1.65
        if self.robot.step_mm:
            self.cam.lookat[2] = 0.156
            if index == 0:
                self.cam.azimuth, self.cam.elevation, self.cam.distance = 67, -12, 0.94
            elif index == 1:
                self.cam.distance = 0.72
        # Snap the inspection views to the current heading, then keep the camera
        # orientation fixed so a subsequent steering command remains visible.
        if index in (1, 2):
            self.snap_yaw = self.robot.yaw
            self.cam.azimuth += math.degrees(self.snap_yaw)

    def camera_target(self):
        target = self.d.qpos[:2].copy()
        if isinstance(self.robot.course, Course) and self.index in (0, 1, 3):
            target[0] += .24
        if self.robot.step_mm:
            target[0] += np.clip((self.robot.edge - target[0]) * 0.4, -0.11, 0.17)
        return target

    def reset_view(self):
        self.paused = False
        self.mouse_leg = self.leg_direction = 0
        self.credit = self.notice = 0.0
        self.follow_z = self.d.qpos[2]
        self.follow[:] = self.camera_target()
        self.view(max(self.index, 0))
        c = self.robot.course
        self.manual_trace = []
        if not self.trial:
            self.finished = None
            self.first_trace = []
            self.robot.measure_work = False
        if isinstance(c, Course):
            heights = np.array([c.surface_z(self.m, self.d, x, TRACK/2)
                                for x in np.linspace(0., c.finish, 241)])
            self.profile = 39 - 28*(heights-heights.min()) / max(.01, np.ptp(heights))
        self.prev = time.monotonic()

    def replace_scene(self, course=None):
        self.robot = DualRobot(controller=self.robot.pending or self.robot.controller, course=course)
        self.m, self.d = self.robot.m, self.robot.d
        self.scene = mj.MjvScene(self.m, maxgeom=200)
        self.ctx.free()
        self.ctx = mj.MjrContext(self.m, mj.mjtFontScale.mjFONTSCALE_100)
        self.trial = None
        self.scores.clear()
        self.reset_view()

    def course(self, height, gap=None):
        if self.robot.course:
            self.replace_scene()
        if height:
            self.height_mm = height
        self.robot.set_step(height, gap=gap)
        self.reset_view()

    def comparison(self,mode):
        if isinstance(self.robot.course,Arena):
            return Mission(self.robot,mode,self.route_task,self.rep,self.cruise)
        return Trial(self.robot,mode,self.test_speed)

    @property
    def cruise(self):
        return .85 if self.test_speed == SPEED else .60

    def compare_step(self):
        status = self.trial.step()
        if status:
            mode = self.robot.controller
            self.scores[mode] = self.trial.row()
            if isinstance(self.trial,Mission):
                self.finished = self.trial
            if mode == MODES[0] and getattr(self.trial,'task','')!='wander':
                if isinstance(self.trial,Mission):
                    self.first_trace = self.trial.trail
                self.trial = self.comparison(MODES[1])
                self.reset_view()
            else:
                self.trial = None
                self.paused = True
                self.credit = 0.

    def action(self, code):
        r = self.robot
        arena = isinstance(r.course,Arena)
        if code=="dimension":
            self.seed = DEFAULT_SEED if arena else TRAIN_SEED
            code = "rough" if arena else "scree"
        if code in ("validation","summit_maps","pass_maps","recovery_maps","archive_maps","last_maps","reward_maps"):
            maps=held_out()
            if code in ("summit_maps","pass_maps","recovery_maps","last_maps","reward_maps"):
                import json
                folder=dict(summit_maps=SUMMIT,pass_maps=PASS,recovery_maps=STABLE,reward_maps=REWARD,last_maps=CONTINUATION)[code]
                schedule=json.loads((folder/"schedule.json").read_text(encoding="utf8"))
                maps=[(v["family"],v["seed"]) for v in schedule["layouts"]]
            if code=="archive_maps":
                from recovery_stats import SEEDS, sites
                maps=[m for seed in SEEDS for m in sites(seed)]
            current=(r.course.kind,r.course.seed) if arena else None
            i=(maps.index(current)+1)%len(maps) if current in maps else 0
            code,self.seed=maps[i]
        if code=="route" and arena:
            if not self.trial:
                self.rep=(self.rep+1)%6
                self.action("reset")
            return
        if code=="square" and arena:
            if not self.trial:
                self.route_task = "square" if self.route_task=="route" else "route"
                self.action("reset")
            return
        if code=="wander":
            if not arena:
                self.action("dimension")
                r=self.robot
            if self.trial:
                self.action("reset")
            else:
                self.scores.clear()
                self.first_trace=[]
                self.trial=Mission(r,r.pending or r.controller,"wander",random.randrange(2**31),self.cruise)
                self.reset_view()
            return
        if code == "test_speed":
            if not self.trial:
                self.test_speed = .6 if self.test_speed == SPEED else SPEED
                self.scores.clear()
            return
        if code in ARENAS or code in TERRAINS or code in ("shuffle", "previous_seed", "next_seed"):
            if code not in TERRAINS and code not in ARENAS:
                if code == "shuffle":
                    self.seed = random.randrange(10000000, 100000000)
                else:
                    self.seed += 1 if code == "next_seed" else -1
                code = r.course.kind if r.course else "rough"
            self.replace_scene(build_course(code, self.seed))
            return
        if code == "compare":
            if not r.course:
                self.replace_scene(Course("rough", self.seed))
            self.scores.clear()
            if self.trial:
                self.trial = None
                self.robot.reset()
            else:
                self.first_trace=[]
                self.trial = self.comparison(MODES[0])
            self.reset_view()
            return
        if code in ("reset", "tilt"):
            self.trial = None
            self.scores.clear()
        if self.trial and code in (*MODES, "switch", "jump", "shorter", "longer", "normal"):
            return
        if code in MODES or code == "switch":
            if code == "switch":
                code = r.controller if r.pending else MODES[(MODES.index(r.controller)+1) % len(MODES)]
            r.request_controller(code)
            self.mouse_leg = self.leg_direction = 0
            self.notice = 0.
        elif code.startswith("view"):
            self.view(int(code[-1]))
        elif code == "loads":
            self.show_loads = not self.show_loads
        elif code == "curves":
            self.show_loads = True
            self.plot_torque = not self.plot_torque
        elif code == "peaks":
            self.show_loads = True
            self.peak_mode = not self.peak_mode
        elif code == "markers":
            self.markers = not self.markers
        elif r.using_pd and code in ("shorter", "longer", "normal"):
            change = .1 if code == "longer" else -.1
            r.ppo_speed = 1.0 if code == "normal" else max(.6, min(1.5, round(r.ppo_speed + change, 1)))
        elif code in ("shorter", "longer"):
            # Also register short taps that arrive between two GUI ticks.
            self.robot.adjust_leg_mm(1 if code == "longer" else -1)
        elif code == "normal":
            self.robot.set_leg_mm(DEFAULT)
        elif code == "jump":
            # A drive key and Space may arrive in the same GLFW event batch.
            drive, turn, _ = self.read_keys()
            if drive:
                self.robot.target_v = drive * self.robot.speed_limit
            if turn:
                self.robot.target_turn = turn * r.turn_limit
            if self.robot.jump():
                self.paused = False
                self.notice = 0.0
            elif self.robot.state == "stand":
                self.notice = time.monotonic() + 1
        elif code == "pause":
            self.paused = not self.paused
        elif code == "slow":
            self.slow = not self.slow
        elif code == "random":
            self.course(random.randint(STEP_MIN, STEP_MAX), gap=random.uniform(0.18, 1.5))
        elif code in ("lower_step", "higher_step"):
            delta = 5 if code == "higher_step" else -5
            self.course(max(STEP_MIN, min(STEP_MAX, self.height_mm + delta)))
        elif code == "floor":
            self.course(0)
        elif code == "terrain":
            self.course(self.height_mm)
        elif code in ("reset", "tilt"):
            self.robot.reset(5 if code == "tilt" else 0)
            self.reset_view()

    def key(self, window, k, scancode, act, mods):
        if act != glfw.PRESS:
            return
        if k == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        if k == glfw.KEY_V:
            self.view((self.index + 1) % len(CAMS))
        keys = {
            **{glfw.KEY_1 + i: kind for i, kind in enumerate(TERRAINS)},
            **{key: kind for key,kind in zip((glfw.KEY_6,glfw.KEY_7,glfw.KEY_8,glfw.KEY_9,glfw.KEY_0),ARENAS)},
            glfw.KEY_U: "wander",
            glfw.KEY_Y: "validation",
            glfw.KEY_F4: "summit_maps",
            glfw.KEY_F5: "pass_maps",
            glfw.KEY_F6: "recovery_maps",
            glfw.KEY_F7: "reward_maps",
            glfw.KEY_F8: "last_maps",
            glfw.KEY_F9: "archive_maps",
            glfw.KEY_I: "route",
            glfw.KEY_O: "square",
            glfw.KEY_Z: "dimension",
            glfw.KEY_G: "shuffle",
            glfw.KEY_X: "test_speed",
            glfw.KEY_COMMA: "previous_seed",
            glfw.KEY_PERIOD: "next_seed",
            glfw.KEY_ENTER: "compare",
            glfw.KEY_KP_ENTER: "compare",
            glfw.KEY_TAB: "switch",
            glfw.KEY_N: "random",
            glfw.KEY_B: "floor",
            glfw.KEY_LEFT_BRACKET: "lower_step",
            glfw.KEY_RIGHT_BRACKET: "higher_step",
            glfw.KEY_L: "loads",
            glfw.KEY_K: "peaks",
            glfw.KEY_J: "curves",
            glfw.KEY_Q: "shorter",
            glfw.KEY_E: "longer",
            glfw.KEY_F: "normal",
            glfw.KEY_SPACE: "jump",
            glfw.KEY_P: "pause",
            glfw.KEY_R: "reset",
            glfw.KEY_T: "tilt",
            glfw.KEY_C: "markers",
            glfw.KEY_M: "slow",
        }
        if k in keys:
            self.action(keys[k])

    def read_keys(self):
        def held(*keys):
            return any(glfw.get_key(self.win, k) == glfw.PRESS for k in keys)

        drive = held(glfw.KEY_UP, glfw.KEY_W) - held(glfw.KEY_DOWN, glfw.KEY_S)
        turn = held(glfw.KEY_LEFT, glfw.KEY_A) - held(glfw.KEY_RIGHT, glfw.KEY_D)
        up = held(glfw.KEY_E) or self.mouse_leg == 1
        down = held(glfw.KEY_Q) or self.mouse_leg == -1
        return drive, turn, up - down

    def tick(self):
        now = time.monotonic()
        delta = min(0.10, now - self.prev)
        self.prev = now
        if self.paused:
            return
        r = self.robot

        drive, turn, leg = self.read_keys()
        self.credit += delta * (0.25 if self.slow else 1.0)
        while self.credit >= r.dt:
            # A queued handoff can change the period at the end of this tick.
            elapsed = r.dt
            if self.trial:
                self.credit -= elapsed
                self.compare_step()
                continue
            r.fast = r.using_pd and any(glfw.get_key(self.win, key) == glfw.PRESS
                                          for key in (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT))
            r.target_turn = r.turn_limit * turn if r.manual else 0.0
            if isinstance(r.course,Arena) and drive and turn and r.manual and not r.fast:
                r.target_turn = 1.85 * turn
            self.leg_direction = leg if r.manual and not r.using_pd else 0
            if self.leg_direction:
                r.adjust_leg_mm(self.leg_direction * LEG_SPEED_MM_S * elapsed)
            # Keep the live key request separate from the climb speed override.
            r.target_v = r.drive_command(drive)
            r.step()
            self.credit -= elapsed
        # Follow XY throughout flight, leaving Z fixed so the jump stays visible.
        shift = (self.camera_target() - self.follow) * (1 - math.exp(-35 * delta))
        self.cam.lookat[:2] += shift
        self.follow += shift
        if r.course:
            if isinstance(r.course,Arena) and not self.trial:
                xy=tuple(self.d.qpos[:2])
                if not self.manual_trace or math.dist(self.manual_trace[-1],xy)>.04:
                    self.manual_trace.append(xy)
                    self.manual_trace=self.manual_trace[-800:]
                if max(map(abs,xy))>=4.36:
                    self.paused=True
            dz = (self.d.qpos[2] - self.follow_z) * (1 - math.exp(-8 * delta))
            self.cam.lookat[2] += dz
            self.follow_z += dz

    def cursor(self, x, y):
        w, h = glfw.get_window_size(self.win)
        return x * self.w / max(w, 1), y * self.h / max(h, 1)

    def mouse(self, win, button, act, mods):
        if act == glfw.RELEASE:
            self.mouse_leg = 0
            self.drag = None
            return
        x, y = self.xy = self.cursor(*glfw.get_cursor_pos(win))
        for x0, y0, x1, y1, code in self.buttons:
            if x0 <= x <= x1 and y0 <= y <= y1:
                if code in ("shorter", "longer") and not self.robot.using_pd and self.robot.manual:
                    self.mouse_leg = 1 if code == "longer" else -1
                self.action(code)
                return
        if TOP + 50 < y < self.h - BOTTOM and x < self.scene_width:
            self.drag = "rotate" if button == glfw.MOUSE_BUTTON_LEFT else "pan"

    def motion(self, win, x, y):
        if not self.drag:
            return
        x, y = self.cursor(x, y)
        dx, dy = x - self.xy[0], y - self.xy[1]
        self.xy = x, y
        scale = max(1, self.h - TOP - BOTTOM)
        if self.drag == "rotate":
            self.index = -1
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
        else:
            action = mj.mjtMouse.mjMOUSE_MOVE_V
        mj.mjv_moveCamera(self.m, action, dx / scale, dy / scale, self.cam)

    def scroll(self, win, dx, dy):
        self.cam.distance = float(np.clip(self.cam.distance * math.exp(-0.095 * dy), 0.09, 3))

    def bars(self):
        self.buttons = []
        w, h = self.w, self.h

        def button(x, y, width, label, code, active=False):
            draw.rounded_rectangle((x, y, x + width, y + 36), 7, fill=ACCENT if active else PALE)
            draw.text(
                (x + width / 2, y + 17),
                label,
                font=font(15, True),
                anchor="mm",
                fill="white" if active else INK,
            )
            self.buttons.append((x, y + offset, x + width, y + 36 + offset, code))

        def blit(im, base):
            rgb = np.ascontiguousarray(np.asarray(im)[::-1])
            mj.mjr_drawPixels(rgb.ravel(), None, mj.MjrRect(0, base, *im.size), self.ctx)

        offset = 0
        im = Image.new("RGB", (w, TOP), "#FCFDFE")
        draw = ImageDraw.Draw(im)
        r = self.robot
        for x, width, code in [(12, 68, "lqr"), (86, 108, "ppo_pd")]:
            button(x, 15, width, NAMES[code], code, r.controller == code)
        if w >= 1000:
            auto = getattr(self.trial,'task','')=='wander'
            draw.text((207, 32), "Patrolling" if auto else "Comparing" if self.trial else "Tab Switch", font=font(14), anchor="lm", fill=GRAY)
        phase = LABELS[r.state]
        if r.climb.phase == "failed":
            phase = r.climb.reason
        elif r.reason:
            phase = "Jump Aborted"
        elif self.paused:
            phase = "Paused"
        elif r.climb.active:
            phase = climb_label(r)
        elif self.notice > time.monotonic() and not r.can_jump():
            phase = (
                "Stop Turning" if abs(r.yaw_rate) > 0.12 or abs(r.target_turn) > 0.01 else "Stabilizing"
            )
        elif r.using_pd:
            phase = ppo_phase(r)
        elif r.state == "stand":
            if abs(r.stand_target - r.L) > 0.0006 and (
                self.leg_direction or abs(r.ref - r.stand_target) > 1e-6 or abs(r.rate) > 0.01
            ):
                phase = "Extending" if r.stand_target > r.L else "Retracting"
            elif abs(r.turn_ref) > 0.005:
                phase = ("Pivot " if abs(r.vref) < 0.005 else "Drive ") + (
                    "Left" if r.turn_ref > 0 else "Right"
                )
            elif abs(r.vref) > 0.005:
                phase = "Forward" if r.vref > 0 else "Reverse"
            elif r.can_jump():
                phase = "Balanced"
            else:
                phase = "Leveling"
        if w >= 880:
            draw.text(
                (209 if w < 1000 else 293, 32), phase, font=font(16 if w < 1000 else 18, True),
                anchor="lm", fill=ACCENT
            )
        if w >= 1110:
            draw.text(
                (454, 33),
                f"{self.d.time:6.2f} s    /    {'0.25×' if self.slow else '1×'}",
                font=font(15, True),
                anchor="lm",
                fill=GRAY,
            )
        if w >= 1340:
            draw.text(
                (615, 33), f"Cruise Cap {self.cruise:.2f} m/s    ·    P Pause" if isinstance(self.trial,Mission) else
                f"Drive Cmd {self.test_speed:.2f} m/s    ·    P Pause" if self.trial else
                "↑ ↓ Drive    ← → Steer    Space Jump", font=font(15), anchor="lm", fill=GRAY
            )
        for i, t in enumerate(("3D", "Side", "Front", "Top")):
            button(w - 480 + 72 * i, 15, 65, t, "view" + str(i), self.index == i)
        button(w - 192, 15, 85, "Loads L", "loads", self.show_loads)
        button(w - 100, 15, 80, "CoM C", "markers", self.markers)
        c = r.course
        arena = isinstance(c,Arena)
        button(12,65,80,"Track Z" if arena else "Arena Z","dimension")
        spacing = min(104, (w - 342)//5)
        for i, (key, name) in enumerate((ARENAS if arena else TERRAINS).items()):
            k=(i+6)%10 if arena else i+1
            button(98+i*spacing,65,spacing-6,f"{k} {name}" if spacing>=93 else name,key,c and c.kind==key)
        x = 98 + 5*spacing
        button(x, 65, 90, "Shuffle G", "shuffle")
        caption = "Compare Enter" if w >= 1250 or arena else f"Cmp {self.test_speed:.1f} m/s"
        button(x+96, 65, 132, "Stop Enter" if self.trial else caption,
               "compare", bool(self.trial))
        if w >= 1075:
            button(x+242, 65, 35, "−", "previous_seed")
            button(x+419, 65, 35, "+", "next_seed")
            draw.text((x+348, 83), f"Seed  {self.seed}", font=font(15, True), fill=GRAY, anchor="mm")
        elif w >= 980:
            draw.text((x+240, 83), f"Seed  {self.seed}", font=font(15, True), fill=GRAY, anchor="lm")
        if w >= 1250:
            button(w-176, 65, 156, f"Cruise {self.cruise:.2f} m/s   X" if arena else f"Cmp {self.test_speed:.1f} m/s   X", "test_speed",
                   self.test_speed != SPEED)
        blit(im, h - TOP)
        offset = TOP
        im = Image.new("RGB", (self.scene_width, 50), "#DDE8EE")
        draw = ImageDraw.Draw(im)
        button(12, 7, 77, "Flat B", "floor", not r.step_mm and not c)
        if arena:
            auto=getattr(self.trial,"task","")=="wander"
            button(96,7,102,"Stop U" if self.trial else "Patrol U","wander",auto)
            button(205,7,111,"Val Maps F4","summit_maps")
            button(323,7,100,f"Route {self.rep+1}/6 I","route")
            if self.scene_width>535:
                button(430,7,99,"Arena 4pt O" if self.route_task=="square" else "Patrol 3pt O","square",self.route_task=="square")
            if auto:
                hint=f"Waypoints {self.trial.pilot.index}    ·    Yellow = current target"
            elif self.scores or self.trial:
                parts=[NAMES[k]+" "+v['status'] for k,v in self.scores.items()]
                if self.trial:parts.append(f"{NAMES[r.controller]}  Goals {self.trial.reached}/{len(self.trial.pilot.goals)}")
                hint="     ".join(parts)
            elif max(abs(self.d.qpos[:2]))>=4.36:
                hint="Boundary reached — press R to reset"
            elif r.pending:
                hint=f"Switching to {NAMES[r.pending]} when stable    ·    Tab cancel"
            else:
                hint=c.description
            if self.scene_width>750:
                draw.text((545,25),hint,font=font(12 if self.scene_width<870 else 15, True),fill=INK,anchor="lm")
        elif c:
            button(96, 7, 77, "Step N", "random")
            progress = min(self.d.geom_xpos[j, 0] for j in r.wheel_ids)
            distance = f"{progress:.2f} / {c.finish:.2f} m"
            wide = self.scene_width >= 695
            if self.trial or self.scores:
                parts = []
                for mode in MODES:
                    score = self.scores.get(mode)
                    if score:
                        result = score["status"]
                        if wide:
                            result += f" {score['elapsed_s']:.1f} s" if score["result"] == "pass" else f" {score['stop_x_m']:.2f} m"
                    else:
                        result = "Running" if self.trial and r.controller == mode else "Pending"
                    parts.append(f"{NAMES[mode]}  {result}")
                hint = "     ".join(parts)
            elif r.pending:
                hint = f"Switching to {NAMES[r.pending]} when stable    ·    Tab cancel"
            else:
                hint = c.description
            small = self.scene_width < 640
            draw.text((185, 25), hint, font=font(12 if small else 15, True), fill=INK, anchor="lm")
            if wide:
                draw.text((self.scene_width-14, 25), distance, font=font(15, True), fill=ACCENT,
                          anchor="rm")
            if self.scene_width >= 940:
                x = self.scene_width - 392
                draw.line([(x+i, y) for i, y in enumerate(self.profile)], fill=GRAY, width=2)
                j = int(np.clip(progress/c.finish, 0., 1.)*240)
                y = self.profile[j]
                draw.ellipse((x+j-5, y-5, x+j+5, y+5), fill=ACCENT, outline="white", width=1)
        else:
            button(98, 7, 55, "−  [", "lower_step")
            impact = r.impact if r.using_pd else (
                (r.climb.loss, -r.climb.shock) if r.climb.hit_time else None
            )
            concealed = r.scene_gap is not None and impact is None
            button(
                157,
                7,
                108,
                "Random Step" if concealed else f"Step {self.height_mm} mm",
                "terrain",
                bool(r.step_mm),
            )
            button(269, 7, 55, "+  ]", "higher_step")
            if r.pending:
                waiting = "After steering" if abs(r.yaw_rate) > 1.65 or abs(r.target_turn) > .01 else "When stable"
                draw.text((336, 25), f"Next {NAMES[r.pending]}" if self.scene_width < 675 else
                          f"{waiting}: switch to {NAMES[r.pending]}    ·    Tab cancel", font=font(15, True),
                          anchor="lm", fill="#995506")
            elif r.using_pd and r.policy.steering.active and self.scene_width >= 680:
                turning = r.policy.steering
                hint = f"Cmd {turning.target:+.1f}    Act {r.yaw_rate:+.2f} rad/s    Roll {math.degrees(r.roll):+z.1f}°"
                draw.text((345, 25), hint, font=font(15, True), anchor="lm", fill=ACCENT)
            elif impact is not None and self.scene_width >= 680:
                draw.text(
                    (345, 25),
                    f"Trigger Wheel Drop {impact[0]:.3f} m/s    IMU {impact[1]:.1f} m/s²",
                    font=font(15, True),
                    anchor="lm",
                    fill=INK,
                )
            elif r.using_pd and self.scene_width >= 680:
                draw.text((345, 25), "PPO sets hip/knee angles & wheel vel    ·    PD tracks", font=font(15),
                          anchor="lm", fill=GRAY)
            elif self.scene_width >= 680:
                hint = "Q / E adjust leg length    ·    F reset 100 mm"
                draw.text((345, 25), hint, font=font(15), anchor="lm", fill=GRAY)
        blit(im, h - TOP - 50)
        offset = h - BOTTOM
        im = Image.new("RGB", (w, BOTTOM), "#FCFDFE")
        draw = ImageDraw.Draw(im)
        cells = [
            ("Leg Length", f"{r.L * 1000:.1f} mm"),
            ("Target Len", f"{(r.stand_target if r.state == 'stand' else r.ref) * 1000:.1f} mm"),
            ("Speed", f"{r.speed:+z.2f} m/s"),
            ("Speed Cap", f"{r.speed_limit:.2f} m/s"),
            ("Yaw Rate", f"{r.yaw_rate:+z.2f} rad/s"),
            ("Peak Clear", f"{r.peak * 1000:.1f} mm"),
            ("Flight Time", f"{max(r.last_flight, r.flight) * 1000:.0f} ms"),
        ]
        if r.using_pd:
            cells[1] = ("Drive Limit", f"{r.speed_limit:.1f} m/s")
            cells[3] = ("Body Roll", f"{math.degrees(r.roll):+z.2f}°")
        if r.step_mm:
            cells[3] = ("Leg Pitch", f"{-math.degrees(r.theta):+z.1f}°")
            cells[4] = ("Body Load", f"{r.support:.1f} N")
            cells[5] = ("Wheel Load", f"{r.load:.1f} N")
            cells[6] = ("Air Time", f"{max(r.last_flight, r.flight) * 1000:.0f} ms")
        if w >= 940:
            cells.append(("Clearance", f"{max(0.0, r.gap) * 1000:.1f} mm"))
        if w >= 1080:
            cells.append(("Body Pitch", f"{math.degrees(r.pitch):+z.2f}°"))
        if w >= 1200:
            cells.append(("Yaw Angle", f"{math.degrees(r.yaw):+z.1f}°"))
        if w >= 1350 and not r.step_mm:
            cells.append(("Wheel Load", f"{r.load:.1f} N"))
        for i, (name, value) in enumerate(cells):
            x = 22 + (w - 18) * i / len(cells)
            draw.text((x, 15), name, font=font(14), anchor="lm", fill=GRAY)
            draw.text(
                (x, 41),
                value,
                font=font(18 if w >= 860 else 15, True),
                anchor="lm",
                fill=ACCENT if i in (2, 4) else INK,
            )
        controls = [
            ("Short  Q", "shorter", self.leg_direction < 0),
            ("Long   E", "longer", self.leg_direction > 0),
            ("100 mm  F", "normal", False),
            ("Jump Spc", "jump", r.can_jump()),
            ("Slow   M", "slow", self.slow),
            ("Play   P" if self.paused else "Pause  P", "pause", self.paused),
            ("Tilt 5 T", "tilt", False),
            ("Reset  R", "reset", False),
        ]
        if r.using_pd:
            controls[:3] = [("Slower Q", "shorter", False), ("Faster E", "longer", False),
                            ("1.0 m/s  F", "normal", False)]
        step = min(116, (w - 32) // len(controls))
        for i, (title, code, active) in enumerate(controls):
            button(20 + i * step, 64, step - 8, title, code, active)
        if w >= 1290:
            draw.text(
                (w - 20, 82),
                ("PPO 180 Hz    /    PD 1800 Hz    /    3.442 kg" if r.using_pd else
                 f"{r.hz} Hz Loop    /    3.442 kg    /    Track {TRACK * 1000:.1f} mm"),
                font=font(14),
                anchor="rm",
                fill=GRAY,
            )
        blit(im, 0)

    def draw(self):
        self.w, self.h = glfw.get_framebuffer_size(self.win)
        if self.w < 720 or self.h < 300:
            return
        mj.mjv_updateScene(
            self.m, self.d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scene
        )
        panel_width = min(364, max(274, round(0.28 * self.w))) if self.show_loads else 0
        vp = mj.MjrRect(0, BOTTOM, self.w - panel_width, self.h - TOP - BOTTOM)
        self.scene_width = vp.width
        mj.mjr_render(vp, self.scene, self.ctx)
        # Clear depth across the old viewport as well when the sidebar reopens.
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        if self.markers or self.index in (1, 2, 3):
            pixels = np.empty((vp.height, vp.width, 3), dtype=np.uint8)
            mj.mjr_readPixels(pixels, None, vp, self.ctx)
            im = Image.fromarray(pixels[::-1])
            if self.index in (1, 2) and not self.robot.course:
                guide = ImageDraw.Draw(im)
                base = self.robot.deck if all(self.robot.top) else 0
                y = project(self.scene, [0.0, 0.0, base], *im.size)[1]
                if not self.robot.step_mm:
                    guide.line([(30, y), (im.width - 30, y)], "#7491A6", 2)
                elif self.index == 1 and abs(self.snap_yaw) < 0.003:
                    x, y0 = project(self.scene, [self.robot.edge, 0, 0], *im.size)
                    y1 = project(self.scene, [self.robot.edge, 0, self.robot.deck], *im.size)[1]
                    if x >= 0:
                        guide.line((0, y0, min(x, im.width), y0), "#7491A6", 2)
                    if (
                        0 < x < im.width - 95
                        and y0 - y1 > 15
                        and (self.robot.scene_gap is None or self.robot.climb.hit_time or self.robot.impact)
                    ):
                        guide.line((x + 12, y0, x + 12, y1), "#FFCA79", 2)
                        for yy in (y0, y1):
                            guide.line((x + 1, yy, x + 17, yy), "#FFCA79", 2)
                        guide.text(
                            (x + 23, (y0 + y1) // 2),
                            f"{self.robot.step_mm} mm",
                            font=font(15, True),
                            fill="white",
                            anchor="lm",
                        )
                if self.index == 2 and abs(wrap(self.robot.yaw - self.snap_yaw)) < 0.003:
                    for side in ("left", "right"):
                        hip = self.d.joint(side + "_hip").xanchor
                        x = project(self.scene, hip, *im.size)[0]
                        for yg in range(55, min(y, im.height), 17):
                            guide.line([(x, yg), (x, yg + 7)], "#82D7CC", 2)
                    guide.text(
                        (24, 59),
                        "Hip plumb line   /   Check lateral alignment of hip, knee, and shank",
                        font=font(15),
                        fill="#B0C5D3",
                    )
            if self.index == 3:
                # Heading arrow is a screen annotation, never a model part.
                draw = ImageDraw.Draw(im)
                a = self.robot.yaw
                u, v = math.cos(a), math.sin(a)
                p = self.d.qpos[:3]

                def point(x, y):
                    return project(
                        self.scene, p + np.array([u * x - v * y, v * x + u * y, 0]), *im.size
                    )

                draw.polygon(
                    [point(0.072, 0), point(0.034, 0.018), point(0.044, 0), point(0.034, -0.018)],
                    fill="#6BE5D5",
                    outline=INK,
                )
            if self.markers:
                mark(im, self.m, self.d, self.scene)
            rgb = np.ascontiguousarray(np.asarray(im)[::-1])
            mj.mjr_drawPixels(rgb.ravel(), None, vp, self.ctx)
        self.bars()
        if isinstance(self.robot.course,Arena) and vp.height>=230:
            size=min(225,vp.height-85,vp.width//4)
            plan=minimap(self,size)
            rgb=np.ascontiguousarray(np.asarray(plan)[::-1])
            mj.mjr_drawPixels(rgb.ravel(),None,mj.MjrRect(vp.width-size-16,self.h-TOP-65-size,size,size),self.ctx)
        if panel_width:
            im, rect = panel(
                self.robot.meter, panel_width, vp.height, self.peak_mode, self.plot_torque
            )
            rgb = np.ascontiguousarray(np.asarray(im)[::-1])
            mj.mjr_drawPixels(
                rgb.ravel(), None, mj.MjrRect(vp.width, BOTTOM, panel_width, vp.height), self.ctx
            )
            x0, y0, x1, y1 = rect
            self.buttons.append((vp.width + x0, TOP + y0, vp.width + x1, TOP + y1, "peaks"))
            if vp.height >= 525:
                self.buttons.append((vp.width, TOP + 60, self.w, self.h - BOTTOM, "curves"))


def run(capture=None, step_mm=0, controller="lqr", terrain=None, seed=DEFAULT_SEED):
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    try:
        x, y, w, h = glfw.get_monitor_workarea(glfw.get_primary_monitor())
        width, height = min(1380, w - 60), min(930, h - 85)
        glfw.window_hint(glfw.SAMPLES, 4)
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        win = glfw.create_window(
            width, height, "SeriesLegRobot  |  MuJoCo  |  LQR  /  PPO + PD Angled-Curb Edition    ·    Tab Switch", None, None
        )
        if not win:
            raise RuntimeError("OpenGL window creation failed")
        glfw.set_window_size_limits(win, 760, 480, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.set_window_pos(win, x + (w - width) // 2, y + (h - height) // 2)
        glfw.make_context_current(win)
        glfw.swap_interval(1)
        app = Inspector(win, controller, terrain, seed)
        if step_mm:
            app.course(step_mm)
        app.draw()
        if capture:
            Path(capture).mkdir(parents=True, exist_ok=True)
        if capture and terrain:
            pixels = np.empty((app.h, app.w, 3), dtype=np.uint8)
            mj.mjr_readPixels(pixels, None, mj.MjrRect(0, 0, app.w, app.h), app.ctx)
            Image.fromarray(pixels[::-1]).save(Path(capture) / f"{terrain}_{seed}.png")
        elif capture:
            for i, cmd in enumerate(("view2", "view0", "jump", "markers", "view1")):
                if i == 1:
                    for _ in range(app.robot.hz):
                        app.robot.step()
                app.action(cmd)
                if i == 2:
                    for _ in range(70 if app.robot.using_pd else 132):
                        app.robot.step()
                    assert app.robot.gap > 0.10
                if i == 4:
                    for _ in range(800):
                        app.robot.step()
                    assert app.robot.can_jump()
                app.draw()
                pixels = np.empty((app.h, app.w, 3), dtype=np.uint8)
                mj.mjr_readPixels(pixels, None, mj.MjrRect(0, 0, app.w, app.h), app.ctx)
                Image.fromarray(pixels[::-1]).save(Path(capture) / f"window{i}.png")
        else:
            glfw.swap_buffers(win)
            glfw.show_window(win)
            app.prev = time.monotonic()
            while not glfw.window_should_close(win):
                app.tick()
                app.draw()
                glfw.swap_buffers(win)
                glfw.wait_events_timeout(0.12 if app.paused else 0.005)
        app.ctx.free()
        glfw.destroy_window(win)
    finally:
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", choices=MODES, default="lqr")
    parser.add_argument("--capture")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--terrain", choices=[*TERRAINS,*ARENAS])
    scene.add_argument(
        "--step-mm", type=int, default=0, choices=[0, *range(STEP_MIN, STEP_MAX + 1)]
    )
    args = parser.parse_args()
    run(args.capture, args.step_mm, args.controller, args.terrain, args.seed)
