"""Body-frame balance, differential steering and jumping. No joint or root positions are driven."""

from math import atan2, cos, pi, sin, sqrt
from pathlib import Path

import mujoco as mj
import numpy as np

from climb import DRIVE_ACCEL, HANDOFF, LEG_RATE, SHORT, Climb
from feedback import Board
from loads import JointLoads
from poses import DEFAULT, RADIUS, TRACK, pose

STEP_MIN, STEP_MAX = 25, 60
ROOT = Path(__file__).resolve().parent
DT = 1 / 300
MANUAL_MIN_MM, MANUAL_MAX_MM = 65.0, 140.0
LEG_SPEED_MM_S = LEG_RATE * 1000
MAX_TURN = 9.0  # rad/s, positive toward the left
TURN_ACCEL = 15.0  # rad/s²
MAX_LATERAL = 1.8  # m/s²; limit combined speed and yaw for two-wheel support
G = 9.80665
SIGN = (1.0, -1.0)


def clip(x, limit):
    return min(limit, max(-limit, x))


def wrap(a):
    return atan2(sin(a), cos(a))


def blend(t):
    s = min(1.0, max(0.0, t))
    return s**3 * (10 + s * (-15 + 6 * s))


class Robot:
    def __init__(self, step_mm=0, *, course=None):
        self.course = course
        self.m = course.model() if course else mj.MjModel.from_xml_path(str(ROOT / "scene.xml"))
        self.d = mj.MjData(self.m)
        self.substeps = round(DT / self.m.opt.timestep)
        assert abs(self.substeps * self.m.opt.timestep - DT) < 1.0e-12
        self.weight = mj.mj_getTotalmass(self.m) * G
        self.wheel_ids = [self.m.geom(s + "_tire_collision").id for s in ("left", "right")]
        self.ground = self.m.geom("floor").id
        self.platform = self.m.geom("step").id
        self.block = self.m.geom("block_collision").id
        self.step_mm = 0
        self.table = np.loadtxt(ROOT / "gains.csv", delimiter=",")
        self.spr = self.m.joint("left_knee").stiffness[0]
        self.rest = self.m.qpos_spring[8]
        self.spin_damping = self.m.dof_damping[self.m.joint("left_spin").dofadr[0]]
        self.meter = JointLoads(self.m, DT)
        self.measure_work = False
        self.set_step(step_mm)

    def set_step(self, height, *, gap=None):
        if self.course and (height or gap is not None):
            raise ValueError("Single steps and a random course are mutually exclusive")
        if height != 0 and not STEP_MIN <= height <= STEP_MAX:
            raise ValueError("Step height must be 0 (flat) or 25–60 mm")
        self.step_mm = height
        self.scene_gap = gap
        self.reset()

    def reset(self, pitch_deg=0.0, length=DEFAULT):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        self.climb = Climb(self.spr, self.rest)
        self.board = Board()
        self.last_sample = 0.0
        self.deck = self.step_mm * 0.001
        if self.step_mm:
            d.mocap_pos[0, 2] = self.deck - m.geom_size[self.platform, 2]
        sx, sy, _ = m.geom_size[self.platform]
        if self.scene_gap is not None:
            d.mocap_pos[0, 0] = sx + RADIUS + self.scene_gap
        x = d.mocap_pos[0, 0]
        self.edge, self.far_edge, self.half_width = x - sx, x + sx, sy
        self.meter.reset()
        d.qpos[:] = pose(length)
        p = pitch_deg * pi / 180
        # Initial perturbation rotates just the trunk. Wheels start on the ground.
        d.qpos[3:7] = [cos(p / 2), 0, sin(p / 2), 0]
        d.qpos[7] -= p
        d.qpos[10] += p
        self.state = "stand"
        self.start = 0.0
        self.stand_target = self.ref = length * 0.001
        self.sref = self.distance = 0.0
        self.last_xy = d.qpos[:2].copy()
        self.yaw = self.yaw_ref = 0.0
        self.target_turn = self.turn_ref = 0.0
        self.vref = 0.0
        self.target_v = self.jump_speed = 0.0
        self.timer = 0.0
        self.reason = ""
        self.events = []
        self.last_ctrl = np.zeros(6)
        self.work_j = 0.
        self.air = False
        self.contact_ok = 0
        self.legs = [(0,) * 5] * 2
        self.peak = 0.0
        self.gap = 0.0
        self.last_flight = 0.0
        self.flight = 0.0
        self._takeoff = None
        self.max_angle = 0.0
        self.bad_touch = self.nose_touch = False
        mj.mj_forward(m, d)
        self.observe()

    def observe(self):
        m, d = self.m, self.d
        # The onboard estimator receives only simulated sensor channels.
        f = self.feedback = self.board.read(
            d.sensordata, d.time - self.last_sample, self.climb.phase
        )
        self.last_sample = d.time
        old_yaw = self.yaw
        self.pitch, self.roll, self.yaw = f.pitch, f.roll, f.yaw
        self.pdot = f.pdot
        self.yaw_rate = (sin(self.roll) * f.gyro[1] + cos(self.roll) * f.gyro[2]) / max(
            1e-6, cos(self.pitch)
        )
        self.legs = f.legs
        self.L, self.rate, self.theta, self.dtheta, _ = [(a + b) * 0.5 for a, b in zip(*self.legs)]
        # Simulator diagnostics for plots and independent validation.
        self.speed = cos(self.yaw) * d.qvel[0] + sin(self.yaw) * d.qvel[1]
        # Accumulate signed longitudinal travel, even across the ±pi branch cut.
        mid = old_yaw + 0.5 * wrap(self.yaw - old_yaw)
        dx, dy = d.qpos[:2] - self.last_xy
        self.distance += cos(mid) * dx + sin(mid) * dy
        if self.state == "recover":
            # Synchronize odometry after a deliberate jump, when wheels lost contact.
            self.board.distance = self.distance
            self.board.speed = self.speed
        self.last_xy[:] = d.qpos[:2]
        loads = [0.0, 0.0]
        traction = [0.0, 0.0]
        force = np.zeros(6)
        self.support = 0.0
        self.edge_hits = [False, False]
        self.top = [False, False]
        for n in range(d.ncon):
            con = d.contact[n]
            ground, g = con.geom
            if g == self.platform or m.geom_bodyid[g] == 0:
                ground, g = g, ground
            mj.mj_contactForce(m, d, n, force)
            # Contact basis vectors are rows; the reported wrench acts on geom2.
            world = con.frame.reshape(3, 3).T @ force[:3]
            direction = 1.0 if con.geom2 == g else -1.0
            if g == self.block and (ground == self.platform or self.course):
                if direction * con.frame[2] > 0.85:
                    self.support += direction * world[2]
                else:
                    self.nose_touch = True
                continue
            if g not in self.wheel_ids:
                self.bad_touch = True
                continue
            side = self.wheel_ids.index(g)
            loads[side] += direction * world[2]
            if ground == self.platform or self.course:
                nx, _, nz = direction * con.frame[:3]
                if nx < -0.65:
                    self.edge_hits[side] = True
                if nz > 0.98 and force[0] > 1:
                    self.top[side] = True
            traction[side] += direction * (cos(self.yaw) * world[0] + sin(self.yaw) * world[1])
        self.meter.sample(m, d, traction, loads)
        self.loads = loads
        self.load = sum(loads)
        # Ellipsoid support in the world vertical, including wheel tilt.
        self.gap = float("inf")
        for j in self.wheel_ids:
            x, y, z = d.geom_xpos[j]
            if self.course:
                floor = self.course.surface_z(m, d, x, y)
            else:
                floor = self.deck if self.edge <= x <= self.far_edge and abs(y) <= self.half_width else 0
            radius = sqrt(RADIUS**2 + (m.geom_size[j, 2] ** 2 - RADIUS**2) * d.geom_xmat[j, 8] ** 2)
            self.gap = min(self.gap, z - radius - floor)
        self.max_angle = max(self.max_angle, abs(self.pitch))
        if self.load + self.support < 0.01 and self.gap > 0:
            if self._takeoff is None:
                self._takeoff = d.time
            self.flight = d.time - self._takeoff
            self.peak = max(self.peak, self.gap)
        elif self._takeoff is not None:
            if self.flight > 0.01:
                self.last_flight = max(self.last_flight, self.d.time - self._takeoff)
            self._takeoff = None
            self.flight = 0.0
        if self.load > 5:
            self.contact_ok += 1
        else:
            self.contact_ok = 0

    def enter(self, state):
        if state == "land":
            self.land0 = self.ref
        if state == "recover":
            self.recover0 = self.ref
        if state == "extend":
            self.ref = 0.1415
        if state == "retract":
            self.ref = self.L
        self.events.append((self.d.time, state))
        self.state = state
        self.start = self.d.time
        self.timer = 0.0

    def set_leg_mm(self, target):
        """Set the common stance length. A jump owns the leg command through recovery."""
        if self.state == "stand" and not self.climb.active:
            self.stand_target = min(MANUAL_MAX_MM, max(MANUAL_MIN_MM, target)) * 0.001

    def adjust_leg_mm(self, delta):
        self.set_leg_mm(self.stand_target * 1000 + delta)

    @property
    def speed_limit(self):
        # Map the commanded stance, not the rapidly changing jump leg length.
        f = (self.stand_target * 1000 - MANUAL_MIN_MM) / (MANUAL_MAX_MM - MANUAL_MIN_MM)
        return 1.5 - 0.9 * min(1.0, max(0.0, f))

    def can_jump(self):
        # Driving in a straight line is allowed. Do not initiate a jump in a turn.
        return (
            self.state == "stand"
            and not self.climb.active
            and self.contact_ok >= 15
            and min(self.loads) > 3
            and abs(self.pitch) < 0.10
            and abs(self.roll) < 0.05
            and abs(self.theta) < 0.42
            and abs(self.target_turn) < 0.005
            and abs(self.turn_ref) < 0.03
            and abs(self.yaw_rate) < 0.12
            and abs(wrap(self.yaw - self.yaw_ref)) < 0.04
        )

    def settled_for_takeoff(self):
        return (
            min(self.loads) > 5
            and abs(self.pdot) < 0.25
            and abs(self.pitch) < 0.035
            and abs(self.roll) < 0.025
            and abs(self.theta) < 0.028
            and abs(self.dtheta) < 0.22
            and abs(self.speed - self.jump_speed) < 0.045
            and abs(self.L - self.stand_target) < 0.0006
            and abs(self.rate) < 0.010
        )

    def jump(self):
        if not self.can_jump():
            return False
        self.jump_speed = clip(self.vref, self.speed_limit)
        # A very short lead on the drive key should still produce a travelling jump.
        if self.target_v * self.jump_speed >= 0 and abs(self.jump_speed) < min(
            0.35, abs(self.target_v)
        ):
            self.jump_speed = clip(self.target_v, 0.35)
        self.air = False
        self.peak = self.last_flight = 0.0
        self.reason = ""
        if self.settled_for_takeoff():
            self.start_squat()
        else:
            self.enter("prepare")
        return True

    def start_squat(self):
        self.compress_start = self.L
        self.squat_time = 0.120 + 6.0 * max(0.0, self.stand_target - DEFAULT * 0.001)
        self.enter("compress")

    def sequence(self):
        t = self.d.time - self.start
        if self.state in ("stand", "prepare"):
            self.ref += clip(self.stand_target - self.ref, LEG_SPEED_MM_S * 0.001 * DT)
            if self.state == "prepare":
                if self.settled_for_takeoff():
                    self.start_squat()
                elif t > 1.5:
                    self.reason = "prepare_timeout"
                    self.enter("stand")
        elif self.state == "compress":
            self.ref = self.compress_start + (0.065 - self.compress_start) * blend(
                t / self.squat_time
            )
            ready = (
                max(z[0] for z in self.legs) < 0.070
                and abs(self.rate) < 0.08
                and abs(self.pitch) < 0.14
                and abs(self.roll) < 0.105
                and abs(self.pdot) < 0.6
                and self.load > 8
            )
            self.timer = self.timer + DT if ready else 0.0
            if self.timer >= 0.030:
                self.enter("extend")
            elif t > 1.0:
                self.reason = "compress_timeout"
                self.enter("recover")
        elif self.state == "extend":
            self.ref = 0.1415
            end = self.L + max(self.rate, 0) ** 2 / 70 + 0.003
            if (self.L > 0.109 and end >= 0.1415) or self.L > 0.135 or t > 0.32:
                self.enter("retract")
                self.tuck0 = self.L
                self.air = False
        elif self.state == "retract":
            self.ref = self.tuck0 + (0.067 - self.tuck0) * blend(t / 0.055)
            if self.flight > 0.01:
                self.air = True
            if self.air and self.d.qvel[2] < 0.05:
                self.tuck0 = self.ref
                self.enter("deploy")
            elif t > 0.24 and not self.air:
                self.reason = "no_takeoff"
                self.enter("land")
        elif self.state == "deploy":
            self.ref = self.tuck0 + (0.130 - self.tuck0) * blend(t / 0.055)
            if self.load > 5:
                self.enter("land")
            elif t > 0.7:
                self.reason = "landing_timeout"
                self.enter("land")
        elif self.state == "land":
            self.ref = self.land0 + (0.090 - self.land0) * blend(t / 0.115)
            if t > 0.2 and self.contact_ok >= 12:
                self.enter("recover")
        elif self.state in ("recover", "rise"):
            self.ref = self.recover0 + (self.stand_target - self.recover0) * blend(t / 0.60)
            if t >= 0.60:
                self.ref = self.stand_target
                self.enter("stand")

    def gain(self):
        last = len(self.table) - 1
        v = min(
            last,
            max(0.0, (self.L - self.table[0, 0]) * last / (self.table[-1, 0] - self.table[0, 0])),
        )
        j = min(last - 1, int(v))
        return (self.table[j, 1:] + (v - j) * (self.table[j + 1, 1:] - self.table[j, 1:])).reshape(
            2, 6
        )

    def drive_assist(self):
        c = self.climb
        if self.state == "stand" and c.phase in ("idle", "done"):
            if self.target_v > 0 and abs(self.target_turn) < 0.01 and abs(self.turn_ref) < 0.25:
                if c.detector.update(self.feedback):
                    c.start(self.d.time, self.stand_target, self.feedback)
                    if c.phase == "unload":
                        self.stand_target = 0.086
                        self.ref = 0.075
                        self.vref = 0.0
                        self.sref = self.feedback.distance
                    else:
                        self.stand_target = DEFAULT * 0.001
                        self.enter("crawl")
            else:
                c.detector.last = None
            return
        if not c.active:
            c.detector.last = None
            return
        prev = c.phase
        c.update(self.feedback, self.d.time, self.state, self.target_v)
        if c.phase in ("done", "brake", "failed"):
            self.stand_target = c.saved_length
        if prev == c.phase:
            return
        if c.phase == "brace":
            self.stand_target = DEFAULT * 0.001
            self.enter("crawl")
        if c.phase == "rise":
            self.ref = self.recover0 = SHORT
            self.vref = 0.10
            self.sref = self.feedback.distance
            self.yaw_ref = self.yaw
            self.enter("rise")
        elif c.phase == "failed":
            self.target_v = self.target_turn = 0.0
            if self.state == "crawl":
                self.enter("halt")

    def control(self):
        d = self.d
        self.control_yaw_rate = self.yaw_rate
        self.drive_assist()
        if self.state == "halt":
            self.apply_torque(np.zeros(6))
            return
        if self.state == "crawl":
            tau, _, self.ref = self.climb.command(self.feedback, d.time)
            self.apply_torque(tau)
            return
        self.sequence()
        t = d.time - self.start
        air = self.state in ("retract", "deploy")
        # Freeze the signed takeoff speed until the wheels have landed. Read
        # the current drive input again during recovery, including key release.
        driving = self.state in ("stand", "recover")
        demand = clip(self.target_v, self.speed_limit) if driving else self.jump_speed
        requested = clip(self.target_turn, MAX_TURN) if self.state == "stand" else 0.0
        if self.climb.active:
            demand = self.climb.speed()
            requested = 0.0
        onboard = self.state in ("stand", "rise")
        velocity = self.feedback.speed if onboard else self.speed
        travel = self.feedback.distance if onboard else self.distance
        # Turning at full speed and pivoting use different amounts of traction.
        # Slow the pivot before accelerating out of it and vice versa.
        requested = clip(
            requested, MAX_LATERAL / max(0.01, abs(velocity), abs(self.vref), abs(demand))
        )
        demand = clip(demand, MAX_LATERAL / max(0.01, abs(self.yaw_rate)))
        # Taper the last part of a fast spin-up to avoid overshooting the cap.
        turn_gain = 3.6 if abs(requested) > 7.5 else 7.0
        self.turn_ref += clip(turn_gain * (requested - self.turn_ref), TURN_ACCEL) * DT
        self.yaw_ref = wrap(self.yaw_ref + self.turn_ref * DT)
        self.vref += clip(7.0 * (demand - self.vref), DRIVE_ACCEL) * DT
        self.sref += self.vref * DT
        # Avoid integrating the acceleration lag into a reversal after braking.
        if abs(self.vref) > 0.0001 or abs(demand) > 0.0001:
            self.sref = travel
        err = (
            self.theta,
            self.dtheta,
            clip(travel - self.sref, 0.15),
            velocity - self.vref,
            self.pitch,
            self.pdot,
        )
        # State order and signs match the reduced rolling model in design.py.
        W, M = -self.gain() @ err
        W += self.spin_damping * self.vref / RADIUS
        if self.state == "extend":
            # Late takeoff: use wheel-ground reaction to reduce residual pitch
            # momentum. 0.054 kg m²/s is a lead target, not a flight constraint.
            mj.mj_subtreeVel(self.m, d)
            # Project the world angular momentum onto the lateral pitch axis.
            hx, hy, _ = d.subtree_angmom[1]
            H = -sin(self.yaw) * hx + cos(self.yaw) * hy
            W += 14.0 * (H - 0.054) * blend((self.L - 0.095) / 0.025)
        if air:
            W = 0.0
            M = -1.6 * self.theta - 0.12 * self.dtheta - 3 * self.pitch - 0.20 * self.pdot
        W = clip(W, 0.6)
        M = clip(M, 1.0)
        limit = 0.8 if self.state in ("stand", "prepare") else 2.0
        if self.state in ("recover", "rise"):
            limit = 2.0 - 1.2 * blend(t / 0.6)
        transfer = self.weight / G * velocity * self.yaw_rate * (self.L + RADIUS) / TRACK
        roll = clip(110 * self.roll + 5 * self.feedback.gyro[0] + transfer, 10.0)
        # Differential wheel torque. Preserve priority for common LQR effort.
        yaw = clip(
            0.52 * wrap(self.yaw - self.yaw_ref) + 0.115 * (self.yaw_rate - self.turn_ref),
            min(0.10, 0.6 - abs(W)),
        )
        # With less spring assist at high stance, each knee needs 0.886 Nm
        # just to hold 140 mm. Reserve some torque for the steering transient.
        knee_limit = limit
        if self.state in ("stand", "prepare"):
            # Reserve for lateral load transfer and differential wheel reaction.
            knee_limit += 0.45 * min(1.0, max(abs(self.turn_ref), abs(self.yaw_rate)) / 1.1)
            knee_limit += min(0.30, max(0.0, 8.0 * (self.ref - DEFAULT * 0.001)))
        tau = []
        for i, s in enumerate(SIGN):
            L, v, theta, rate, J = self.legs[i]
            sync = clip(7.0 * (theta - self.theta) + 0.25 * (rate - self.dtheta), 0.4)
            # Differential rolling force also tends to scissor the two legs.
            counter = 0.0 if air else s * yaw * (1.0 + L / RADIUS)
            moment = clip(M - sync - counter, limit)
            wheel = 0.0 if air else clip(W + s * yaw, 0.6)
            if self.climb.phase == "unload":
                wheel = clip(wheel, 0.35)
            F = 0.5 * self.weight * cos(theta) + 1400 * (self.ref - L) - 63 * v - s * roll
            spring = self.spr * (self.rest - s * self.feedback.q[1 + i * 3])
            if self.state == "extend":
                F = 65.0 - s * roll
            if air:
                F = 1600 * (self.ref - L) - 34 * v
            # VMC virtual work: dL/dk=J, d(alpha)/dk=-1/2.
            # Wheel reaction and the passive joint spring also act on the shin.
            knee = J * F - 0.5 * moment + 0.5 * wheel - spring
            cap = knee_limit
            if self.climb.phase == "unload" and L < 0.069 and v < -0.025:
                cap = 2.0
                knee = max(knee, (0.067 - L) * 300 - 2 * v)
            if self.state == "rise" and L < 0.067 and L + 0.01 * v < 0.063:
                cap = 2.0
                knee = max(knee, (0.067 - L) * 300 - 2 * v)
            tau.extend((-s * moment, s * clip(knee, cap), -s * wheel))
        if self.state == "rise" and t < HANDOFF:
            stance, weight, _ = self.climb.command(self.feedback, d.time)
            tau = (1 - weight) * np.asarray(stance) + weight * np.asarray(tau)
        self.apply_torque(tau)

    def apply_torque(self, tau):
        if not np.isfinite(tau).all():
            raise FloatingPointError("Invalid torque")
        self.last_ctrl[:] = tau
        self.d.ctrl[:] = tau

    def physics_step(self):
        mj.mj_step(self.m, self.d)
        if self.measure_work:
            power = self.d.actuator_force * self.d.actuator_velocity
            self.work_j += float(np.maximum(power, 0.).sum()) * self.m.opt.timestep

    def step(self):
        self.control()
        if self.measure_work:
            for _ in range(self.substeps):
                self.physics_step()
        else:
            mj.mj_step(self.m, self.d, nstep=self.substeps)
        mj.mj_forward(self.m, self.d)
        self.observe()
