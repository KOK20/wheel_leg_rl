"""Motor/IMU-only obstacle reaction. This module has no simulator interface."""

from feedback import Feedback
from poses import RADIUS

LEG_RATE = 0.04
DRIVE_ACCEL = 1.8
LONG, SHORT = 0.132, 0.070
SWEEP_ANGLE = 1.59
TUCK_ANGLE = 1.48

PLACE_TIME, PUSH_START, PUSH_RAMP = 0.270, 0.110, 0.064
PUSH_TORQUE, TRANSFER, FORWARD, ASSIST = 0.45, 0.160, 0.085, 5
HANDOFF, FOLD_TIME = 0.173, 0.20
EPS = 1e-9
# Approximate encoder change per Nm at 300 Hz, R * dt / (wheel inertia + armature).
BRAKE_GAIN = 1.9


def ramp(t):
    s = max(0.0, min(1.0, t))
    return s**3 * (10 + s * (-15 + 6 * s))


class ImpactDetector:
    """Require correlated wheel deceleration, motor effort and inertial shock."""

    def __init__(self):
        self.last = None
        self.loss = self.shock = 0.0
        self.approach_speed = 0.0

    def update(self, f: Feedback):
        prev = self.last
        self.last = f
        if prev is None:
            return False
        # Leg swing also moves the axles. Schedule damping on the filtered
        # chassis estimate immediately before impact, not raw wheel motion.
        self.approach_speed = prev.speed
        # A deliberate braking command also slows an encoder. Discount the
        # speed change it can generate on the motor's own reflected inertia.
        candidates = []
        for side, s in enumerate((1, -1)):
            drop = prev.wheels[side] - f.wheels[side]
            drive = -s * f.tau[3 * side + 2]
            candidates.append(drop + min(0.0, drive) * BRAKE_GAIN)
        self.loss = max(candidates)
        # On oblique hits the IMU impulse may lead encoder slowdown by one tick.
        self.shock = -f.ax
        rotating = max(prev.wheels) > 0.12
        kick = max(abs(f.pdot - prev.pdot), abs(f.gyro[2] - prev.gyro[2]))
        # At low forward speed the first wheel can receive only a weak shock.
        if (
            self.approach_speed < 0.70
            and self.loss > 0.15
            and abs(candidates[0] - candidates[1]) > 0.15
            and kick > 0.12
        ):
            self.shock = max(self.shock, -prev.ax)
            return rotating and self.shock > 3.0
        return rotating and self.loss > 0.045 and self.shock > 4 and kick > 0.05


class Climb:
    def __init__(self, spring, rest):
        self.spring, self.rest = spring, rest
        self.phase = "idle"
        self.since = self.hit_time = 0.0
        self.events = []
        self.reason = ""
        self.detector = ImpactDetector()
        self.stopped = 0
        self.planted = [0, 0]
        self.loaded = False
        self.rate_peak = 0.0

    @property
    def active(self):
        return self.phase not in ("idle", "failed", "done")

    def enter(self, t, phase):
        self.phase = phase
        self.since = t
        self.events.append((t, phase))

    def start(self, t, stance, f):
        self.hit_time = t
        self.saved_length = stance
        self.loss, self.shock = self.detector.loss, self.detector.shock
        self.detector.last = None
        self.events.clear()
        self.stopped = 0
        self.planted = [0, 0]
        self.loaded = False
        # A low housing can meet the riser before a tyre. Both hip encoders
        # move forward instead of registering the usual rearward wheel kick.
        if f.L < 0.074 and max(f.dq[0], -f.dq[3]) < 0:
            self.enter(t, "unload")
        else:
            self.brace(t, f)

    def brace(self, t, f):
        self.strike = t
        self.detector.last = None
        self.fast = self.phase in ("idle", "done") and self.detector.approach_speed > 1.32
        self.entry_length = f.L
        self.entry_angle = -f.legs[0][2] * 0.5 - f.legs[1][2] * 0.5 - f.pitch
        self.rate_peak = 0.0
        self.enter(t, "brace")

    def fail(self, t, reason):
        self.reason = reason
        self.enter(t, "failed")

    def update(self, f: Feedback, t, state, forward):
        elapsed = t - self.since
        if abs(f.pitch) > 1.2 or abs(f.roll) > 0.30:
            self.fail(t, "Tilt limit exceeded")
            return
        if self.phase == "unload":
            if 0.021 < elapsed < 0.035 and f.speed > 0.42:
                self.brace(t, f)
            elif elapsed > 0.66 and abs(f.pitch) < 0.045 and abs(f.L - 0.086) < 0.003:
                self.enter(t, "return")
            elif elapsed > 1.6:
                self.fail(t, "Failed to unload")
        elif self.phase == "return":
            if self.detector.update(f):
                self.brace(t, f)
            elif elapsed > 2.25:
                self.fail(t, "Rim impact not confirmed")
        elif self.phase == "brace":
            # The nose contacts a support after pitching forward. Look for
            # either a vertical impulse or the end of the pitch-rate surge.
            self.rate_peak = max(self.rate_peak, f.pdot)
            if elapsed > 0.018 and f.pitch > 0.018 and (f.az > 12 or self.rate_peak - f.pdot > 0.4):
                self.enter(t, "sweep")
            elif elapsed > 0.32:
                self.fail(t, "Forward lean not confirmed")
        elif self.phase == "sweep":
            if (
                t - self.strike + EPS >= 0.96
                and abs(f.pitch) < 0.04
                and abs(f.pdot) < 0.35
                and max(a[2] for a in f.legs) < -1.5
                and 6 < f.az < 14
            ):
                self.enter(t, "fold")
            elif elapsed > 1.3:
                self.fail(t, "Wheel lift timeout")
        elif self.phase == "fold":
            if elapsed + EPS >= FOLD_TIME and f.L < 0.078 and abs(f.pitch) < 0.05:
                self.enter(t, "place")
            elif elapsed > 0.4:
                self.fail(t, "Leg fold timeout")
        elif self.phase == "place":
            for i, s in enumerate((1, -1)):
                # Opposing hip effort while returning the feet under the trunk.
                self.planted[i] = self.planted[i] + 1 if -s * f.tau[3 * i] > 0.60 else 0
            if min(self.planted) >= 3 and f.az > 6:
                self.loaded = True
            if elapsed + EPS >= TRANSFER and self.loaded and f.pitch > 0.15 and f.pdot > 0:
                self.place_time = elapsed
                self.enter(t, "rise")
            elif elapsed > 0.26:
                self.fail(t, "Touchdown not confirmed")
        elif self.phase == "rise":
            if state == "stand" and abs(f.pitch) < 0.06 and abs(f.pdot) < 0.6:
                self.enter(t, "done" if forward > 0 else "brake")
        elif self.phase == "brake":
            ok = (
                abs(f.speed) < 0.01 and abs(f.pitch) < 0.02 and abs(f.L - self.saved_length) < 0.001
            )
            self.stopped = self.stopped + 1 if ok else 0
            if self.stopped >= 90 or (forward > 0):
                self.enter(t, "done")
        if t - self.hit_time > 6 and self.active:
            self.fail(t, "Stabilization timeout")

    def speed(self):
        if self.phase == "unload":
            return -0.18
        if self.phase == "return":
            return 0.74
        return 0.10 if self.phase == "rise" else 0.0

    def command(self, f: Feedback, now):
        t = now - self.strike
        elapsed = now - self.since
        # Absorb the impact by tracking the initial joint configuration,
        # counteracting pitch rate and gradually transferring load to the box.
        lead = 0.98 * self.entry_angle * (1 - ramp((t - 0.044) / 0.08))
        angle = min(SWEEP_ANGLE, 0.156 + 1.925 * t + lead) + 0.665 * f.pitch + 0.019 * f.pdot
        # Preserve measured length on the first tick, then absorb and extend.
        length = 0.089 + (self.entry_length - 0.089) * (1 - ramp(t / 0.13))
        length += (LONG - 0.089) * ramp((t - 0.056) / 0.44)
        # A fast wheel strike needs earlier rearward swing and more damping.
        # This branch only runs once the encoder and IMU agree on an impact.
        if self.fast:
            lead = (0.67 * self.entry_angle + 0.114 * ramp(t / 0.139)) * (
                1 - ramp((t - 0.139) / 0.179)
            )
            angle = min(SWEEP_ANGLE, 0.174 + 2.113 * t + lead) + 0.578 * f.pitch + 0.036 * f.pdot
            length = 0.0824 + (self.entry_length - 0.0824) * (1 - ramp(t / 0.076))
            length += (LONG - 0.0824) * ramp((t - 0.154) / 0.373)
        stiffness, drag = (23.28, 0.341) if self.fast else (19.7, 0.376)
        push_at, cap, spin_target = (0.064, 0.343, 12.235) if self.fast else (0.145, 0.29, 7.84)
        weight = assist = push = 0.0
        if self.phase == "fold":
            part = ramp(elapsed / FOLD_TIME)
            angle = SWEEP_ANGLE + (TUCK_ANGLE - SWEEP_ANGLE) * part
            length = LONG + (SHORT - LONG) * part
        if self.phase in ("place", "rise"):
            length = SHORT
            if self.phase == "rise":
                weight = ramp(elapsed / HANDOFF)
                elapsed += self.place_time
            angle = TUCK_ANGLE - (TUCK_ANGLE + FORWARD) * ramp(elapsed / PLACE_TIME)
            assist = ASSIST * ramp(elapsed / 0.04)
            if self.loaded:
                push = PUSH_TORQUE * ramp((elapsed - PUSH_START) / PUSH_RAMP)
        tau = []
        for i, s in enumerate((1, -1)):
            L, rate, theta, dtheta, J = f.legs[i]
            gains = (stiffness, drag) if self.phase in ("brace", "sweep") else (18.0, 0.32)
            hip = max(
                -2.0, min(2.0, gains[0] * (angle + theta + f.pitch) + gains[1] * (dtheta + f.pdot))
            )
            wheel = push
            if self.phase in ("sweep", "brace") and push_at <= t + EPS < 0.56:
                wheel = min(cap, max(0.0, 0.04 * (spin_target - f.wheels[i] / RADIUS)))
            force = 7 + assist + 3200 * (length - L) - 36 * rate
            spring = self.spring * (self.rest - s * f.q[1 + 3 * i])
            knee = J * force + 0.5 * (hip + wheel) - spring
            if self.phase == "brace" and L < 0.068 and rate < -0.02:
                # Reserve compression travel when only one wheel takes the impact.
                knee = max(knee, min(2.0, (0.068 - L) * 290 - 3 * rate))
            tau.extend((s * hip, s * max(-2.0, min(2.0, knee)), -s * wheel))
        return tau, weight, length
