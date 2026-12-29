"""LQR and PPO + PD on the same MuJoCo state."""

import mujoco as mj

from climb import Climb
from control import DT, MAX_TURN, Robot, clip
from loads import JointLoads
from poses import DEFAULT
from ppo.level import Level
from ppo.pd import JointServo, TargetPolicy
from ppo.turn import MAX_YAW
from ppo.policy import DT as PPO_DT

MODES = ("lqr", "ppo_pd")
NAMES = {"lqr": "LQR", "ppo_pd": "PPO + PD"}
PPO_TURN = MAX_YAW
# Measured zero-drive reference of the deployed PPO on this model. Only the
# keyboard's neutral position is trimmed, never an active speed request.
PPO_PD_NEUTRAL = -.044268


class DualRobot(Robot):
    def __init__(self, step_mm=0, controller="lqr", *, course=None):
        if controller not in MODES:
            raise ValueError(controller)
        self.controller = controller
        self.pending = None
        self.policy = Level()
        self.servo = None
        self.ppo_speed = 1.0
        self.fast = False
        super().__init__(step_mm, course=course)
        assert self.m.nsensordata == 28 and self.m.nu == 6

    @property
    def using_pd(self):
        return self.controller == "ppo_pd"

    @property
    def dt(self):
        return PPO_DT if self.using_pd else DT

    @property
    def hz(self):
        return round(1 / self.dt)

    @property
    def speed_limit(self):
        if self.using_pd:
            return 1.5 if self.fast else self.ppo_speed
        return super().speed_limit

    @property
    def turn_limit(self):
        if self.using_pd:
            return PPO_TURN if self.fast else 3.0
        return MAX_TURN

    def drive_command(self, direction):
        if self.using_pd and not direction:
            return PPO_PD_NEUTRAL
        return self.speed_limit * direction

    @property
    def manual(self):
        if self.using_pd:
            return (self.policy.jump_tick < 0 and self.policy.phase < 0 and not self.jump_requested
                    and (not self.policy.recovery or self.policy.recovery.age<0))
        return self.state == "stand" and not self.climb.active

    def _configure(self):
        self.substeps = round(self.dt / self.m.opt.timestep)
        assert abs(self.substeps * self.m.opt.timestep - self.dt) < 1e-12
        # Each graph always represents three seconds at the displayed controller rate.
        self.meter = JointLoads(self.m, self.dt)
        self.policy.reset()
        if self.using_pd and self.servo is None:
            self.servo = JointServo(self.m)
            self.reference_policy = TargetPolicy(self.policy, self.servo.ranges)
        if self.servo is not None:
            self.servo.reset()
        self.jump_requested = False
        self.impact = None
        self.approach = 0.
        self.fast = False
        self.pending = None

    def reset(self, pitch_deg=0.0, length=DEFAULT):
        if self.pending is not None:
            self.controller = self.pending
        self._configure()
        super().reset(pitch_deg, length)

    def request_controller(self, mode):
        """Repeating a request for the active mode cancels a queued handoff."""
        if mode not in MODES:
            raise ValueError(mode)
        self.pending = None if mode == self.controller else mode
        self._try_handoff()

    def _try_handoff(self):
        if self.pending is None:
            return
        # Finish any maneuver on the actor that initiated it. Only onboard
        # measurements are used for deciding when a handoff is settled.
        if (not self.manual or abs(self.pitch) > .12 or abs(self.roll) > .09
                or abs(self.pdot) > 1.1 or abs(self.rate) > .12 or abs(self.yaw_rate) > 1.65):
            return
        previous = self.meter.values.copy()
        self.controller = self.pending
        self._configure()
        self.climb = Climb(self.spr, self.rest)
        self.reason = ""
        self.peak = self.flight = self.last_flight = 0.
        self._takeoff = None
        self.contact_ok = 0
        self.yaw_ref = self.yaw
        self.turn_ref = self.yaw_rate
        self.sref = self.feedback.distance
        self.ref = self.L
        self.vref = clip(self.feedback.speed, self.speed_limit)
        self.policy.speed = self.vref
        # Neither pose nor time is changed. Hold the previous motor output until
        # the first full tick at the new frequency.
        self.meter.values[:] = previous

    def can_jump(self):
        if self.pending:
            return False
        if not self.using_pd:
            return super().can_jump()
        return (self.manual and not self.policy.jump_lock
                and abs(self.target_turn) < .005 and abs(self.yaw_rate) < .12
                and abs(self.pitch) < .13 and abs(self.roll) < .065)

    def jump(self):
        if not self.using_pd:
            return super().jump()
        if not self.can_jump():
            return False
        self.jump_requested = True
        self.peak = self.last_flight = 0.
        return True

    def set_leg_mm(self, target):
        if not self.using_pd:
            super().set_leg_mm(target)

    def control(self):
        if not self.using_pd:
            super().control()
            return
        p = self.policy
        # This is the sole policy boundary. No scene, contacts, world pose or LQR output.
        # Keep the triggering command consistent across the classifier and the
        # entire rolling/support sequence, even if W or Shift was released.
        if p.phase < 0:
            self.approach = clip(self.target_v, self.speed_limit)
        args = (self.d.sensordata, self.approach, clip(self.target_turn, PPO_TURN),
                self.jump_requested)
        self.servo.latch(self.reference_policy(*args), self.d.sensordata)
        u = self.servo.torque(self.d.sensordata, 0)
        self.jump_requested = False
        self.apply_torque(u)
        if p.mode == "DIRECT":
            prev, now = p.history[:2]
            self.impact = (float(prev[10] - now[10]), float(now[4] * 65))

    def step(self):
        if self.using_pd:
            self.control()
            # Keep the same references for all ten encoder updates. Avoid
            # an extra mj_forward here, which would change the next IMU sample.
            self.physics_step()
            for k in range(1, self.substeps):
                self.apply_torque(self.servo.torque(self.d.sensordata, k))
                self.physics_step()
            self.observe()
        else:
            super().step()
        self._try_handoff()
