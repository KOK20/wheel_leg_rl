"""Reference policy (180 Hz) and encoder servo (1800 Hz). SI units throughout."""
from dataclasses import dataclass

import numpy as np
from .policy import Policy, ROOT

LEG = np.array([0, 1, 3, 4])
WHEEL = np.array([2, 5])
# Local positive hinge directions are mirrored across the body.
LEG_SIGN = np.array([1., 1., -1., -1.])
WHEEL_SIGN = np.array([-1., 1.])
WHEEL_RADIUS = .03555
MAX_RATE = 480.  # Numerical guard for the simulated wheel, not a hardware rating.


@dataclass(frozen=True)
class References:
    angles: np.ndarray     # left hip, left knee, right hip, right knee [rad]
    spin: np.ndarray       # left and right spin rates in local axes [rad/s]
    jumping: bool
    rolling_impact: bool = False
    follow_motion: bool = False


class TargetPolicy:
    """Reuse the PPO feature networks in a relative joint target action space."""
    def __init__(self, motion, ranges, weights=ROOT/'pd_jump.npz', rolling=ROOT/'pd_roll.npz'):
        self.motion = motion
        self.ranges = np.asarray(ranges)[LEG].copy()
        self.jump = Policy(weights) if weights is not None else None
        self.rolling = Policy(rolling) if rolling is not None else None
        self.fast_rim = 8.

    def __call__(self, sensors, speed, yaw, jump):
        policy = self.motion
        last = policy.last
        a = policy.action(sensors, speed, yaw, jump)
        jumping = policy.mode == 'JUMP'
        rolling = policy.mode == 'ROLL' and policy.fast and speed > policy.fast_threshold
        if jumping and self.jump is not None:
            # The residual is learned in closed loop with the servo, shared by
            # both sides. The previous PPO output is a dimensionless feature.
            obs = np.empty(48, np.float32)
            obs[:44] = policy.jump_actor.features
            obs[44] = policy.jump_frame / 121.
            obs[45:] = .5 * (a[:3]+a[3:])
            correction = .70 * np.tanh(self.jump.net('adapt', obs))
            a[:3] += correction
            a[3:] += correction
        elif rolling and self.rolling is not None:
            obs = np.zeros(48, np.float32)
            obs[:14] = policy.last[:14]
            obs[14:28] = last[:14]
            obs[44] = policy.roll_frame/53.
            obs[45:] = .5 * (a[:3]+a[3:])
            correction = 1.40 * np.tanh(self.rolling.net('adapt', obs))
            a[:3] += correction
            a[3:] += correction

        # The reference is latched once here, never recomputed from the servo's
        # live position. The action ranges are independent of Kp and Kd.
        delta = np.clip((.163 if jumping else .205)*a[LEG], -.32, .32)
        angles = np.clip(sensors[10:16][LEG] + LEG_SIGN*delta,
                         self.ranges[:,0], self.ranges[:,1])
        current = sensors[16:22][WHEEL]
        delta_w = WHEEL_SIGN * np.clip(75.*a[WHEEL], -115., 115.)
        bound = self.fast_rim if rolling and self.rolling is not None else policy.rim_bound()
        if bound is not None:
            atten = np.clip((bound - abs(current)*WHEEL_RADIUS)/2., 0., 1.)
            delta_w *= np.where(current*delta_w > 0., atten, 1.)
        spin = np.clip(current+delta_w, -MAX_RATE, MAX_RATE)
        boost = rolling and speed > 1.2 and policy.score < -170. and policy.roll_frame < 12
        follow = policy.mode == 'ROLL' and not (policy.fast or policy.slow)
        return References(angles, spin, jumping, boost, follow)


class JointServo:
    """PD on held leg positions and on continuously rolling wheel references."""
    def __init__(self, model):
        for j, side in enumerate(('left','right')):
            for i, part in enumerate(('hip','knee','spin')):
                name = side+'_'+part
                idx = 3*j+i
                if (model.actuator(name+'_motor').id != idx or
                        model.sensor(name+'_jointpos').adr[0] != 10+idx or
                        model.sensor(name+'_jointvel').adr[0] != 16+idx or
                        model.actuator_trnid[idx,0] != model.joint(name).id):
                    raise ValueError('PD channel mapping mismatch: '+name)
        self.ranges = model.jnt_range[model.actuator_trnid[:,0]].copy()
        self.limits = model.actuator_ctrlrange.copy()
        self.dt = float(model.opt.timestep)
        self.q = np.zeros(6)
        self.dq = np.zeros(6)
        self.kp = np.array([10., 10., .015]*2)
        self.kd = np.array([.03, .03, .008]*2)
        self.reset()

    def reset(self):
        self.target = None
        self.q.fill(0.)
        self.dq.fill(0.)

    def latch(self, ref, sensors):
        if (not np.isfinite(ref.angles).all() or not np.isfinite(ref.spin).all()
                or (abs(ref.spin)>MAX_RATE).any()
                or (ref.angles<self.ranges[LEG,0]).any()
                or (ref.angles>self.ranges[LEG,1]).any()):
            raise ValueError("Invalid PD target")
        self.target = ref
        self.kp[LEG] = 18. if ref.jumping else 10.
        self.kd[LEG] = .008 if ref.jumping else .03
        if ref.rolling_impact:
            # First 12 policy frames after selecting fast roll-over.
            self.kp[LEG] = (20., 23., 20., 23.)
            self.kd[LEG] = (.008, .02, .008, .02)
        self.q[LEG] = ref.angles
        self.dq[LEG] = 0.
        if ref.follow_motion:
            # Keep the measured motion for one decision interval during an
            # ordinary roll-over. Clip the trajectory at the travel stops.
            rate = sensors[16:22][LEG]
            bound = (self.ranges[LEG] - ref.angles[:, None]) * 180.
            self.dq[LEG] = np.clip(rate, bound[:,0], bound[:,1])
        self.q[WHEEL] = sensors[10:16][WHEEL]
        self.dq[WHEEL] = ref.spin

    def torque(self, sensors, substep):
        if self.target is None:
            raise RuntimeError("Missing joint references")
        # Wheel angle is local to the policy interval, so turns cannot wind up
        # an absolute wheel angle error.
        error = self.q + self.dq*(substep*self.dt) - sensors[10:16]
        effort = self.kp*error + self.kd*(self.dq-sensors[16:22])
        if not np.isfinite(effort).all():
            raise FloatingPointError('Nonfinite servo input')
        return np.clip(effort, self.limits[:,0], self.limits[:,1])
