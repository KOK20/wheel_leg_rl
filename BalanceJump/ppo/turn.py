"""Differential PPO steering. All features are odd under a left/right swap."""
import numpy as np
from .policy import Policy, ROOT

GAIN = np.array([.38,4,2,.55,10,2,4,1,1,1,2,2,1], np.float32)


class Steering(Policy):
    def __init__(self, weights=ROOT / 'turn.npz'):
        super().__init__(weights)
        self.gain = self.w['gain']
        self.input_gain = GAIN.copy()
        self.input_gain[[0,3]] *= self.w.get('sensitivity', 1.)

    def action(self, common, a, last, smoothed, cmd, gyro_z, heading=None, frame=None):
        x = np.empty(30, np.float32)
        x[:13] = a[14:] * self.input_gain
        x[13:26] = last[14:] * self.input_gain
        x[26:] = (np.clip((cmd - gyro_z)*.8, -2., 2.),
                  a[10]*gyro_z*.5, smoothed*gyro_z*.5, a[0]*cmd*.5)
        if heading is not None:
            x[29] = np.clip(40. * heading, -2., 2.)
        raw=self.net('turn', x)
        if frame is not None and 'phase.0.weight' in self.w:
            j=int(frame>=37)+int(frame>=77)+int(frame>=121)
            raw=raw+self.net('phase', x).reshape(4,3)[j]
        diff = self.gain * np.tanh(raw.astype(float))
        base = np.tanh(common.astype(float))
        return np.clip(np.concatenate([base+diff, base-diff]), -1., 1.)


NEUTRAL = -.03896
MAX_YAW = 9.


class Turning:
    """Select PPO differential actors using only commands, gyro and encoders."""
    def __init__(self):
        self.arc = Steering(ROOT / 'arena_turn.npz')
        self.fast_arc = Steering()
        self.spin = Steering(ROOT / 'pivot.npz')
        self.brake = Steering(ROOT / 'brake.npz')
        self.reset()

    def reset(self):
        self.active = False
        self.rapid = False
        self.braking = False
        self.pivot = False
        self.target = 0.
        self.quiet_ticks = 0
        self.velocity = NEUTRAL

    @property
    def actor(self):
        if not self.pivot:
            return self.fast_arc if self.rapid else self.arc
        return self.brake if self.braking else self.spin

    def commands(self, v, yaw, smoothed, sensors):
        gyro = float(sensors[5])
        rolling = (sensors[21] - sensors[18]) * .03555 / 2
        # Rate-limit the drive command while cornering or reversing at speed.
        # A full step from reverse to forward can otherwise look like an impact.
        if not self.active:
            if not yaw and abs(v - smoothed) <= 1.56:
                return v, yaw
            self.active = True
            self.velocity = smoothed
        # Latch the original arc actor on aggressive commands until steering settles.
        self.rapid |= bool(abs(yaw) > 2.4 or abs(v) > 1.15)

        self.braking = self.pivot and not yaw and abs(gyro) > 1.25
        if self.pivot and abs(v) > .10 and abs(gyro) > .8:
            self.braking = abs(gyro) > 1.25
            self.target = 0.
            self.velocity = NEUTRAL
            return NEUTRAL, 0.

        self.velocity += float(np.clip(v-self.velocity, -5/180, 5/180))
        settled = not yaw and abs(gyro) < .04 and abs(v-self.velocity) < .02
        self.quiet_ticks = self.quiet_ticks + 1 if settled else 0
        if self.quiet_ticks >= 90:
            self.reset()
            return v, 0.

        if abs(v) > .10 or abs(self.velocity) > .10:
            self.pivot = False
        elif not self.pivot:
            # Don't engage a pivot until the wheels have shed their forward speed.
            self.pivot = abs(smoothed) < .10 and abs(rolling) < .07 and abs(gyro) < 2.7

        limit = MAX_YAW
        if not self.pivot:
            # Shape the keyboard request to bound lateral acceleration in arcs.
            limit = min(2.4, 1.8 / max(.1, abs(v), abs(self.velocity), abs(smoothed)))
            limit = min(limit, np.clip(3.2 - 5*abs(rolling-self.velocity), .55, 2.4))
        self.target = float(np.clip(yaw, -limit, limit))
        return self.velocity, self.target
