"""Straight-line PPO actors, using only IMU, motor features and command history."""
from math import atan2, pi
import numpy as np
from .policy import ROOT, Policy
from .turn import Steering


class Straight:
    def __init__(self):
        self.heading = Steering(ROOT/'heading.npz')
        self.contact = Steering(ROOT/'contact.npz')
        self.roll = Policy(ROOT/'roller.npz')
        self.drop = Policy(ROOT/'descent.npz')
        self.reset()

    def reset(self):
        self.origin = None
        self.free = 0
        self.timer = -1

    @property
    def ready(self):
        return self.origin is not None

    def observe(self, sensors, allow_drop):
        w,x,y,z = sensors[6:10]
        yaw = atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        if self.origin is None:
            self.origin = yaw
        self.error = (yaw-self.origin+pi)%(2*pi)-pi
        self.free = self.free+1 if allow_drop and sensors[2]<2. else 0
        if not allow_drop:
            self.timer = -1
        elif self.free >= 2 and self.timer < 0:
            self.timer = 0

    def impact(self, common, a, last, smooth, sensors, mode, frame, fast):
        # Retain the shared obstacle policy. Only update its differential
        # references and short transition residuals at 180 Hz.
        u = self.contact.action(common, a, last, smooth, 0., sensors[5], self.error)
        if mode=='ROLL' and not fast and self.roll is not None:
            u = self.correct(u, self.roll, a, last, frame / 50., sensors, .48)
        return u

    @staticmethod
    def correct(u, actor, now, prev, phase, sensors, gain):
        inp = np.empty(30, np.float32)
        inp[:14], inp[14:28] = now[:14], prev[:14]
        inp[28:] = phase, sensors[2]/10.
        correction = gain*np.tanh(actor.net('turn', inp))
        return np.clip(u + np.tile(correction,2), -1., 1.)

    def action(self, common, a, last, smooth, sensors, f, b):
        u = self.heading.action(common, a, last, smooth, 0., sensors[5], self.error)
        if self.timer >= 0:
            u = self.correct(u, self.drop, f, b, self.timer/60., sensors, .65)
            self.timer += 1
            if self.timer >= 60:
                self.timer = -1
        return u