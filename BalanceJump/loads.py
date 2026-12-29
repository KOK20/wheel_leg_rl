"""Measured joint loads in SI units. No feedback into the controller."""

import mujoco as mj
import numpy as np

from poses import RADIUS

SIDES = ("left", "right")
JOINTS = ("hip", "knee", "spin")
# Each row has two columns, left and right. A common +Y torque convention
# makes symmetric commands comparable even though the hinges are mirrored.
CHANNELS = (
    "hip_load_N",
    "hip_drive_Nm",
    "knee_load_N",
    "knee_drive_Nm",
    "knee_spring_Nm",
    "hub_load_N",
    "hub_drive_Nm",
    "rim_equiv_N",
    "ground_longitudinal_N",
    "ground_normal_N",
)
LOAD_ROWS = (0, 2, 5)
DRIVE_ROWS = (1, 3, 6)


class JointLoads:
    def __init__(self, model, dt):
        joints = np.array([[model.joint(f"{side}_{key}").id for side in SIDES] for key in JOINTS])
        self.dofs = model.jnt_dofadr[joints]
        self.bodies = model.jnt_bodyid[joints]
        self.sign = model.jnt_axis[joints, 1]
        if not np.allclose(np.abs(self.sign), 1.0):
            raise ValueError("The stance monitor expects the six local hinge axes along ±Y.")
        self.values = np.zeros((len(CHANNELS), 2))
        self.peak = np.zeros_like(self.values)
        self.sample_hz = round(1.0 / dt)
        self.history = np.zeros((round(3.0 / dt), 2, 3, 2))
        self.reset()

    def reset(self):
        self.values.fill(0)
        self.peak.fill(0)
        self.history.fill(0)
        self.index = 0
        self.count = 0

    def sample(self, m, d, traction, normal):
        # Populate the internal spatial wrenches at the same post-forward state
        # as the actuator outputs. Only the force part is needed for reaction N.
        mj.mj_rnePostConstraint(m, d)
        load = np.linalg.norm(d.cfrc_int[self.bodies, 3:], axis=2)
        self.values[list(LOAD_ROWS)] = load
        drive = d.qfrc_actuator[self.dofs] * self.sign
        self.values[list(DRIVE_ROWS)] = drive
        self.values[4] = d.qfrc_spring[self.dofs[1]] * self.sign[1]
        self.values[7] = drive[2] / RADIUS
        self.values[8] = traction
        self.values[9] = normal
        # t=0 is an unactuated reset, not a control sample.
        if d.time <= 0:
            return
        np.maximum(self.peak, np.abs(self.values), out=self.peak)
        self.history[self.index, 0] = load
        self.history[self.index, 1] = drive
        self.index = (self.index + 1) % len(self.history)
        self.count = min(self.count + 1, len(self.history))

    def curves(self, torque):
        if self.count < len(self.history):
            return self.history[: self.count, int(torque)]
        return np.roll(self.history[:, int(torque)], -self.index, axis=0)
