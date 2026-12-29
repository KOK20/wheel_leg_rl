"""Inverse kinematics for a pair of sagittal two-link legs."""

from math import atan2, sqrt

import numpy as np

# Dimensions in metres, effective length presets in millimetres.
UPPER = LOWER = 0.1002
RADIUS, TIRE_WIDTH = 0.03555, 0.0191
BODY_WIDTH, THIGH_RADIUS = 0.1309, 0.011
SHIN_RADIUS = 0.0065
SPIN_DY = TIRE_WIDTH / 2 + SHIN_RADIUS - 0.0005
HIP_Y = KNEE_Y = BODY_WIDTH / 2 + THIGH_RADIUS
TRACK = 2 * (HIP_Y + SPIN_DY)
DEFAULT = 100.0
PRESETS = (61.9, DEFAULT, 141.5)


def angles(mm):
    length = mm * 0.001
    drop = (length**2 + UPPER**2 - LOWER**2) / (2 * length)
    reach = sqrt(UPPER**2 - drop**2)
    upper = atan2(drop, -reach)
    lower = atan2(length - drop, reach)
    return upper, lower - upper, lower


def pose(mm):
    if not PRESETS[0] <= mm <= PRESETS[-1]:
        raise ValueError("Outside the viewing range")
    h, k, w = np.subtract(angles(mm), angles(DEFAULT))
    return np.array([0, 0, mm * 0.001 + RADIUS, 1, 0, 0, 0, h, k, w, -h, -k, -w])


def centers(model, data):
    left = data.xanchor[model.joint("left_hip").id].copy()
    right = data.xanchor[model.joint("right_hip").id].copy()
    com = data.subtree_com[model.body("trunk").id].copy()
    return (left + right) / 2, com, left, right
