"""Six-state sampled-data LQR, recomputed from the local MJCF.

Design only. Neither the solver nor a firmware checkout is needed for replay.
"""

import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import mujoco as mj
import numpy as np
from scipy.linalg import expm, solve_discrete_are

from poses import PRESETS, RADIUS, pose

ROOT = Path(__file__).resolve().parent
DT = 1 / 300


def plant(m, length):
    # Rigid sagittal rolling constraint at frozen common leg length.
    # Coordinates: world leg angle (wheel ahead positive), hip X, nose-down pitch.
    d = mj.MjData(m)
    d.qpos[:] = pose(np.clip(length * 1000, PRESETS[0], PRESETS[2]))
    mj.mj_forward(m, d)
    M = np.empty((m.nv, m.nv))
    mj.mj_fullM(m, d, M)
    T = np.zeros((m.nv, 3))
    T[0, 1] = T[4, 2] = 1.0
    for i, s in [(6, 1), (9, -1)]:
        T[i] = [-s, 0, -s]
        T[i + 2] = [-s * (1 + length / RADIUS), -s / RADIUS, 0]
    H = T.T @ M @ T
    D = T.T @ (m.dof_damping[:, None] * T)
    G = np.diag([-m.opt.gravity[2] * m.body_mass.sum() * length, 0.0, 0.0])
    # Per-side positive wheel torque and VMC angular moment, including reaction.
    U = 2 * np.array([[1 + length / RADIUS, 1], [1 / RADIUS, 0], [0, 1]])
    A = np.zeros((6, 6))
    B = np.zeros((6, 2))
    A[::2, 1::2] = np.eye(3)
    A[1::2, ::2] = np.linalg.solve(H, G)
    A[1::2, 1::2] = np.linalg.solve(H, -D)
    B[1::2] = np.linalg.solve(H, U)
    zoh = expm(DT * np.block([[A, B], [np.zeros((2, 8))]]))
    return zoh[:6, :6], zoh[:6, 6:]


def synthesize():
    m = mj.MjModel.from_xml_path(str(ROOT / "scene.xml"))
    lengths = np.linspace(PRESETS[0], PRESETS[2], 25) * 0.001
    C = np.eye(6)
    C[0, 4] = C[1, 5] = 1
    Q = C.T @ np.diag([8.0, 15.0, 2400.0, 350.0, 30000.0, 120.0]) @ C
    gains = []
    for i, L in enumerate(lengths):
        A, B = plant(m, L)
        R = np.diag([1000.0, 60.0 + i])
        P = solve_discrete_are(A, B, Q, R)
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        gains.append(K)
    poles = []
    for i, L in enumerate(np.linspace(*lengths[[0, -1]], 241)):
        j = min(23, i // 10)
        K = gains[j] + (i * 0.1 - j) * (gains[j + 1] - gains[j])
        A, B = plant(m, L)
        poles.append(max(abs(np.linalg.eigvals(A - B @ K))))
    assert max(poles) < 1
    print("max scheduled spectral radius", max(poles))
    print("mid-range K", gains[12])
    np.savetxt(
        ROOT / "gains.csv",
        np.column_stack([lengths, np.array(gains).reshape(-1, 12)]),
        delimiter=",",
        fmt="%.14g",
        header="L_m,w_theta,w_rate,w_x,w_v,w_pitch,w_pitchrate,m_theta,m_rate,m_x,m_v,m_pitch,m_pitchrate",
    )


if __name__ == "__main__":
    synthesize()
