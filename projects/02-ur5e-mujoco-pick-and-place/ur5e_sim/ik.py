"""Numerical inverse kinematics with damped least squares (Levenberg-Marquardt).

Lab 1.2 of the workshop used an analytic IK library for the UR5e. Here we solve IK numerically
with the Jacobian MuJoCo gives us, which works for any arm:

    error e = [position error ; orientation error]           (6 numbers)
    dq      = J^T (J J^T + lambda^2 I)^-1 e                   (damped least squares step)
    q      <- q + alpha * dq,   repeated until |e| is tiny

The damping lambda keeps the step small near singularities (e.g. wrist straight up) instead of
letting the joints jump.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .scene import Robot


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    position_error: float
    rotation_error: float
    iterations: int


def orientation_error(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle, world frame) that turns R_current into R_target."""
    q_target, q_current = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q_target, R_target.flatten())
    mujoco.mju_mat2Quat(q_current, R_current.flatten())
    q_err = np.zeros(4)
    q_conj = np.zeros(4)
    mujoco.mju_negQuat(q_conj, q_current)
    mujoco.mju_mulQuat(q_err, q_target, q_conj)
    rotvec = np.zeros(3)
    mujoco.mju_quat2Vel(rotvec, q_err, 1.0)
    return rotvec


def solve_ik(model: mujoco.MjModel, robot: Robot, target_pos: np.ndarray, target_rot: np.ndarray,
             q_init: np.ndarray, *, max_iters: int = 200, tol_pos: float = 1e-4, tol_rot: float = 1e-3,
             damping: float = 0.05, step: float = 0.8) -> IKResult:
    """Find arm joints that put the TCP site at target_pos with orientation target_rot."""
    data = mujoco.MjData(model)        # scratch data: IK must not disturb the running simulation
    q = q_init.copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    lower = model.jnt_range[[model.dof_jntid[i] for i in robot.dof_idx], 0]
    upper = model.jnt_range[[model.dof_jntid[i] for i in robot.dof_idx], 1]

    for it in range(1, max_iters + 1):
        data.qpos[robot.qpos_idx] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        pos = data.site_xpos[robot.tcp_site]
        rot = data.site_xmat[robot.tcp_site].reshape(3, 3)
        e_pos = target_pos - pos
        e_rot = orientation_error(target_rot, rot)
        if np.linalg.norm(e_pos) < tol_pos and np.linalg.norm(e_rot) < tol_rot:
            return IKResult(q, True, float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot)), it)

        mujoco.mj_jacSite(model, data, jacp, jacr, robot.tcp_site)
        J = np.vstack([jacp[:, robot.dof_idx], jacr[:, robot.dof_idx]])   # 6 x 6
        e = np.concatenate([e_pos, e_rot])
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
        q = np.clip(q + step * dq, lower, upper)

    return IKResult(q, False, float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot)), max_iters)


def top_down_rotation(yaw: float = 0.0) -> np.ndarray:
    """Gripper pointing straight down (TCP z-axis = -world z), rotated by `yaw` about world z."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    down = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
    return Rz @ down
