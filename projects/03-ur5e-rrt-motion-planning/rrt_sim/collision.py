"""Is this arm configuration in collision?  Asked thousands of times per plan.

How: write the joint angles into a scratch MjData, run MuJoCo's position stage (kinematics +
collision detection, no dynamics) and look at the contact list. A contact counts when one side
is the robot (or the cube it carries) and the other side is an obstacle.

The planning model is built with `margin` on the obstacles, so MuJoCo already reports contacts
when a part is closer than the margin: every planned path keeps that clearance.
"""

from __future__ import annotations

from typing import Optional

import mujoco
import numpy as np

from .scene import OBSTACLES, Robot


class CollisionChecker:
    def __init__(self, model: mujoco.MjModel, robot: Robot):
        self.model, self.robot = model, robot
        self.data = mujoco.MjData(model)
        self.obstacles = {model.geom(n).id for n in OBSTACLES}
        robot_bodies = {b for b in range(model.nbody)
                        if model.body(b).name.startswith(("ur5e_", "gripper_"))}
        self.robot_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] in robot_bodies}
        self.cube_geom = model.geom("cube").id
        self.cube_qpos = model.joint("cube_joint").qposadr[0]
        self.carrying: Optional[np.ndarray] = None   # cube pose in the TCP frame while carried
        self.checks = 0

    # -------------------------------------------------------------- attached object
    def attach_cube(self, q: np.ndarray, cube_pos: np.ndarray) -> None:
        """From now on the cube moves with the gripper (remember where it sits in the TCP frame)."""
        self._kinematics(q)
        R = self.data.site_xmat[self.robot.tcp_site].reshape(3, 3)
        p = self.data.site_xpos[self.robot.tcp_site]
        self.carrying = R.T @ (np.asarray(cube_pos) - p)

    def detach_cube(self) -> None:
        self.carrying = None

    # -------------------------------------------------------------- queries
    def _kinematics(self, q: np.ndarray) -> None:
        self.data.qpos[self.robot.qpos_idx] = q
        mujoco.mj_kinematics(self.model, self.data)

    def in_collision(self, q: np.ndarray) -> bool:
        self.checks += 1
        d = self.data
        d.qpos[self.robot.qpos_idx] = q
        if self.carrying is not None:
            mujoco.mj_kinematics(self.model, d)
            R = d.site_xmat[self.robot.tcp_site].reshape(3, 3)
            d.qpos[self.cube_qpos:self.cube_qpos + 3] = d.site_xpos[self.robot.tcp_site] + R @ self.carrying
        else:
            d.qpos[self.cube_qpos:self.cube_qpos + 3] = (5.0, 5.0, 0.1)   # park it far away
        mujoco.mj_fwdPosition(self.model, d)
        moving = self.robot_geoms | ({self.cube_geom} if self.carrying is not None else set())
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            if (g1 in moving and g2 in self.obstacles) or (g2 in moving and g1 in self.obstacles):
                return True
        return False

    def edge_free(self, qa: np.ndarray, qb: np.ndarray, resolution: float = 0.03) -> bool:
        """Check the straight joint-space segment qa -> qb every `resolution` rad."""
        n = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / resolution)))
        return not any(self.in_collision(qa + (qb - qa) * k / n) for k in range(1, n + 1))

    def fraction_in_collision(self, path: np.ndarray, resolution: float = 0.03) -> float:
        """Share of a densely sampled path that is in collision (to judge a naive plan)."""
        samples = densify(path, resolution)
        return float(np.mean([self.in_collision(q) for q in samples]))


def densify(path: np.ndarray, resolution: float) -> np.ndarray:
    out = [path[0]]
    for qa, qb in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / resolution)))
        out += [qa + (qb - qa) * k / n for k in range(1, n + 1)]
    return np.array(out)
