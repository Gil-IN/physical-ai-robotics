"""Turns a symbolic task ("stack red, green, blue") into a smooth joint trajectory.

Three layers, mirroring the workshop's Reason -> Plan -> Act structure:
  1. task level   : which cube goes where, in which order          (make_stack_plan)
  2. motion level : Cartesian waypoints -> IK -> joint trajectory  (Planner.plan)
  3. control      : MuJoCo's position servos track the trajectory  (run_pick_place.py)

Every segment uses a minimum-jerk time profile s(t) = 10t^3 - 15t^4 + 6t^5, which starts and
ends with zero velocity and zero acceleration, so the arm never jerks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import mujoco
import numpy as np

from .ik import solve_ik, top_down_rotation
from .scene import CUBE_HALF, TABLE_TOP_Z, TARGET_XY, Robot

GRIP_OPEN, GRIP_CLOSED = 0.0, 255.0
APPROACH_HEIGHT = 0.14     # hover this far above a grasp/place point [m]


def min_jerk(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5


@dataclass
class Waypoint:
    pos: np.ndarray                    # TCP position (world) [m]
    yaw: float = 0.0                   # gripper rotation about world z [rad]
    duration: float = 1.5              # time to get here from the previous waypoint [s]
    gripper: float = GRIP_OPEN         # gripper command while moving here
    label: str = ""
    cartesian: bool = True             # straight line in space (True) or in joint space (False)


@dataclass
class Trajectory:
    t: np.ndarray                      # (N,) time stamps
    q: np.ndarray                      # (N, 6) arm joint targets
    grip: np.ndarray                   # (N,) gripper commands
    labels: List[Tuple[float, str]] = field(default_factory=list)  # (start time, label)
    ik_failures: int = 0

    def sample(self, time: float) -> Tuple[np.ndarray, float]:
        i = int(np.searchsorted(self.t, time, side="right") - 1)
        i = max(0, min(i, len(self.t) - 2))
        a = (time - self.t[i]) / max(self.t[i + 1] - self.t[i], 1e-9)
        a = min(max(a, 0.0), 1.0)
        return (1 - a) * self.q[i] + a * self.q[i + 1], self.grip[i]


def make_stack_plan(cube_positions: dict, order: List[str]) -> List[Waypoint]:
    """Pick each cube in `order` and stack it on the target spot, the first one at the bottom."""
    wps: List[Waypoint] = []
    tx, ty = TARGET_XY
    up = np.array([0, 0, APPROACH_HEIGHT])
    for level, name in enumerate(order):
        cube = np.array(cube_positions[name], dtype=float)
        grasp = np.array([cube[0], cube[1], cube[2] + 0.004])
        place = np.array([tx, ty, TABLE_TOP_Z + CUBE_HALF * (2 * level + 1) + 0.006])
        wps += [
            Waypoint(grasp + up, duration=2.0, gripper=GRIP_OPEN, label=f"move above {name}", cartesian=False),
            Waypoint(grasp, duration=1.2, gripper=GRIP_OPEN, label=f"descend to {name}"),
            Waypoint(grasp, duration=0.8, gripper=GRIP_CLOSED, label=f"grasp {name}"),
            Waypoint(grasp + up, duration=1.2, gripper=GRIP_CLOSED, label=f"lift {name}"),
            Waypoint(place + up, duration=2.0, gripper=GRIP_CLOSED, label="carry to tower", cartesian=False),
            Waypoint(place, duration=1.3, gripper=GRIP_CLOSED, label=f"place {name}"),
            Waypoint(place, duration=0.7, gripper=GRIP_OPEN, label=f"release {name}"),
            Waypoint(place + up, duration=1.0, gripper=GRIP_OPEN, label="retreat"),
        ]
    return wps


class Planner:
    def __init__(self, model: mujoco.MjModel, robot: Robot, dt: float = 0.02,
                 max_joint_speed: float = 1.0):
        self.model, self.robot, self.dt = model, robot, dt
        self.max_joint_speed = max_joint_speed   # [rad/s], the real UR5e allows ~3.1

    def _tcp_pose(self, q: np.ndarray) -> np.ndarray:
        data = mujoco.MjData(self.model)
        data.qpos[self.robot.qpos_idx] = q
        mujoco.mj_kinematics(self.model, data)
        return data.site_xpos[self.robot.tcp_site].copy()

    def plan(self, q_start: np.ndarray, waypoints: List[Waypoint], start_yaw: Optional[float] = None) -> Trajectory:
        ts, qs, gs, labels = [0.0], [q_start.copy()], [waypoints[0].gripper], []
        q = q_start.copy()
        pos = self._tcp_pose(q)
        yaw = 0.0 if start_yaw is None else start_yaw
        t = 0.0
        failures = 0
        for wp in waypoints:
            labels.append((t, wp.label))
            n = max(1, int(round(wp.duration / self.dt)))
            if wp.cartesian:
                # straight line: interpolate the pose, solve IK at every step (warm-started)
                for k in range(1, n + 1):
                    s = min_jerk(k / n)
                    p = (1 - s) * pos + s * wp.pos
                    y = (1 - s) * yaw + s * wp.yaw
                    res = solve_ik(self.model, self.robot, p, top_down_rotation(y), q)
                    failures += int(not res.success)
                    q = res.q
                    t += self.dt
                    ts.append(t); qs.append(q.copy()); gs.append(wp.gripper)
            else:
                # free-space move: solve IK once at the goal, interpolate in joint space
                res = solve_ik(self.model, self.robot, wp.pos, top_down_rotation(wp.yaw), q, max_iters=400)
                failures += int(not res.success)
                q0, q1 = q.copy(), res.q
                # A min-jerk move peaks at 1.875x its average speed: stretch the segment so that no
                # joint has to go faster than max_joint_speed (otherwise the servos lag behind).
                needed = 1.875 * float(np.max(np.abs(q1 - q0))) / self.max_joint_speed
                n = max(n, int(np.ceil(needed / self.dt)))
                for k in range(1, n + 1):
                    s = min_jerk(k / n)
                    t += self.dt
                    ts.append(t); qs.append((1 - s) * q0 + s * q1); gs.append(wp.gripper)
                q = q1
            pos, yaw = wp.pos.copy(), wp.yaw
        return Trajectory(np.array(ts), np.array(qs), np.array(gs), labels, failures)
