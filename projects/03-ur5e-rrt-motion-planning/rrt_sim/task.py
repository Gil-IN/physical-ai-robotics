"""The full task as a list of segments, and turning segments into one timed joint trajectory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import mujoco
import numpy as np

from ur5e_sim.ik import solve_ik, top_down_rotation
from ur5e_sim.planner import GRIP_CLOSED, GRIP_OPEN, min_jerk

from .collision import CollisionChecker
from .rrt_connect import PlanResult, RRTConnect, path_length, shortcut
from .scene import CUBE_GOAL, CUBE_HALF, CUBE_START, HOME_Q, TABLE_TOP_Z, Robot

HOVER = 0.14     # height of the approach point above the grasp point [m]


@dataclass
class Trajectory:
    t: List[float] = field(default_factory=lambda: [0.0])
    q: List[np.ndarray] = field(default_factory=list)
    grip: List[float] = field(default_factory=list)
    labels: List[Tuple[float, str]] = field(default_factory=list)
    plans: List[Tuple[str, PlanResult, np.ndarray]] = field(default_factory=list)  # (name, raw result, smoothed)

    def append(self, q: np.ndarray, grip: float, dt: float) -> None:
        self.t.append(self.t[-1] + dt)
        self.q.append(q.copy())
        self.grip.append(grip)

    def sample(self, time: float) -> Tuple[np.ndarray, float]:
        t = np.asarray(self.t)
        i = int(np.clip(np.searchsorted(t, time, side="right") - 1, 0, len(t) - 2))
        a = float(np.clip((time - t[i]) / (t[i + 1] - t[i]), 0, 1))
        return (1 - a) * self.q[i] + a * self.q[i + 1], self.grip[i]


def timed_path(path: np.ndarray, max_joint_speed: float, dt: float) -> List[np.ndarray]:
    """Move along a piecewise-linear joint path with ONE minimum-jerk profile over its length."""
    seg = np.max(np.abs(np.diff(path, axis=0)), axis=1)          # max-norm length per segment
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-9:
        return [path[-1]]
    duration = max(0.5, 1.875 * total / max_joint_speed)         # peak speed = 1.875 x average
    n = int(np.ceil(duration / dt))
    out = []
    for k in range(1, n + 1):
        s = min_jerk(k / n) * total
        i = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1))
        a = 0.0 if seg[i] < 1e-12 else (s - cum[i]) / seg[i]
        out.append(path[i] + a * (path[i + 1] - path[i]))
    return out


class TaskPlanner:
    def __init__(self, plan_model: mujoco.MjModel, robot: Robot, *, method: str = "rrt",
                 seed: int = 0, dt: float = 0.02, max_joint_speed: float = 1.0):
        self.model, self.robot, self.method = plan_model, robot, method
        self.checker = CollisionChecker(plan_model, robot)
        jr = plan_model.jnt_range[[plan_model.dof_jntid[i] for i in robot.dof_idx]]
        # sample within +-180 deg of home: the full +-360 deg range only invites wild detours
        self.lower = np.maximum(jr[:, 0], HOME_Q - np.pi)
        self.upper = np.minimum(jr[:, 1], HOME_Q + np.pi)
        self.seed, self.dt, self.vmax = seed, dt, max_joint_speed

    # ---------------------------------------------------------------- pieces
    def ik(self, pos: np.ndarray, q_init: np.ndarray) -> np.ndarray:
        res = solve_ik(self.model, self.robot, pos, top_down_rotation(0.0), q_init, max_iters=400)
        if not res.success:
            raise RuntimeError(f"IK failed for {pos}")
        return res.q

    def transit(self, traj: Trajectory, q_from: np.ndarray, q_to: np.ndarray, grip: float, name: str) -> None:
        traj.labels.append((traj.t[-1], name))
        if self.method == "direct":
            path = np.array([q_from, q_to])
        else:
            res = RRTConnect(self.checker, self.lower, self.upper, seed=self.seed).plan(q_from, q_to)
            if not res.success:
                raise RuntimeError(f"RRT-Connect found no path for '{name}'")
            path = shortcut(res.path, self.checker, seed=self.seed)
            traj.plans.append((name, res, path))
        for q in timed_path(path, self.vmax, self.dt):
            traj.append(q, grip, self.dt)

    def straight(self, traj: Trajectory, q: np.ndarray, p_from: np.ndarray, p_to: np.ndarray,
                 grip: float, duration: float, name: str) -> np.ndarray:
        """Cartesian straight line (descend / lift), IK at every step."""
        traj.labels.append((traj.t[-1], name))
        n = int(np.ceil(duration / self.dt))
        for k in range(1, n + 1):
            p = p_from + min_jerk(k / n) * (p_to - p_from)
            q = self.ik(p, q)
            traj.append(q, grip, self.dt)
        return q

    def hold(self, traj: Trajectory, q: np.ndarray, grip: float, duration: float, name: str) -> None:
        traj.labels.append((traj.t[-1], name))
        for _ in range(int(np.ceil(duration / self.dt))):
            traj.append(q, grip, self.dt)

    # ---------------------------------------------------------------- the task
    def plan_task(self, cube_pos: np.ndarray) -> Trajectory:
        grasp = np.array([cube_pos[0], cube_pos[1], cube_pos[2] + 0.004])
        place = np.array([CUBE_GOAL[0], CUBE_GOAL[1], TABLE_TOP_Z + CUBE_HALF + 0.006])
        up = np.array([0, 0, HOVER])
        traj = Trajectory(q=[HOME_Q.copy()], grip=[GRIP_OPEN])

        q_pre_grasp = self.ik(grasp + up, HOME_Q)
        q_pre_place = self.ik(place + up, q_pre_grasp)

        self.checker.detach_cube()
        self.transit(traj, HOME_Q, q_pre_grasp, GRIP_OPEN, "move to the cube")
        q = self.straight(traj, q_pre_grasp, grasp + up, grasp, GRIP_OPEN, 1.2, "descend")
        self.hold(traj, q, GRIP_CLOSED, 0.8, "grasp")
        q = self.straight(traj, q, grasp, grasp + up, GRIP_CLOSED, 1.2, "lift")

        self.checker.attach_cube(q, cube_pos + up)      # the cube now moves with the gripper
        self.transit(traj, q, q_pre_place, GRIP_CLOSED, "carry over the wall")
        self.checker.detach_cube()

        q = self.straight(traj, q_pre_place, place + up, place, GRIP_CLOSED, 1.3, "place")
        self.hold(traj, q, GRIP_OPEN, 0.7, "release")
        q = self.straight(traj, q, place, place + up, GRIP_OPEN, 1.0, "retreat")
        self.transit(traj, q, HOME_Q, GRIP_OPEN, "return home")
        return traj


def path_stats(name: str, res: PlanResult, smoothed: np.ndarray) -> dict:
    return {"segment": name, "iterations": res.iterations, "tree_nodes": res.nodes,
            "collision_checks": res.collision_checks, "plan_time_ms": round(1000 * res.time_s, 1),
            "raw_waypoints": len(res.raw_path), "smoothed_waypoints": len(smoothed),
            "raw_length_rad": round(path_length(res.raw_path), 2),
            "smoothed_length_rad": round(path_length(smoothed), 2)}


def cube_start_pos() -> np.ndarray:
    return np.array([CUBE_START[0], CUBE_START[1], TABLE_TOP_Z + CUBE_HALF])
