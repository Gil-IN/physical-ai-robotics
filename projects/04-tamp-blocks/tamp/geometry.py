"""The motion layer: turn one symbolic action into arm motion, or prove it can't be done.

`Refiner.refine(action)` either returns the joint-space segments for that action and updates its
own copy of the world (where every cube is), or raises `Infeasible` with the reason. The TAMP loop
uses that reason to forbid the action and ask the task planner for a new plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import mujoco
import numpy as np

# .scene must come first: it puts projects 02 and 03 on the import path
from .scene import CUBE_HALF, FIXED_OBSTACLES, HOME_Q, SPOTS, TABLE_TOP_Z, Robot  # isort: skip
from .pddl import GroundAction

from rrt_sim.collision import densify  # noqa: E402
from rrt_sim.rrt_connect import RRTConnect, shortcut  # noqa: E402
from rrt_sim.task import timed_path  # noqa: E402
from ur5e_sim.ik import solve_ik, top_down_rotation  # noqa: E402
from ur5e_sim.planner import GRIP_CLOSED, GRIP_OPEN, min_jerk  # noqa: E402

HOVER = 0.14


class Infeasible(Exception):
    pass


class MultiCubeChecker:
    """Robot (+ carried cube) vs. wall, pole, table and every other cube at its current place."""

    def __init__(self, model: mujoco.MjModel, robot: Robot, cubes: List[str]):
        self.model, self.robot, self.cubes = model, robot, cubes
        self.data = mujoco.MjData(model)
        self.geom = {n: model.geom(n).id for n in list(FIXED_OBSTACLES) + cubes}
        self.qadr = {c: model.joint(f"{c}_joint").qposadr[0] for c in cubes}
        bodies = {b for b in range(model.nbody) if model.body(b).name.startswith(("ur5e_", "gripper_"))}
        self.robot_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies}
        self.positions: Dict[str, np.ndarray] = {}
        self.carried: Optional[str] = None
        self.offset = np.zeros(3)
        self.ignore: Set[str] = set()       # obstacles allowed to touch (e.g. the cube being grasped)
        self.checks = 0

    def tcp(self, q) -> Tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.robot.qpos_idx] = q
        mujoco.mj_kinematics(self.model, self.data)
        return (self.data.site_xpos[self.robot.tcp_site].copy(),
                self.data.site_xmat[self.robot.tcp_site].reshape(3, 3).copy())

    def in_collision(self, q) -> bool:
        self.checks += 1
        d = self.data
        d.qpos[self.robot.qpos_idx] = q
        for c, p in self.positions.items():
            d.qpos[self.qadr[c]:self.qadr[c] + 3] = p
            d.qpos[self.qadr[c] + 3:self.qadr[c] + 7] = (1, 0, 0, 0)
        if self.carried:
            mujoco.mj_kinematics(self.model, d)
            R = d.site_xmat[self.robot.tcp_site].reshape(3, 3)
            d.qpos[self.qadr[self.carried]:self.qadr[self.carried] + 3] = d.site_xpos[self.robot.tcp_site] + R @ self.offset
        mujoco.mj_fwdPosition(self.model, d)
        moving = set(self.robot_geoms)
        if self.carried:
            moving.add(self.geom[self.carried])
        obstacles = {g for n, g in self.geom.items() if n not in self.ignore and n != self.carried}
        for c in d.contact[:d.ncon]:
            if (c.geom1 in moving and c.geom2 in obstacles) or (c.geom2 in moving and c.geom1 in obstacles):
                return True
        return False

    # interface used by RRTConnect / shortcut
    def edge_free(self, qa, qb, resolution: float = 0.03) -> bool:
        return not any(self.in_collision(q) for q in densify(np.array([qa, qb]), resolution)[1:])


@dataclass
class Segment:
    label: str
    q: List[np.ndarray]
    grip: float
    kind: str                  # "transit" | "straight" | "hold"
    rrt_nodes: int = 0


@dataclass
class Refinement:
    action: GroundAction
    segments: List[Segment] = field(default_factory=list)


class Refiner:
    def __init__(self, model: mujoco.MjModel, robot: Robot, cube_pos: Dict[str, Tuple[float, float, float]],
                 seed: int = 0, dt: float = 0.02, max_joint_speed: float = 1.0):
        self.model, self.robot, self.dt, self.vmax, self.seed = model, robot, dt, max_joint_speed, seed
        self.checker = MultiCubeChecker(model, robot, list(cube_pos))
        self.checker.positions = {c: np.array(p, dtype=float) for c, p in cube_pos.items()}
        jr = model.jnt_range[[model.dof_jntid[i] for i in robot.dof_idx]]
        self.lower = np.maximum(jr[:, 0], HOME_Q - np.pi)
        self.upper = np.minimum(jr[:, 1], HOME_Q + np.pi)
        self.q = HOME_Q.copy()

    # ------------------------------------------------------------ snapshot / restore
    def snapshot(self):
        c = self.checker
        return (self.q.copy(), {k: v.copy() for k, v in c.positions.items()}, c.carried, c.offset.copy())

    def restore(self, snap) -> None:
        self.q, pos, self.checker.carried, self.checker.offset = snap[0].copy(), dict(snap[1]), snap[2], snap[3].copy()
        self.checker.positions = {k: v.copy() for k, v in pos.items()}

    # ------------------------------------------------------------ helpers
    def _ik(self, p, q0, why: str):
        res = solve_ik(self.model, self.robot, p, top_down_rotation(0.0), q0, max_iters=400)
        if not res.success:
            raise Infeasible(f"no IK solution {why}")
        return res.q

    def _transit(self, q_goal, grip, label) -> Segment:
        if self.checker.in_collision(q_goal):
            raise Infeasible(f"{label}: the target pose itself collides")
        res = RRTConnect(self.checker, self.lower, self.upper, seed=self.seed, max_iters=3000).plan(self.q, q_goal)
        if not res.success:
            raise Infeasible(f"{label}: RRT-Connect found no path")
        path = shortcut(res.path, self.checker, seed=self.seed)
        self.q = q_goal.copy()
        return Segment(label, timed_path(path, self.vmax, self.dt), grip, "transit", res.nodes)

    def _straight(self, p_from, p_to, grip, duration, label) -> Segment:
        n = int(np.ceil(duration / self.dt))
        qs, q = [], self.q
        for k in range(1, n + 1):
            q = self._ik(p_from + min_jerk(k / n) * (p_to - p_from), q, f"while {label}")
            if self.checker.in_collision(q):
                raise Infeasible(f"{label}: collision on the way down/up")
            qs.append(q)
        self.q = q.copy()
        return Segment(label, qs, grip, "straight")

    def _hold(self, grip, duration, label) -> Segment:
        return Segment(label, [self.q.copy()] * int(np.ceil(duration / self.dt)), grip, "hold")

    def top_of(self, x: str) -> np.ndarray:
        """Where the bottom of a cube placed on x will be (centre of the new cube)."""
        if x in SPOTS:
            return np.array([*SPOTS[x], TABLE_TOP_Z + CUBE_HALF])
        return self.checker.positions[x] + np.array([0, 0, 2 * CUBE_HALF])

    # ------------------------------------------------------------ the two actions
    def refine(self, action: GroundAction) -> Refinement:
        snap = self.snapshot()
        try:
            if action.name == "pick":
                return Refinement(action, self._pick(*action.args))
            if action.name == "place":
                return Refinement(action, self._place(*action.args))
            raise ValueError(action.name)
        except Infeasible:
            self.restore(snap)
            raise

    def _pick(self, cube: str, support: str) -> List[Segment]:
        c = self.checker
        grasp = c.positions[cube] + np.array([0, 0, 0.004])
        up = np.array([0, 0, HOVER])
        segs = [self._transit(self._ik(grasp + up, self.q, f"above {cube}"), GRIP_OPEN, f"move above {cube}")]
        c.ignore = {cube, support, "table_top"}
        segs.append(self._straight(grasp + up, grasp, GRIP_OPEN, 1.2, f"descend to {cube}"))
        segs.append(self._hold(GRIP_CLOSED, 0.8, f"grasp {cube}"))
        p, R = c.tcp(self.q)
        c.carried, c.offset = cube, R.T @ (c.positions[cube] - p)
        c.ignore = {support, "table_top"}
        segs.append(self._straight(grasp, grasp + up, GRIP_CLOSED, 1.2, f"lift {cube}"))
        c.ignore = set()
        return segs

    def _place(self, cube: str, target: str) -> List[Segment]:
        c = self.checker
        place = self.top_of(target) + np.array([0, 0, 0.006])
        up = np.array([0, 0, HOVER])
        q_above = self._ik(place + up, self.q, f"above {target}")
        segs = [self._transit(q_above, GRIP_CLOSED, f"carry {cube} to {target}")]
        c.ignore = {target, "table_top"}
        segs.append(self._straight(place + up, place, GRIP_CLOSED, 1.3, f"lower {cube} onto {target}"))
        segs.append(self._hold(GRIP_OPEN, 0.7, f"release {cube}"))
        c.positions[cube] = self.top_of(target).copy()
        c.carried = None
        c.ignore = {cube, target, "table_top"}     # the open fingers still surround the cube
        segs.append(self._straight(place, place + up, GRIP_OPEN, 1.0, "retreat"))
        c.ignore = set()
        return segs
