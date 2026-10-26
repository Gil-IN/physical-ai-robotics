"""RRT-Connect (Kuffner & LaValle, 2000) in the 6-D joint space of the UR5e, plus shortcutting.

RRT: grow a tree of collision-free configurations by repeatedly
    1. sampling a random configuration q_rand,
    2. finding the nearest tree node q_near,
    3. stepping from q_near toward q_rand by at most `step` and adding it if the edge is free.
RRT-Connect grows TWO trees, one from the start and one from the goal. After each extension of
one tree, the other tree tries to CONNECT (keeps stepping) to the new node. When they meet,
the path is start-tree branch + goal-tree branch. Swapping roles every iteration makes it much
faster than a single tree in narrow passages (like "over the wall").

The raw path is jagged (it is made of random samples), so `shortcut` repeatedly picks two
points on the path and replaces the part between them by a straight segment when that is free.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .collision import CollisionChecker


@dataclass
class Tree:
    nodes: List[np.ndarray] = field(default_factory=list)
    parents: List[int] = field(default_factory=list)

    def add(self, q: np.ndarray, parent: int) -> int:
        self.nodes.append(q)
        self.parents.append(parent)
        return len(self.nodes) - 1

    def nearest(self, q: np.ndarray) -> int:
        d = np.max(np.abs(np.asarray(self.nodes) - q), axis=1)   # max-norm: slowest joint decides
        return int(np.argmin(d))

    def branch(self, i: int) -> List[np.ndarray]:
        out = []
        while i != -1:
            out.append(self.nodes[i])
            i = self.parents[i]
        return out[::-1]


@dataclass
class PlanResult:
    success: bool
    path: Optional[np.ndarray]          # (N, 6) waypoints, start ... goal
    raw_path: Optional[np.ndarray]
    iterations: int
    nodes: int
    collision_checks: int
    time_s: float


class RRTConnect:
    def __init__(self, checker: CollisionChecker, lower: np.ndarray, upper: np.ndarray,
                 step: float = 0.15, max_iters: int = 5000, seed: Optional[int] = None):
        self.checker, self.lower, self.upper = checker, lower, upper
        self.step, self.max_iters = step, max_iters
        self.rng = np.random.default_rng(seed)

    def _steer(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        d = q_to - q_from
        m = np.max(np.abs(d))
        return q_to.copy() if m <= self.step else q_from + d * (self.step / m)

    def _extend(self, tree: Tree, q_target: np.ndarray) -> Optional[int]:
        i = tree.nearest(q_target)
        q_new = self._steer(tree.nodes[i], q_target)
        if self.checker.edge_free(tree.nodes[i], q_new):
            return tree.add(q_new, i)
        return None

    def _connect(self, tree: Tree, q_target: np.ndarray) -> Optional[int]:
        """Keep extending toward q_target; return the node index if we reach it."""
        while True:
            j = self._extend(tree, q_target)
            if j is None:
                return None
            if np.max(np.abs(tree.nodes[j] - q_target)) < 1e-9:
                return j

    def plan(self, q_start: np.ndarray, q_goal: np.ndarray) -> PlanResult:
        t0, checks0 = time.time(), self.checker.checks
        for name, q in (("start", q_start), ("goal", q_goal)):
            if self.checker.in_collision(q):
                raise ValueError(f"{name} configuration is in collision")
        a, b = Tree(), Tree()
        a.add(q_start.copy(), -1)
        b.add(q_goal.copy(), -1)
        a_is_start = True
        for it in range(1, self.max_iters + 1):
            q_rand = self.rng.uniform(self.lower, self.upper)
            i = self._extend(a, q_rand)
            if i is not None:
                j = self._connect(b, a.nodes[i])
                if j is not None:
                    pa, pb = a.branch(i), b.branch(j)
                    raw = pa + pb[::-1][1:] if a_is_start else pb + pa[::-1][1:]
                    raw = np.array(raw)
                    return PlanResult(True, raw.copy(), raw, it, len(a.nodes) + len(b.nodes),
                                      self.checker.checks - checks0, time.time() - t0)
            a, b, a_is_start = b, a, not a_is_start
        return PlanResult(False, None, None, self.max_iters, len(a.nodes) + len(b.nodes),
                          self.checker.checks - checks0, time.time() - t0)


def shortcut(path: np.ndarray, checker: CollisionChecker, iterations: int = 150,
             seed: Optional[int] = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    path = [q for q in path]
    for _ in range(iterations):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        if checker.edge_free(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return np.array(path)


def path_length(path: np.ndarray) -> float:
    """Sum of joint-space segment lengths (Euclidean, radians)."""
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
