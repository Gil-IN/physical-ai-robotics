"""A tiny 2D world: rectangles + circles, a unicycle robot and a 360-degree laser scanner.

It imitates what Gazebo gives a TurtleBot3 (an /odom pose and a /scan with 360 beams)
so the exact same BugPlanner can be tested without installing ROS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

Segment = Tuple[Tuple[float, float], Tuple[float, float]]


@dataclass
class Circle:
    cx: float
    cy: float
    r: float


@dataclass
class World:
    segments: List[Segment] = field(default_factory=list)
    circles: List[Circle] = field(default_factory=list)
    rects: List[Tuple[float, float, float, float]] = field(default_factory=list)  # for drawing

    def add_rect(self, x0: float, y0: float, x1: float, y1: float) -> "World":
        """Axis-aligned solid rectangle with corners (x0, y0) and (x1, y1)."""
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        self.segments += [(c[i], c[(i + 1) % 4]) for i in range(4)]
        self.rects.append((x0, y0, x1, y1))
        return self

    def add_circle(self, cx: float, cy: float, r: float) -> "World":
        self.circles.append(Circle(cx, cy, r))
        return self

    # ------------------------------------------------------------------ sensing
    def raycast(self, ox: float, oy: float, angle: float, max_range: float) -> float:
        dx, dy = math.cos(angle), math.sin(angle)
        best = math.inf
        for (ax, ay), (bx, by) in self.segments:
            ex, ey = bx - ax, by - ay
            denom = dx * ey - dy * ex
            if abs(denom) < 1e-12:
                continue
            t = ((ax - ox) * ey - (ay - oy) * ex) / denom   # distance along the ray
            u = ((ax - ox) * dy - (ay - oy) * dx) / denom   # position along the segment
            if t > 0 and 0.0 <= u <= 1.0:
                best = min(best, t)
        for c in self.circles:
            fx, fy = ox - c.cx, oy - c.cy
            b = fx * dx + fy * dy
            disc = b * b - (fx * fx + fy * fy - c.r * c.r)
            if disc >= 0:
                t = -b - math.sqrt(disc)
                if t > 0:
                    best = min(best, t)
        return best if best <= max_range else math.inf

    def scan(self, pose, n_beams: int = 360, max_range: float = 3.5):
        """Return ranges like a TurtleBot3 LDS: beam i points at angle i*(2pi/n) from the heading."""
        x, y, yaw = pose
        inc = 2 * math.pi / n_beams
        return [self.raycast(x, y, yaw + i * inc, max_range) for i in range(n_beams)], inc

    # ------------------------------------------------------------------ collisions
    def clearance(self, x: float, y: float) -> float:
        """Distance from (x, y) to the closest obstacle surface."""
        best = math.inf
        for (ax, ay), (bx, by) in self.segments:
            ex, ey = bx - ax, by - ay
            L2 = ex * ex + ey * ey
            t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * ex + (y - ay) * ey) / L2))
            best = min(best, math.hypot(x - (ax + t * ex), y - (ay + t * ey)))
        for c in self.circles:
            best = min(best, math.hypot(x - c.cx, y - c.cy) - c.r)
        for x0, y0, x1, y1 in self.rects:
            if x0 < x < x1 and y0 < y < y1:
                return 0.0
        return best


# ---------------------------------------------------------------------- scenarios
def scenario(name: str):
    """Returns (world, start_pose, goal, title). Units are metres."""
    w = World()
    if name == "box":
        w.add_rect(-0.6, -0.8, 0.6, 0.8)
        return w, (-2.5, 0.1, 0.0), (2.5, -0.1), "One box between start and goal"
    if name == "obstacles":
        w.add_rect(-1.6, -0.3, -1.0, 1.2)
        w.add_circle(0.4, -0.2, 0.55)
        w.add_rect(1.4, -1.4, 1.8, 0.5)
        return w, (-3.0, 0.2, 0.0), (3.0, 0.0), "Several obstacles"
    if name == "trap":
        # A "C" shape opening toward the start: the classic case where Bug0 can loop forever.
        t = 0.15
        w.add_rect(-0.2, -1.4, 0.2 + t, 1.4)          # back wall (facing the start)
        w.add_rect(-1.6, 1.4 - t, 0.35, 1.4)          # top arm
        w.add_rect(-1.6, -1.4, 0.35, -1.4 + t)        # bottom arm
        return w, (-1.0, 0.0, 0.0), (2.0, 0.0), "C-shaped trap (Bug0 failure case)"
    if name == "unreachable":
        t = 0.15
        w.add_rect(0.8, -1.0, 2.6, -1.0 + t)
        w.add_rect(0.8, 1.0 - t, 2.6, 1.0)
        w.add_rect(0.8, -1.0, 0.8 + t, 1.0)
        w.add_rect(2.6 - t, -1.0, 2.6, 1.0)
        return w, (-2.0, 0.0, 0.0), (1.7, 0.0), "Goal inside a closed room (unreachable)"
    if name == "tb3_world":
        # The 3x3 pillars of the official turtlebot3_world (its outer hexagon walls are left out).
        for px in (-1.1, 0.0, 1.1):
            for py in (-1.1, 0.0, 1.1):
                w.add_circle(px, py, 0.15)
        return w, (-2.0, -0.5, 0.0), (1.8, 0.4), "Pillars of the official TurtleBot3 world"
    raise ValueError(f"unknown scenario {name!r}")


SCENARIOS = ["box", "obstacles", "trap", "unreachable", "tb3_world"]
