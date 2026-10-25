"""Bug0 / Bug1 / Bug2 navigation, written without any ROS dependency.

The same `BugPlanner` class is used by:
  * the ROS 2 node (`bug_node.py`), which feeds it /odom and /scan from a TurtleBot3, and
  * the stand-alone 2D simulator (`sim2d/`), which feeds it a fake laser scanner.

Keeping the algorithm free of ROS means it can be unit-tested and debugged in plain Python,
and the ROS node stays a thin "adapter" between topics and the algorithm.

Conventions (same as ROS / TurtleBot3):
  * pose = (x, y, yaw) in metres / radians, yaw measured counter-clockwise from +x.
  * laser angles are relative to the robot's heading: 0 = straight ahead, +pi/2 = left.
  * command = (v, w): forward speed [m/s] and turn rate [rad/s], positive w turns left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence, Tuple

Pose = Tuple[float, float, float]
Point = Tuple[float, float]


# --------------------------------------------------------------------------------------
# Small geometry helpers
# --------------------------------------------------------------------------------------

def wrap_angle(a: float) -> float:
    """Wrap an angle to the interval (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def distance_to_line(p: Point, a: Point, b: Point) -> float:
    """Perpendicular distance from point p to the infinite line through a and b."""
    ax, ay = a
    bx, by = b
    length = math.hypot(bx - ax, by - ay)
    if length < 1e-9:
        return distance(p, a)
    return abs((bx - ax) * (ay - p[1]) - (ax - p[0]) * (by - ay)) / length


# --------------------------------------------------------------------------------------
# Laser scan wrapper
# --------------------------------------------------------------------------------------

@dataclass
class Scan:
    """A minimal copy of sensor_msgs/LaserScan."""

    ranges: Sequence[float]
    angle_min: float
    angle_increment: float
    range_max: float
    range_min: float = 0.0

    def clean(self, r: float) -> float:
        """Invalid readings (0, NaN, inf, below range_min) are treated as 'nothing seen'."""
        if r is None or math.isnan(r) or math.isinf(r) or r <= self.range_min or r <= 0.0:
            return math.inf
        return min(r, self.range_max) if r <= self.range_max else math.inf

    def sector_min(self, center: float, half_width: float) -> float:
        """Smallest range inside [center - half_width, center + half_width] (robot frame)."""
        n = len(self.ranges)
        if n == 0:
            return math.inf
        best = math.inf
        for i in range(n):
            angle = self.angle_min + i * self.angle_increment
            if abs(wrap_angle(angle - center)) <= half_width:
                best = min(best, self.clean(self.ranges[i]))
        return best


# --------------------------------------------------------------------------------------
# Parameters and state machine
# --------------------------------------------------------------------------------------

class Algorithm(str, Enum):
    BUG0 = "bug0"
    BUG1 = "bug1"
    BUG2 = "bug2"


class Mode(str, Enum):
    GO_TO_GOAL = "GO_TO_GOAL"
    FOLLOW_WALL = "FOLLOW_WALL"
    GOAL_REACHED = "GOAL_REACHED"
    FAILED = "FAILED"            # Bug1/Bug2 proved the goal cannot be reached


@dataclass
class BugParams:
    goal_tolerance: float = 0.12     # [m] stop when this close to the goal
    max_linear: float = 0.18         # [m/s] TurtleBot3 Burger limit is 0.22
    max_angular: float = 1.2         # [rad/s] Burger limit is 2.84
    k_heading: float = 2.0           # P-gain that turns the robot toward the goal
    obstacle_distance: float = 0.32  # [m] something closer than this in front = "hit"
    wall_distance: float = 0.30      # [m] distance to keep from the wall while following
    k_wall: float = 3.5              # P-gain on wall-distance error
    d_wall: float = 0.6              # D-gain on wall-distance error
    follow_side: str = "right"       # keep the obstacle on this side ("right" -> turn left at a hit)
    leave_clearance: float = 0.60    # [m] free space toward goal required before leaving the wall
    m_line_tolerance: float = 0.08   # [m] Bug2: how close counts as "on the M-line"
    min_follow_distance: float = 0.35  # [m] travel this far along a wall before you may leave
    hit_point_tolerance: float = 0.20  # [m] Bug1/Bug2: "back at the hit point"


@dataclass
class Status:
    mode: Mode
    algorithm: Algorithm
    distance_to_goal: float
    note: str = ""


class BugPlanner:
    """One step = one call to `step(pose, scan)`; it returns the velocity command."""

    def __init__(self, goal: Point, algorithm: str | Algorithm = Algorithm.BUG2,
                 params: Optional[BugParams] = None):
        self.goal: Point = (float(goal[0]), float(goal[1]))
        self.algorithm = Algorithm(algorithm)
        self.p = params or BugParams()
        if self.p.follow_side not in ("right", "left"):
            raise ValueError("follow_side must be 'right' or 'left'")
        # +1 if the wall is on the right (we turn left to avoid it), -1 otherwise
        self._side = 1.0 if self.p.follow_side == "right" else -1.0

        self.mode = Mode.GO_TO_GOAL
        self.note = ""
        self.start: Optional[Point] = None      # Bug2: the M-line runs from start to goal
        self.hit_point: Optional[Point] = None
        self.hit_distance = math.inf            # distance to goal at the hit point
        self.followed = 0.0                     # metres travelled along the current wall
        self._last_xy: Optional[Point] = None
        self._last_wall_err: Optional[float] = None
        # Bug1 bookkeeping
        self.bug1_phase = "circumnavigate"      # -> "return_to_closest"
        self.closest_point: Optional[Point] = None
        self.closest_distance = math.inf
        self.hits = 0                           # how many times we switched to wall following

    # ---------------------------------------------------------------- public API
    def step(self, pose: Pose, scan: Scan) -> Tuple[float, float]:
        x, y, yaw = pose
        here = (x, y)
        if self.start is None:
            self.start = here
        if self._last_xy is not None and self.mode == Mode.FOLLOW_WALL:
            self.followed += distance(here, self._last_xy)
        self._last_xy = here

        d_goal = distance(here, self.goal)
        if self.mode in (Mode.GOAL_REACHED, Mode.FAILED):
            return 0.0, 0.0
        if d_goal < self.p.goal_tolerance:
            self._set_mode(Mode.GOAL_REACHED, "within goal tolerance")
            return 0.0, 0.0

        if self.mode == Mode.GO_TO_GOAL:
            v, w = self._go_to_goal(pose)
            # Only treat it as a hit while we are actually driving forward, otherwise the
            # robot would "hit" a wall it is merely rotating next to.
            front = scan.sector_min(0.0, math.radians(25))
            if v > 0.0 and front < self.p.obstacle_distance:
                self._start_following(here, d_goal)
                return self._follow_wall(scan)
            return v, w

        # ---- FOLLOW_WALL: decide whether to leave, otherwise keep following
        leave = self._should_leave(pose, scan, d_goal)
        if self.mode == Mode.FAILED:
            return 0.0, 0.0
        if leave:
            self._set_mode(Mode.GO_TO_GOAL, "left the wall")
            return self._go_to_goal(pose)
        return self._follow_wall(scan)

    def status(self, pose: Pose) -> Status:
        return Status(self.mode, self.algorithm, distance((pose[0], pose[1]), self.goal), self.note)

    # ---------------------------------------------------------------- behaviours
    def _go_to_goal(self, pose: Pose) -> Tuple[float, float]:
        x, y, yaw = pose
        heading_error = wrap_angle(math.atan2(self.goal[1] - y, self.goal[0] - x) - yaw)
        w = _clip(self.p.k_heading * heading_error, self.p.max_angular)
        # Turn in place when the goal is far off to the side, then drive and steer.
        if abs(heading_error) > math.radians(35):
            return 0.0, w
        v = self.p.max_linear * math.cos(heading_error)
        v = min(v, 0.5 + distance((x, y), self.goal))  # gentle near the goal
        return v, w

    def _follow_wall(self, scan: Scan) -> Tuple[float, float]:
        s = self._side
        side_angle = -s * math.pi / 2           # -90 deg for a wall on the right
        front = scan.sector_min(0.0, math.radians(20))
        front_side = scan.sector_min(-s * math.radians(45), math.radians(15))
        side = scan.sector_min(side_angle, math.radians(30))
        wall = min(side, front_side * math.cos(math.radians(45)) + 0.04)

        # 1) Wall straight ahead (inside corner): rotate away from it.
        if front < self.p.wall_distance * 1.1:
            self._last_wall_err = None
            return 0.0, s * 0.8 * self.p.max_angular

        # 2) Lost the wall (outside corner): arc around toward the wall side.
        if wall > 2.0 * self.p.wall_distance:
            self._last_wall_err = None
            return 0.5 * self.p.max_linear, -s * 0.55 * self.p.max_angular

        # 3) Normal case: PD control on the distance to the wall.
        err = self.p.wall_distance - wall       # > 0 means too close
        derr = 0.0 if self._last_wall_err is None else err - self._last_wall_err
        self._last_wall_err = err
        w = _clip(s * (self.p.k_wall * err + self.p.d_wall * derr), self.p.max_angular)
        v = self.p.max_linear * (0.6 if front < 2 * self.p.wall_distance else 0.85)
        return v, w

    # ---------------------------------------------------------------- leaving rules
    def _goal_direction_free(self, pose: Pose, scan: Scan, d_goal: float,
                             needed: Optional[float] = None) -> bool:
        """Is there at least `needed` metres of free space in the direction of the goal?"""
        x, y, yaw = pose
        rel = wrap_angle(math.atan2(self.goal[1] - y, self.goal[0] - x) - yaw)
        clear = scan.sector_min(rel, math.radians(18))
        needed = self.p.leave_clearance if needed is None else needed
        return clear > min(needed, d_goal)

    def _should_leave(self, pose: Pose, scan: Scan, d_goal: float) -> bool:
        here = (pose[0], pose[1])
        if self.followed < self.p.min_follow_distance:
            return False
        back_at_hit = distance(here, self.hit_point) < self.p.hit_point_tolerance

        if self.algorithm == Algorithm.BUG0:
            # Bug0: leave as soon as the way to the goal looks free. Simple, but can loop forever.
            return self._goal_direction_free(pose, scan, d_goal)

        if self.algorithm == Algorithm.BUG2:
            on_m_line = distance_to_line(here, self.start, self.goal) < self.p.m_line_tolerance
            closer = d_goal < self.hit_distance - 0.05
            # Leave only if the robot will not bump into an obstacle again right away.
            free = self._goal_direction_free(pose, scan, d_goal, needed=self.p.obstacle_distance + 0.15)
            if on_m_line and closer and free:
                return True
            if back_at_hit and self.followed > 4 * self.p.min_follow_distance:
                self._set_mode(Mode.FAILED, "Bug2: back at the hit point without a leave point")
            return False

        # BUG1
        if self.bug1_phase == "circumnavigate":
            if d_goal < self.closest_distance:
                self.closest_distance, self.closest_point = d_goal, here
            if back_at_hit and self.followed > 4 * self.p.min_follow_distance:
                self.bug1_phase = "return_to_closest"
                self.note = "Bug1: full loop done, returning to the closest point"
            return False
        # return_to_closest
        if distance(here, self.closest_point) < self.p.hit_point_tolerance * 0.75:
            # At the closest point we leave as long as the goal is not *directly* behind this
            # wall. If even here the wall blocks the way, Bug1 has proven the goal unreachable.
            if self._goal_direction_free(pose, scan, d_goal, needed=self.p.obstacle_distance + 0.1):
                return True
            self._set_mode(Mode.FAILED, "Bug1: blocked even at the closest point -> unreachable")
        return False

    # ---------------------------------------------------------------- internals
    def _start_following(self, here: Point, d_goal: float) -> None:
        self.hits += 1
        self.hit_point = here
        self.hit_distance = d_goal
        self.followed = 0.0
        self._last_wall_err = None
        self.bug1_phase = "circumnavigate"
        self.closest_point, self.closest_distance = here, d_goal
        self._set_mode(Mode.FOLLOW_WALL, f"hit #{self.hits} at ({here[0]:.2f}, {here[1]:.2f})")

    def _set_mode(self, mode: Mode, note: str) -> None:
        self.mode = mode
        self.note = note


def _clip(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


__all__: List[str] = [
    "Algorithm", "BugParams", "BugPlanner", "Mode", "Scan", "Status",
    "distance", "distance_to_line", "wrap_angle",
]
