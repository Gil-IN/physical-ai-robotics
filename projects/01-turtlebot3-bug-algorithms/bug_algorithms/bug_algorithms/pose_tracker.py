"""World-frame pose from wheel odometry + IMU heading (no ROS dependency).

Why: wheel odometry gets its heading from the difference between the two wheels. When the
robot turns in place (which wall following does at every inside corner), the wheels slip and
the heading error grows. A small heading error rotates every later step, so after one lap
around an obstacle the robot can be a metre or more from where it thinks it is. That breaks
Bug1/Bug2, which decide where to leave the wall from the believed position.

The IMU measures rotation directly and does not care about wheel slip. So:
    distance travelled  <- wheel odometry  (good)
    heading             <- IMU             (good)
    position            <- integrate distance along the IMU heading

This is the simplest form of sensor fusion: use each sensor for what it measures well
(see Lab 3.1 of the workshop on state estimation).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from .bug_core import wrap_angle

Pose = Tuple[float, float, float]


class PoseTracker:
    def __init__(self, start_x: float, start_y: float, start_yaw: float = 0.0, use_imu: bool = True):
        self.x, self.y, self.yaw = start_x, start_y, start_yaw
        self.start_yaw = start_yaw
        self.use_imu = use_imu
        self._last_odom: Optional[Pose] = None
        self._odom_yaw0: Optional[float] = None
        self._imu_yaw: Optional[float] = None
        self._imu_yaw0: Optional[float] = None

    @property
    def imu_active(self) -> bool:
        return self.use_imu and self._imu_yaw is not None

    def update_imu(self, imu_yaw: float) -> None:
        """Absolute yaw from the IMU orientation (any fixed reference: it is re-zeroed at start)."""
        if self._imu_yaw0 is None:
            self._imu_yaw0 = imu_yaw
        self._imu_yaw = imu_yaw

    def heading(self, odom_yaw: float) -> float:
        if self.imu_active:
            return wrap_angle(self.start_yaw + self._imu_yaw - self._imu_yaw0)
        return wrap_angle(self.start_yaw + odom_yaw - self._odom_yaw0)

    def update_odom(self, ox: float, oy: float, oyaw: float) -> Pose:
        """Feed one odometry pose (in the odom frame). Returns the world pose (x, y, yaw)."""
        if self._last_odom is None:
            self._last_odom = (ox, oy, oyaw)
            self._odom_yaw0 = oyaw
            self.yaw = self.heading(oyaw)
            return self.pose
        px, py, pyaw = self._last_odom
        # signed distance driven since the last message, measured along the odometry heading
        o_mid = pyaw + 0.5 * wrap_angle(oyaw - pyaw)
        ds = (ox - px) * math.cos(o_mid) + (oy - py) * math.sin(o_mid)
        new_yaw = self.heading(oyaw)
        mid = self.yaw + 0.5 * wrap_angle(new_yaw - self.yaw)
        self.x += ds * math.cos(mid)
        self.y += ds * math.sin(mid)
        self.yaw = new_yaw
        self._last_odom = (ox, oy, oyaw)
        return self.pose

    @property
    def pose(self) -> Pose:
        return self.x, self.y, self.yaw


def yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
