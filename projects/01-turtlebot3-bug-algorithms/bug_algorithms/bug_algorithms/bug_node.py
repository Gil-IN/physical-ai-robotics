"""ROS 2 node: drives a TurtleBot3 to a goal with Bug0 / Bug1 / Bug2.

Topics
  subscribes  /odom   (nav_msgs/Odometry)       robot pose from wheel odometry
              /scan   (sensor_msgs/LaserScan)   360-degree LiDAR
  publishes   /cmd_vel (geometry_msgs/Twist on Humble, TwistStamped on Jazzy and newer)
              /bug/status (std_msgs/String)     current mode, e.g. "bug2 FOLLOW_WALL d=1.23"
              /bug/path   (nav_msgs/Path)       the path driven so far (view it in RViz)

Parameters (all can be set from the command line with -p name:=value or from the launch file)
  algorithm        bug0 | bug1 | bug2
  goal_x, goal_y   goal position in WORLD coordinates [m]
  start_x, start_y where the robot was spawned in the world [m] (odometry starts at 0,0 there)
  follow_side      right | left
  max_linear, max_angular, wall_distance, obstacle_distance, goal_tolerance
"""

from __future__ import annotations

import math
import os

import rclpy
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from bug_algorithms.bug_core import BugParams, BugPlanner, Mode, Scan


def yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class BugNode(Node):
    def __init__(self) -> None:
        super().__init__("bug_navigator")
        defaults = BugParams()
        distro = os.environ.get("ROS_DISTRO", "jazzy")
        self.declare_parameter("algorithm", "bug2")
        self.declare_parameter("goal_x", 2.5)
        self.declare_parameter("goal_y", 0.0)
        self.declare_parameter("start_x", 0.0)
        self.declare_parameter("start_y", 0.0)
        self.declare_parameter("follow_side", defaults.follow_side)
        self.declare_parameter("max_linear", defaults.max_linear)
        self.declare_parameter("max_angular", defaults.max_angular)
        self.declare_parameter("wall_distance", defaults.wall_distance)
        self.declare_parameter("obstacle_distance", defaults.obstacle_distance)
        self.declare_parameter("goal_tolerance", defaults.goal_tolerance)
        self.declare_parameter("control_rate", 20.0)
        # TurtleBot3's Gazebo bridge expects TwistStamped on Jazzy and newer, Twist on Humble
        self.declare_parameter("cmd_vel_stamped", distro != "humble")

        gp = self.get_parameter
        params = BugParams(
            follow_side=gp("follow_side").value,
            max_linear=gp("max_linear").value,
            max_angular=gp("max_angular").value,
            wall_distance=gp("wall_distance").value,
            obstacle_distance=gp("obstacle_distance").value,
            goal_tolerance=gp("goal_tolerance").value,
        )
        self.start = (gp("start_x").value, gp("start_y").value)
        goal = (gp("goal_x").value, gp("goal_y").value)
        self.planner = BugPlanner(goal, gp("algorithm").value, params)
        self.stamped = bool(gp("cmd_vel_stamped").value)

        self.offset = None   # world = odom + offset; fixed on the first odometry message
        self.pose = None
        self.scan = None
        self.last_mode = None

        msg_type = TwistStamped if self.stamped else Twist
        self.cmd_pub = self.create_publisher(msg_type, "cmd_vel", 10)
        self.status_pub = self.create_publisher(String, "bug/status", 10)
        self.path_pub = self.create_publisher(Path, "bug/path", 10)
        self.path = Path()
        self.path.header.frame_id = "odom"

        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_timer(1.0 / gp("control_rate").value, self.on_timer)

        self.get_logger().info(
            f"{self.planner.algorithm.value.upper()} -> goal {goal} (world frame), "
            f"cmd_vel type: {msg_type.__name__}")

    # -------------------------------------------------------------- callbacks
    def on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose
        ox, oy, oyaw = p.position.x, p.position.y, yaw_from_quaternion(p.orientation)
        if self.offset is None:
            # Works whether odometry starts at (0,0) or at the spawn point: we assume the robot
            # has not moved yet and is standing on (start_x, start_y).
            self.offset = (self.start[0] - ox, self.start[1] - oy)
        self.pose = (ox + self.offset[0], oy + self.offset[1], oyaw)

        stamped = PoseStamped()
        stamped.header = msg.header
        stamped.pose = p
        self.path.poses.append(stamped)
        if len(self.path.poses) % 10 == 0:
            self.path.header.stamp = msg.header.stamp
            self.path_pub.publish(self.path)

    def on_scan(self, msg: LaserScan) -> None:
        self.scan = Scan(list(msg.ranges), msg.angle_min, msg.angle_increment,
                         msg.range_max, msg.range_min)

    def on_timer(self) -> None:
        if self.pose is None or self.scan is None:
            self.get_logger().info("waiting for /odom and /scan ...", throttle_duration_sec=2.0)
            return
        v, w = self.planner.step(self.pose, self.scan)
        self.publish_cmd(v, w)

        status = self.planner.status(self.pose)
        text = f"{status.algorithm.value} {status.mode.value} d={status.distance_to_goal:.2f} {status.note}"
        self.status_pub.publish(String(data=text))
        if status.mode != self.last_mode:
            self.get_logger().info(f"[{status.mode.value}] {status.note}")
            self.last_mode = status.mode
            if status.mode in (Mode.GOAL_REACHED, Mode.FAILED):
                self.get_logger().info("done - robot stopped. Ctrl+C to exit.")

    def publish_cmd(self, v: float, w: float) -> None:
        twist = Twist()
        twist.linear.x = float(v)
        twist.angular.z = float(w)
        if self.stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            msg.twist = twist
            self.cmd_pub.publish(msg)
        else:
            self.cmd_pub.publish(twist)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BugNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_cmd(0.0, 0.0)   # never leave the robot driving
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
