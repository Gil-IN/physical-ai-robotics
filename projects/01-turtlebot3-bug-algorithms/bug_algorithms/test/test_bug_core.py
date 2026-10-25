"""Unit tests for the ROS-free Bug planner.

Run with either:
    python -m pytest test/            (inside the package folder)
    python -m unittest discover test  (no pytest needed)
They drive the planner through the 2D simulator, so they check real behaviour, not just math.
"""

import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "sim2d"))

from bug_algorithms.bug_core import (BugPlanner, Mode, Scan, distance_to_line,  # noqa: E402
                                     wrap_angle)


class GeometryTests(unittest.TestCase):
    def test_wrap_angle(self):
        self.assertAlmostEqual(wrap_angle(3 * math.pi / 2), -math.pi / 2)
        self.assertAlmostEqual(wrap_angle(-3 * math.pi / 2), math.pi / 2)

    def test_distance_to_line(self):
        self.assertAlmostEqual(distance_to_line((1, 1), (0, 0), (2, 0)), 1.0)

    def test_scan_sector_ignores_invalid_readings(self):
        ranges = [math.inf] * 360
        ranges[0] = 0.0          # a real LDS reports 0 for "no return"
        ranges[10] = 1.5
        scan = Scan(ranges, 0.0, math.radians(1), 3.5, 0.12)
        self.assertAlmostEqual(scan.sector_min(0.0, math.radians(15)), 1.5)


class PlannerTests(unittest.TestCase):
    def test_free_space_goes_straight_to_goal(self):
        planner = BugPlanner((1.0, 0.0), "bug2")
        empty = Scan([math.inf] * 360, 0.0, math.radians(1), 3.5)
        v, w = planner.step((0.0, 0.0, 0.0), empty)
        self.assertGreater(v, 0.0)
        self.assertAlmostEqual(w, 0.0)
        self.assertEqual(planner.mode, Mode.GO_TO_GOAL)

    def test_wall_ahead_switches_to_wall_following(self):
        planner = BugPlanner((3.0, 0.0), "bug2")
        ranges = [math.inf] * 360
        for i in list(range(0, 30)) + list(range(330, 360)):
            ranges[i] = 0.25
        planner.step((0.0, 0.0, 0.0), Scan(ranges, 0.0, math.radians(1), 3.5))
        self.assertEqual(planner.mode, Mode.FOLLOW_WALL)


class PoseTrackerTests(unittest.TestCase):
    def test_imu_heading_beats_slipping_wheel_odometry(self):
        """Drive a 1 m square; wheel odometry over-reports every turn by 30 %."""
        from bug_algorithms.pose_tracker import PoseTracker
        tracker = PoseTracker(0.0, 0.0, 0.0, use_imu=True)
        true_yaw, ox, oy, oyaw = 0.0, 0.0, 0.0, 0.0
        for _ in range(4):
            for _ in range(100):                       # 1 m straight in 1 cm steps
                ox += 0.01 * math.cos(oyaw)
                oy += 0.01 * math.sin(oyaw)
                tracker.update_imu(true_yaw + 1.0)     # IMU reference is arbitrary
                tracker.update_odom(ox, oy, oyaw)
            for _ in range(90):                        # turn 90 degrees in place
                true_yaw += math.radians(1)
                oyaw += math.radians(1.3)
                tracker.update_imu(true_yaw + 1.0)
                tracker.update_odom(ox, oy, oyaw)
        x, y, _ = tracker.pose
        self.assertLess(math.hypot(x, y), 0.05, "should be back at the start")
        self.assertGreater(math.hypot(ox, oy), 0.5, "raw odometry should be far off")


class SimulationTests(unittest.TestCase):
    """End-to-end: the classic textbook outcomes of each algorithm."""

    @classmethod
    def setUpClass(cls):
        from run_demo import simulate
        from world import scenario
        cls.simulate, cls.scenario = staticmethod(simulate), staticmethod(scenario)

    def run_case(self, name, alg):
        world, start, goal, _ = self.scenario(name)
        return self.simulate(world, start, goal, alg)

    def test_all_reach_goal_around_one_box(self):
        for alg in ("bug0", "bug1", "bug2"):
            with self.subTest(alg=alg):
                r = self.run_case("box", alg)
                self.assertEqual(r.outcome, "reached")
                self.assertGreater(r.min_clearance, 0.0, "robot touched an obstacle")

    def test_bug2_escapes_the_c_trap(self):
        self.assertEqual(self.run_case("trap", "bug2").outcome, "reached")

    def test_bug1_and_bug2_detect_unreachable_goal(self):
        for alg in ("bug1", "bug2"):
            with self.subTest(alg=alg):
                self.assertEqual(self.run_case("unreachable", alg).outcome, "reported unreachable")


if __name__ == "__main__":
    unittest.main()
