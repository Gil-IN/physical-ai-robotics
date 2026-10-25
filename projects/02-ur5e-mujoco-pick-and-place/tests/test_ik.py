"""Checks for IK and the minimum-jerk profile.   Run:  python -m unittest discover tests"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ur5e_sim.planner import min_jerk  # noqa: E402


class MinJerkTests(unittest.TestCase):
    def test_endpoints_and_midpoint(self):
        self.assertAlmostEqual(min_jerk(0.0), 0.0)
        self.assertAlmostEqual(min_jerk(1.0), 1.0)
        self.assertAlmostEqual(min_jerk(0.5), 0.5)

    def test_zero_velocity_at_ends(self):
        h = 1e-5
        self.assertLess(abs(min_jerk(h) - min_jerk(0)) / h, 1e-3)
        self.assertLess(abs(min_jerk(1) - min_jerk(1 - h)) / h, 1e-3)


class IKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mujoco  # noqa: F401
            from ur5e_sim.scene import build, HOME_Q
            cls.model, cls.robot = build()
            cls.home = HOME_Q
        except (ImportError, FileNotFoundError) as exc:
            raise unittest.SkipTest(f"MuJoCo or models missing: {exc}")

    def test_reaches_reachable_targets(self):
        from ur5e_sim.ik import solve_ik, top_down_rotation
        for target in ([0.45, -0.2, 0.85], [0.6, 0.1, 0.8], [0.35, 0.25, 0.95]):
            with self.subTest(target=target):
                res = solve_ik(self.model, self.robot, np.array(target), top_down_rotation(0.3), self.home)
                self.assertTrue(res.success, f"IK did not converge: {res}")
                self.assertLess(res.position_error, 1e-3)


if __name__ == "__main__":
    unittest.main()
