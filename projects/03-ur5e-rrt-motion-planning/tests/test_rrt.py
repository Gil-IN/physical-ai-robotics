"""Run:  python -m unittest discover tests     (needs MuJoCo + the models from project 02)"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


class RRTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from rrt_sim.scene import build
            from rrt_sim.task import TaskPlanner
        except ImportError as exc:
            raise unittest.SkipTest(f"MuJoCo missing: {exc}")
        try:
            model, robot = build(margin=0.02)
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc))
        cls.tp = TaskPlanner(model, robot)

    def carry_problem(self):
        from rrt_sim.scene import CUBE_GOAL, CUBE_HALF, HOME_Q, TABLE_TOP_Z
        from rrt_sim.task import HOVER, cube_start_pos
        up = np.array([0, 0, HOVER])
        q0 = self.tp.ik(cube_start_pos() + np.array([0, 0, 0.004]) + up, HOME_Q)
        q1 = self.tp.ik(np.array([CUBE_GOAL[0], CUBE_GOAL[1], TABLE_TOP_Z + CUBE_HALF + 0.006]) + up, q0)
        self.tp.checker.attach_cube(q0, cube_start_pos() + up)
        return q0, q1

    def tearDown(self):
        self.tp.checker.detach_cube()

    def test_straight_line_hits_the_wall(self):
        q0, q1 = self.carry_problem()
        self.assertFalse(self.tp.checker.edge_free(q0, q1))

    def test_rrt_path_is_collision_free_and_connects(self):
        from rrt_sim.collision import densify
        from rrt_sim.rrt_connect import RRTConnect, shortcut
        q0, q1 = self.carry_problem()
        res = RRTConnect(self.tp.checker, self.tp.lower, self.tp.upper, seed=1).plan(q0, q1)
        self.assertTrue(res.success)
        path = shortcut(res.path, self.tp.checker, seed=1)
        np.testing.assert_allclose(path[0], q0)
        np.testing.assert_allclose(path[-1], q1)
        self.assertFalse(any(self.tp.checker.in_collision(q) for q in densify(path, 0.02)))


if __name__ == "__main__":
    unittest.main()
