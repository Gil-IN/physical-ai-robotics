"""Run:  python -m unittest discover tests
The PDDL tests need only Python; the TAMP test needs MuJoCo + project 02's models (skipped otherwise)."""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

from tamp.pddl import apply, astar, ground, load  # noqa: E402


def read(name):
    with open(os.path.join(ROOT, "pddl", name)) as f:
        return f.read()


class PDDLTests(unittest.TestCase):
    def setUp(self):
        self.problem = load(read("domain.pddl"), read("problem.pddl"))
        self.actions = ground(self.problem)

    def test_parsing(self):
        self.assertEqual({a.name for a in self.problem.actions}, {"pick", "place"})
        self.assertIn(("on", "blue", "red"), self.problem.init)
        self.assertEqual(len(self.problem.goal), 3)

    def test_plan_is_valid_and_reaches_goal(self):
        plan = astar(self.problem, self.actions).plan
        state = self.problem.init
        for a in plan:
            self.assertTrue(a.pre <= state, f"{a} not applicable")
            state = apply(state, a)
        self.assertTrue(self.problem.goal <= state)
        self.assertEqual(len(plan), 8, "the shortest plan has 8 actions")

    def test_forbidden_actions_are_avoided(self):
        bad = [a for a in self.actions if a.name == "place" and a.args[1] == "spot_c"]
        plan = astar(self.problem, self.actions, bad).plan
        self.assertTrue(all(a not in bad for a in plan))

    def test_unsolvable_returns_none(self):
        bad = [a for a in self.actions if a.name == "place" and a.args[1] == "spot_goal"]
        self.assertIsNone(astar(self.problem, self.actions, bad).plan)


class TampLoopTests(unittest.TestCase):
    def test_replans_around_the_pole(self):
        try:
            from tamp.geometry import Refiner
            from tamp.loop import solve
            from tamp.scene import build, initial_cube_positions
            problem = load(read("domain.pddl"), read("problem.pddl"))
            cubes = initial_cube_positions(problem.init)
            model, robot = build(cubes, margin=0.01)
        except (ImportError, FileNotFoundError) as exc:
            self.skipTest(f"MuJoCo or models missing: {exc}")
        result = solve(problem, Refiner(model, robot, cubes), verbose=False)
        self.assertTrue(result.success)
        self.assertEqual(result.forbidden, ["(place blue spot_c)"])
        self.assertEqual(len(result.attempts), 2)


if __name__ == "__main__":
    unittest.main()
