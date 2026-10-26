"""The TAMP loop: plan symbolically, refine geometrically, and replan when geometry says no.

    forbidden = {}
    repeat:
        plan = A*(problem, without forbidden actions)          # task layer
        for each action in plan:
            try:   segments += refine(action)                   # motion layer
            except Infeasible:
                forbidden.add(action); start over               # feedback
        return segments                                         # every step is feasible

Forbidding the whole ground action is the simplest feedback that works here (spot_c is never
usable). A smarter version would learn *why* it failed and forbid only that situation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from .geometry import Infeasible, Refinement, Refiner
from .pddl import GroundAction, Problem, astar, ground


@dataclass
class Attempt:
    plan: List[str]
    expanded: int
    failed_step: Optional[int] = None
    failed_action: Optional[str] = None
    reason: Optional[str] = None


@dataclass
class TampResult:
    success: bool
    refinements: List[Refinement] = field(default_factory=list)
    attempts: List[Attempt] = field(default_factory=list)
    forbidden: List[str] = field(default_factory=list)
    time_s: float = 0.0
    collision_checks: int = 0


def solve(problem: Problem, refiner: Refiner, max_rounds: int = 10, verbose: bool = True) -> TampResult:
    t0 = time.time()
    actions = ground(problem)
    forbidden: List[GroundAction] = []
    result = TampResult(False)
    start = refiner.snapshot()
    for _ in range(max_rounds):
        search = astar(problem, actions, forbidden)
        if search.plan is None:
            if verbose:
                print("task planner: no plan left without the forbidden actions -> give up")
            break
        attempt = Attempt([str(a) for a in search.plan], search.expanded)
        result.attempts.append(attempt)
        if verbose:
            print(f"\nround {len(result.attempts)}: task plan with {len(search.plan)} actions "
                  f"({search.expanded} states expanded)")
        refiner.restore(start)
        refs: List[Refinement] = []
        for i, a in enumerate(search.plan):
            try:
                refs.append(refiner.refine(a))
                if verbose:
                    print(f"  {i + 1}. {str(a):28s} ok")
            except Infeasible as e:
                attempt.failed_step, attempt.failed_action, attempt.reason = i + 1, str(a), str(e)
                forbidden.append(a)
                result.forbidden.append(str(a))
                if verbose:
                    print(f"  {i + 1}. {str(a):28s} INFEASIBLE: {e}")
                    print(f"     -> forbid {a} and replan")
                break
        else:
            result.success, result.refinements = True, refs
            break
    result.time_s = time.time() - t0
    result.collision_checks = refiner.checker.checks
    return result
