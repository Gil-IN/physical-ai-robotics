"""A small PDDL reader and an A* task planner (STRIPS subset: untyped, positive preconditions).

Enough for classic planning domains like the blocks world, and short enough to read in one sitting.
A state is a frozenset of ground atoms, e.g. ("on", "blue", "red").
"""

from __future__ import annotations

import heapq
import itertools
import re
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

Atom = Tuple[str, ...]
State = FrozenSet[Atom]


# ----------------------------------------------------------------------------- parsing
def _tokenize(text: str) -> List[str]:
    text = re.sub(r";[^\n]*", "", text).lower()
    return re.findall(r"\(|\)|[^\s()]+", text)


def _parse(tokens: List[str]):
    """Tokens -> nested Python lists (an s-expression tree)."""
    stack: List[list] = [[]]
    for tok in tokens:
        if tok == "(":
            stack.append([])
        elif tok == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(tok)
    return stack[0][0]


def _section(tree, key: str):
    for item in tree:
        if isinstance(item, list) and item and item[0] == key:
            return item
    return None


def _conjunction(expr) -> Tuple[List[list], List[list]]:
    """(and (p a) (not (q b)) ...) -> (positive atoms, negated atoms), as parameterised lists."""
    if not expr:
        return [], []
    items = expr[1:] if expr[0] == "and" else [expr]
    pos, neg = [], []
    for it in items:
        if it[0] == "not":
            neg.append(it[1])
        else:
            pos.append(it)
    return pos, neg


@dataclass
class Action:
    name: str
    params: List[str]
    pre: List[list]
    add: List[list]
    delete: List[list]


@dataclass(frozen=True)
class GroundAction:
    name: str
    args: Tuple[str, ...]
    pre: FrozenSet[Atom] = field(compare=False)
    add: FrozenSet[Atom] = field(compare=False)
    delete: FrozenSet[Atom] = field(compare=False)

    def __str__(self) -> str:
        return f"({self.name} {' '.join(self.args)})"


@dataclass
class Problem:
    actions: List[Action]
    objects: List[str]
    init: State
    goal: FrozenSet[Atom]


def load(domain_text: str, problem_text: str) -> Problem:
    dom, prob = _parse(_tokenize(domain_text)), _parse(_tokenize(problem_text))
    actions = []
    for item in dom:
        if isinstance(item, list) and item and item[0] == ":action":
            kv = {item[i]: item[i + 1] for i in range(2, len(item) - 1, 2)}
            params = [p for p in kv.get(":parameters", []) if p.startswith("?")]
            pre, _ = _conjunction(kv.get(":precondition", []))
            add, delete = _conjunction(kv.get(":effect", []))
            actions.append(Action(item[1], params, pre, add, delete))
    objects = [o for o in _section(prob, ":objects")[1:] if o != "-"]
    init = frozenset(tuple(a) for a in _section(prob, ":init")[1:])
    goal_pos, _ = _conjunction(_section(prob, ":goal")[1])
    return Problem(actions, objects, init, frozenset(tuple(a) for a in goal_pos))


# ----------------------------------------------------------------------------- grounding
def ground(problem: Problem) -> List[GroundAction]:
    """Every action with every combination of objects whose static preconditions can hold."""
    out = []
    for act in problem.actions:
        for combo in itertools.product(problem.objects, repeat=len(act.params)):
            if len(set(combo)) < len(combo):
                continue                       # no action uses the same object twice here
            sub = dict(zip(act.params, combo))
            g = lambda atoms: frozenset(tuple(sub.get(t, t) for t in a) for a in atoms)  # noqa: E731
            out.append(GroundAction(act.name, combo, g(act.pre), g(act.add), g(act.delete)))
    return out


def apply(state: State, a: GroundAction) -> State:
    return (state - a.delete) | a.add


# ----------------------------------------------------------------------------- search
@dataclass
class SearchResult:
    plan: Optional[List[GroundAction]]
    expanded: int


def astar(problem: Problem, actions: Sequence[GroundAction],
          forbidden: Iterable[GroundAction] = ()) -> SearchResult:
    """A* with the goal-count heuristic: h = number of goal atoms not yet true.

    `forbidden` lets the motion layer veto ground actions it proved impossible.
    """
    banned: Set[GroundAction] = set(forbidden)
    usable = [a for a in actions if a not in banned]
    h = lambda s: len(problem.goal - s)  # noqa: E731
    tie = itertools.count()
    frontier = [(h(problem.init), 0, next(tie), problem.init)]
    parent: Dict[State, Tuple[Optional[State], Optional[GroundAction]]] = {problem.init: (None, None)}
    cost = {problem.init: 0}
    expanded = 0
    while frontier:
        _, g, _, state = heapq.heappop(frontier)
        if g > cost[state]:
            continue
        expanded += 1
        if problem.goal <= state:
            plan = []
            while parent[state][0] is not None:
                state, a = parent[state]
                plan.append(a)
            return SearchResult(plan[::-1], expanded)
        for a in usable:
            if a.pre <= state:
                nxt = apply(state, a)
                if g + 1 < cost.get(nxt, 1 << 30):
                    cost[nxt] = g + 1
                    parent[nxt] = (state, a)
                    heapq.heappush(frontier, (g + 1 + h(nxt), g + 1, next(tie), nxt))
    return SearchResult(None, expanded)
