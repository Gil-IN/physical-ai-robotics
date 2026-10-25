"""Run Bug0, Bug1 and Bug2 on several 2D scenarios and save figures, GIFs and a results table.

Usage (from this folder):
    python run_demo.py                     # all scenarios, all algorithms
    python run_demo.py --scenario trap     # one scenario
    python run_demo.py --gif bug2:obstacles  # also make an animated GIF for one run

No ROS needed: only numpy + matplotlib (+ pillow for GIFs).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bug_algorithms"))   # the ROS package's pure-Python core
sys.path.insert(0, HERE)

from bug_algorithms.bug_core import BugPlanner, Mode, Scan  # noqa: E402
from world import SCENARIOS, World, scenario  # noqa: E402

ROBOT_RADIUS = 0.105   # TurtleBot3 Burger footprint radius [m]
DT = 0.05              # control period [s] (20 Hz)
COLORS = {"bug0": "#d1495b", "bug1": "#00798c", "bug2": "#edae49"}


@dataclass
class RunResult:
    algorithm: str
    scenario: str
    outcome: str
    time_s: float
    path_length: float
    min_clearance: float
    hits: int
    trajectory: List[Tuple[float, float, float]]
    modes: List[str]


def simulate(world: World, start, goal, algorithm: str, max_time: float = 240.0) -> RunResult:
    planner = BugPlanner(goal, algorithm)
    x, y, yaw = start
    traj, modes = [(x, y, yaw)], [planner.mode.value]
    length, min_clear, t = 0.0, math.inf, 0.0
    while t < max_time:
        ranges, inc = world.scan((x, y, yaw))
        v, w = planner.step((x, y, yaw), Scan(ranges, 0.0, inc, 3.5, 0.12))
        if planner.mode in (Mode.GOAL_REACHED, Mode.FAILED):
            break
        # unicycle kinematics (what a differential-drive robot does)
        nx = x + v * math.cos(yaw) * DT
        ny = y + v * math.sin(yaw) * DT
        yaw = math.atan2(math.sin(yaw + w * DT), math.cos(yaw + w * DT))
        length += math.hypot(nx - x, ny - y)
        x, y = nx, ny
        min_clear = min(min_clear, world.clearance(x, y) - ROBOT_RADIUS)
        traj.append((x, y, yaw))
        modes.append(planner.mode.value)
        t += DT
    outcome = {Mode.GOAL_REACHED: "reached", Mode.FAILED: "reported unreachable"}.get(planner.mode, "timeout")
    return RunResult(algorithm, "", outcome, round(t, 1), round(length, 2), round(min_clear, 3),
                     planner.hits, traj, modes)


# ---------------------------------------------------------------------- drawing
def draw_world(ax, world: World, start, goal, title: str):
    import matplotlib.patches as patches
    for x0, y0, x1, y1 in world.rects:
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, color="#3d405b"))
    for c in world.circles:
        ax.add_patch(patches.Circle((c.cx, c.cy), c.r, color="#3d405b"))
    ax.plot([start[0], goal[0]], [start[1], goal[1]], ls=":", color="#999", lw=1, label="M-line")
    ax.plot(*start[:2], "o", color="#222", ms=7)
    ax.plot(*goal, "*", color="#2a9d8f", ms=16)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)


def save_comparison(name: str, results: List[RunResult], out_dir: str):
    import matplotlib.pyplot as plt
    world, start, goal, title = scenario(name)
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.6), constrained_layout=True)
    for ax, r in zip(axes, results):
        draw_world(ax, world, start, goal, f"{r.algorithm.upper()}: {r.outcome}")
        xs, ys = [p[0] for p in r.trajectory], [p[1] for p in r.trajectory]
        ax.plot(xs, ys, color=COLORS[r.algorithm], lw=2.2)
        ax.text(0.02, 0.02, f"path {r.path_length} m · {r.time_s} s · hits {r.hits}",
                transform=ax.transAxes, fontsize=9, color="#333",
                bbox=dict(fc="white", ec="none", alpha=0.8))
        pad = 0.6
        allx = xs + [start[0], goal[0]] + [v for rc in world.rects for v in (rc[0], rc[2])] \
            + [c.cx + s * c.r for c in world.circles for s in (-1, 1)]
        ally = ys + [start[1], goal[1]] + [v for rc in world.rects for v in (rc[1], rc[3])] \
            + [c.cy + s * c.r for c in world.circles for s in (-1, 1)]
        ax.set_xlim(min(allx) - pad, max(allx) + pad)
        ax.set_ylim(min(ally) - pad, max(ally) + pad)
    fig.suptitle(title, fontsize=13, weight="bold")
    path = os.path.join(out_dir, f"{name}_comparison.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def save_gif(name: str, r: RunResult, out_dir: str, fps: int = 20, max_frames: int = 300):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    world, start, goal, title = scenario(name)
    fig, ax = plt.subplots(figsize=(5.4, 4.3), dpi=80, constrained_layout=True)
    draw_world(ax, world, start, goal, f"{r.algorithm.upper()} · {title}")
    xs, ys = [p[0] for p in r.trajectory], [p[1] for p in r.trajectory]
    pad = 0.6
    ax.set_xlim(min(xs + [goal[0]]) - pad, max(xs + [goal[0]]) + pad)
    ax.set_ylim(min(ys + [goal[1]]) - pad - 0.5, max(ys + [goal[1]]) + pad + 0.5)
    line, = ax.plot([], [], color=COLORS[r.algorithm], lw=2.2)
    body = plt.Circle((xs[0], ys[0]), ROBOT_RADIUS, color="#222", zorder=5)
    ax.add_patch(body)
    heading, = ax.plot([], [], color="white", lw=2, zorder=6)
    label = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=10, va="top",
                    bbox=dict(fc="white", ec="none", alpha=0.85))
    stride = max(4, len(xs) // max_frames)          # long runs are sped up to keep the GIF small
    frames = list(range(0, len(xs), stride)) + [len(xs) - 1] * fps   # hold the last frame 1 s

    def update(i):
        line.set_data(xs[: i + 1], ys[: i + 1])
        body.center = (xs[i], ys[i])
        yaw = r.trajectory[i][2]
        heading.set_data([xs[i], xs[i] + 0.1 * math.cos(yaw)], [ys[i], ys[i] + 0.1 * math.sin(yaw)])
        label.set_text(f"t = {i * DT:5.1f} s   mode: {r.modes[i]}")
        return line, body, heading, label

    anim = FuncAnimation(fig, update, frames=frames, blit=True)
    path = os.path.join(out_dir, f"{r.algorithm}_{name}.gif")
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=SCENARIOS, help="run only this scenario")
    ap.add_argument("--gif", action="append", default=[],
                    help="algorithm:scenario to animate, e.g. bug2:obstacles (repeatable)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "media"))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    names = [args.scenario] if args.scenario else SCENARIOS
    rows = []
    all_results = {}
    for name in names:
        world, start, goal, _ = scenario(name)
        results = []
        for alg in ("bug0", "bug1", "bug2"):
            r = simulate(world, start, goal, alg)
            r.scenario = name
            results.append(r)
            all_results[(alg, name)] = r
            rows.append(r)
            print(f"{name:12s} {alg}: {r.outcome:22s} time {r.time_s:6.1f}s  path {r.path_length:6.2f}m  "
                  f"min clearance {r.min_clearance:+.3f}m  hits {r.hits}")
        if not args.no_plots:
            save_comparison(name, results, args.out)

    for spec in args.gif:
        alg, name = spec.split(":")
        r = all_results.get((alg, name))
        if r is None:
            world, start, goal, _ = scenario(name)
            r = simulate(world, start, goal, alg)
        print("GIF ->", save_gif(name, r, args.out))

    table = os.path.join(args.out, "results.md")
    with open(table, "w") as f:
        f.write("| scenario | algorithm | outcome | time [s] | path [m] | min clearance [m] | wall hits |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r.scenario} | {r.algorithm} | {r.outcome} | {r.time_s} | {r.path_length} | "
                    f"{r.min_clearance} | {r.hits} |\n")
    print("table ->", table)


if __name__ == "__main__":
    main()
