"""Task and Motion Planning: a PDDL planner and RRT-Connect build a tower behind a wall.

    python run_tamp.py               # plan, simulate, check the goal -> media/
    python run_tamp.py --viewer      # watch it live
    python run_tamp.py --gif         # also a small GIF for the README

Steps
  1. read pddl/domain.pddl + pddl/problem.pddl and plan with A*            (task layer)
  2. refine every action into collision-free arm motion (IK + RRT)        (motion layer)
     an impossible action is forbidden and the task planner replans       (feedback)
  3. execute the whole motion in MuJoCo physics                           (control)
  4. read the cube positions back, turn them into symbols, check the goal (state estimation)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if sys.platform.startswith("linux") and "--viewer" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

from tamp.geometry import Refiner  # noqa: E402
from tamp.loop import solve  # noqa: E402
from tamp.pddl import load  # noqa: E402
from tamp.scene import CUBE_HALF, HOME_Q, SPOTS, TABLE_TOP_Z, build, initial_cube_positions  # noqa: E402

PLANNING_MARGIN = 0.01        # [m] cubes and table are inflated by this much for planning
OBSTACLE_MARGIN = 0.035       # [m] wall and pole: more, the arm passes them fast and the servos lag


def perceive(positions: dict) -> set:
    """Cube positions -> symbolic facts (on x y), the way a camera-based system would."""
    facts = set()
    for c, p in positions.items():
        for spot, (x, y) in SPOTS.items():
            if np.hypot(p[0] - x, p[1] - y) < 0.02 and abs(p[2] - (TABLE_TOP_Z + CUBE_HALF)) < 0.01:
                facts.add(("on", c, spot))
        for other, q in positions.items():
            if other != c and np.hypot(p[0] - q[0], p[1] - q[1]) < 0.02 and abs(p[2] - q[2] - 2 * CUBE_HALF) < 0.01:
                facts.add(("on", c, other))
    return facts


def plot_rounds(result, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rounds = result.attempts
    n = max(len(a.plan) for a in rounds)
    fig, ax = plt.subplots(figsize=(13, 1.3 + 1.1 * len(rounds)), constrained_layout=True)
    for r, att in enumerate(rounds):
        y = len(rounds) - 1 - r
        for i, act in enumerate(att.plan):
            step = i + 1
            if att.failed_step is None or step < att.failed_step:
                face, edge, txt = "#e3f1e6", "#2f7a3a", "#1d3b22"
            elif step == att.failed_step:
                face, edge, txt = "#f8dcd8", "#b23a2e", "#5c1a14"
            else:
                face, edge, txt = "#f2f2f2", "#cccccc", "#9a9a9a"
            ax.add_patch(plt.Rectangle((i + 0.05, y + 0.12), 0.9, 0.76, facecolor=face, edgecolor=edge, lw=1.4))
            name, *args = act.strip("()").split()
            ax.text(i + 0.5, y + 0.6, name, ha="center", va="center", fontsize=9, color=txt, weight="bold")
            ax.text(i + 0.5, y + 0.36, " ".join(args), ha="center", va="center", fontsize=8, color=txt)
        label = f"round {r + 1}"
        if att.failed_step:
            label += f"\nstep {att.failed_step} infeasible"
        else:
            label += "\nall steps feasible"
        ax.text(-0.15, y + 0.5, label, ha="right", va="center", fontsize=9)
    ax.set_xlim(-1.6, n)
    ax.set_ylim(0, len(rounds))
    ax.axis("off")
    ax.set_title("Task plan -> motion check -> replan  (green: refined into motion, red: impossible, grey: not tried)",
                 fontsize=10, loc="left")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", default=os.path.join(HERE, "pddl", "domain.pddl"))
    ap.add_argument("--problem", default=os.path.join(HERE, "pddl", "problem.pddl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--camera", default="side")
    ap.add_argument("--out", default=os.path.join(HERE, "media"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(args.domain) as f, open(args.problem) as g:
        problem = load(f.read(), g.read())
    cube_pos = initial_cube_positions(problem.init)

    # ---- 1 + 2: plan and refine
    plan_model, plan_robot = build(cube_pos, margin=PLANNING_MARGIN, obstacle_margin=OBSTACLE_MARGIN)
    result = solve(problem, Refiner(plan_model, plan_robot, cube_pos, seed=args.seed))
    if not result.success:
        sys.exit("no feasible plan found")
    segments = [s for r in result.refinements for s in r.segments]
    qs = [HOME_Q.copy()] + [q for s in segments for q in s.q]
    grips = [segments[0].grip] + [s.grip for s in segments for _ in s.q]
    labels, t = [], 0.0
    for s in segments:
        labels.append((t, s.label))
        t += len(s.q) * 0.02
    print(f"\nplanned {len(result.attempts)} round(s), {len(result.refinements)} actions, "
          f"{t:.1f} s of motion in {result.time_s:.2f} s ({result.collision_checks} collision checks)")

    # ---- 3: execute in physics
    model, robot = build(cube_pos, margin=0.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[robot.qpos_idx] = HOME_Q
    data.ctrl[robot.arm_act] = HOME_Q
    mujoco.mj_forward(model, data)
    for _ in range(200):
        mujoco.mj_step(model, data)
    renderer = None if (args.no_video or args.viewer) else mujoco.Renderer(model, 480, 720)
    viewer = None
    if args.viewer:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
    obstacle_ids = {model.geom("wall").id, model.geom("pole").id}
    hits, frames, next_frame, fps, current = 0, [], 0.0, 30, ""
    t0, wall0 = data.time, time.time()
    T = len(qs) * 0.02
    while data.time - t0 < T + 1.0:
        tt = data.time - t0
        k = min(int(tt / 0.02), len(qs) - 2)
        a = (tt - k * 0.02) / 0.02
        data.ctrl[robot.arm_act] = (1 - min(a, 1)) * qs[k] + min(a, 1) * qs[k + 1]
        data.ctrl[robot.grip_act] = grips[k]
        mujoco.mj_step(model, data)
        for c in data.contact[:data.ncon]:
            if (c.geom1 in obstacle_ids) != (c.geom2 in obstacle_ids) and c.dist < 0:
                b1 = model.body(model.geom_bodyid[c.geom1]).name
                b2 = model.body(model.geom_bodyid[c.geom2]).name
                if b1.startswith(("ur5e_", "gripper_")) or b2.startswith(("ur5e_", "gripper_")) or \
                        b1 in cube_pos or b2 in cube_pos:
                    hits += 1
                    break
        lab = [l for (s, l) in labels if s <= tt]
        if lab and lab[-1] != current:
            current = lab[-1]
        if renderer is not None and tt >= next_frame:
            renderer.update_scene(data, camera=args.camera)
            frames.append(renderer.render().copy())
            next_frame += 1.0 / fps
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            lag = (data.time - t0) - (time.time() - wall0)
            if lag > 0:
                time.sleep(lag)
    if renderer is not None:
        renderer.close()

    # ---- 4: perceive and check the goal
    final = {c: data.body(c).xpos.copy() for c in cube_pos}
    facts = perceive(final)
    missing = problem.goal - facts
    success = not missing and hits == 0
    print("perceived:", sorted(" ".join(f) for f in facts))
    print("goal:     ", sorted(" ".join(f) for f in problem.goal))
    print(f"obstacle contacts during execution: {hits} steps")
    print("SUCCESS: goal holds in the simulated world" if success else f"FAILED, missing: {missing}")

    summary = {
        "success": bool(success), "rounds": len(result.attempts),
        "attempts": [a.__dict__ for a in result.attempts], "forbidden": result.forbidden,
        "planning_time_s": round(result.time_s, 2), "collision_checks": result.collision_checks,
        "motion_time_s": round(T, 1), "obstacle_contact_steps": hits,
        "perceived": sorted(" ".join(f) for f in facts),
        "final_positions": {c: [round(float(v), 4) for v in p] for c, p in final.items()},
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    plot_rounds(result, os.path.join(args.out, "rounds.png"))
    if frames:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "rp", os.path.join(HERE, "..", "02-ur5e-mujoco-pick-and-place", "run_pick_place.py"))
        rp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rp)
        print("video ->", rp.save_video(frames, os.path.join(args.out, "tamp.mp4"), fps))
        if args.gif:
            print("gif   ->", rp.save_gif(frames, os.path.join(args.out, "tamp.gif"), fps))
    if viewer is not None:
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
