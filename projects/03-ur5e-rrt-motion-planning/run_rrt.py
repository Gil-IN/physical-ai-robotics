"""UR5e carries a cube over a wall: RRT-Connect motion planning in MuJoCo.

    python run_rrt.py                    # plan with RRT-Connect, simulate, save video/plots -> media/
    python run_rrt.py --viewer           # watch it live
    python run_rrt.py --method direct    # the naive way (straight in joint space): hits the wall
    python run_rrt.py --compare --gif    # both, plus the comparison plot used in the README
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

from rrt_sim.scene import CUBE_GOAL, CUBE_HALF, POST, TABLE_TOP_Z, WALL, WALL_HEIGHT, build, reset  # noqa: E402
from rrt_sim.task import TaskPlanner, path_stats  # noqa: E402

SAFETY_MARGIN = 0.02   # [m] planned paths keep this distance from obstacles


def simulate(method: str, seed: int, out_dir: str, video: bool, gif: bool, viewer: bool, camera: str):
    sim_model, robot = build(margin=0.0)            # physics: true geometry
    plan_model, plan_robot = build(margin=SAFETY_MARGIN)   # planning: inflated obstacles
    data = mujoco.MjData(sim_model)
    reset(sim_model, data, robot)
    for _ in range(200):                            # let the cube settle
        mujoco.mj_step(sim_model, data)

    t0 = time.time()
    planner = TaskPlanner(plan_model, plan_robot, method=method, seed=seed)
    traj = planner.plan_task(data.body("cube").xpos.copy())
    plan_time = time.time() - t0
    print(f"[{method}] planned {traj.t[-1]:.1f} s of motion in {plan_time:.2f} s")
    for name, res, sm in traj.plans:
        s = path_stats(name, res, sm)
        print(f"   {name:22s} RRT iters {s['iterations']:3d}, nodes {s['tree_nodes']:3d}, "
              f"{s['plan_time_ms']:6.1f} ms, path {s['raw_length_rad']:.2f} -> {s['smoothed_length_rad']:.2f} rad")

    # gripper (TCP) position along the plan, for the comparison plot
    kin = mujoco.MjData(plan_model)
    tcp = []
    for q in traj.q:
        kin.qpos[plan_robot.qpos_idx] = q
        mujoco.mj_kinematics(plan_model, kin)
        tcp.append(kin.site_xpos[plan_robot.tcp_site].copy())

    renderer = None if (not video or viewer) else mujoco.Renderer(sim_model, 480, 720)
    v = None
    if viewer:
        from mujoco import viewer as mj_viewer
        v = mj_viewer.launch_passive(sim_model, data)
    obstacle_ids = {sim_model.geom(n).id for n in ("wall", "post")}
    hits, frames, fps, next_frame = 0, [], 30, 0.0
    t_start, wall_clock = data.time, time.time()
    while data.time - t_start < traj.t[-1] + 1.0:
        t = data.time - t_start
        q_des, grip = traj.sample(t)
        data.ctrl[robot.arm_act] = q_des
        data.ctrl[robot.grip_act] = grip
        mujoco.mj_step(sim_model, data)
        for c in data.contact[:data.ncon]:
            if (c.geom1 in obstacle_ids) != (c.geom2 in obstacle_ids) and c.dist < 0:
                hits += 1
                break
        if renderer is not None and t >= next_frame:
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render().copy())
            next_frame += 1.0 / fps
        if v is not None:
            if not v.is_running():
                break
            v.sync()
            lag = (data.time - t_start) - (time.time() - wall_clock)
            if lag > 0:
                time.sleep(lag)
    if renderer is not None:
        renderer.close()

    cube = data.body("cube").xpos
    err = float(np.linalg.norm(cube[:2] - np.array(CUBE_GOAL)))
    success = err < 0.02 and abs(cube[2] - (TABLE_TOP_Z + CUBE_HALF)) < 0.01 and hits == 0
    result = {"method": method, "seed": seed, "success": bool(success),
              "cube_xy_error_mm": round(1000 * err, 1),
              "obstacle_contact_steps": hits,
              "motion_time_s": round(traj.t[-1], 1), "planning_time_s": round(plan_time, 2),
              "segments": [path_stats(n, r, s) for n, r, s in traj.plans]}
    print(f"[{method}] cube {1000 * err:.0f} mm from the goal, {hits} sim steps touching the wall/post "
          f"-> {'SUCCESS' if success else 'FAILED'}")

    if frames:
        sys.path.insert(0, os.path.join(HERE, "..", "02-ur5e-mujoco-pick-and-place"))
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "rp", os.path.join(HERE, "..", "02-ur5e-mujoco-pick-and-place", "run_pick_place.py"))
        rp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rp)
        print("video ->", rp.save_video(frames, os.path.join(out_dir, f"{method}.mp4"), fps))
        if gif:
            print("gif   ->", rp.save_gif(frames, os.path.join(out_dir, f"{method}.gif"), fps))
    if v is not None:
        while v.is_running():
            v.sync()
            time.sleep(0.05)
    return result, traj, np.array(tcp)


def plot_compare(runs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    colors = {"direct": "#c0392b", "rrt": "#1f6fb2"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    wx, wy = WALL["center"]
    hx, hy = WALL["half"]
    ax1.add_patch(patches.Rectangle((wx - hx, wy - hy), 2 * hx, 2 * hy, color="#8a4b3a"))
    ax1.add_patch(patches.Circle(POST["center"], POST["radius"], color="#8a4b3a"))
    for method, (res, traj, tcp) in runs.items():
        t = np.asarray(traj.t)
        c0 = [s for s, l in traj.labels if l == "carry over the wall"][0]
        c1 = [s for s, l in traj.labels if l == "place"][0]
        m = (t >= c0) & (t <= c1)
        ax1.plot(tcp[m, 0], tcp[m, 1], color=colors[method], lw=2, label=method.upper())
        ax2.plot(t[m] - c0, tcp[m, 2] - TABLE_TOP_Z, color=colors[method], lw=2,
                 label=f"{method.upper()}: {'success' if res['success'] else 'hits the wall'}")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title("Gripper path while carrying (top view)")
    ax1.legend()
    ax2.axhline(WALL_HEIGHT, color="#8a4b3a", ls="--")
    ax2.text(0.05, WALL_HEIGHT + 0.01, "top of the wall", color="#8a4b3a", fontsize=9)
    ax2.set_xlabel("time since lift [s]")
    ax2.set_ylabel("gripper (TCP) height above table [m]")
    ax2.set_title("The cube must clear the wall")
    ax2.legend(loc="lower right")
    fig.savefig(os.path.join(out_dir, "compare.png"), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["rrt", "direct"], default="rrt")
    ap.add_argument("--compare", action="store_true", help="run both methods")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--camera", default="side")
    ap.add_argument("--out", default=os.path.join(HERE, "media"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    methods = ["direct", "rrt"] if args.compare else [args.method]
    runs = {}
    for m in methods:
        runs[m] = simulate(m, args.seed, args.out, not args.no_video, args.gif, args.viewer, args.camera)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({m: r[0] for m, r in runs.items()}, f, indent=2)
    if args.compare:
        plot_compare(runs, args.out)
        print("plot  ->", os.path.join(args.out, "compare.png"))


if __name__ == "__main__":
    main()
