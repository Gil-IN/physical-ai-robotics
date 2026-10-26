"""UR5e + Robotiq 2F-85 stacks three cubes into a tower in MuJoCo.

Examples
    python run_pick_place.py                         # run headless, save video + plots to media/
    python run_pick_place.py --viewer                # watch it live in the MuJoCo viewer
    python run_pick_place.py --order blue,red,green  # different stacking order
    python run_pick_place.py --noise 0.01            # 1 cm perception noise: does it still work?

Outputs (in media/ unless --out is given)
    pick_place.mp4    video of the run          tracking.png   joint targets vs actual joints
    results.json      success + placement errors
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if sys.platform.startswith("linux") and "--viewer" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")   # off-screen rendering without a window

import mujoco  # noqa: E402

from ur5e_sim.planner import Planner, make_stack_plan  # noqa: E402
from ur5e_sim.scene import (CUBE_HALF, TABLE_TOP_Z, TARGET_XY, build, cube_names,  # noqa: E402
                            reset_home)


def save_video(frames, path: str, fps: int) -> str:
    """MP4 through ffmpeg if available (imageio-ffmpeg or system ffmpeg), otherwise a GIF."""
    ffmpeg = None
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg = shutil.which("ffmpeg")
    h, w, _ = frames[0].shape
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-crf", "26", path]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        proc.wait()
        return path
    from PIL import Image
    gif = os.path.splitext(path)[0] + ".gif"
    imgs = [Image.fromarray(f) for f in frames[::2]]
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=int(2000 / fps), loop=0)
    return gif


def save_gif(frames, path: str, fps: int, width: int = 400, speedup: float = 2.0) -> str:
    """A small looping GIF for the README: 2x speed, 6 frames per (sped-up) second, 64 colours."""
    from PIL import Image
    step = max(1, int(round(fps * speedup / 6)))
    imgs = []
    for f in frames[::step]:
        img = Image.fromarray(f)
        img = img.resize((width, int(img.height * width / img.width)))
        imgs.append(img.convert("P", palette=Image.ADAPTIVE, colors=64))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / 6), loop=0)
    return path


def plot_tracking(log, labels, path: str, title: str = "Planned (dashed) vs. actual joint angles") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array(log["t"])
    q, qd = np.array(log["q"]), np.array(log["q_des"])
    names = ["shoulder pan", "shoulder lift", "elbow", "wrist 1", "wrist 2", "wrist 3"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, constrained_layout=True)
    for j in range(6):
        axes[0].plot(t, qd[:, j], lw=1.2, ls="--", color=f"C{j}")
        axes[0].plot(t, q[:, j], lw=1.6, color=f"C{j}", label=names[j])
    axes[0].set_ylabel("joint angle [rad]")
    fig.suptitle(title)
    axes[0].legend(ncol=6, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    err = np.degrees(np.abs(q - qd)).max(axis=1)
    axes[1].plot(t, err, color="#333")
    axes[1].set_ylabel("max joint error [deg]")
    axes[1].set_xlabel("time [s]")
    for t0, lab in labels:
        if lab.startswith(("grasp", "release")):
            axes[1].axvline(t0, color="#bbb", lw=0.8)
            axes[1].text(t0, err.max() * 0.95, lab, rotation=90, fontsize=7, va="top", color="#666")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", default="red,green,blue", help="stacking order, bottom first")
    ap.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer")
    ap.add_argument("--noise", type=float, default=0.0, help="std-dev of cube position noise [m]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--camera", default="overview")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(HERE, "media"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--gif", action="store_true", help="also save a small GIF (for the README)")
    ap.add_argument("--max-joint-speed", type=float, default=1.0,
                    help="joint speed limit for free-space moves [rad/s] (the real UR5e allows ~3.1)")
    ap.add_argument("--plot-name", default="tracking.png", help="file name of the tracking plot")
    args = ap.parse_args()

    order = [c.strip() for c in args.order.split(",")]
    if sorted(order) != sorted(cube_names()):
        sys.exit(f"--order must contain each of {cube_names()} once")
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---- build the world and let the cubes settle on the table
    model, robot = build()
    data = mujoco.MjData(model)
    reset_home(model, data, robot)
    for _ in range(250):
        mujoco.mj_step(model, data)

    # ---- "perception": read cube positions (optionally noisy, like a real camera would be)
    seen = {n: data.body(n).xpos.copy() + np.r_[rng.normal(0, args.noise, 2), 0.0] for n in order}

    # ---- plan
    t0 = time.time()
    traj = Planner(model, robot, max_joint_speed=args.max_joint_speed).plan(data.qpos[robot.qpos_idx].copy(), make_stack_plan(seen, order))
    print(f"planned {traj.t[-1]:.1f} s of motion in {time.time() - t0:.1f} s "
          f"({len(traj.t)} IK solutions, {traj.ik_failures} not fully converged)")

    # ---- execute
    renderer = None if args.no_video or args.viewer else mujoco.Renderer(model, 480, 720)
    frames, log = [], {"t": [], "q": [], "q_des": []}
    sim_end = traj.t[-1] + 1.0
    viewer = None
    if args.viewer:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
    t_start, wall_start, next_frame, current, step = data.time, time.time(), 0.0, "", 0
    while data.time - t_start < sim_end:
        t = data.time - t_start
        q_des, grip = traj.sample(t)
        data.ctrl[robot.arm_act] = q_des
        data.ctrl[robot.grip_act] = grip
        mujoco.mj_step(model, data)
        step += 1
        if step % 10 == 0:                         # log at 50 Hz
            log["t"].append(t); log["q"].append(data.qpos[robot.qpos_idx].copy()); log["q_des"].append(q_des)
        label = [lab for (ts, lab) in traj.labels if ts <= t]
        if label and label[-1] != current:
            current = label[-1]
            print(f"  t={t:5.1f}s  {current}")
        if renderer is not None and t >= next_frame:
            renderer.update_scene(data, camera=args.camera)
            frames.append(renderer.render().copy())
            next_frame += 1.0 / args.fps
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            lag = (data.time - t_start) - (time.time() - wall_start)
            if lag > 0:
                time.sleep(lag)

    if renderer is not None:
        renderer.close()

    # ---- evaluate: is every cube where the tower plan wanted it?
    results = {"order": order, "noise_m": args.noise, "cubes": {}}
    ok = True
    for level, name in enumerate(order):
        want = np.array([TARGET_XY[0], TARGET_XY[1], TABLE_TOP_Z + CUBE_HALF * (2 * level + 1)])
        got = data.body(name).xpos
        xy_err, z_err = float(np.linalg.norm(got[:2] - want[:2])), float(abs(got[2] - want[2]))
        placed = xy_err < 0.015 and z_err < 0.01
        ok &= placed
        results["cubes"][name] = {"level": level, "xy_error_mm": round(1000 * xy_err, 1),
                                  "z_error_mm": round(1000 * z_err, 1), "placed": placed}
        print(f"  {name:6s} level {level}: xy error {1000 * xy_err:5.1f} mm, z error {1000 * z_err:5.1f} mm"
              f"  -> {'OK' if placed else 'MISSED'}")
    q_err = np.degrees(np.abs(np.array(log["q"]) - np.array(log["q_des"])))
    results.update(success=bool(ok), max_joint_speed=args.max_joint_speed, duration_s=round(float(traj.t[-1]), 1),
                   max_joint_tracking_error_deg=round(float(q_err.max()), 2),
                   mean_joint_tracking_error_deg=round(float(q_err.mean()), 3),
                   ik_not_converged=int(traj.ik_failures))
    print("SUCCESS: tower built" if ok else "FAILED: tower not built as planned")

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    plot_tracking(log, traj.labels, os.path.join(args.out, args.plot_name),
                  title=f"Planned (dashed) vs. actual joint angles, max joint speed {args.max_joint_speed:g} rad/s")
    if frames:
        print("video ->", save_video(frames, os.path.join(args.out, "pick_place.mp4"), args.fps))
        if args.gif:
            print("gif   ->", save_gif(frames, os.path.join(args.out, "pick_place.gif"), args.fps))
    if viewer is not None:
        print("close the viewer window to exit")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
