"""How reliable and how fast is RRT-Connect here, and how much does shortcutting help?

Plans the hardest segment ("carry the cube over the wall") with many random seeds and records
planning time, tree size and path length before/after shortcutting. Planning only, no physics,
so it runs in seconds.

    python benchmark.py              # 100 seeds -> media/benchmark.png + media/benchmark.json
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rrt_sim.rrt_connect import RRTConnect, path_length, shortcut  # noqa: E402
from rrt_sim.scene import CUBE_GOAL, CUBE_HALF, HOME_Q, TABLE_TOP_Z, build  # noqa: E402
from rrt_sim.task import HOVER, TaskPlanner, cube_start_pos  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--step", type=float, default=0.15, help="RRT step size [rad]")
    args = ap.parse_args()

    model, robot = build(margin=0.02)
    tp = TaskPlanner(model, robot)
    cube = cube_start_pos()
    up = np.array([0, 0, HOVER])
    q_lift = tp.ik(cube + np.array([0, 0, 0.004]) + up, HOME_Q)
    place = np.array([CUBE_GOAL[0], CUBE_GOAL[1], TABLE_TOP_Z + CUBE_HALF + 0.006])
    q_place = tp.ik(place + up, q_lift)
    tp.checker.attach_cube(q_lift, cube + up)

    rows = []
    for seed in range(args.seeds):
        res = RRTConnect(tp.checker, tp.lower, tp.upper, step=args.step, seed=seed).plan(q_lift, q_place)
        if not res.success:
            rows.append({"seed": seed, "success": False})
            continue
        sm = shortcut(res.path, tp.checker, seed=seed)
        rows.append({"seed": seed, "success": True, "time_ms": 1000 * res.time_s, "nodes": res.nodes,
                     "raw_len": path_length(res.raw_path), "smooth_len": path_length(sm)})
    ok = [r for r in rows if r["success"]]
    direct = float(np.linalg.norm(q_place - q_lift))
    summary = {
        "seeds": args.seeds, "step_rad": args.step, "success_rate": len(ok) / len(rows),
        "time_ms_median": round(float(np.median([r["time_ms"] for r in ok])), 1),
        "time_ms_p95": round(float(np.percentile([r["time_ms"] for r in ok], 95)), 1),
        "nodes_median": int(np.median([r["nodes"] for r in ok])),
        "raw_len_median": round(float(np.median([r["raw_len"] for r in ok])), 2),
        "smooth_len_median": round(float(np.median([r["smooth_len"] for r in ok])), 2),
        "direct_len_in_collision": round(direct, 2),
    }
    print(json.dumps(summary, indent=2))
    out = os.path.join(HERE, "media")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "benchmark.json"), "w") as f:
        json.dump({"summary": summary, "runs": rows}, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    raw = np.array([r["raw_len"] for r in ok])
    smooth = np.array([r["smooth_len"] for r in ok])
    times = np.array([r["time_ms"] for r in ok])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    order = np.argsort(raw)
    a1.vlines(np.arange(len(ok)), smooth[order], raw[order], color="#bbb", lw=1)
    a1.plot(np.arange(len(ok)), raw[order], "o", ms=3, color="#999", label="raw RRT path")
    a1.plot(np.arange(len(ok)), smooth[order], "o", ms=3, color="#1f6fb2", label="after shortcutting")
    a1.axhline(direct, color="#c0392b", ls="--", lw=1)
    a1.text(len(ok) - 1, direct - 0.06, "straight line (goes through the wall)", color="#c0392b",
            fontsize=9, ha="right", va="top")
    a1.set_ylim(direct - 0.35, None)
    a1.set_xlabel("run (sorted by raw length)")
    a1.set_ylabel("joint-space path length [rad]")
    a1.set_title(f"Shortcutting: median {np.median(raw):.2f} -> {np.median(smooth):.2f} rad")
    a1.legend(loc="upper left")
    a2.hist(times, bins=20, color="#1f6fb2")
    a2.set_xlabel("planning time [ms]")
    a2.set_ylabel("runs")
    a2.set_title(f"{len(ok)}/{len(rows)} solved, median {np.median(times):.0f} ms")
    fig.savefig(os.path.join(out, "benchmark.png"), dpi=110)
    print("plot -> media/benchmark.png")


if __name__ == "__main__":
    main()
