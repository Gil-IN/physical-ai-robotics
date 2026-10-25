"""How much perception error can the open-loop pick-and-place tolerate?

Runs the task many times with Gaussian noise added to the cube positions the robot "sees"
(like an imperfect camera, see Lab 3.1 of the workshop) and plots the success rate.

    python noise_sweep.py                 # ~5 minutes, writes media/noise_sweep.png + .json
    python noise_sweep.py --trials 3      # quicker
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--levels", default="0,5,10,15,20,25,30", help="noise std-devs in millimetres")
    args = ap.parse_args()
    levels = [int(x) for x in args.levels.split(",")]
    out_dir = os.path.join(HERE, "media")
    tmp = os.path.join(out_dir, "_sweep_tmp")
    os.makedirs(tmp, exist_ok=True)

    table = []
    for mm in levels:
        ok = 0
        for seed in range(args.trials):
            subprocess.run([sys.executable, os.path.join(HERE, "run_pick_place.py"), "--no-video",
                            "--noise", str(mm / 1000), "--seed", str(seed), "--out", tmp],
                           check=True, capture_output=True)
            with open(os.path.join(tmp, "results.json")) as f:
                ok += json.load(f)["success"]
        rate = ok / args.trials
        table.append({"noise_mm": mm, "success_rate": rate, "trials": args.trials})
        print(f"noise {mm:3d} mm: {ok}/{args.trials} towers built")

    with open(os.path.join(out_dir, "noise_sweep.json"), "w") as f:
        json.dump(table, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    ax.plot([r["noise_mm"] for r in table], [100 * r["success_rate"] for r in table], "o-", color="#00798c", lw=2)
    ax.set_xlabel("perception noise, std-dev per axis [mm]")
    ax.set_ylabel("towers built [%]")
    ax.set_ylim(-5, 105)
    ax.set_title(f"Open-loop stacking vs. perception noise ({args.trials} runs per level)")
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(out_dir, "noise_sweep.png"), dpi=110)
    for name in os.listdir(tmp):
        os.remove(os.path.join(tmp, name))
    os.rmdir(tmp)
    print("plot -> media/noise_sweep.png")


if __name__ == "__main__":
    main()
