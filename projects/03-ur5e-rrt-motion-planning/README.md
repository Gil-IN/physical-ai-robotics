# UR5e Motion Planning with RRT-Connect (MuJoCo)

The UR5e has to move a cube to the other side of a wall. Moving the joints straight from A to B (what project 02 does) drives the cube into the wall. A sampling-based planner, **RRT-Connect**, written from scratch here, finds a collision-free way over it.

| Straight joint-space move: hits the wall | RRT-Connect: over the wall |
|---|---|
| ![direct](media/direct.gif) | ![rrt](media/rrt.gif) |

## How it works

| Piece | File | What it does |
|---|---|---|
| Scene | `rrt_sim/scene.py` | Project 02's UR5e + Robotiq gripper, a table split by a 26 cm wall, a pole, one cube. A second copy of the model with obstacles inflated by 2 cm is used only for planning |
| Collision checking | `rrt_sim/collision.py` | Writes joint angles into a scratch `MjData`, runs MuJoCo's collision detection only (`mj_fwdPosition`), and looks for robot-or-cube vs. obstacle contacts. While carrying, the **cube is attached** to the gripper so it is checked too |
| Planner | `rrt_sim/rrt_connect.py` | **RRT-Connect** in 6-D joint space: two trees, one from the start and one from the goal; each round one tree extends toward a random sample and the other tries to connect to it. Edges are checked every 0.03 rad. Then **shortcutting**: replace parts of the path with straight segments where that is free |
| Task | `rrt_sim/task.py` | Free-space moves are planned with RRT-Connect; descend, grasp, lift and place are straight Cartesian lines with IK (from project 02). The path is timed with a single minimum-jerk profile, limited to 1 rad/s per joint |

## Results

| | straight joint move | RRT-Connect |
|---|---|---|
| cube at the goal | no, 408 mm away (knocked off course) | yes, 3 mm away |
| physics steps touching the wall/pole | 4,085 | 0 |
| planning time, whole task | 0.2 s (IK only) | 0.34 s |

![Comparison](media/compare.png)

**Benchmark** (`benchmark.py`, the "carry over the wall" move, 100 random seeds): 100/100 solved, median 11 ms, 95th percentile 25 ms, median 36 tree nodes. Shortcutting cuts the median path from 3.44 to 2.03 rad (the straight line, which goes through the wall, is 1.49 rad).

![Benchmark](media/benchmark.png)

## Run it

This project reuses code and models from [project 02](../02-ur5e-mujoco-pick-and-place):

```bash
cd ../02-ur5e-mujoco-pick-and-place && pip install -r requirements.txt && python fetch_models.py && cd -
python run_rrt.py --viewer            # watch it live
python run_rrt.py --compare --gif     # both methods: videos, GIFs, compare.png, results.json -> media/
python run_rrt.py --seed 7            # another random tree, another path
python benchmark.py                   # 100 plans, ~5 s
python -m unittest discover tests
```

## What I learned / next steps
- Collision checking is the expensive part of sampling-based planning, not the tree: ~300 checks per plan here.
- Planning on an inflated model (2 cm margin) and executing on the true one gives free safety clearance.
- A carried object must be part of the collision model, or the arm "clears" the wall while the cube does not.
- RRT paths are random and jagged; shortcutting is not optional. Next: compare with RRT* and OMPL's planners (workshop Lab 2.1), and replace the single min-jerk profile with time-optimal parameterization (TOPP-RA).

Based on the Physical AI workshop of the [CLAIR lab, Technion](https://github.com/CLAIR-LAB-TECHNION/physical-ai-workshop) (Lab 2.1, motion planning).
