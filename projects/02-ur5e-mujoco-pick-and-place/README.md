# UR5e Pick & Place in MuJoCo: Building a Tower

A UR5e arm with a Robotiq 2F-85 gripper picks three cubes off a table and stacks them into a tower, holding each cube by **friction** (no "magic" weld constraints).

![Pick and place](media/pick_place.gif)

*Full-quality video: [media/pick_place.mp4](media/pick_place.mp4)*

## How it works: Reason → Plan → Act

| Layer | File | What it does |
|---|---|---|
| Task | `planner.py` · `make_stack_plan` | turns "stack red, green, blue" into 24 waypoints: hover, descend, close, lift, carry, place, open, retreat |
| Motion | `planner.py` · `Planner` | **Cartesian** segments (straight down/up) solve IK every 20 ms; **free-space** segments solve IK once and interpolate in joint space. Every segment follows a minimum-jerk profile 10t³ − 15t⁴ + 6t⁵ (zero velocity and acceleration at both ends), and is stretched so no joint exceeds 1 rad/s |
| Kinematics | `ik.py` | numerical IK with **damped least squares**: `dq = Jᵀ(JJᵀ + λ²I)⁻¹ e`, with the 6×6 Jacobian from `mj_jacSite`, a 6-D pose error (position + rotation vector), and joint limits |
| Control | `run_pick_place.py` | MuJoCo position servos on each joint track the trajectory at 500 Hz; the gripper closes with a force-limited tendon actuator |
| Scene | `scene.py` | UR5e and 2F-85 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), combined with `MjSpec.attach`; elliptic friction cones for stable grasps |

## Results

| metric | value |
|---|---|
| task success (no noise) | 3/3 cubes stacked |
| placement error per cube | 2.6 / 3.7 / 2.9 mm (xy), < 1 mm (z) |
| IK solutions | 1,645, all converged (< 0.1 mm, < 0.06°) |
| joint tracking error | mean 1.3°, peak 11° while accelerating, back near 0° when the arm stops |
| motion time | 32.9 s |

### Speed vs. tracking error

What does a faster arm cost? I doubled the joint speed limit of the free-space moves (`--max-joint-speed`) and compared:

| max joint speed | task time | peak joint tracking error | mean error | cube placement error |
|---|---|---|---|---|
| 1.0 rad/s | 32.9 s | 11.1° | 1.33° | 2.6 / 3.7 / 2.9 mm |
| 2.0 rad/s | 30.7 s | 21.3° | 1.41° | 2.6 / 3.7 / 2.9 mm |

Twice the speed limit saves only 7% of the task time (most segments are short, fixed-duration Cartesian moves), but doubles the peak tracking error: the position servos lag further behind during fast moves. Placement accuracy is unchanged, because the arm catches up before every grasp and release. The servos are fine for this task, but a velocity feed-forward or gravity compensation (workshop Lab 2.2) would be needed for faster or more precise paths.

| 1.0 rad/s | 2.0 rad/s |
| :---: | :---: |
| ![Normal Speed](media/tracking_normal.png) | ![Fast Speed](media/tracking_fast.png) |

**Robustness to perception noise.** The plan uses the cube positions the robot "sees". Adding Gaussian noise to them (like an imperfect camera) shows how fragile open-loop execution is: the success rate falls from 100% to 40% at just 1 cm of noise.

![Noise sweep](media/noise_sweep.png)

This is the workshop's main lesson in one plot: a plan is only as good as the state estimate it was made from. Closing the loop (re-detecting the cube after grasping, or a wrist camera) is the natural next step.

## Run it

```bash
pip install -r requirements.txt
python fetch_models.py                 # downloads the UR5e + gripper models (~15 MB)
python run_pick_place.py --viewer      # watch it live
python run_pick_place.py --gif         # headless: video, GIF, plot, results.json -> media/
python run_pick_place.py --order blue,green,red --noise 0.005
python run_pick_place.py --no-video --max-joint-speed 2.0 --plot-name tracking_fast.png
python noise_sweep.py                  # the robustness experiment (~5 min)
python -m unittest discover tests      # IK and trajectory tests
```

## What I learned / next steps
- Numerical IK is ~40 lines with a good Jacobian, and works for any arm, unlike an analytic solver.
- Joint-space moves need a speed limit, or the position servos fall behind (the peak error dropped from 23° to 11° after adding it).
- Friction grasps need `cone="elliptic"` and a high `impratio`; with the defaults the cubes slip.
- Next: velocity feed-forward and gravity compensation (workshop Lab 2.2), motion planning around obstacles (Lab 2.1), closed-loop re-grasping under noise (Lab 3.1).

Based on the Physical AI workshop of the [CLAIR lab, Technion](https://github.com/CLAIR-LAB-TECHNION/physical-ai-workshop).
