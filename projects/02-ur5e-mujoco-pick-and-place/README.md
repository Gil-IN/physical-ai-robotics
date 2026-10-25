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

![Tracking](media/tracking.png)

### Performance Analysis: Speed vs. Tracking Error
To demonstrate the dynamic limitations of the control system, I conducted an experiment increasing the `max_joint_speed` from 1.0 to 2.0. As shown below, higher speeds result in significantly larger joint tracking errors, highlighting the engineering trade-off between task execution time and trajectory precision.

| Speed = 1.0 (Normal) | Speed = 2.0 (Fast) |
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
python noise_sweep.py                  # the robustness experiment (~5 min)
python -m unittest discover tests      # IK and trajectory tests
```

## What I learned / next steps
- Numerical IK is ~40 lines with a good Jacobian, and works for any arm, unlike an analytic solver.
- Joint-space moves need a speed limit, or the position servos fall behind (the peak error dropped from 23° to 11° after adding it).
- Friction grasps need `cone="elliptic"` and a high `impratio`; with the defaults the cubes slip.
- Next: velocity feed-forward and gravity compensation (workshop Lab 2.2), motion planning around obstacles (Lab 2.1), closed-loop re-grasping under noise (Lab 3.1).

Based on the Physical AI workshop of the [CLAIR lab, Technion](https://github.com/CLAIR-LAB-TECHNION/physical-ai-workshop).
