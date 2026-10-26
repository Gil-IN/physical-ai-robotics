# Task and Motion Planning: a Tower Behind a Wall

The robot gets a goal in symbols, "green on the goal spot, red on green, blue on red", and has to make it true in a physical world with a wall and a pole. This connects every layer of the earlier projects: a **PDDL task planner** decides *what* to do, **IK and RRT-Connect** decide *how* to move, **servos** execute it in MuJoCo physics, and **perception** checks that the goal really holds.

![TAMP](media/tamp.gif)

## The interesting part: geometry talks back to the planner

The task planner only sees symbols. To it, `spot_c` is a free spot like any other, so its first plan parks the blue cube there. But a pole stands next to `spot_c`, and the arm can't place a cube there without hitting it. The motion layer finds this out, forbids that action, and the task planner plans again:

![Rounds](media/rounds.png)

```
round 1: task plan with 8 actions (71 states expanded)
  1. (pick green spot_b)          ok
  2. (place green spot_goal)      ok
  3. (pick blue red)              ok
  4. (place blue spot_c)          INFEASIBLE: carry blue to spot_c: the target pose itself collides
     -> forbid (place blue spot_c) and replan

round 2: task plan with 8 actions (54 states expanded)
  1. (pick green spot_b)          ok
  ...
  8. (place blue red)             ok

perceived: ['on blue red', 'on green spot_goal', 'on red green']
SUCCESS: goal holds in the simulated world
```

## How it works

| Layer | File | What it does |
|---|---|---|
| Task | `pddl/*.pddl`, `tamp/pddl.py` | A small PDDL reader (STRIPS subset) and an **A\* planner** with the goal-count heuristic, written from scratch. Accepts a list of forbidden actions |
| Motion | `tamp/geometry.py` | Refines each action: `pick` = RRT to above the cube, straight descend, close, straight lift; `place` = RRT carrying the cube, lower, open, retreat. Collision checks include the **other cubes where they currently are** and the **cube in the gripper** |
| Feedback | `tamp/loop.py` | Plan, refine step by step, and on the first impossible step forbid that action and replan |
| Control | `run_tamp.py` | Executes all motion in MuJoCo with the UR5e's position servos |
| Perception | `run_tamp.py` · `perceive` | Reads the final cube positions back as symbols (`on x y`) and compares them with the PDDL goal |

The robot, gripper, IK and trajectory code come from [project 02](../02-ur5e-mujoco-pick-and-place); RRT-Connect from [project 03](../03-ur5e-rrt-motion-planning).

## Results

| | |
|---|---|
| goal in the simulated world | holds: `on green spot_goal`, `on red green`, `on blue red` |
| replanning rounds | 2 (one geometric failure, then a fully feasible plan) |
| planning time, both layers | under 3 s, about 12,000 collision checks |
| contacts with the wall or pole | 0 |
| random seeds tried (RRT) | 5/5 succeed with 0 contacts |

### How much safety margin does planning need?

The plan is computed for a perfect arm, but the real servos lag behind fast moves (up to 11°, see project 02). I inflated the wall and pole by a margin during planning and measured the result in physics:

| wall/pole margin | contact steps during execution | outcome |
|---|---|---|
| 1.0 cm | 44 (the carried red cube brushes the wall) | tower built, but not safely |
| 2.5 cm | 3 | almost |
| **3.5 cm** | **0** | **tower built, no contact** |
| 4.5 cm | no plan | too cautious: the pole now blocks a needed spot as well |

Too little margin and the real arm touches what the planned arm missed; too much and the planner can't find any solution. The cubes and table keep a 1 cm margin, because the arm approaches them slowly.

## Run it

```bash
cd ../02-ur5e-mujoco-pick-and-place && pip install -r requirements.txt && python fetch_models.py && cd -
python run_tamp.py --viewer        # watch it live
python run_tamp.py --gif           # video, GIF, rounds.png, results.json -> media/
python -m unittest discover tests  # PDDL parsing, planning, forbidden actions, the full TAMP loop
```

Change the goal in `pddl/problem.pddl`, for example `(:goal (and (on blue spot_goal) (on green blue)))`, and run again: nothing else needs to change.

## What I learned / next steps
- A task planner that ignores geometry will happily choose impossible actions; the motion layer has to be able to say *no*, and the task layer has to listen.
- Collision checking has to know the whole world state: where every cube is now, and which cube moves with the gripper.
- A planning margin is a contract between planning and control: it has to cover the tracking error.
- Next: forbid only the failing *situation* instead of the whole action, try alternative grasps or placements before replanning, and re-perceive after each action to recover from slips (closed loop).

Based on Labs 1.1, 3.2 and 4.1 of the Physical AI workshop of the [CLAIR lab, Technion](https://github.com/CLAIR-LAB-TECHNION/physical-ai-workshop).
