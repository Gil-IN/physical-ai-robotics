# Physical AI & Robotics

**Robots that reason, plan and act, built from first principles and measured honestly.**

Four end-to-end robotics projects: a mobile robot navigating with ROS 2 and Gazebo, and a UR5e arm that grasps, plans around obstacles and reasons about tasks in MuJoCo. The core algorithms are my own implementations: Bug0/1/2, numerical inverse kinematics, RRT-Connect, a PDDL planner with A\*, odometry + IMU fusion. Each one is tested, benchmarked, and pushed until it breaks, so the README of every project shows both what works and where it fails.

Started after the [Physical AI workshop](https://github.com/CLAIR-LAB-TECHNION/physical-ai-workshop) (*Reason. Plan. Act.*) at the CLAIR lab, Technion.

[![tests](https://github.com/Gil-IN/physical-ai-robotics/actions/workflows/tests.yml/badge.svg)](https://github.com/Gil-IN/physical-ai-robotics/actions/workflows/tests.yml)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros)
![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-F58113)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.x-1f6fb2)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)

<table>
<tr>
<td width="50%"><a href="projects/04-tamp-blocks"><img src="projects/04-tamp-blocks/media/tamp.gif"></a></td>
<td width="50%"><a href="projects/03-ur5e-rrt-motion-planning"><img src="projects/03-ur5e-rrt-motion-planning/media/rrt.gif"></a></td>
</tr>
<tr>
<td align="center"><b>04 · Task and motion planning</b><br>PDDL + A* + RRT · MuJoCo</td>
<td align="center"><b>03 · RRT-Connect over a wall</b><br>UR5e + Robotiq · MuJoCo</td>
</tr>
<tr>
<td><a href="projects/02-ur5e-mujoco-pick-and-place"><img src="projects/02-ur5e-mujoco-pick-and-place/media/pick_place.gif"></a></td>
<td><a href="projects/01-turtlebot3-bug-algorithms"><img src="projects/01-turtlebot3-bug-algorithms/media/bug2_trap.gif"></a></td>
</tr>
<tr>
<td align="center"><b>02 · Pick & place tower</b><br>UR5e + Robotiq · MuJoCo</td>
<td align="center"><b>01 · Bug algorithms</b><br>TurtleBot3 · ROS 2 · Gazebo</td>
</tr>
</table>

## Highlights

| | |
|---|---|
| **2 rounds** | of task planning: the motion layer proves one symbolic action impossible, the PDDL planner replans, and the goal holds in physics |
| **3/3** | cubes stacked into a tower with friction grasps, placed within **2.6 to 3.7 mm** |
| **100/100** | RRT-Connect plans solved over the wall, median **11 ms**; shortcutting cuts the path by **41%** |
| **0** | simulation steps touching an obstacle with RRT, versus **4,085** for a straight-line move |
| **1.4 m → 0.11 m** | final error to the goal after fusing IMU heading with wheel odometry (30% wheel slip) |
| **100% → 40%** | open-loop grasp success when perception noise reaches just 1 cm |
| **4 projects** | tested in CI on every push |

## Projects

### [01 · Bug algorithms on a TurtleBot3](projects/01-turtlebot3-bug-algorithms) · ROS 2 Jazzy, Gazebo Harmonic

A robot with no map, only a LiDAR and a goal, has to reach the goal or prove it can't. Bug0, Bug1 and Bug2 are compared on five worlds.

- **Architecture:** the algorithm is pure Python with no ROS imports. A thin ROS 2 node adapts `/scan`, `/odom` and `/imu` to it, so the same code runs unchanged in unit tests, a 2D simulator and Gazebo, and is ready for a real robot.
- **Results match theory:** Bug0 loops forever in a C-shaped trap (23 wall hits); Bug1 and Bug2 both detect an unreachable goal; Bug2 paths are 2 to 3× shorter than Bug1's.
- **A bug that only appeared in Gazebo:** wall following worked, but the robot declared "goal reached" more than a metre away. Wheel slip during in-place turns corrupted the odometry heading. Taking the heading from the IMU fixed it ([video](projects/01-turtlebot3-bug-algorithms/media/gazebo_bug2_trap.mp4)).

### [02 · Pick & place tower with a UR5e](projects/02-ur5e-mujoco-pick-and-place) · MuJoCo

The arm picks three cubes and stacks them, holding each one by friction between two fingers rather than a "magic" weld.

- **Numerical IK** with damped least squares on MuJoCo's Jacobian: 1,645 solutions, all converged to under 0.1 mm.
- **Minimum-jerk trajectories** with joint-speed limits, tracked by position servos at 500 Hz.
- **Stress tests:** doubling the speed limit saves only 7% of the time but doubles the peak tracking error (11° → 21°). With 1 cm of perception noise, open-loop success drops from 100% to 40%.

### [03 · Motion planning with RRT-Connect](projects/03-ur5e-rrt-motion-planning) · MuJoCo

The arm has to move a cube over a 26 cm wall. A straight joint-space move smashes it into the wall; a bidirectional RRT, written from scratch, finds a way over it.

- **Collision checking** with MuJoCo's contact detection on an inflated planning model (2 cm safety margin), with the **carried cube attached** to the gripper.
- **RRT-Connect + shortcutting** in 6-D joint space; the cube lands 3 mm from the goal.
- **Benchmarked** over 100 random seeds: 100% success, median 11 ms, median path 3.44 → 2.03 rad after shortcutting.

### [04 · Task and motion planning](projects/04-tamp-blocks) · PDDL, A*, MuJoCo

The robot gets a goal in symbols, "green on the goal spot, red on green, blue on red", and has to make it true in a world with a wall and a pole. All the layers work together here.

- **Task layer:** a PDDL reader and A\* planner written from scratch find the shortest action sequence.
- **Geometry talks back:** the first plan parks a cube next to a pole. The motion layer proves that impossible, forbids the action, and the planner replans. 2 rounds, under 3 s.
- **Closed check:** after execution in physics, cube positions are read back as symbols and compared with the goal. A planning-margin study shows why 3.5 cm is needed: 1 cm gives 44 contact steps, 4.5 cm gives no plan at all.

## How the pieces fit

The workshop splits a robot's intelligence into layers that run at different speeds. Each project builds and stresses a different one:

| Layer | Question it answers | 01 · Bug | 02 · Pick & place | 03 · RRT | 04 · TAMP |
|---|---|:---:|:---:|:---:|:---:|
| **Task planning** | what to do, in which order | | stacking order | pick → carry → place | **PDDL + A\*** |
| **Motion planning** | which path is collision-free | Bug0/1/2 | IK + min-jerk paths | **RRT-Connect** | RRT + feedback |
| **Control** | which commands follow the path | P / PD controllers | **joint servos, 500 Hz** | servos | servos + safety margin |
| **State estimation** | where am I, what's around me | **odometry + IMU** | perception-noise study | attached-object model | goal check from positions |

Bold marks each project's main focus.

## Run it

Every project has its own README with exact commands. The quickest way to see something move, with no ROS needed:

```bash
git clone https://github.com/Gil-IN/physical-ai-robotics.git
cd physical-ai-robotics/projects/01-turtlebot3-bug-algorithms/sim2d
pip install numpy matplotlib pillow
python run_demo.py --scenario trap --gif bug2:trap
```

Tests for all four projects run automatically on every push ([workflow](.github/workflows/tests.yml)).

## Repository layout

```text
physical-ai-robotics/
├── projects/
│   ├── 01-turtlebot3-bug-algorithms/    ROS 2 package, 2D simulator, Gazebo worlds
│   ├── 02-ur5e-mujoco-pick-and-place/   scene, IK, trajectory planner, experiments
│   ├── 03-ur5e-rrt-motion-planning/     collision checker, RRT-Connect, benchmark
│   └── 04-tamp-blocks/                  PDDL planner, motion refinement, replanning loop
├── templates/PROJECT_README_TEMPLATE.md
└── .github/workflows/tests.yml
```

## Next

- Closed-loop grasping that re-detects the cube after each step (fixes the noise result in project 02)
- RRT* and OMPL's planners compared against my RRT-Connect
- Smarter TAMP feedback: forbid only the failing situation, and re-perceive after every action
