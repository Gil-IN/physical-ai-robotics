# Bug Algorithms on a TurtleBot3 (ROS 2)

Reactive navigation with **Bug0, Bug1 and Bug2**: a robot that knows only where the goal is and what its LiDAR sees right now has to reach the goal, or prove that it can't.

| Bug0 gets stuck in a C-shaped trap | Bug2 escapes the same trap | Bug1 proves the goal is unreachable |
|---|---|---|
| ![Bug0 trap](media/bug0_trap.gif) | ![Bug2 trap](media/bug2_trap.gif) | ![Bug1 unreachable](media/bug1_unreachable.gif) |

## In Gazebo

The same code on a simulated TurtleBot3 Burger in Gazebo Harmonic (ROS 2 Jazzy): Bug2 escapes the C-shaped trap and stops at the green goal marker. Click the image for the video.

[![Bug2 in Gazebo](media/gazebo_bug2_trap.png)](media/gazebo_bug2_trap.mp4)

## What's inside

```
01-turtlebot3-bug-algorithms/
├── bug_algorithms/                ROS 2 package (ament_python)
│   ├── bug_algorithms/
│   │   ├── bug_core.py            the algorithm - pure Python, no ROS
│   │   ├── pose_tracker.py        world pose = odometry distance + IMU heading
│   │   └── bug_node.py            ROS 2 node: /odom + /scan in, /cmd_vel out
│   ├── launch/bug_sim.launch.py   Gazebo + TurtleBot3 + Bug node, one command
│   ├── worlds/                    Gazebo worlds (generated from sim2d/world.py)
│   ├── config/scenarios.yaml      start/goal for each world
│   └── test/test_bug_core.py      unit + end-to-end tests
├── sim2d/                         a 2D simulator to develop and test without ROS
│   ├── world.py                   obstacles, fake 360° LiDAR, collision check
│   ├── run_demo.py                runs all algorithms, makes plots/GIFs/table
│   └── make_gazebo_worlds.py      exports the same scenarios to Gazebo
└── media/                         results
```

**Design choice:** the algorithm (`bug_core.py`) does not import ROS. The ROS node is a thin adapter that converts messages to plain Python and back. This means the same code runs in the 2D simulator, in unit tests, in Gazebo and on a real robot, and bugs can be found in seconds instead of minutes.

## The three algorithms

All three alternate between two behaviours: **go to goal** (turn toward the goal and drive) and **follow the wall** (keep the obstacle on your right at ~30 cm with a PD controller). They differ only in *when to stop following the wall*:

| | Leaves the wall when… | Complete?* | Typical path |
|---|---|---|---|
| **Bug0** | the direction to the goal looks free | ❌ can loop forever | shortest when it works |
| **Bug1** | it has gone **all the way around** the obstacle and come back to the point closest to the goal | ✅ | long (≥ 1 full lap per obstacle) |
| **Bug2** | it is back on the **M-line** (start→goal) and closer to the goal than where it hit the wall | ✅ | usually short |

\* *Complete* = always reaches the goal if possible, and reports failure if not. Bug1 and Bug2 detect an unreachable goal when they return to the hit point without finding a way out.

## Results (2D simulator, TurtleBot3 Burger limits)

| scenario | algorithm | outcome | time [s] | path [m] | min clearance [m] |
|---|---|---|---|---|---|
| box | bug0 / bug1 / bug2 | reached / reached / reached | 40 / 110 / 49 | 6.5 / 16.0 / 7.3 | 0.09 / 0.11 / 0.11 |
| obstacles | bug0 / bug1 / bug2 | reached / reached / reached | 48 / 206 / 74 | 7.7 / 28.8 / 10.3 | 0.03 / 0.08 / 0.09 |
| trap | bug0 / bug1 / bug2 | **timeout (loops)** / reached / reached | 240 / 170 / 64 | 18.6 / 24.1 / 9.1 | 0.10 |
| unreachable | bug0 / bug1 / bug2 | **timeout** / reported unreachable / reported unreachable | 240 / 90 / 87 | 34.6 / 13.2 / 12.7 | 0.10 |

Full table: [media/results.md](media/results.md). Comparison plots: [box](media/box_comparison.png) · [obstacles](media/obstacles_comparison.png) · [trap](media/trap_comparison.png) · [unreachable](media/unreachable_comparison.png) · [TurtleBot3 world](media/tb3_world_comparison.png)

![Trap comparison](media/trap_comparison.png)

**Takeaways**
- Bug2 was the best trade-off in every solvable scenario: 2–3× shorter paths than Bug1.
- Bug1 pays for its guarantee with a full lap around every obstacle, but its behaviour is the most predictable.
- Bug0 is the simplest and fastest when obstacles are convex, and fails exactly where theory says: in a C-shaped trap it leaves the wall, drives back into the same pocket, and loops (23 wall hits in 4 minutes).

## Run it

**2D simulator (any OS, no ROS):**
```bash
cd sim2d
pip install numpy matplotlib pillow
python run_demo.py                          # all scenarios -> ../media
python run_demo.py --scenario trap --gif bug2:trap
```

**Tests:**
```bash
cd bug_algorithms
python -m unittest discover test            # or: python -m pytest test
```

**Gazebo + ROS 2 (Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic):**
```bash
# once: put the package into your workspace and build it
ln -s ~/robotics-portfolio/projects/01-turtlebot3-bug-algorithms/bug_algorithms ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --symlink-install --packages-select bug_algorithms
source install/setup.bash
export TURTLEBOT3_MODEL=burger

ros2 launch bug_algorithms bug_sim.launch.py scenario:=trap algorithm:=bug2
# watch the state machine in another terminal:
ros2 topic echo /bug/status
```
Scenarios: `box`, `obstacles`, `trap`, `unreachable`, `tb3_world`. To use the node with any other world or a real robot: `ros2 run bug_algorithms bug_node --ros-args -p algorithm:=bug1 -p goal_x:=2.0 -p goal_y:=0.5`.

## What I learned / next steps
- Separating the algorithm from the middleware made it testable without a simulator.
- Real LiDARs report `0` or `inf` for "no echo"; both are filtered in `Scan.clean()`.
- **The bug that only showed up in Gazebo:** wall following worked, but the robot declared "goal reached" more than a metre from the goal. Wall following only uses the LiDAR; the *decisions* (leave the wall, stop) use the believed position. Wheel odometry gets its heading from the wheels, which slip during in-place turns, and after one lap round an obstacle the heading error had rotated the whole believed path. Fix (`pose_tracker.py`): distance from wheel odometry, heading from the IMU. With 30 % simulated wheel slip in turns, odometry alone stopped 1.4 m from the goal; with the IMU heading it stopped 0.11 m away.
- Next: TangentBug (uses the full range of the LiDAR), and comparing against Nav2's global planner.

Based on the Physical AI workshop of the [CLAIR lab, Technion](https://github.com/CLAIR-LAB-TECHNION/physical-ai-workshop).
