# Robotics & Physical AI

Personal robotics projects: mobile-robot navigation with **ROS 2**, manipulation with **MuJoCo**, and the planning and control ideas behind them. Started after the [Physical AI workshop](https://github.com/CLAIR-LAB-TECHNION/physical-ai-workshop) (*Reason. Plan. Act.*) at the CLAIR lab, Technion.

[![tests](https://github.com/Gil-IN/physical-ai-robotics/actions/workflows/tests.yml/badge.svg)](https://github.com/Gil-IN/physical-ai-robotics/actions/workflows/tests.yml)

## Projects

| # | Project | Robot | Topics | Tools |
|---|---|---|---|---|
| 01 | [Bug algorithms](projects/01-turtlebot3-bug-algorithms) | TurtleBot3 Burger | reactive navigation, wall following, state machines, completeness | ROS 2 Jazzy, Gazebo, Python |
| 02 | [Pick & place tower](projects/02-ur5e-mujoco-pick-and-place) | UR5e + Robotiq 2F-85 | inverse kinematics, trajectory generation, grasping | MuJoCo, Python |
| 03 | [RRT-Connect over a wall](projects/03-ur5e-rrt-motion-planning) | UR5e + Robotiq 2F-85 | sampling-based motion planning, collision checking, path shortcutting | MuJoCo, Python |

<table><tr>
<td><a href="projects/01-turtlebot3-bug-algorithms"><img src="projects/01-turtlebot3-bug-algorithms/media/bug2_trap.gif" width="380"></a></td>
<td><a href="projects/02-ur5e-mujoco-pick-and-place"><img src="projects/02-ur5e-mujoco-pick-and-place/media/pick_place.gif" width="380"></a></td>
</tr><tr>
<td><a href="projects/03-ur5e-rrt-motion-planning"><img src="projects/03-ur5e-rrt-motion-planning/media/rrt.gif" width="380"></a></td>
<td><a href="projects/01-turtlebot3-bug-algorithms"><img src="projects/01-turtlebot3-bug-algorithms/media/gazebo_bug2_trap.png" width="380"></a></td>
</tr></table>

## Repository layout

```text
physical-ai-robotics/
├── projects/
│   ├── 01-turtlebot3-bug-algorithms/
│   ├── 02-ur5e-mujoco-pick-and-place/
│   └── 03-ur5e-rrt-motion-planning/
├── templates/PROJECT_README_TEMPLATE.md   start every new project from this
└── .github/workflows/tests.yml            runs every project's tests on each push
```

## Adding a new project

1. Create `projects/NN-short-name/` (next number, lowercase, dashes).
2. Copy `templates/PROJECT_README_TEMPLATE.md` into it as `README.md` and fill it in.
3. Put a GIF or image in `media/` - visitors look at that first.
4. Add a row to the table above, then `git add`, `git commit`, `git push`.

## Contact

Gil-IN · [LinkedIn](https://www.linkedin.com/) · 
