"""Scene for project 03: the UR5e from project 02, a table split by a wall, and one cube.

The robot, gripper, IK and trajectory helpers are reused from project 02 (`ur5e_sim`), so this
project only adds what is new: obstacles, collision checking and sampling-based planning.
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_02 = os.path.normpath(os.path.join(HERE, "..", "..", "02-ur5e-mujoco-pick-and-place"))
sys.path.insert(0, PROJECT_02)
os.environ.setdefault("MENAGERIE_PATH", os.path.join(PROJECT_02, "models", "mujoco_menagerie"))

from ur5e_sim.scene import (ARM_JOINTS, CUBE_HALF, GRIPPER_XML, HOME_Q, TABLE_TOP_Z,  # noqa: E402,F401
                            UR5E_XML, Robot, check_models)

CUBE_START = (0.48, -0.28)    # the cube starts on this side of the wall ...
CUBE_GOAL = (0.48, 0.28)      # ... and has to end up on the other side
WALL_HEIGHT = 0.26            # above the table top [m]
WALL = dict(center=(0.48, 0.0), half=(0.22, 0.015))   # a thin wall across the table
POST = dict(center=(0.64, 0.13), radius=0.035, height=0.40)  # a pole between the wall and the goal

OBSTACLES = ("wall", "post", "table_top")


def scene_xml(margin: float) -> str:
    """`margin` inflates the obstacles for collision checking only (planning model)."""
    wx, wy = WALL["center"]
    hx, hy = WALL["half"]
    px, py = POST["center"]
    z = TABLE_TOP_Z
    return f"""
<mujoco model="ur5e_rrt">
  <option integrator="implicitfast" cone="elliptic" impratio="10" timestep="0.002"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4"
             rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="table" rgba="0.78 0.74 0.68 1"/>
    <material name="obstacle" rgba="0.75 0.35 0.25 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" contype="0"/>
    <body name="mount" pos="0 0 {z}">
      <geom name="pedestal" type="cylinder" size="0.1 {z / 2}" pos="0 0 -{z / 2}" rgba="0.2 0.2 0.2 1"/>
      <site name="mount_site"/>
    </body>
    <body name="table" pos="0.55 0 0">
      <geom name="table_top" type="box" size="0.3 0.45 0.01" pos="0 0 {z - 0.01}" material="table" margin="{margin}"/>
    </body>
    <geom name="wall" type="box" size="{hx} {hy} {WALL_HEIGHT / 2}" pos="{wx} {wy} {z + WALL_HEIGHT / 2}"
          material="obstacle" margin="{margin}"/>
    <geom name="post" type="cylinder" size="{POST['radius']} {POST['height'] / 2}"
          pos="{px} {py} {z + POST['height'] / 2}" material="obstacle" margin="{margin}"/>
    <geom name="goal_marker" type="cylinder" size="0.035 0.0005" pos="{CUBE_GOAL[0]} {CUBE_GOAL[1]} {z + 0.0005}"
          rgba="1 0.8 0.1 0.6" contype="0" conaffinity="0"/>
    <body name="cube" pos="{CUBE_START[0]} {CUBE_START[1]} {z + CUBE_HALF}">
      <freejoint name="cube_joint"/>
      <geom name="cube" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" mass="0.05"
            friction="1.5 0.02 0.002" rgba="0.85 0.2 0.2 1"/>
    </body>
    <body name="focus" pos="0.35 0 {z + 0.2}"/>
    <camera name="overview" mode="targetbody" target="focus" pos="1.45 -1.15 1.55"/>
    <camera name="side" mode="targetbody" target="focus" pos="1.75 0.0 1.25"/>
  </worldbody>
</mujoco>
"""


def build(margin: float = 0.0) -> Tuple[mujoco.MjModel, Robot]:
    check_models()
    scene = mujoco.MjSpec.from_string(scene_xml(margin))
    scene.attach(mujoco.MjSpec.from_file(UR5E_XML), site="mount_site", prefix="ur5e_")
    scene.attach(mujoco.MjSpec.from_file(GRIPPER_XML), site="ur5e_attachment_site", prefix="gripper_")
    model = scene.compile()
    robot = Robot(
        model=model,
        qpos_idx=np.array([model.joint("ur5e_" + j).qposadr[0] for j in ARM_JOINTS]),
        dof_idx=np.array([model.joint("ur5e_" + j).dofadr[0] for j in ARM_JOINTS]),
        arm_act=np.array([model.actuator("ur5e_" + a).id for a in
                          ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]]),
        grip_act=model.actuator("gripper_fingers_actuator").id,
        tcp_site=model.site("gripper_pinch").id,
    )
    return model, robot


def reset(model: mujoco.MjModel, data: mujoco.MjData, robot: Robot) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[robot.qpos_idx] = HOME_Q
    data.ctrl[robot.arm_act] = HOME_Q
    mujoco.mj_forward(model, data)
