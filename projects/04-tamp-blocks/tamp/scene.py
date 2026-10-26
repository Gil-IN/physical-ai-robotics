"""Scene for project 04: UR5e + Robotiq (from project 02), a wall, a pole, three cubes, four spots."""

from __future__ import annotations

import os
import sys
from typing import Dict, Tuple

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECTS = os.path.normpath(os.path.join(HERE, "..", ".."))
PROJECT_02 = os.path.join(PROJECTS, "02-ur5e-mujoco-pick-and-place")
PROJECT_03 = os.path.join(PROJECTS, "03-ur5e-rrt-motion-planning")
sys.path[:0] = [PROJECT_02, PROJECT_03]
os.environ.setdefault("MENAGERIE_PATH", os.path.join(PROJECT_02, "models", "mujoco_menagerie"))

from ur5e_sim.scene import (ARM_JOINTS, CUBE_HALF, GRIPPER_XML, HOME_Q, TABLE_TOP_Z,  # noqa: E402,F401
                            UR5E_XML, Robot, check_models)

# table spots (x, y) in the world frame; the robot base is at the origin
SPOTS: Dict[str, Tuple[float, float]] = {
    "spot_a": (0.45, -0.30),
    "spot_b": (0.60, -0.15),
    "spot_c": (0.72, -0.32),
    "spot_goal": (0.48, 0.28),
}
CUBES = {"red": "0.85 0.2 0.2 1", "green": "0.2 0.7 0.3 1", "blue": "0.2 0.35 0.9 1"}
WALL = dict(center=(0.48, 0.0), half=(0.22, 0.015), height=0.26)
POLE = dict(center=(0.72, -0.235), radius=0.03, height=0.40)
FIXED_OBSTACLES = ("wall", "pole", "table_top")


def scene_xml(margin: float, cube_pos: Dict[str, Tuple[float, float, float]], obstacle_margin: float = None) -> str:
    """`margin` inflates cubes and table; `obstacle_margin` (default: same) inflates the wall and pole."""
    om = margin if obstacle_margin is None else obstacle_margin
    z = TABLE_TOP_Z
    wx, wy = WALL["center"]
    hx, hy = WALL["half"]
    px, py = POLE["center"]
    spots = "".join(
        f'<geom name="mark_{n}" type="cylinder" size="0.03 0.0005" pos="{x} {y} {z + 0.0005}" '
        f'rgba="{"1 0.8 0.1 0.7" if n == "spot_goal" else "0.5 0.5 0.5 0.35"}" contype="0" conaffinity="0"/>'
        for n, (x, y) in SPOTS.items())
    cubes = "".join(
        f'<body name="{n}" pos="{p[0]} {p[1]} {p[2]}"><freejoint name="{n}_joint"/>'
        f'<geom name="{n}" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" mass="0.05" '
        f'friction="1.5 0.02 0.002" rgba="{CUBES[n]}" margin="{margin}"/></body>'
        for n, p in cube_pos.items())
    return f"""
<mujoco model="ur5e_tamp">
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
    <geom name="wall" type="box" size="{hx} {hy} {WALL['height'] / 2}" pos="{wx} {wy} {z + WALL['height'] / 2}"
          material="obstacle" margin="{om}"/>
    <geom name="pole" type="cylinder" size="{POLE['radius']} {POLE['height'] / 2}"
          pos="{px} {py} {z + POLE['height'] / 2}" material="obstacle" margin="{om}"/>
    {spots}
    {cubes}
    <body name="focus" pos="0.38 0 {z + 0.15}"/>
    <camera name="side" mode="targetbody" target="focus" pos="1.75 0.0 1.25"/>
    <camera name="overview" mode="targetbody" target="focus" pos="1.35 -1.25 1.55"/>
  </worldbody>
</mujoco>
"""


def initial_cube_positions(init_atoms) -> Dict[str, Tuple[float, float, float]]:
    """Turn the symbolic start state (on ...) into 3-D cube positions."""
    on = {a[1]: a[2] for a in init_atoms if a[0] == "on"}
    pos: Dict[str, Tuple[float, float, float]] = {}

    def place(b):
        if b in pos:
            return pos[b]
        below = on[b]
        if below in SPOTS:
            x, y = SPOTS[below]
            pos[b] = (x, y, TABLE_TOP_Z + CUBE_HALF)
        else:
            x, y, zb = place(below)
            pos[b] = (x, y, zb + 2 * CUBE_HALF)
        return pos[b]

    for b in on:
        place(b)
    return pos


def build(cube_pos, margin: float = 0.0, obstacle_margin: float = None) -> Tuple[mujoco.MjModel, Robot]:
    check_models()
    scene = mujoco.MjSpec.from_string(scene_xml(margin, cube_pos, obstacle_margin))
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
