"""Builds the MuJoCo scene: a UR5e arm on a pedestal, a Robotiq 2F-85 gripper, a table and cubes.

The robot and gripper models come from MuJoCo Menagerie (downloaded by fetch_models.py) and are
combined with MjSpec, the same way the CLAIR workshop labs attach the suction tool - except that
here the tool is a real two-finger gripper that holds cubes by friction, not by a weld constraint.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MENAGERIE = os.environ.get("MENAGERIE_PATH", os.path.join(HERE, "..", "models", "mujoco_menagerie"))
UR5E_XML = os.path.join(MENAGERIE, "universal_robots_ur5e", "ur5e.xml")
GRIPPER_XML = os.path.join(MENAGERIE, "robotiq_2f85", "2f85.xml")

TABLE_TOP_Z = 0.72        # height of the table surface [m]
CUBE_HALF = 0.022         # cubes are 4.4 cm wide
ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
HOME_Q = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])

# name -> (x, y, rgba). Positions are on the table, in world coordinates.
CUBES: Dict[str, Tuple[float, float, str]] = {
    "red":   (0.50, -0.25, "0.85 0.2 0.2 1"),
    "green": (0.62, 0.05, "0.2 0.7 0.3 1"),
    "blue":  (0.42, 0.22, "0.2 0.35 0.9 1"),
}
TARGET_XY = (0.35, -0.02)  # where the tower is built

SCENE_XML = f"""
<mujoco model="ur5e_pick_and_place">
  <!-- elliptic cones + high impratio = realistic, non-slipping friction grasps -->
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
    <material name="pedestal" rgba="0.2 0.2 0.2 1"/>
  </asset>

  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>

    <body name="mount" pos="0 0 {TABLE_TOP_Z}">
      <geom name="pedestal" type="cylinder" size="0.1 {TABLE_TOP_Z / 2}" pos="0 0 -{TABLE_TOP_Z / 2}" material="pedestal"/>
      <site name="mount_site"/>
    </body>

    <body name="table" pos="0.55 0 0">
      <geom name="table_top" type="box" size="0.3 0.45 0.01" pos="0 0 {TABLE_TOP_Z - 0.01}" material="table"/>
      <geom type="cylinder" size="0.02 {(TABLE_TOP_Z - 0.02) / 2}" pos="0.26 0.4 {(TABLE_TOP_Z - 0.02) / 2}" material="table"/>
      <geom type="cylinder" size="0.02 {(TABLE_TOP_Z - 0.02) / 2}" pos="0.26 -0.4 {(TABLE_TOP_Z - 0.02) / 2}" material="table"/>
      <geom type="cylinder" size="0.02 {(TABLE_TOP_Z - 0.02) / 2}" pos="-0.26 0.4 {(TABLE_TOP_Z - 0.02) / 2}" material="table"/>
      <geom type="cylinder" size="0.02 {(TABLE_TOP_Z - 0.02) / 2}" pos="-0.26 -0.4 {(TABLE_TOP_Z - 0.02) / 2}" material="table"/>
    </body>

    <!-- a flat marker showing where the tower should go (visual only: contype/conaffinity 0) -->
    <geom name="target" type="cylinder" size="0.04 0.0005" pos="{TARGET_XY[0]} {TARGET_XY[1]} {TABLE_TOP_Z + 0.0005}"
          rgba="1 0.8 0.1 0.6" contype="0" conaffinity="0"/>

    {"".join(
        f'<body name="{n}" pos="{x} {y} {TABLE_TOP_Z + CUBE_HALF}"><freejoint name="{n}_joint"/>'
        f'<geom name="{n}" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" mass="0.05" '
        f'friction="1.5 0.02 0.002" rgba="{rgba}"/></body>'
        for n, (x, y, rgba) in CUBES.items())}

    <!-- an empty body the cameras look at: between the robot and the table, just above it -->
    <body name="focus" pos="0.3 0 {TABLE_TOP_Z + 0.2}"/>
    <camera name="overview" mode="targetbody" target="focus" pos="1.35 -1.05 1.5"/>
    <camera name="front" mode="targetbody" target="focus" pos="1.6 0 1.2"/>
    <camera name="side" mode="targetbody" target="focus" pos="0.35 -1.5 1.15"/>
  </worldbody>
</mujoco>
"""


@dataclass
class Robot:
    """Handy indices into MjModel/MjData so the rest of the code can use names."""

    model: mujoco.MjModel
    qpos_idx: np.ndarray      # where the 6 arm joints live in data.qpos
    dof_idx: np.ndarray       # ... and in data.qvel / Jacobian columns
    arm_act: np.ndarray       # the 6 arm actuators (position servos)
    grip_act: int             # gripper actuator: ctrl 0 = open, 255 = closed
    tcp_site: int             # the "pinch" point between the fingertips


def check_models() -> None:
    for path in (UR5E_XML, GRIPPER_XML):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found.\nRun `python fetch_models.py` first (downloads MuJoCo Menagerie models).")


def build() -> Tuple[mujoco.MjModel, Robot]:
    check_models()
    scene = mujoco.MjSpec.from_string(SCENE_XML)
    arm = mujoco.MjSpec.from_file(UR5E_XML)
    gripper = mujoco.MjSpec.from_file(GRIPPER_XML)
    scene.attach(arm, site="mount_site", prefix="ur5e_")
    scene.attach(gripper, site="ur5e_attachment_site", prefix="gripper_")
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


def reset_home(model: mujoco.MjModel, data: mujoco.MjData, robot: Robot) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[robot.qpos_idx] = HOME_Q
    data.ctrl[robot.arm_act] = HOME_Q
    data.ctrl[robot.grip_act] = 0.0
    mujoco.mj_forward(model, data)


def cube_names() -> List[str]:
    return list(CUBES)
