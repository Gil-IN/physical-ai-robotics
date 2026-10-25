"""Start Gazebo with a Bug scenario, spawn a TurtleBot3 and run the Bug navigator.

    ros2 launch bug_algorithms bug_sim.launch.py scenario:=trap algorithm:=bug2

Arguments
  scenario   box | obstacles | trap | unreachable | tb3_world   (see config/scenarios.yaml)
  algorithm  bug0 | bug1 | bug2
  gui        true | false   (false = headless Gazebo, faster)

Needs ROS 2 Jazzy (or newer) with Gazebo Harmonic and the turtlebot3_gazebo package,
and the environment variable TURTLEBOT3_MODEL=burger.
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription, OpaqueFunction, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context, *args, **kwargs):
    pkg = get_package_share_directory("bug_algorithms")
    tb3 = get_package_share_directory("turtlebot3_gazebo")
    ros_gz_sim = get_package_share_directory("ros_gz_sim")

    name = LaunchConfiguration("scenario").perform(context)
    with open(os.path.join(pkg, "config", "scenarios.yaml")) as f:
        scenarios = yaml.safe_load(f)["scenarios"]
    if name not in scenarios:
        raise RuntimeError(f"unknown scenario '{name}', choose one of {list(scenarios)}")
    sc = scenarios[name]
    world = os.path.join(pkg, "worlds", sc["world"])
    (sx, sy), (gx, gy) = sc["start"], sc["goal"]

    gz_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz_sim, "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": ["-r -s -v2 ", world], "on_exit_shutdown": "true"}.items())
    gz_client = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz_sim, "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": "-g -v2 ", "on_exit_shutdown": "true"}.items(),
        condition=IfCondition(LaunchConfiguration("gui")))
    robot_state_publisher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(tb3, "launch", "robot_state_publisher.launch.py")),
        launch_arguments={"use_sim_time": "true"}.items())
    spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(tb3, "launch", "spawn_turtlebot3.launch.py")),
        launch_arguments={"x_pose": str(sx), "y_pose": str(sy)}.items())

    bug = Node(
        package="bug_algorithms",
        executable="bug_node",
        name="bug_navigator",
        output="screen",
        parameters=[{
            "use_sim_time": True,
            "algorithm": LaunchConfiguration("algorithm").perform(context),
            "start_x": float(sx), "start_y": float(sy),
            "goal_x": float(gx), "goal_y": float(gy),
        }],
    )

    return [
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.join(tb3, "models")),
        gz_server, gz_client, robot_state_publisher, spawn,
        # give Gazebo a few seconds to load and spawn the robot before we start driving
        TimerAction(period=6.0, actions=[bug]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="obstacles"),
        DeclareLaunchArgument("algorithm", default_value="bug2"),
        DeclareLaunchArgument("gui", default_value="true"),
        OpaqueFunction(function=_setup),
    ])
