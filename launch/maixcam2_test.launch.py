"""Launch MaixCAM 2 nodes with shared ROS parameters."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from scripts.launch_helpers import (
    launch_maixcam_ssh,
    load_storage_parameter_overrides,
)


def launch_nodes(context):
    params_file = LaunchConfiguration('params_file').perform(context)
    mission_file = LaunchConfiguration('mission_file').perform(context)
    storage_overrides = load_storage_parameter_overrides(
        Path(mission_file)
    )
    camera_node = Node(
        package='ff_magpie_ros',
        executable='camera',
        name='vision_bridge',
        output='screen',
        parameters=[params_file, storage_overrides['camera']],
    )
    return [
        *launch_maixcam_ssh(context, camera_node),
        camera_node,
        Node(
            package='ff_magpie_ros',
            executable='histogram_generator',
            name='histogram_generator',
            output='screen',
            parameters=[params_file, storage_overrides['histogram_generator']],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    # Resolve params from the installed package share directory.
    default_params_file = PathJoinSubstitution([
        FindPackageShare('ff_magpie_ros'),
        'config',
        'params.yaml',
    ])
    # LaunchDescription lists the actions ROS runs for this launch.
    return LaunchDescription([
        # Allow a different parameter YAML to be selected, e.g.
        # params_file:=/path/to/params.yaml on the ros2 launch command.
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params_file,
            description='Path to the ROS parameter file.',
        ),
        DeclareLaunchArgument(
            'mission_file',
            default_value=PathJoinSubstitution([
                FindPackageShare('ff_magpie_ros'),
                'config',
                'mission.yaml',
            ]),
            description='Path to the mission configuration file.',
        ),
        OpaqueFunction(function=launch_nodes),
    ])
