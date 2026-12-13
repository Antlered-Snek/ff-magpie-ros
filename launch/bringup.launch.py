"""Launch the package nodes with shared ROS parameters."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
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
        name='camera',
        output='screen',
        parameters=[params_file, storage_overrides['camera']],
    )
    return [
        *launch_maixcam_ssh(context, camera_node),
        camera_node,
        Node(
            package='ff_magpie_ros',
            executable='lidar_parser',
            name='lidar_parser',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='ff_magpie_ros',
            executable='histogram_generator',
            name='histogram_generator',
            output='screen',
            parameters=[params_file, storage_overrides['histogram_generator']],
        ),
        Node(
            package='ff_magpie_ros',
            executable='mqtt_bridge',
            name='mqtt_bridge',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='ff_magpie_ros',
            executable='serial_bridge',
            name='serial_bridge',
            output='screen',
            parameters=[params_file],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    # Resolve params from the installed package share directory.
    default_params_file = PathJoinSubstitution([
        FindPackageShare('ff_magpie_ros'),
        'config',
        'params.yaml',
    ])
    slam_params_file = PathJoinSubstitution([
        FindPackageShare('ff_magpie_ros'),
        'config',
        'slam_toolbox.yaml',
    ])
    slam_launch_file = PathJoinSubstitution([
        FindPackageShare('slam_toolbox'),
        'launch',
        'online_async_launch.py',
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
        DeclareLaunchArgument(
            'slam_params_file',
            default_value=slam_params_file,
            description='Path to the slam_toolbox parameter file.',
        ),
        OpaqueFunction(function=launch_nodes),
        # Use slam_toolbox's lifecycle-aware async mapping launch.
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(slam_launch_file),
            launch_arguments={
                'slam_params_file': LaunchConfiguration('slam_params_file'),
                'use_sim_time': 'false',
            }.items(),
        ),
    ])
