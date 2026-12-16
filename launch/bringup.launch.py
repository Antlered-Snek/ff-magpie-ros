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

from scripts.launch_helpers import launch_maixcam_ssh, load_storage_parameter_overrides


def get_bringup_arguments() -> list:
    """Declare the launch arguments."""
    package_share = FindPackageShare('ff_magpie_ros')
    return [
        DeclareLaunchArgument(
            'params_file',
            default_value=PathJoinSubstitution([
                package_share, 'config', 'params.yaml',
            ]),
            description='Path to the ROS parameter file.',
        ),
        DeclareLaunchArgument(
            'mission_file',
            default_value=PathJoinSubstitution([
                package_share, 'config', 'mission.yaml',
            ]),
            description='Path to the mission configuration file.',
        ),
        DeclareLaunchArgument(
            'slam_params_file',
            default_value=PathJoinSubstitution([
                package_share, 'config', 'slam_mapping.yaml',
            ]),
            description='Path to the slam_toolbox parameter file.',
        ),
    ]


def get_bringup_nodes(context, launch_state: dict[str, Node]) -> list:
    """Create the bringup nodes and included SLAM launch."""
    params_file = LaunchConfiguration('params_file').perform(context)
    mission_file = Path(
        LaunchConfiguration('mission_file').perform(context)
    )
    storage_overrides = load_storage_parameter_overrides(mission_file)
    camera_node = Node(
        package='ff_magpie_ros',
        executable='camera',
        name='vision_bridge',
        output='screen',
        parameters=[params_file, storage_overrides['camera']],
    )
    launch_state['camera_node'] = camera_node
    return [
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
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare('slam_toolbox'),
                'launch',
                'online_async_launch.py',
            ])),
            launch_arguments={
                'slam_params_file': LaunchConfiguration('slam_params_file'),
                'use_sim_time': 'false',
            }.items(),
        ),
    ]


def get_bringup_scripts(
    context, launch_state: dict[str, Node]
) -> list:
    """Launch the external MaixCAM SSH session."""
    return launch_maixcam_ssh(context, launch_state['camera_node'])


def generate_launch_description() -> LaunchDescription:
    """Compose arguments, nodes, and external scripts."""
    launch_state: dict[str, Node] = {}
    return LaunchDescription([
        *get_bringup_arguments(),
        OpaqueFunction(
            function=get_bringup_nodes,
            args=[launch_state],
        ),
        OpaqueFunction(
            function=get_bringup_scripts,
            args=[launch_state],
        ),
    ])
