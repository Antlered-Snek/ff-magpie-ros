"""Launch manual mapping with serial odometry and save the final map."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from scripts.launch_helpers import load_mapping_map_path


def launch_mapping_nodes(context):
    """Create the mapping nodes and location-specific map saver."""
    params_file = LaunchConfiguration('params_file').perform(context)
    mission_file = Path(LaunchConfiguration('mission_file').perform(context))
    map_path = load_mapping_map_path(mission_file).expanduser()
    map_path.parent.mkdir(parents=True, exist_ok=True)

    return [
        Node(
            package='ff_magpie_ros',
            executable='pilot_interface',
            name='pilot_interface',
            output='screen',
            emulate_tty=True,
            parameters=[params_file],
        ),
        Node(
            package='ff_magpie_ros',
            executable='serial_bridge',
            name='serial_bridge',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='ff_magpie_ros',
            executable='lidar_parser',
            name='lidar_parser',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_filter_node',
            output='screen',
            parameters=[PathJoinSubstitution([
                FindPackageShare('ff_magpie_ros'),
                'config',
                'ekf.yaml',
            ])],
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
        RegisterEventHandler(
            OnShutdown(on_shutdown=[
                ExecuteProcess(
                    cmd=[
                        'ros2',
                        'run',
                        'nav2_map_server',
                        'map_saver_cli',
                        '-f',
                        str(map_path),
                    ],
                    output='screen',
                ),
            ])
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    """Declare mapping configuration and compose the mapping nodes."""
    package_share = FindPackageShare('ff_magpie_ros')
    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=PathJoinSubstitution([
                package_share,
                'config',
                'params.yaml',
            ]),
            description='Path to the ROS parameter file.',
        ),
        DeclareLaunchArgument(
            'mission_file',
            default_value=PathJoinSubstitution([
                package_share,
                'config',
                'mission.yaml',
            ]),
            description='Mission file containing the map location name.',
        ),
        DeclareLaunchArgument(
            'slam_params_file',
            default_value=PathJoinSubstitution([
                package_share,
                'config',
                'slam_toolbox.yaml',
            ]),
            description='Path to the slam_toolbox parameter file.',
        ),
        OpaqueFunction(function=launch_mapping_nodes),
    ])
