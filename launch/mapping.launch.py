"""Launch manual mapping with serial odometry and save the final map."""

# Modules
from pathlib import Path

	# Launch
from launch import LaunchDescription
from launch.actions import (
	DeclareLaunchArgument,
	ExecuteProcess,
	IncludeLaunchDescription,
	OpaqueFunction,
	RegisterEventHandler,
	DeclareBooleanLaunchArgument,
)
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

	# Scripts
from scripts.launch_helpers import load_mapping_map_path


def get_mapping_arguments() -> list:
	"""Declare and return all launch arguments"""
	package_share	= FindPackageShare('ff_magpie_ros')
	slam_share		= FindPackageShare('slam_toolbox')

	params_file = DeclareLaunchArgument(
		'params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'params.yaml']),
		description='Path to the ROS parameter file.',
	)
	mission_file = DeclareLaunchArgument(
		'mission_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'mission.yaml']),
		description='Mission file containing the map location name.',
	)
	ekf_file = DeclareLaunchArgument(
		'ekf_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'ekf.yaml']),
		description='Path to the ROS EKF parameter file.',
	)
	slam_params_file = DeclareLaunchArgument(
		'slam_params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'slam_mapping.yaml']),
		description='Path to the slam_toolbox parameter file for mapping.',
	)
	slam_launch_file = DeclareLaunchArgument(
		'slam_launch_file',
		default_value=PathJoinSubstitution([slam_share, 'launch', 'online_async_launch.py']),
		description='Path to the slam_toolbox launch file.',
	)
	rviz_config_file = DeclareLaunchArgument(
		'rviz_config_file',
		default_value=PathJoinSubstitution([package_share, 'rviz', 'default.rviz']),
		description='Path to the slam_toolbox launch file.',
	)
	use_rviz = DeclareBooleanLaunchArgument(
		'use_rviz',
		default_value=False,
		description='Boolean for launching with RViZ or not. Default is False'
	)

	return [params_file, mission_file, ekf_file, slam_launch_file, slam_params_file, rviz_config_file, use_rviz]


def get_mapping_nodes() -> list:
	"""Create and return standard ROS 2 nodes"""
	params_file		 = LaunchConfiguration('params_file')
	ekf_file		 = LaunchConfiguration('ekf_file')
	slam_launch_file = LaunchConfiguration('slam_launch_file')
	slam_params_file = LaunchConfiguration('slam_params_file')
	rviz_config_file = LaunchConfiguration('rviz_config_file')
	use_rviz		 = LaunchConfiguration('use_rviz')

	pilot_interface = Node(
		package='ff_magpie_ros',
		executable='pilot_interface',
		name='pilot_interface',
		output='screen',
		emulate_tty=True,
		parameters=[params_file],
	)
	serial_bridge = Node(
		package='ff_magpie_ros',
		executable='serial_bridge',
		name='serial_bridge',
		output='screen',
		parameters=[params_file],
	)
	lidar_parser = Node(
		package='ff_magpie_ros',
		executable='lidar_parser',
		name='lidar_parser',
		output='screen',
		parameters=[params_file],
	)
	ekf_node = Node(
		package='robot_localization',
		executable='ekf_node',
		name='ekf_filter_node',
		output='screen',
		parameters=[ekf_file],
	)
	slam_toolbox = IncludeLaunchDescription(
		PythonLaunchDescriptionSource(slam_launch_file),
		launch_arguments={
			'slam_params_file': slam_params_file,
			'use_sim_time': 'false',
		}.items(),
	)
	rviz = Node(
		package='rviz2',
		executable='rviz2',
		name='rviz2',
		output='screen',
		arguments=['-d', rviz_config_file],
		condition=IfCondition(use_rviz),
	)

	return [pilot_interface, serial_bridge, lidar_parser, ekf_node, slam_toolbox, rviz]


def get_mapping_scripts(context) -> list:
	"""Run shell commands"""
	mission_file	= Path(LaunchConfiguration('mission_file').perform(context))
	map_path		= load_mapping_map_path(mission_file).expanduser()
	map_path.parent.mkdir(parents=True, exist_ok=True)


	map_saver_process = ExecuteProcess(
		cmd=[
			'ros2', 'run', 'nav2_map_server', 'map_saver_cli',
			'-f', str(map_path),
		],
		output='screen',
	)
	save_map_on_shutdown = RegisterEventHandler(OnShutdown(on_shutdown=[map_saver_process]))
	return [save_map_on_shutdown]


def generate_launch_description() -> LaunchDescription:
	"""Compose full LaunchDescription"""
	return LaunchDescription([
		*get_mapping_arguments(),
		*get_mapping_nodes(),
		OpaqueFunction(function=get_mapping_scripts),
	])
