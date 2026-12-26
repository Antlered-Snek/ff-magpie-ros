"""
Launch manual mapping with serial odometry
Meant to be paired with pilot_interface_bringup.launch
"""

# Modules
from datetime import UTC, datetime
from pathlib import Path

from launch.actions import (
	DeclareBooleanLaunchArgument,
	DeclareLaunchArgument,
	ExecuteProcess,
	IncludeLaunchDescription,
	OpaqueFunction,
	RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# Launch
from launch import LaunchDescription

# Scripts
from ff_magpie_ros.scripts.launch_helpers import load_location_name


def get_mapping_arguments() -> list:
	"""Declare and return all launch arguments"""
	package_share	= FindPackageShare('ff_magpie_ros')
	slam_share		= FindPackageShare('slam_toolbox')

	params_file = DeclareLaunchArgument(
		'params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'params.yaml']),
		description='Path to the ROS parameter file.',
	)
	ekf_file = DeclareLaunchArgument(
		'ekf_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'external', 'ekf.yaml']),
		description='Path to the ROS EKF parameter file.',
	)
	slam_params_file = DeclareLaunchArgument(
		'slam_params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'external', 'slam_mapping.yaml']),
		description='Path to the slam_toolbox parameter file for mapping.',
	)
	slam_launch_file = DeclareLaunchArgument(
		'slam_launch_file',
		default_value=PathJoinSubstitution([slam_share, 'launch', 'online_async_launch.py']),
		description='Path to the slam_toolbox launch file.',
	)
	rviz_config_file = DeclareLaunchArgument(
		'rviz_config_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'external', 'default.rviz']),
		description='Path to the slam_toolbox launch file.',
	)
	use_rviz = DeclareBooleanLaunchArgument(
		'use_rviz',
		default_value=False,
		description='Boolean for launching with RViZ or not. Default is False'
	)

	return [params_file, ekf_file, slam_launch_file, slam_params_file, rviz_config_file, use_rviz]


def get_mapping_nodes() -> list:
	"""Create and return standard ROS 2 nodes"""
	params_file		 = LaunchConfiguration('params_file')
	ekf_file		 = LaunchConfiguration('ekf_file')
	slam_launch_file = LaunchConfiguration('slam_launch_file')
	slam_params_file = LaunchConfiguration('slam_params_file')
	rviz_config_file = LaunchConfiguration('rviz_config_file')
	use_rviz		 = LaunchConfiguration('use_rviz')

	
	serial_bridge = Node(
		package='ff_magpie_ros',
		executable='serial_bridge',
		name='serial_bridge',
		# output='screen',
		parameters=[params_file],
	)
	static_laser_tf = Node(
		package='tf2_ros',
		executable='static_transform_publisher',
		name='static_laser_tf',
		# output='screen',
		arguments=[
			'--x', '0', '--y', '0', '--z', '0',
			'--roll', '0', '--pitch', '0', '--yaw', '0',
			'--frame-id', 'base_link', '--child-frame-id', 'laser_frame',
		],
	)
	map_saver = Node(
		package='ff_magpie_ros',
		executable='map_saver',
		name='map_saver',
		output='screen',
		parameters=[params_file],
	)
	lidar_parser = Node(
		package='ff_magpie_ros',
		executable='lidar_parser',
		name='lidar_parser',
		# output='screen',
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
		# output='screen',
		arguments=['-d', rviz_config_file],
		condition=IfCondition(use_rviz),
	)

	return [serial_bridge, static_laser_tf, map_saver, lidar_parser, ekf_node, slam_toolbox, rviz]


def get_mapping_scripts() -> list:
	ekf_start = ExecuteProcess(
		cmd=[
			'bash', '-c',
			'until ros2 lifecycle set /ekf_filter_node configure; do sleep 0.5; done && '
			'ros2 lifecycle set /ekf_filter_node activate'
		],
		output='screen',
	)
	return [ekf_start]


def generate_launch_description() -> LaunchDescription:
	"""Compose full LaunchDescription"""
	return LaunchDescription([
		*get_mapping_arguments(),
		*get_mapping_nodes(),
		*get_mapping_scripts(),
	])
