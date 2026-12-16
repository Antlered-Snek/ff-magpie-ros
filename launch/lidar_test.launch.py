"""Launch the LiDAR parser and RViz configured to display its scan."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def get_lidar_test_arguments() -> list:
	"""Declare the launch arguments"""
	package_share	= FindPackageShare('ff_magpie_ros')
	slam_share		= FindPackageShare('slam_toolbox')

	params_file = DeclareLaunchArgument(
		'params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'params.yaml']),
		description='Path to the ROS parameter file.',
	)
	slam_params_file = DeclareLaunchArgument(
		'slam_params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'slam_mapping.yaml']),
		description='Path to the slam_toolbox parameter file.',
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

	return [params_file, slam_launch_file, slam_params_file, rviz_config_file]


def get_lidar_test_nodes() -> list:
	"""Create the LiDAR, SLAM, and RViz actions."""
	slam_launch_file = LaunchConfiguration('slam_launch_file')
	slam_params_file = LaunchConfiguration('slam_params_file')
	rviz_config_file = LaunchConfiguration('rviz_config_file')


	lidar_parser = Node(
		package='ff_magpie_ros',
		executable='lidar_parser',
		name='lidar_parser',
		output='screen',
		parameters=[LaunchConfiguration('params_file')],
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
	)
	
	return [lidar_parser, slam_toolbox, rviz]


def generate_launch_description() -> LaunchDescription:
	"""Compose arguments and nodes."""
	return LaunchDescription([
		*get_lidar_test_arguments(),
		*get_lidar_test_nodes(),
	])
