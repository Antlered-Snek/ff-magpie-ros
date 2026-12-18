"""Launch the manual-piloting control and localization nodes."""

# Modules
	# Launch
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from launch import LaunchDescription


def get_manual_piloting_arguments() -> list:
	"""Declare the launch arguments."""
	package_share = FindPackageShare('ff_magpie_ros')

	params_file = DeclareLaunchArgument(
		'params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'params.yaml']),
		description='Path to the ROS parameter file.',
	)
	ekf_file = DeclareLaunchArgument(
		'ekf_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'ekf.yaml']),
		description='Path to the ROS EKF parameter file.',
	)

	return [params_file, ekf_file]


def get_manual_piloting_nodes() -> list:
	"""Create the pilot, serial, and EKF nodes"""
	params_file		= LaunchConfiguration('params_file')
	ekf_file		= LaunchConfiguration('ekf_file')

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
	ekf_node = Node(
		package='robot_localization',
		executable='ekf_node',
		name='ekf_filter_node',
		output='screen',
		parameters=[ekf_file],
	)

	return [pilot_interface, serial_bridge, ekf_node]



def generate_launch_description() -> LaunchDescription:
	"""Compose arguments and nodes."""
	return LaunchDescription([
		*get_manual_piloting_arguments(),
		*get_manual_piloting_nodes(),
	])
