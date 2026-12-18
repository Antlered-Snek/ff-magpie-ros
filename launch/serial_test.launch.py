"""Launch the manual-piloting control and localization nodes."""

# Modules
	# Launch
from launch.actions import DeclareBooleanLaunchArgument, DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from launch import LaunchDescription


def get_serial_arguments() -> list:
	"""Declare the launch arguments."""
	package_share = FindPackageShare('ff_magpie_ros')

	params_file = DeclareLaunchArgument(
		'params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'params.yaml']),
		description='Path to the ROS parameter file.',
	)
	printing_serial = DeclareBooleanLaunchArgument(
		'printing_serial',
		default_value=True,
		description='Boolean printing serial input to terminal. Default is True'
	)

	return [params_file, printing_serial]


def get_serial_nodes() -> list:
	"""Create the pilot, serial, and EKF nodes"""
	params_file		= LaunchConfiguration('params_file')
	printing_serial	= LaunchConfiguration('printing_serial')

	serial_bridge = Node(
		package='ff_magpie_ros',
		executable='serial_bridge',
		name='serial_bridge',
		output='screen',
		parameters=[params_file, {'printing_serial': printing_serial}],
	)

	return [serial_bridge]



def generate_launch_description() -> LaunchDescription:
	"""Compose arguments and nodes."""
	return LaunchDescription([
		*get_serial_arguments(),
		*get_serial_nodes(),
	])
