"""For launching pilot_interface node separatedly in another terminal"""

# Modules
	# Launch
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from launch import LaunchDescription


def get_pilot_interface_arguments() -> list:
	"""Declare the launch arguments."""
	package_share = FindPackageShare('ff_magpie_ros')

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

	return [params_file, mission_file]


def get_pilot_interface_nodes() -> list:
	"""Create the pilot, serial, and EKF nodes"""
	params_file		= LaunchConfiguration('params_file')
	mission_file	= LaunchConfiguration('mission_file')

	pilot_interface = Node(
		package='ff_magpie_ros',
		executable='pilot_interface',
		name='pilot_interface',
		output='screen',
		emulate_tty=True,
		parameters=[params_file, {'mission_file': mission_file}],
	)

	return [pilot_interface]



def generate_launch_description() -> LaunchDescription:
	"""Compose arguments and nodes."""
	return LaunchDescription([
		*get_pilot_interface_arguments(),
		*get_pilot_interface_nodes(),
	])
