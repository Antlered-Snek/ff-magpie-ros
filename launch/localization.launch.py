"""Launch the full localization, navigation, planning, and robot bringup."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from scripts.launch_helpers import launch_maixcam_ssh, load_storage_parameter_overrides


def get_localization_arguments() -> list:
	"""Declare launch inputs shared by the robot and navigation stack."""
	package_share = FindPackageShare('ff_magpie_ros')
	nav2_share = FindPackageShare('nav2_bringup')

	return [
		DeclareLaunchArgument(
			'params_file',
			default_value=PathJoinSubstitution([
				package_share, 'config', 'params.yaml',
			]),
			description='Shared robot and mission parameters.',
		),
		DeclareLaunchArgument(
			'mission_file',
			default_value=PathJoinSubstitution([
				package_share, 'config', 'mission.yaml',
			]),
			description='Mission file containing the location-specific storage path.',
		),
		DeclareLaunchArgument(
			'ekf_file',
			default_value=PathJoinSubstitution([
				package_share, 'config', 'ekf.yaml',
			]),
			description='Robot-localization EKF parameters.',
		),
		DeclareLaunchArgument(
			'slam_params_file',
			default_value=PathJoinSubstitution([
				package_share, 'config', 'slam_localization.yaml',
			]),
			description='SLAM Toolbox parameters for saved-map localization.',
		),
		DeclareLaunchArgument(
			'slam_map_file',
			default_value='',
			description='Saved pose-graph base name, for example /path/to/slam_map_timestamp.',
		),
		DeclareLaunchArgument(
			'nav2_params_file',
			default_value=PathJoinSubstitution([
				nav2_share, 'params', 'nav2_params.yaml',
			]),
			description='Nav2 controller, planner, costmap, and behavior parameters.',
		),
	]


def get_localization_nodes(context, launch_state: dict[str, Node]) -> list:
	"""Create robot nodes and include both SLAM Toolbox and Nav2."""
	params_file = LaunchConfiguration('params_file').perform(context)
	mission_file = Path(
		LaunchConfiguration('mission_file').perform(context)
	)
	ekf_file = LaunchConfiguration('ekf_file').perform(context)
	slam_params_file = LaunchConfiguration('slam_params_file').perform(context)
	slam_map_file = LaunchConfiguration('slam_map_file').perform(context).strip()
	nav2_params_file = LaunchConfiguration('nav2_params_file').perform(context)

	storage_overrides = load_storage_parameter_overrides(mission_file)
	camera_node = Node(
		package='ff_magpie_ros',
		executable='camera',
		name='vision_bridge',
		output='screen',
		parameters=[params_file, storage_overrides['camera']],
	)
	launch_state['camera_node'] = camera_node

	# SLAM Toolbox localization consumes the serialized pose graph and the
	# occupancy-grid metadata associated with it. The launch argument overrides
	# map_file_name from slam_localization.yaml without modifying that file.
	slam_parameters = [slam_params_file]
	if slam_map_file:
		slam_parameters.append({'map_file_name': slam_map_file})

	slam_toolbox = Node(
		package='slam_toolbox',
		executable='async_slam_toolbox_node',
		name='slam_toolbox',
		output='screen',
		parameters=[
			*slam_parameters,
			{'use_sim_time': False},
		],
	)

	# Nav2 navigation is included here so localization.launch is complete:
	# localization provides map-to-odom/pose estimates and Nav2 accepts goals
	# over /navigate_to_pose while the robot moves.
	nav2 = IncludeLaunchDescription(
		PythonLaunchDescriptionSource(PathJoinSubstitution([
			FindPackageShare('nav2_bringup'),
			'launch',
			'navigation_launch.py',
		])),
		launch_arguments={
			'params_file': nav2_params_file,
			'use_sim_time': 'false',
			'autostart': 'true',
		}.items(),
	)

	nodes = [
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
			executable='mission_planner',
			name='mission_planner',
			output='screen',
			parameters=[
				params_file,
				{'mission_file': str(mission_file)},
			],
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
			executable='map_saver',
			name='map_saver',
			output='screen',
			parameters=[params_file],
		),
		Node(
			package='robot_localization',
			executable='ekf_node',
			name='ekf_filter_node',
			output='screen',
			parameters=[ekf_file],
		),
		slam_toolbox,
		nav2,
	]
	return nodes


def get_localization_scripts(
	context,
	launch_state: dict[str, Node],
) -> list:
	"""Launch the external MaixCAM SSH session when localization starts."""
	return launch_maixcam_ssh(context, launch_state['camera_node'])


def generate_launch_description() -> LaunchDescription:
	"""Compose all localization launch arguments and nodes."""
	launch_state: dict[str, Node] = {}
	return LaunchDescription([
		*get_localization_arguments(),
		OpaqueFunction(
			function=get_localization_nodes,
			args=[launch_state],
		),
		OpaqueFunction(
			function=get_localization_scripts,
			args=[launch_state],
		),
	])
