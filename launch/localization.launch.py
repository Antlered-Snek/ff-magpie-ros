"""Launch the full localization, navigation, planning, and robot bringup."""


from pathlib import Path
from ament_index_python.packages import get_package_share_path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from ff_magpie_ros.scripts.launch_helpers import launch_maixcam_ssh, get_latest_slam_map_path


def get_localization_arguments() -> list:
	"""Declare launch inputs shared by the robot and navigation stack."""
	package_share = FindPackageShare('ff_magpie_ros')
	# nav2_share = FindPackageShare('nav2_bringup')
	params_file_path  = get_package_share_path('ff_magpie_ros') / 'config' / 'params.yaml'
	mission_file_path = get_package_share_path('ff_magpie_ros') / 'config' / 'mission.yaml'

	cust_params_file = DeclareLaunchArgument(
		'cust_params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'params.yaml']),
		description='Shared robot and mission parameters.',
	)
	mission_file = DeclareLaunchArgument(
		'mission_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'mission.yaml']),
		description='Mission file containing the location-specific storage path.',
	)
	ekf_file = DeclareLaunchArgument(
		'ekf_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'external', 'ekf.yaml']),
		description='Robot-localization EKF parameters.',
	)
	slam_params_file = DeclareLaunchArgument(
		'slam_params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'external', 'slam_localization.yaml']),
		description='SLAM Toolbox parameters for saved-map localization.',
	)
	slam_map_file = DeclareLaunchArgument(
		'slam_map_file',
		default_value=get_latest_slam_map_path(params_file_path, mission_file_path, "mission_planner"),
		description='Saved pose-graph base name, for example /path/to/slam_map_timestamp.',
	)
	nav2_params_file = DeclareLaunchArgument(
		'nav2_params_file',
		default_value=PathJoinSubstitution([package_share, 'config', 'external', 'nav2_params.yaml']),
		description='Nav2 controller, planner, costmap, and behavior parameters.',
	)
	
	return [cust_params_file, mission_file, ekf_file, slam_params_file, slam_map_file, nav2_params_file]


def get_localization_nodes(context, share_node: dict[str, Node]) -> list:
	"""Create robot nodes and include both SLAM Toolbox and Nav2."""
	cust_params_file  = LaunchConfiguration('cust_params_file')	# Different name because Nav2's override
	mission_file	  = LaunchConfiguration('mission_file')
	ekf_file		  = LaunchConfiguration('ekf_file')
	slam_params_file  = LaunchConfiguration('slam_params_file')
	slam_map_file	  = LaunchConfiguration('slam_map_file').perform(context).strip()
	nav2_params_file  = LaunchConfiguration('nav2_params_file')

	# Custom Nodes
	vision_bridge = Node(
		package='ff_magpie_ros',
		executable='vision_bridge',
		name='vision_bridge',
		output='screen',
		parameters=[cust_params_file, {'mission_file': mission_file}],
	)
	lidar_parser = Node(
		package='ff_magpie_ros',
		executable='lidar_parser',
		name='lidar_parser',
		output='screen',
		parameters=[cust_params_file],
	)
	histogram_generator = Node(
		package='ff_magpie_ros',
		executable='histogram_generator',
		name='histogram_generator',
		output='screen',
		parameters=[cust_params_file, {'mission_file': mission_file}],
	)
	mqtt_bridge = Node(
		package='ff_magpie_ros',
		executable='mqtt_bridge',
		name='mqtt_bridge',
		output='screen',
		parameters=[cust_params_file],
	)
	mission_planner = Node(
		package='ff_magpie_ros',
		executable='mission_planner',
		name='mission_planner',
		output='screen',
		parameters=[cust_params_file, {'mission_file': mission_file}],
	)
	serial_bridge = Node(
		package='ff_magpie_ros',
		executable='serial_bridge',
		name='serial_bridge',
		output='screen',
		parameters=[cust_params_file],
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
		parameters=[cust_params_file],
	)
	share_node['vision_bridge'] = vision_bridge


	# External Nodes
	slam_parameters = [slam_params_file]
	if slam_map_file:
		slam_parameters.append({
			'map_file_name': slam_map_file,
			'map_start_pose': [0.0, 0.0, 0.0],	# [ x, y, yaw ]   /   [ meter, meter, rad ]
		})
	slam_toolbox = Node(
		package='slam_toolbox',
		executable='localization_slam_toolbox_node',
		name='slam_toolbox',
		output='screen',
		parameters=[*slam_parameters, {'use_sim_time': False}],
	)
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
	ekf_node = Node(
		package='robot_localization',
		executable='ekf_node',
		name='ekf_filter_node',
		output='screen',
		parameters=[ekf_file],
	)
	nav2_lifecycle_manager = Node(
		package='nav2_lifecycle_manager',
		executable='lifecycle_manager',
		name='lifecycle_manager_navigation',
		output='screen',
		parameters=[{
			'use_sim_time': False,
			'autostart': True,
			'node_names': [
				'controller_server',
				'smoother_server',
				'planner_server',
				# 'route_server',
				'behavior_server',
				'bt_navigator',
				# 'waypoint_follower',
				'velocity_smoother',
				# 'collision_monitor',
			],
		}],
	)

	return [
		vision_bridge, lidar_parser, histogram_generator, mqtt_bridge, mission_planner, serial_bridge, 
		static_laser_tf, map_saver, slam_toolbox, nav2, ekf_node, nav2_lifecycle_manager,
	]


def get_localization_scripts(context, share_node: dict[str, Node]) -> list:
	"""Launch the external MaixCAM SSH session when localization starts."""
	ssh_script = launch_maixcam_ssh(context, share_node['vision_bridge'], 'cust_params_file')
	ekf_start = ExecuteProcess(
		cmd=[
			'bash', '-c',
			'until ros2 lifecycle set /ekf_filter_node configure; do sleep 0.5; done && '
			'ros2 lifecycle set /ekf_filter_node activate'
		],
		output='screen',
	)

	return [*ssh_script, ekf_start]


def generate_launch_description() -> LaunchDescription:
	"""Compose all localization launch arguments and nodes."""
	share_node: dict[str, Node] = {}
	return LaunchDescription([
		*get_localization_arguments(),
		OpaqueFunction(function=get_localization_nodes,		args=[share_node]),
		OpaqueFunction(function=get_localization_scripts,	args=[share_node]),
	])