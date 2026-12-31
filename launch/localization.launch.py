"""Launch the full localization, navigation, planning, and robot bringup."""


from pathlib import Path
from typing import Any

from ament_index_python.packages import get_package_share_path

from launch import LaunchDescription
from launch.conditions import IfCondition
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, DeclareBooleanLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import LoadComposableNodes, ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.substitutions import FindPackageShare

from nav2_bringup.navigation_launch import get_lifecycle_nodes as get_navigation_nodes
from ff_magpie_ros.scripts.launch_helpers import (
	get_latest_slam_map_path,
	launch_maixcam_ssh,
	launch_nav2_after_slam_pose,
	launch_lifecycle,
	launch_ready_notifier,
)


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
	
	return [cust_params_file, mission_file, ekf_file, slam_params_file, slam_map_file, nav2_params_file, rviz_config_file, use_rviz]


def make_localization_composable_nodes(container_name: str, nav2_params_file, slam_parameters, active_nav2_nodes: list[str]) -> list:
	static_laser_tf = ComposableNode(
		package="tf2_ros",
		plugin="tf2_ros::StaticTransformBroadcasterNode",
		name="static_laser_tf",
		parameters=[{
			"translation.x": 0.0, "translation.y": 0.0, "translation.z": 0.0,
			"rotation.x": 0.0, "rotation.y": 0.0, "rotation.z": 0.0, "rotation.w": 1.0,
			"frame_id": "base_link", "child_frame_id": "laser_frame",
		}],
	)
	slam_toolbox = ComposableNode(
		package="slam_toolbox",
		plugin="slam_toolbox::LocalizationSlamToolbox",
		name="slam_toolbox",
		parameters=[*slam_parameters, {"use_sim_time": False}],
	)
	nav2_lifecycle_manager = ComposableNode(
		package="nav2_lifecycle_manager",
		plugin="nav2_lifecycle_manager::LifecycleManager",
		name="lifecycle_manager_navigation",
		parameters=[
			nav2_params_file,
			{"use_sim_time": False, "autostart": True, "node_names": active_nav2_nodes},
		],
	)

	container = ComposableNodeContainer(
		package="rclcpp_components",
		namespace='',
		executable="component_container_mt",
		name=container_name,
		output="screen",
		composable_node_descriptions=[],
	)
	load_all = LoadComposableNodes(
		target_container=container_name,
		composable_node_descriptions=[static_laser_tf, slam_toolbox, nav2_lifecycle_manager],
	)

	return container, load_all


def get_localization_nodes(context, share_node: dict[str, Any]) -> list:
	"""Create robot and SLAM nodes and share the Nav2 launch action."""
	cust_params_file = LaunchConfiguration('cust_params_file')	# Different name because Nav2's override
	mission_file	 = LaunchConfiguration('mission_file')
	ekf_file		 = LaunchConfiguration('ekf_file')
	slam_params_file = LaunchConfiguration('slam_params_file')
	slam_map_file	 = LaunchConfiguration('slam_map_file').perform(context).strip()
	nav2_params_file = LaunchConfiguration('nav2_params_file')
	rviz_config_file = LaunchConfiguration('rviz_config_file')
	use_rviz		 = LaunchConfiguration('use_rviz')

	skip_nodes = {"route_server", "docking_server", "following_server", "waypoint_follower"}
	active_nav2_nodes: list = [
		name for name in get_navigation_nodes(context)
		if name not in skip_nodes
	]
	container_name: str = 'localization_container'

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
		# output='screen',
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
		# output='screen',
		parameters=[cust_params_file],
	)
	# map_saver = Node(
	# 	package='ff_magpie_ros',
	# 	executable='map_saver',
	# 	name='map_saver',
	# 	output='screen',
	# 	parameters=[cust_params_file],
	# )
	share_node['vision_bridge'] = vision_bridge


	# External Nodes
	slam_parameters = [slam_params_file]
	if slam_map_file:
		slam_parameters.append({
			'map_file_name': slam_map_file,
			'map_start_pose': [0.0, 0.0, 0.0],	# [ x, y, yaw ]   /   [ meter, meter, rad ]
		})
	composable_nodes = make_localization_composable_nodes(container_name, nav2_params_file, slam_parameters, active_nav2_nodes)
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
			'use_composition': 'true',
			'container_name': container_name,
		}.items(),
	)
	ekf_node = Node(
		package='robot_localization',
		executable='ekf_node',
		name='ekf_filter_node',
		output='screen',
		parameters=[ekf_file],
	)
	rviz = Node(
		package='rviz2',
		executable='rviz2',
		name='rviz2',
		# output='screen',
		arguments=['-d', rviz_config_file],
		condition=IfCondition(use_rviz),
	)
	share_node['nav2'] = nav2

	return [ 
		*composable_nodes, ekf_node, rviz,
		vision_bridge, lidar_parser, serial_bridge, histogram_generator, mission_planner, mqtt_bridge
	]


def get_localization_scripts(context, share_node: dict[str, Any]) -> list:
	"""Launch the external MaixCAM SSH session and Nav2, SLAM Toolbox, EKF lifecycles when localization starts."""
	ssh_script = launch_maixcam_ssh(context, share_node["vision_bridge"], 'cust_params_file')
	ekf_start  = launch_lifecycle("/ekf_filter_node")
	slam_start = launch_lifecycle("/slam_toolbox")
	nav2_start = launch_nav2_after_slam_pose(share_node["nav2"])
	# finished   = launch_ready_notifier()
	# return [*ssh_script, ekf_start, slam_start, *nav2_start, *finished]
	return [*ssh_script, ekf_start, slam_start, *nav2_start]


def generate_launch_description() -> LaunchDescription:
	"""Compose all localization launch arguments and nodes."""
	share_node: dict[str, Any] = {}
	return LaunchDescription([
		*get_localization_arguments(),
		OpaqueFunction(function=get_localization_nodes,		args=[share_node]),
		OpaqueFunction(function=get_localization_scripts,	args=[share_node]),
	])