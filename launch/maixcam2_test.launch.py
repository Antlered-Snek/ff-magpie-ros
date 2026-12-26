"""Launch the MaixCAM camera and histogram nodes with shared parameters."""


from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from launch import LaunchDescription
from ff_magpie_ros.scripts.launch_helpers import launch_maixcam_ssh


def get_maixcam_test_arguments() -> list:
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


def get_maixcam_test_nodes(context, share_node: dict[str, Node]) -> list:
	"""Create the MaixCAM camera and histogram nodes."""
	params_file  = LaunchConfiguration('params_file')
	mission_file = LaunchConfiguration('mission_file')
	# storage_overrides = load_storage_parameter_overrides(mission_file)
	
	vision_bridge = Node(
		package='ff_magpie_ros',
		executable='vision_bridge',
		name='vision_bridge',
		output='screen',
		parameters=[params_file, {'mission_file': mission_file}],
	)
	histogram_generator = Node(
		package='ff_magpie_ros',
		executable='histogram_generator',
		name='histogram_generator',
		output='screen',
		parameters=[params_file, {'mission_file': mission_file}],
	)
	share_node['vision_bridge'] = vision_bridge
	
	return [vision_bridge, histogram_generator]


def get_maixcam_test_scripts(context, share_node: dict[str, Node]) -> list:
	"""Launch the external MaixCAM SSH session."""
	ssh_script = launch_maixcam_ssh(context, share_node['vision_bridge'], 'params_file')
	fake_pose_publish = ExecuteProcess(
		cmd=[
			'ros2', 'topic', 'pub', '-r', '10',
			'/slam_toolbox/pose',
			'geometry_msgs/msg/PoseWithCovarianceStamped',
			"{header: {frame_id: 'map'}, pose: {pose: {position: {x: 0.0, y: 0.0, z: 0.0}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}}",
		],
		# output='screen',
	)

	return [*ssh_script, fake_pose_publish]


def generate_launch_description() -> LaunchDescription:
	"""Compose arguments, nodes, and external scripts."""
	share_node: dict[str, Node] = {}
	return LaunchDescription([
		*get_maixcam_test_arguments(),
		OpaqueFunction(function=get_maixcam_test_nodes,		args=[share_node]),
		OpaqueFunction(function=get_maixcam_test_scripts,	args=[share_node]),
	])
