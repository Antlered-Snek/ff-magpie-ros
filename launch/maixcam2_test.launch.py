"""Launch MaixCAM 2 nodes with shared ROS parameters."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.actions import OpaqueFunction

from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from scripts.launch_helpers import launch_maixcam_ssh


def generate_launch_description() -> LaunchDescription:
    # Resolve params from the installed package share directory.
    default_params_file = PathJoinSubstitution([
        FindPackageShare('ff_magpie_ros'),
        'config',
        'params.yaml',
    ])
    ethernet_reader_node = Node(
        package='ff_magpie_ros',
        executable='ethernet_reader',
        name='ethernet_reader',
        output='screen',
        parameters=[LaunchConfiguration('params_file')],
    )
    # LaunchDescription lists the actions ROS runs for this launch.
    return LaunchDescription([
        # Allow a different parameter YAML to be selected, e.g.
        # params_file:=/path/to/params.yaml on the ros2 launch command.
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params_file,
            description='Path to the ROS parameter file.',
        ),
        # Read SSH credentials and remote script path from ethernet_reader's
        # parameters in the selected YAML file.
        OpaqueFunction(
            function=launch_maixcam_ssh,
            args=[ethernet_reader_node],
        ),
        # Nodes
        ethernet_reader_node,
        Node(
            package='ff_magpie_ros',
            executable='data_preplanner',
            name='data_preplanner',
            output='screen',
            parameters=[LaunchConfiguration('params_file')],
        ),
    ])
