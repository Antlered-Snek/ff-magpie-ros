"""Helpers shared by the package launch files."""

import textwrap
import shlex
from pathlib import Path
from typing import Any

import yaml
from ament_index_python.packages import get_package_share_directory
from launch.actions import EmitEvent, ExecuteProcess, RegisterEventHandler, LogInfo
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown, matches_action
from launch.events.process import ShutdownProcess
from launch.substitutions import LaunchConfiguration

pkg_share = Path(get_package_share_directory('ff_magpie_ros'))
ssh_wait_path = str(pkg_share / 'scripts' / 'ssh_wait.py')


def launch_maixcam_ssh(context: Any, camera_action: Any, params_file_name: str) -> list[Any]:
	"""Wait for SSH, then open a terminal for the interactive camera session."""
	params_file = Path(LaunchConfiguration(params_file_name).perform(context)).expanduser()
	with params_file.open(encoding='utf-8') as config_file:
		config = yaml.safe_load(config_file)

	try:
		camera_params = config['vision_bridge']['ros__parameters']
		username = str(camera_params['hostname']).strip()
		password = str(camera_params['password'])
		host = str(camera_params['target_ip']).strip()
		package_path = str(camera_params['ssh_package_name']).rstrip('/')
	except (KeyError, TypeError) as error:
		vb = config.get("vision_bridge") if isinstance(config, dict) else None
		params = vb.get("ros__parameters") if isinstance(vb, dict) else None
		has_params = isinstance(params, dict)
		
		def _check_success(is_successful: bool) -> str:
			return "SUCCESS" if is_successful else "FAILED"

		raise ValueError(
			"params_file fails to define the following:\n"
			f"- vision_bridge:        {_check_success(isinstance(vb, dict))}\n"
			f"-   ros__parameters:    {_check_success(has_params)}\n"
			f"-     hostname:         {_check_success(has_params and 'hostname' in params)}\n"
			f"-     password:         {_check_success(has_params and 'password' in params)}\n"
			f"-     target_ip:        {_check_success(has_params and 'target_ip' in params)}\n"
			f"-     ssh_package_name: {_check_success(has_params and 'ssh_package_name' in params)}\n"
		) from error
	if not username or not password or not host or not package_path:
		raise ValueError(
			'hostname, password, target_ip, and ssh_package_name '
			'must not be empty'
		)

	remote_script = f'{package_path}/main.py'
	script_command = (
		f'systemctl stop launcher; '
		f'python3 {shlex.quote(remote_script)} > /dev/null'
	)
	remote_command = f'bash -lc {shlex.quote(script_command)}'
	ssh_process = ExecuteProcess(
		cmd=[
			'python3',
			ssh_wait_path,
			host,
			password,
			'-o',
			'ConnectTimeout=50',
			f'{username}@{host}',
			remote_command,
		],
		output='screen',
	)
	return [
		ssh_process,
		RegisterEventHandler(
			OnProcessExit(
				target_action=camera_action,
				on_exit=[
					EmitEvent(
						event=ShutdownProcess(
							process_matcher=matches_action(ssh_process),
						)
					)
				],
			)
		)
	]


def launch_nav2_after_slam_pose(nav2_action: Any) -> list[Any]:
    """Start Nav2 after receiving the first localized /pose message via rclpy."""
    wait_script = textwrap.dedent(
        """
        import sys
        import rclpy
        from rclpy.node import Node
        from geometry_msgs.msg import PoseWithCovarianceStamped

        rclpy.init()
        node = Node("wait_for_slam_pose")
        received = []

        def on_pose(msg):
            if not received:
                received.append(msg)

        node.create_subscription(PoseWithCovarianceStamped, "/pose", on_pose, 1)
        print("[wait_for_slam_pose] waiting on /pose...", flush=True)

        try:
            while rclpy.ok() and not received:
                rclpy.spin_once(node, timeout_sec=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            got_pose = bool(received)
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

        if got_pose:
            print("[wait_for_slam_pose] received /pose, starting Nav2", flush=True)
            sys.exit(0)
        sys.exit(1)
        """
    ).strip()

    wait_for_slam_pose = ExecuteProcess(
        cmd=["python3", "-c", wait_script],
        output="screen",
    )

    def start_nav2(event: Any, context: Any) -> list[Any]:
        if event.returncode == 0:
            return [nav2_action]
        return [
            EmitEvent(
                event=Shutdown(
                    reason="Stopped before receiving /pose; Nav2 was not started."
                )
            )
        ]

    return [
        wait_for_slam_pose,
        RegisterEventHandler(
            OnProcessExit(target_action=wait_for_slam_pose, on_exit=start_nav2)
        ),
    ]


def load_location_name(mission_file: Path) -> str:
	"""Load and validate the single-directory mission location name."""
	with mission_file.expanduser().open(encoding='utf-8') as config_file:
		mission = yaml.safe_load(config_file)
	location_dir = mission.get('location_dir')
	return location_dir


def get_latest_slam_map_path(params_file: Path, mission_file: Path, node_name: str) -> str:
	"""Return the full path to the latest timestamped SLAM map for a node."""
	
	# Load and Check Params file
	with params_file.expanduser().open(encoding='utf-8') as config_file:
		config = yaml.safe_load(config_file)
	try:
		ros_params		= config[node_name]['ros__parameters']
		map_path		= str(ros_params['map_path'])
		slam_map_name	= str(ros_params['slam_map_name'])
	except (KeyError, TypeError) as error:
		raise ValueError(
			f'params_file must define {node_name}.ros__parameters '
			'map_path and slam_map_name'
		) from error

	# Load Mission file and get Map directory
	location_name = load_location_name(mission_file.expanduser())
	map_directory = Path(map_path.replace('<LOCATION>', str(location_name))).expanduser()
	
	# Get latest .posegraph and .data SLAM map
	map_files = [
		path
		for path in map_directory.glob(f'{slam_map_name}_*')
		if path.is_file()
		and path.suffix.lower() == '.posegraph'
		and path.with_suffix('.data').is_file()
	]
	if not map_files:
		raise FileNotFoundError(
			f'No timestamped SLAM map pairs found for {slam_map_name!r} '
			f'in {map_directory}'
		)
	return str(max(map_files, key=lambda path: path.stem).with_suffix('').resolve())

def launch_lifecycle(node_name: str) -> ExecuteProcess:
	script = (
		f"while true; do "
		f"state=$(ros2 lifecycle get {node_name} 2>/dev/null | awk '{{print $1}}'); "
		f'if [ "$state" = "active" ]; then break; '
		f'elif [ "$state" = "unconfigured" ]; then ros2 lifecycle set {node_name} configure; '
		f'elif [ "$state" = "inactive" ]; then ros2 lifecycle set {node_name} activate; '
		f"fi; "
		f"sleep 0.5; "
		f"done"
	)

	return ExecuteProcess(
		cmd=["bash", "-c", script],
		output="screen",
	)