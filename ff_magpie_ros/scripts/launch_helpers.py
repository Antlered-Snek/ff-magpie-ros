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



# ANSI Colors
RED		= "\033[91m"
BLUE	= "\033[94m"
MAGENTA	= "\033[95m"
CYAN	= "\033[96m"
YELLOW	= "\033[93m"
GREEN	= "\033[92m"
RESET	= "\033[0m"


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
		'cleanup() { '
		'status=$?; '
		'trap - EXIT; '
		'systemctl start launcher || exit $?; '
		'exit "$status"; '
		'}; '
		'trap cleanup EXIT; '
		"trap 'exit 130' INT; "
		"trap 'exit 143' TERM; "
		"trap 'exit 129' HUP; "
		f'systemctl stop launcher && '
		f'python3 {shlex.quote(remote_script)} > /dev/null'
	)
	remote_command = f'bash -lc {shlex.quote(script_command)}'
	ssh_process = ExecuteProcess(
		cmd=[
			'python3',
			ssh_wait_path,
			host,
			password,
			'-tt',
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
    wait_for_slam_pose = ExecuteProcess(cmd=["python3", "-c", wait_script], output="screen")
    def start_nav2(event: Any, context: Any) -> list[Any]:
        if event.returncode == 0:	return [nav2_action]
        return [EmitEvent(event=Shutdown(reason="Stopped before receiving /pose; Nav2 was not started."))]
    return [
        wait_for_slam_pose,
        RegisterEventHandler(OnProcessExit(target_action=wait_for_slam_pose, on_exit=start_nav2)),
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


def launch_ready_notifier() -> list:
    NOTIFIER_NODE = r"""
    import html, os, shutil, subprocess, sys, time, traceback
    try:
        import rclpy
        from lifecycle_msgs.msg import State
        from lifecycle_msgs.srv import GetState

        RED = "\033[91m"
        GREEN = "\033[92m"
        RESET = "\033[0m"

        required_nodes = [
            "/ekf_filter_node",
        ]
        lifecycle_nodes = [
            "/slam_toolbox",
            "/controller_server",
            "/planner_server",
            "/bt_navigator",
        ]
        timeout_sec = 60.0

        def normalize_fqn(ns: str, name: str) -> str:
            ns_clean = "/" + ns.strip("/") if ns.strip("/") else ""
            return f"{ns_clean}/{name.lstrip('/')}"

        def notify(title, body, ok=True):
            print("\a", end="", flush=True)
            if shutil.which("notify-send") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                urgency = "normal" if ok else "critical"
                icon = "dialog-information" if ok else "dialog-error"
                safe_body = html.escape(body)
                subprocess.run(
                    ["notify-send", "-u", urgency, "-i", icon, title, f"<b>{safe_body}</b>"],
                    check=False,
                )
            sound = "/usr/share/sounds/freedesktop/stereo/complete.oga"
            if os.path.exists(sound):
                if shutil.which("paplay"):
                    subprocess.run(["paplay", sound], check=False)
                elif shutil.which("canberra-gtk-play"):
                    subprocess.run(["canberra-gtk-play", "-i", "complete"], check=False)

        rclpy.init()
        node = None
        exit_code = 1
        missing = []

        try:
            node = rclpy.create_node("launch_ready_notifier")
            clients = {
                n: node.create_client(GetState, f"{n.rstrip('/')}/get_state")
                for n in lifecycle_nodes
            }
            pending = {}
            active = set()
            deadline = time.monotonic() + timeout_sec

            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.25)

                discovered = {
                    normalize_fqn(ns, name)
                    for name, ns in node.get_node_names_and_namespaces()
                }
                missing = [n for n in required_nodes if n not in discovered]

                for name, client in clients.items():
                    if name in active:
                        pending.pop(name, None)
                        continue

                    entry = pending.get(name)
                    if entry is not None:
                        fut, sent_at = entry
                        if fut.done():
                            pending.pop(name, None)
                            try:
                                resp = fut.result()
                            except Exception:
                                resp = None
                            if resp is not None and resp.current_state.id == State.PRIMARY_STATE_ACTIVE:
                                active.add(name)
                            continue
                        if time.monotonic() - sent_at >= 2.0:
                            # Drop stale reference; ignore if it completes later.
                            pending.pop(name, None)
                            continue

                    if client.service_is_ready():
                        pending[name] = (client.call_async(GetState.Request()), time.monotonic())

                missing.extend(f"{n} (not active)" for n in lifecycle_nodes if n not in active)
                if not missing:
                    msg = "Everything has launched and is active"
                    node.get_logger().info(f"{GREEN}{msg}{RESET}")
                    notify("ROS 2 Ready", msg, ok=True)
                    exit_code = 0
                    break
            else:
                if rclpy.ok():
                    msg = f"Timed out waiting on: {', '.join(missing)}"
                    node.get_logger().error(f"{RED}{msg}{RESET}")
                    notify("ROS 2 Startup Timeout", msg, ok=False)
        finally:
            if node is not None:
                try:
                    node.destroy_node()
                except Exception:
                    pass
            try:
                if rclpy.ok():
                    rclpy.shutdown()
            except Exception:
                pass

        sys.exit(exit_code)
    except KeyboardInterrupt:
        sys.exit(130)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        sys.exit(1)
    """
    return [
        ExecuteProcess(
            cmd=["python3", "-u", "-c", textwrap.dedent(NOTIFIER_NODE)],
            output="screen",
        )
    ]
