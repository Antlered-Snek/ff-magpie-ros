"""Helpers shared by the package launch files."""

from pathlib import Path
import shlex
import sys
from typing import Any

from launch.actions import EmitEvent, ExecuteProcess, RegisterEventHandler
from launch.events import matches_action
from launch.event_handlers import OnProcessExit
from launch.events.process import ShutdownProcess
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import LaunchConfiguration

import yaml

pkg_share = Path(get_package_share_directory('ff_magpie_ros'))
ssh_wait_path = str(pkg_share / 'scripts' / 'ssh_wait.py')


def launch_maixcam_ssh(context: Any, camera_action: Any) -> list[Any]:
	"""Wait for SSH, then open a terminal for the interactive camera session."""
	params_file = Path(
		LaunchConfiguration('params_file').perform(context)
	).expanduser()
	with params_file.open(encoding='utf-8') as config_file:
		config = yaml.safe_load(config_file)

	try:
		camera_params = config['camera']['ros__parameters']
		username = str(camera_params['hostname']).strip()
		password = str(camera_params['password'])
		host = str(camera_params['target_ip']).strip()
		package_path = str(camera_params['ssh_package_name']).rstrip('/')
	except (KeyError, TypeError) as error:
		raise ValueError(
			'params_file must define camera.ros__parameters '
			'hostname, password, target_ip, and ssh_package_name'
		) from error

	if not username or not password or not host or not package_path:
		raise ValueError(
			'hostname, password, target_ip, and ssh_package_name '
			'must not be empty'
		)

	deactivate_script = f"systemctl stop launcher"
	remote_script = f'{package_path}/main.py'
	script_command = f'{deactivate_script}; python3 {shlex.quote(remote_script)} > /dev/null'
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


def load_storage_parameter_overrides(
	mission_file: Path,
) -> dict[str, dict[str, dict[str, str]]]:
	"""Resolve dataset directories from the mission's location."""
	location = load_location_name(mission_file)

	data_dir = Path.home() / '.ros' / 'ff_magpie' / location
	return {
		'camera': {
			'ros__parameters': {
				'output_dir': str(data_dir / 'dataset_tracked'),
			},
		},
		'histogram_generator': {
			'ros__parameters': {
				'tracked_dir': str(data_dir / 'dataset_tracked'),
				'filtered_dir': str(data_dir / 'dataset_filtered'),
				'histogram_dir': str(data_dir / 'dataset_histogram'),
			},
		},
	}


def load_location_name(mission_file: Path) -> str:
	"""Load and validate the single-directory mission location name."""
	with mission_file.expanduser().open(encoding='utf-8') as config_file:
		mission = yaml.safe_load(config_file)

	location = mission.get('location') if isinstance(mission, dict) else None
	if (
		not isinstance(location, str)
		or not location.strip()
		or location != location.strip()
		or location in {'.', '..'}
		or '/' in location
		or '\\' in location
	):
		raise ValueError(
			f'{mission_file} must define location as a single '
			'directory name'
		)
	return location


def load_mapping_map_path(mission_file: Path) -> Path:
	"""Return the map YAML path for this mission's location."""
	location = load_location_name(mission_file)
	data_dir = Path.home() / '.ros' / 'ff_magpie' / location
	return data_dir / 'map' / 'map'
