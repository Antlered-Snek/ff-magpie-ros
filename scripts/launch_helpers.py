"""Helpers shared by the package launch files."""

from pathlib import Path
import shlex
import sys
from typing import Any

from launch.actions import ExecuteProcess
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory

import yaml

pkg_share = Path(get_package_share_directory('ff_magpie_ros'))
ssh_wait_path = str(pkg_share / 'scripts' / 'ssh_wait.py')


def launch_maixcam_ssh(context: Any) -> list[ExecuteProcess]:
	"""Wait for SSH, then open a terminal for the interactive camera session."""
	params_file = Path(
		LaunchConfiguration('params_file').perform(context)
	).expanduser()
	with params_file.open(encoding='utf-8') as config_file:
		config = yaml.safe_load(config_file)

	try:
		camera_params = config['ethernet_reader']['ros__parameters']
		username = str(camera_params['hostname']).strip()
		password = str(camera_params['password'])
		host = str(camera_params['target_ip']).strip()
		package_path = str(camera_params['ssh_package_name']).rstrip('/')
	except (KeyError, TypeError) as error:
		raise ValueError(
			'params_file must define ethernet_reader.ros__parameters '
			'hostname, password, target_ip, and ssh_package_name'
		) from error

	if not username or not password or not host or not package_path:
		raise ValueError(
			'hostname, password, target_ip, and ssh_package_name '
			'must not be empty'
		)

	deactivate_script = f"systemctl stop launcher"
	remote_script = f'{package_path}/main.py'
	script_command = f'{deactivate_script}; python3 {shlex.quote(remote_script)}'
	remote_command = f'bash -lc {shlex.quote(script_command)}'
	return [
		ExecuteProcess(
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
	]
