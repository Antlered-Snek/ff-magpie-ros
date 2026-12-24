"""Save SLAM Toolbox and Nav2 maps when requested over ROS."""

import subprocess
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import Empty


# ANSI Colors
RED		= "\033[91m"
BLUE	= "\033[94m"
MAGENTA	= "\033[95m"
CYAN	= "\033[96m"
YELLOW	= "\033[93m"
GREEN	= "\033[92m"
RESET	= "\033[0m"


def save_maps(
	map_dir: Path,
	slam_map_name: str,
	nav2_map_name: str,
	log: Callable[[str], None] = print,
	error: Callable[[str], None] = print,
) -> None:
	"""Save SLAM Toolbox and Nav2 maps using the established CLI commands."""
	timestamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S_%fZ')
	slam_map_path = map_dir / f'{slam_map_name}_{timestamp}'
	nav2_map_path = map_dir / f'{nav2_map_name}_{timestamp}'

	log(f'{MAGENTA}Saving maps...{RESET}')
	log(f'Output directory: {CYAN}{map_dir}{RESET}')
	log(f'SLAM map: {BLUE}{slam_map_path}{RESET}')
	log(f'Nav2 map: {BLUE}{nav2_map_path}{RESET}')

	try:
		log(f'{YELLOW}1/2 Serializing SLAM Toolbox map...{RESET}')
		subprocess.run([
			'ros2', 'service', 'call', '/slam_toolbox/serialize_map',
			'slam_toolbox/srv/SerializePoseGraph',
			f'{{filename: "{slam_map_path}"}}',
		], capture_output=True, check=True)
		log(f'{GREEN}SLAM Toolbox map saved!{RESET}')

		log(f'{YELLOW}2/2 Saving Nav2 occupancy map...{RESET}')
		subprocess.run([
			'ros2', 'run', 'nav2_map_server', 'map_saver_cli',
			'-f', str(nav2_map_path),
		], capture_output=True, check=True)
		log(f'{GREEN}Nav2 occupancy map saved.{RESET}')
	except subprocess.CalledProcessError as e:
		error(f'{RED}Map save failed (exit code {e.returncode}).{RESET}')
		error(f'{RED}Failed command: {e.cmd}{RESET}')
		output = e.stderr or e.stdout
		if isinstance(output, bytes):
			output = output.decode(errors='replace')
		if output:
			error(f'{RED}Command output:\n{output.strip()}{RESET}')
		raise


class MapSaver(Node):
	"""Listen for map-save requests and run the established save procedure."""

	def __init__(self) -> None:
		super().__init__('map_saver')
		self.declare_parameter('mission_file_pkgshare_relative', 'config/mission.yaml')
		self.declare_parameter('map_path', '')
		self.declare_parameter('slam_map_name', '')
		self.declare_parameter('nav2_map_name', '')
		self.declare_parameter('save_map_topic', '')

		pkg_share = Path(get_package_share_directory('ff_magpie_ros')).expanduser()
		mission_file_path = pkg_share / str(
			self.get_parameter('mission_file_pkgshare_relative').value
		)
		with open(mission_file_path, 'r') as mission_file_stream:
			mission_file = yaml.full_load(mission_file_stream)
		location_dir = mission_file.get('location_dir')

		self.map_dir = Path(
			str(self.get_parameter('map_path').value).replace('<LOCATION>', location_dir)
		).expanduser()
		self.slam_map_name = str(self.get_parameter('slam_map_name').value)
		self.nav2_map_name = str(self.get_parameter('nav2_map_name').value)
		try:
			self.map_dir.mkdir(parents=True, exist_ok=True)
		except OSError as e:
			self.get_logger().fatal(
				f'{RED}Cannot create map output directory '
				f'{self.map_dir}: {e}{RESET}'
			)
			raise

		self._saving_map = False
		self._save_lock = threading.Lock()
		self.create_subscription(
			Empty,
			str(self.get_parameter('save_map_topic').value),
			self._handle_save_request,
			10,
		)

	def _handle_save_request(self, _: Empty) -> None:
		with self._save_lock:
			if self._saving_map:
				self.get_logger().warning(
					f'{YELLOW}Map save already in progress; ignoring this request.{RESET}'
				)
				return
			self._saving_map = True

		self.get_logger().info(
			f'{MAGENTA}Map save requested; starting now.{RESET} '
			f'{CYAN}Saving to {self.map_dir}{RESET}'
		)
		threading.Thread(target=self._save_maps, daemon=True).start()

	def _save_maps(self) -> None:
		try:
			save_maps(
				self.map_dir,
				self.slam_map_name,
				self.nav2_map_name,
				self.get_logger().info,
				self.get_logger().error,
			)
			self.get_logger().info(f'{GREEN}All maps saved successfully.{RESET}')
		except subprocess.CalledProcessError:
			pass
		finally:
			with self._save_lock:
				self._saving_map = False


def main(args: list[str] | None = None) -> None:
	"""Run the map-saving request listener."""
	rclpy.init(args=args)
	node = MapSaver()
	try:
		rclpy.spin(node)
	except KeyboardInterrupt:
		pass
	finally:
		node.destroy_node()
		rclpy.try_shutdown()


if __name__ == '__main__':
	main()
