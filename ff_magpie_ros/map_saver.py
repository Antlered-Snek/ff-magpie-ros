"""Save SLAM Toolbox and Nav2 maps when requested over ROS."""

import subprocess
import threading
from datetime import UTC, datetime
from pathlib import Path

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import Empty
from yaspin import yaspin
from yaspin.spinners import Spinners


@yaspin(spinner=Spinners.dots, text="Saving Occupancy and Serialized maps...", timer=True)
def save_maps(map_dir: Path, slam_map_name: str, nav2_map_name: str) -> None:
	"""Save SLAM Toolbox and Nav2 maps using the established CLI commands."""
	timestamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S_%fZ')
	slam_map_path = map_dir / f"{slam_map_name}_{timestamp}"
	nav2_map_path = map_dir / f"{nav2_map_name}_{timestamp}"

	try:
		subprocess.run([
			'ros2', 'service', 'call', '/slam_toolbox/serialize_map',
			'slam_toolbox/srv/SerializePoseGraph',
			f'{{filename: "{slam_map_path}"}}',
		], capture_output=True, check=True)
		subprocess.run([
			'ros2', 'run', 'nav2_map_server', 'map_saver_cli',
			'-f', str(nav2_map_path),
		], capture_output=True, check=True)
	except subprocess.CalledProcessError as e:
		print(f"Command failed with exit code {e.returncode}")
		print("Error message:\n", e.stderr)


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
		self.map_dir.mkdir(parents=True, exist_ok=True)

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
				self.get_logger().warning('Map save already in progress; ignoring request.')
				return
			self._saving_map = True

		threading.Thread(target=self._save_maps, daemon=True).start()

	def _save_maps(self) -> None:
		try:
			save_maps(self.map_dir, self.slam_map_name, self.nav2_map_name)
			self.get_logger().info(f"Finished saving maps to {self.map_dir}")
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
