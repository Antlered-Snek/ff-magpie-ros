"""Publish velocity and grabber commands from terminal key presses."""

import math
import os
import select
import subprocess
import sys
import termios
import threading
import tty
from datetime import UTC, datetime
from pathlib import Path
from yaspin import yaspin
from yaspin.spinners import Spinners


import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Int8MultiArray


# ANSI Colors
RED		= "\033[91m"
BLUE	= "\033[94m"
MAGENTA	= "\033[95m"
CYAN	= "\033[96m"
YELLOW	= "\033[93m"
GREEN	= "\033[92m"
RESET	= "\033[0m"


def velocity_for_key(key: str, linear_speed: float, angular_speed: float) -> tuple[float | None, float | None]:
	"""Return updated linear/angular values for a movement key."""
	commands = {
		'w': (linear_speed, None),
		's': (-linear_speed, None),
		'a': (None, angular_speed),
		'd': (None, -angular_speed)
	}
	return commands.get(key.lower(), (None, None))


def is_slam_mapping() -> bool:
	"""Return True when SLAM Toolbox and Nav2 nodes are active."""
	try:
		result = subprocess.run(['ros2', 'node', 'list'], capture_output=True, text=True, timeout=2, check=False)
	except (OSError, subprocess.TimeoutExpired):
		return False
	if result.returncode != 0:
		return False
	
	nodes = set(result.stdout.split())
	slam_is_active = '/slam_toolbox' in nodes
	return slam_is_active


@yaspin(spinner=Spinners.dots, text=f"Saving {GREEN}Occupancy{RESET} and {GREEN}Serialized{RESET} maps...", timer=True)
def save_maps(map_dir: Path, slam_map_name: str, nav2_map_name: str) -> None:
	"""Saving SLAM and Nav2 Maps into Map Directory"""
	
	# File path names
	timestamp		= datetime.now(UTC).strftime('%Y%m%dT%H%M%S_%fZ')
	# slam_map_path	= map_dir / f"slam_map_{timestamp}"
	# nav2_map_path	= map_dir / f"nav2_map_{timestamp}"
	slam_map_path	= map_dir / f"{slam_map_name}_{timestamp}"
	nav2_map_path	= map_dir / f"{nav2_map_name}_{timestamp}"

	# Running commands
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

class PilotInterface(Node):
	"""Read WASD key presses and publish serial-bridge commands."""

	def __init__(self) -> None:
		"""Create publishers and start polling the terminal."""
		super().__init__('pilot_interface')
		self.declare_parameter('mission_file_pkgshare_relative', 'config/mission.yaml')
		# self.declare_parameter('mission_file', '')

		# Declaring SLAM and NAV2 Parameters
		self.declare_parameter('map_path', '')
		self.declare_parameter('slam_map_name', '')
		self.declare_parameter('nav2_map_name', '')

		# Declaring ROS Communication Parameters
		self.declare_parameter('cmd_vel_topic', '')
		self.declare_parameter('grabber_topic', '')

		# Other
		self.declare_parameter('linear_speed_ms', 0.2)
		self.declare_parameter('angular_speed_degs', 0.5)
		self.declare_parameter('key_poll_period', 0.02)

		# Getting Mission Location Directory
		# mission_file_path = Path(str(self.get_parameter('mission_file').value)).expanduser()
		pkg_share: Path		= Path(get_package_share_directory('ff_magpie_ros')).expanduser()
		mission_file_path	= pkg_share / str(self.get_parameter('mission_file_pkgshare_relative').value)
		self.get_logger().info(f"Parameter file from {mission_file_path} loaded")
		with open(mission_file_path, 'r') as f:
			mission_file = yaml.full_load(f)
		location_dir: str  = mission_file.get('location_dir')

		# Getting SLAM and NAV2 Parameters
		self.map_dir: Path = Path(str(self.get_parameter('map_path').value).replace("<LOCATION>", location_dir)).expanduser()
		self.slam_map_name: str = str(self.get_parameter('slam_map_name').value)
		self.nav2_map_name: str = str(self.get_parameter('nav2_map_name').value)
		

		cmd_vel_topic:	str = str(self.get_parameter('cmd_vel_topic').value)
		grabber_topic:	str = str(self.get_parameter('grabber_topic').value)
		self.linear_speed:	float = float(self.get_parameter('linear_speed_ms').value)
		self.angular_speed:	float = float(self.get_parameter('angular_speed_degs').value) * math.pi / 180	# Convert to radians
		poll_period: 		float = float(self.get_parameter('key_poll_period').value)
		
		# Check if values are valid
		if not math.isfinite(self.linear_speed) or self.linear_speed < 0:		raise ValueError('linear_speed must be finite and non-negative')
		if not math.isfinite(self.angular_speed) or self.angular_speed < 0:		raise ValueError('angular_speed must be finite and non-negative')
		if not math.isfinite(poll_period) or poll_period <= 0:					raise ValueError('key_poll_period must be finite and greater than zero')

		self._linear:	 float = 0.0
		self._angular:	 float = 0.0
		self._servo:	  bool = False
		self._saving_map: bool = False

		self._velocity_publisher = self.create_publisher(Twist, cmd_vel_topic, 10)
		self._grabber_publisher	 = self.create_publisher(Int8MultiArray, grabber_topic, 10)
		self.create_timer(poll_period, self._poll_keyboard)
		self.get_logger().info(
			f'{BLUE}Controls:{RESET}'
			f'   {GREEN}W / S{RESET}: {YELLOW}linear{RESET}\n'
			f'   {GREEN}A / D{RESET}: {YELLOW}angular{RESET}\n'
			f'   {GREEN}Space{RESET}: {YELLOW}toggle grabber{RESET}\n'
			f'   {GREEN}  M  {RESET}: {YELLOW}save maps{RESET}'
		)

		# Create directories if they're missing
		self.map_dir.mkdir(parents=True, exist_ok=True)

	def _save_maps(self) -> None:
		# self.get_logger().info("Saving SLAM and Nav2 maps...")
		save_maps(self.map_dir, self.slam_map_name, self.nav2_map_name)
		self.get_logger().info(f"Finished saving maps to {BLUE}{self.map_dir}{RESET}\n")

	def _poll_keyboard(self) -> None:
		movement_key_pressed: bool = False
		while select.select([sys.stdin], [], [], 0)[0]:
			key = os.read(sys.stdin.fileno(), 1).decode('ascii', errors='ignore')
			
			if not key:
				return
			if key == ' ':	# Spacebar
				self._servo = not self._servo
				grabber_message		 = Int8MultiArray()
				grabber_message.data = [int(self._servo), 0]
				self._grabber_publisher.publish(grabber_message)
				continue
			if key == 'm' and (not self._saving_map):
				if is_slam_mapping():
					threading.Thread(target=self._save_maps, daemon=True).start()
					continue
				else:	self.get_logger().info("No SLAM Mapping detected.")

			# Velocity Inputs
			linear, angular = velocity_for_key(key, self.linear_speed, self.angular_speed)
			if linear is None and angular is None:		continue
			movement_key_pressed = True
			if linear is not None:						self._linear = linear
			if angular is not None:						self._angular = angular
			velocity_message = Twist()
			velocity_message.linear.x = self._linear
			velocity_message.angular.z = self._angular
			self._velocity_publisher.publish(velocity_message)

		# Stop
		if not movement_key_pressed and (self._linear != 0.0 or self._angular != 0.0):
			self._linear	= 0.0
			self._angular	= 0.0
			velocity_message = Twist()
			velocity_message.linear.x	= self._linear
			velocity_message.angular.z	= self._angular
			self._velocity_publisher.publish(velocity_message)


def main(args: list[str] | None = None) -> None:
	"""Run the keyboard interface while preserving terminal settings."""
	if not sys.stdin.isatty():
		raise RuntimeError('pilot_interface requires an interactive terminal')

	rclpy.init(args=args)
	node: PilotInterface | None = None
	terminal_fd = sys.stdin.fileno()
	terminal_settings = termios.tcgetattr(terminal_fd)
	try:
		tty.setcbreak(terminal_fd)
		node = PilotInterface()
		rclpy.spin(node)
	except KeyboardInterrupt:
		pass
	finally:
		termios.tcsetattr(terminal_fd, termios.TCSADRAIN, terminal_settings)
		if node is not None:
			node.destroy_node()
		rclpy.try_shutdown()


if __name__ == '__main__':
	main()
