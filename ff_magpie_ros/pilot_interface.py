"""Publish velocity and grabber commands from terminal key presses."""

import math
import os
import select
import subprocess
import sys
import termios
import time
import tty


import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Empty, Int8MultiArray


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
		'a': (None, -angular_speed),
		'd': (None, angular_speed)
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


class PilotInterface(Node):
	"""Read WASD key presses and publish serial-bridge commands."""

	def __init__(self) -> None:
		"""Create publishers and start polling the terminal."""
		super().__init__('pilot_interface')

		# Declaring ROS Communication Parameters
		self.declare_parameter('cmd_vel_topic', '')
		self.declare_parameter('grabber_topic', '')
		self.declare_parameter('save_map_topic', '')

		# Other
		self.declare_parameter('linear_speed_ms', 0.2)
		self.declare_parameter('angular_speed_degs', 0.5)
		self.declare_parameter('key_poll_period', 0.02)
		self.declare_parameter('key_repeat_timeout', 0.75)

		cmd_vel_topic:	str = str(self.get_parameter('cmd_vel_topic').value)
		grabber_topic:	str = str(self.get_parameter('grabber_topic').value)
		self.linear_speed:	float = float(self.get_parameter('linear_speed_ms').value)
		self.angular_speed:	float = float(self.get_parameter('angular_speed_degs').value) * math.pi / 180	# Convert to radians
		poll_period: 		float = float(self.get_parameter('key_poll_period').value)
		key_repeat_timeout:	float = float(self.get_parameter('key_repeat_timeout').value)
		
		# Check if values are valid
		if not math.isfinite(self.linear_speed) or self.linear_speed < 0:		raise ValueError('linear_speed must be finite and non-negative')
		if not math.isfinite(self.angular_speed) or self.angular_speed < 0:		raise ValueError('angular_speed must be finite and non-negative')
		if not math.isfinite(poll_period) or poll_period <= 0:					raise ValueError('key_poll_period must be finite and greater than zero')
		if not math.isfinite(key_repeat_timeout) or key_repeat_timeout <= 0:	raise ValueError('key_repeat_timeout must be finite and greater than zero')

		self._linear:	 float = 0.0
		self._angular:	 float = 0.0
		self._servo:	  bool = False

		# Input Timing
		self._last_move_time:	float = 0.0
		self._key_timeout:		float = key_repeat_timeout
		self._last_vel_pub_time:float = 0.0

		self._velocity_publisher = self.create_publisher(Twist, cmd_vel_topic, 10)
		self._grabber_publisher	 = self.create_publisher(Int8MultiArray, grabber_topic, 10)
		self._map_save_publisher = self.create_publisher(Empty, str(self.get_parameter('save_map_topic').value), 10)
		self.create_timer(poll_period, self._poll_keyboard)
		self.get_logger().info(
			f'{BLUE}Controls:{RESET}'
			f'   {GREEN}W / S{RESET}: {YELLOW}linear{RESET}\n'
			f'   {GREEN}A / D{RESET}: {YELLOW}angular{RESET}\n'
			f'   {GREEN}Space{RESET}: {YELLOW}toggle grabber{RESET}\n'
			f'   {GREEN}  M  {RESET}: {YELLOW}save maps{RESET}'
		)

	def _poll_keyboard(self) -> None:
		now = time.monotonic()
		movement_key_pressed: bool = False
		prev_linear = self._linear
		prev_angular = self._angular

		# Drain all queued bytes; keep only the latest movement state
		while select.select([sys.stdin], [], [], 0)[0]:
			try:
				data = os.read(sys.stdin.fileno(), 256)
			except BlockingIOError:
				break
			if not data:
				return

			for b in data:
				key = bytes([b]).decode('ascii', errors='ignore')
				if not key:
					continue
				if key == ' ':	# Spacebar
					self._servo = not self._servo
					grabber_message = Int8MultiArray()
					grabber_message.data = [int(self._servo), 0]
					self._grabber_publisher.publish(grabber_message)
					continue
				if key == 'm':
					if is_slam_mapping():
						self._map_save_publisher.publish(Empty())
					else:
						self.get_logger().info("No SLAM Mapping detected.")
					continue

				# Velocity Inputs
				linear, angular = velocity_for_key(key, self.linear_speed, self.angular_speed)
				if linear is None and angular is None:
					continue
				movement_key_pressed = True
				self._last_move_time = now
				if linear is not None:
					self._linear = linear
				if angular is not None:
					self._angular = angular

		if movement_key_pressed:
			# Publish immediately if velocity changed, or on a steady keepalive cadence
			if (
				self._linear != prev_linear
				or self._angular != prev_angular
				or (now - self._last_vel_pub_time) >= 0.05
			):
				velocity_message = Twist()
				velocity_message.linear.x = self._linear
				velocity_message.angular.z = self._angular
				self._velocity_publisher.publish(velocity_message)
				self._last_vel_pub_time = now
			return

		# Stop only after key-repeat timeout expires
		if (self._linear != 0.0 or self._angular != 0.0) and (now - self._last_move_time) >= self._key_timeout:
			self._linear = 0.0
			self._angular = 0.0
			velocity_message = Twist()
			velocity_message.linear.x = 0.0
			velocity_message.angular.z = 0.0
			self._velocity_publisher.publish(velocity_message)
			self._last_vel_pub_time = now
			self.get_logger().info("Stopping movement")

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
