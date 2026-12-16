"""Publish velocity and grabber commands from terminal key presses."""

import math
import os
import select
import sys
import termios
import tty

from geometry_msgs.msg import Twist

import rclpy
from rclpy.node import Node

from std_msgs.msg import Int8MultiArray


def velocity_for_key(
	key: str,
	linear_speed: float,
	angular_speed: float,
) -> tuple[float | None, float | None]:
	"""Return updated linear/angular values for a movement key."""
	commands = {
		'w': (linear_speed, None),
		's': (-linear_speed, None),
		'a': (None, angular_speed),
		'd': (None, -angular_speed),
		'x': (0.0, 0.0),
	}
	return commands.get(key.lower(), (None, None))


class PilotInterface(Node):
	"""Read WASD key presses and publish serial-bridge commands."""

	def __init__(self) -> None:
		"""Create publishers and start polling the terminal."""
		super().__init__('pilot_interface')
		self.declare_parameter('cmd_vel_topic', '')
		self.declare_parameter('grabber_topic', '')
		self.declare_parameter('linear_speed_ms', 0.2)
		self.declare_parameter('angular_speed_degs', 0.5)
		self.declare_parameter('key_poll_period', 0.02)

		self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
		self.grabber_topic = str(self.get_parameter('grabber_topic').value)
		self.linear_speed = float(self.get_parameter('linear_speed_ms').value)
		self.angular_speed = float(self.get_parameter('angular_speed_degs').value) * math.pi / 180	# Convert to radians
		poll_period = float(self.get_parameter('key_poll_period').value)
		
		# Check if values are valid
		if not math.isfinite(self.linear_speed) or self.linear_speed < 0:		raise ValueError('linear_speed must be finite and non-negative')
		if not math.isfinite(self.angular_speed) or self.angular_speed < 0:		raise ValueError('angular_speed must be finite and non-negative')
		if not math.isfinite(poll_period) or poll_period <= 0:					raise ValueError('key_poll_period must be finite and greater than zero')

		self._linear:	float = 0.0
		self._angular:	float = 0.0
		self._servo:	bool  = False

		self._velocity_publisher = self.create_publisher(Twist, self.cmd_vel_topic, 10)
		self._grabber_publisher	 = self.create_publisher(Int8MultiArray, self.grabber_topic, 10)
		self.create_timer(poll_period, self._poll_keyboard)
		self.get_logger().info('W/S: linear, A/D: angular, X: stop, Space: toggle grabber')

	def _poll_keyboard(self) -> None:
		while select.select([sys.stdin], [], [], 0)[0]:
			key = os.read(sys.stdin.fileno(), 1).decode('ascii', errors='ignore')
			if not key:
				return
			if key == ' ':
				self._servo = not self._servo
				grabber_message		 = Int8MultiArray()
				grabber_message.data = [int(self._servo), 0]
				self._grabber_publisher.publish(grabber_message)
				continue

			linear, angular = velocity_for_key(
				key, self.linear_speed, self.angular_speed
			)
			if linear is None and angular is None:
				continue
			if linear is not None:
				self._linear = linear
			if angular is not None:
				self._angular = angular
			velocity_message = Twist()
			velocity_message.linear.x = self._linear
			velocity_message.angular.z = self._angular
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
