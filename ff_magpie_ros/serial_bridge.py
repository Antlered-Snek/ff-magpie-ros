

"""Bridge NAV2 and grabber commands to the Raspberry Pi serial link."""

import math
import time

from geometry_msgs.msg import Twist

from nav_msgs.msg import Odometry

import rclpy
from rclpy.node import Node

import serial

from std_msgs.msg import Bool, Float32MultiArray, MultiArrayDimension


SERIAL_RETRY_INTERVAL = 2.0


def format_outgoing_message(
	linear: float,
	angular: float,
	grabber: bool,
) -> str:
	"""Format the command line sent to the Raspberry Pi."""
	linear = linear if math.isfinite(linear) else 0.0
	angular = angular if math.isfinite(angular) else 0.0
	return f'{linear},{angular},{1 if grabber else 0}\n'


def parse_incoming_message(line: bytes | str) -> tuple[float, float, bool, float, float, float]:
	"""Parse telemetry received from the Raspberry Pi."""
	if isinstance(line, bytes):
		line = line.decode('ascii')
	fields = line.strip().split(',')
	if len(fields) != 6:
		raise ValueError(
			'Serial telemetry must contain six comma-separated fields'
		)
	values = tuple(float(field) for field in fields[:3])
	cell1_mv, cell2_mv, distance = (float(field) for field in fields[3:])
	finite_values = (*values, cell1_mv, cell2_mv, distance)
	if not all(math.isfinite(value) for value in finite_values):
		raise ValueError('Serial telemetry fields must be finite numbers')
	return (
		values[0],
		values[1],
		values[2] != 0.0,
		cell1_mv,
		cell2_mv,
		distance,
)


# Short aliases keep the helper names convenient for small scripts and tests.
format_serial_message = format_outgoing_message
parse_serial_message = parse_incoming_message


class SerialBridge(Node):
	"""Send commands over serial; consume telemetry without ROS publishing."""

	def __init__(self) -> None:
		super().__init__('serial_bridge')

		self.declare_parameter('serial_port', '/dev/ttyAMA0')
		self.declare_parameter('serial_baud', 115200)
		self.declare_parameter('serial_timeout', 0.1)
		self.declare_parameter('serial_tx_pin', 8)
		self.declare_parameter('serial_rx_pin', 10)
		self.declare_parameter('cmd_vel_topic', '/cmd_vel')
		self.declare_parameter('grabber_topic', '/grabber/grab')
		self.declare_parameter('odometry_topic', '/odometry/serial')
		self.declare_parameter('battery_topic', '/telemetry/battery')
		self.declare_parameter('serial_write_period', 0.1)

		self.port = str(self.get_parameter('serial_port').value)
		self.baud = int(self.get_parameter('serial_baud').value)
		self.timeout = float(self.get_parameter('serial_timeout').value)
		self.tx_pin = int(self.get_parameter('serial_tx_pin').value)
		self.rx_pin = int(self.get_parameter('serial_rx_pin').value)
		self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
		self.grabber_topic = str(self.get_parameter('grabber_topic').value)
		self.odometry_topic = str(self.get_parameter('odometry_topic').value)
		self.battery_topic = str(self.get_parameter('battery_topic').value)
		write_period = float(self.get_parameter('serial_write_period').value)

		if not self.port:		raise ValueError('serial_port must not be empty')
		if self.baud <= 0:		raise ValueError('serial_baud must be greater than zero')
		if self.timeout < 0:	raise ValueError('serial_timeout must not be negative')
		if write_period <= 0:	raise ValueError('serial_write_period must be greater than zero')

		self.ser: serial.Serial | None = None
		self._last_connection_attempt = -SERIAL_RETRY_INTERVAL
		self._serial_is_connected = False
		self._linear = 0.0
		self._angular = 0.0
		self._grabber = False

		self._odometry_publisher = self.create_publisher(
			Odometry, self.odometry_topic, 10
		)
		self._battery_publisher = self.create_publisher(
			Float32MultiArray, self.battery_topic, 10
		)
		self.create_subscription(Twist, self.cmd_vel_topic, self._cmd_vel_callback, 10)
		self.create_subscription(Bool,	self.grabber_topic, self._grabber_callback, 10)
		self.create_timer(write_period, self._serial_loop)

		self.get_logger().info(
			f'Serial bridge will send to {self.port} at {self.baud} baud '
			f'(TX GPIO {self.tx_pin}, RX GPIO {self.rx_pin})'
		)

	def _cmd_vel_callback(self, message: Twist) -> None:
		self._linear = float(message.linear.x)
		self._angular = float(message.angular.z)

	def _grabber_callback(self, message: Bool) -> None:
		self._grabber = bool(message.data)

	def _connect_serial(self) -> bool:
		now = time.monotonic()
		if now - self._last_connection_attempt < SERIAL_RETRY_INTERVAL:
			return False
		self._last_connection_attempt = now

		try:
			self.ser = serial.Serial(
				self.port,
				self.baud,
				timeout=self.timeout,
			)
		except (serial.SerialException, OSError) as error:
			if self._serial_is_connected:
				self._serial_is_connected = False
				self.get_logger().warning(
					f'Serial device {self.port} disconnected: '
					f'{error}; retrying.'
				)
			else:
				self.get_logger().info(
					f'Waiting for serial device {self.port}: {error}'
				)
			return False

		self._serial_is_connected = True
		self.get_logger().info(
			f'Connected to serial device {self.port} at {self.baud} baud.'
		)
		return True

	def _print_serial_to_console(self, message: tuple[float, float, bool, float, float, float]) -> None:
		"""Debug function that prints incoming serial data to terminal"""
		self.get_logger().log(f"Linear Velocity: {message[0]}   |   Angular Velocity: {message[1]}   |   Battery Cells: {message[3]} | {message[4]}")
		

	def _serial_loop(self) -> None:
		if self.ser is None and not self._connect_serial():
			return
		if self.ser is None:
			return

		try:
			# Writing Serial
			outgoing = format_outgoing_message(self._linear, self._angular, self._grabber)
			self.ser.write(outgoing.encode('ascii'))

			# Reading Serial
			while self.ser.in_waiting:
				line = self.ser.readline()
				if not line:
					break
				try:
					message_from_serial = parse_incoming_message(line)
					self._print_serial_to_console(message_from_serial)
					self._publish_telemetry(message_from_serial)
				except (UnicodeDecodeError, ValueError) as error:
					self.get_logger().warning(
						f'Ignoring invalid serial telemetry: {error}'
					)
		except (serial.SerialException, OSError) as error:
			self.get_logger().warning(
				f'Lost serial connection to {self.port}: {error}; '
				f'retrying in {SERIAL_RETRY_INTERVAL:g} seconds.'
			)
			try:
				self.ser.close()
			except (serial.SerialException, OSError):
				pass
			self.ser = None

	def _publish_telemetry(
		self,
		telemetry: tuple[float, float, bool, float, float, float],
	) -> None:
		linear, angular, _grabber, cell1_mv, cell2_mv, _distance = telemetry
		odometry = Odometry()
		odometry.header.stamp = self.get_clock().now().to_msg()
		odometry.header.frame_id = 'odom'
		odometry.child_frame_id = 'base_link'
		odometry.twist.twist.linear.x = linear
		odometry.twist.twist.angular.z = angular
		odometry.twist.covariance[0] = 0.05
		odometry.twist.covariance[35] = 0.1
		self._odometry_publisher.publish(odometry)

		battery = Float32MultiArray()
		battery.layout.dim = [
			MultiArrayDimension(label='cell voltage (mV)', size=2, stride=2)
		]
		battery.data = [cell1_mv, cell2_mv]
		self._battery_publisher.publish(battery)

	def close(self) -> None:
		if self.ser is not None:
			try:
				self.ser.close()
			except (serial.SerialException, OSError):
				pass
			self.ser = None


def main(args: list[str] | None = None) -> None:
	rclpy.init(args=args)
	node: SerialBridge | None = None
	try:
		node = SerialBridge()
		rclpy.spin(node)
	except KeyboardInterrupt:
		pass
	finally:
		if node is not None:
			node.close()
			node.destroy_node()
		rclpy.try_shutdown()


if __name__ == '__main__':
	main()
