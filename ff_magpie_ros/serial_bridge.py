

"""Bridge NAV2 and grabber commands to the Raspberry Pi serial link."""

import json
import math
import time
from dataclasses import asdict, dataclass

import rclpy
import serial
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Int8MultiArray, MultiArrayDimension

SERIAL_RETRY_INTERVAL = 2.0



# Data Classes
@dataclass
class TelemetryData:
	linear:		float = 0.0
	angular:	float = 0.0
	servo:		bool = False
	magnet:		bool = False
	cell1_mv:	int = 0
	cell2_mv:	int = 0
	distance:	int = 0

	def to_json(self) -> str:
		return json.dumps(asdict(self))

	@classmethod
	def from_json(cls, raw: str) -> "TelemetryData":
		return cls(**json.loads(raw))

@dataclass
class SerialCommandData:
	linear:		float = 0.0
	angular:	float = 0.0
	servo:		bool = False
	magnet:		bool = False

	def to_json(self) -> str:
		return json.dumps(asdict(self))

	@classmethod
	def from_json(cls, raw: str) -> "SerialCommandData":
		return cls(**json.loads(raw))

# Functions
def format_outgoing_message(command: SerialCommandData) -> str:
	"""Format the command line sent to the Raspberry Pi."""
	linear	= command.linear
	angular	= command.angular
	servo	= command.servo
	magnet	= command.magnet

	# Make sure values are within range
	linear	= linear	if math.isfinite(linear)	else 0.0
	angular = angular	if math.isfinite(angular)	else 0.0
	return f'{linear},{angular},{1 if servo else 0},{1 if magnet else 0}\n'


def parse_incoming_message(line: bytes | str) -> TelemetryData:
	"""Parse one comma-separated telemetry line into TelemetryData."""
	if isinstance(line, bytes):
		line = line.decode('ascii')
	fields = line.strip().split(',')
	if len(fields) != 7:
		raise ValueError(
			'Serial telemetry must contain seven comma-separated fields'
		)
	linear	 = float(fields[0])
	angular	 = float(fields[1])
	servo	 = float(fields[2])
	magnet	 = float(fields[3])
	cell1_mv = float(fields[4])
	cell2_mv = float(fields[5])
	distance = float(fields[6])
	finite_values = ( linear, angular, servo, magnet, cell1_mv, cell2_mv, distance )

	# Check values
	if not all(math.isfinite(value) for value in finite_values):				raise ValueError('Serial telemetry fields must be finite numbers')
	if not all(value.is_integer() for value in (servo, magnet)):				raise ValueError('Serial telemetry servo and magnet fields must be 0 or 1')
	if servo not in (0.0, 1.0) or magnet not in (0.0, 1.0):						raise ValueError('Serial telemetry servo and magnet fields must be 0 or 1')
	if not all(value.is_integer() for value in (cell1_mv, cell2_mv, distance)):	raise ValueError('Serial telemetry integer fields must contain whole numbers')
	
	return TelemetryData(
		linear=linear,
		angular=angular,
		servo=servo != 0.0,
		magnet=magnet != 0.0,
		cell1_mv=int(cell1_mv),
		cell2_mv=int(cell2_mv),
		distance=int(distance),
	)


# Short aliases keep the helper names convenient for small scripts and tests.
format_serial_message = format_outgoing_message
parse_serial_message = parse_incoming_message


class SerialBridge(Node):
	"""Send commands over serial; consume telemetry without ROS publishing."""

	def __init__(self) -> None:
		super().__init__('serial_bridge')
		self.declare_parameter('printing_serial', False)

		self.declare_parameter('serial_port', '')
		self.declare_parameter('serial_baud', 115200)
		self.declare_parameter('serial_timeout', 0.1)
		self.declare_parameter('serial_tx_pin', 8)
		self.declare_parameter('serial_rx_pin', 10)
		self.declare_parameter('cmd_vel_topic', '')
		self.declare_parameter('grabber_topic', '')
		self.declare_parameter('odometry_topic', '')
		self.declare_parameter('battery_topic', '')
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
		self._linear:	float = 0.0
		self._angular:	float = 0.0
		self._servo:	bool = False
		self._magnet:	bool = False
		self._serial_buffer = bytearray()
		self.printing_serial = bool(self.get_parameter('printing_serial').value)

		self._odometry_publisher = self.create_publisher(Odometry, self.odometry_topic, 10)
		self._battery_publisher	 = self.create_publisher(Float32MultiArray, self.battery_topic, 10)
		self.create_subscription(Twist,				self.cmd_vel_topic, self._cmd_vel_callback, 1)
		self.create_subscription(Int8MultiArray,	self.grabber_topic, self._grabber_callback, 10)
		self.create_timer(write_period, self._serial_loop)

		self.get_logger().info(
			f'Serial bridge will send to {self.port} at {self.baud} baud '
			f'(TX GPIO {self.tx_pin}, RX GPIO {self.rx_pin})'
		)

	def _cmd_vel_callback(self, message: Twist) -> None:
		self._linear = float(message.linear.x)
		self._angular = float(message.angular.z)

	def _grabber_callback(self, message: Int8MultiArray) -> None:
		self._servo	 = bool(message.data[0])
		self._magnet = bool(message.data[1])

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

	def _print_serial_to_console(self, message: TelemetryData) -> None:
		"""Debug function that prints incoming serial data to terminal"""
		if (not self.printing_serial): return
		self.get_logger().info(
			f'Linear Velocity: {message.linear} | '
			f'Angular Velocity: {message.angular} | '
			f'Battery Cells: {message.cell1_mv} | {message.cell2_mv}'
		)
		

	def _serial_loop(self) -> None:
		if self.ser is None and not self._connect_serial():
			return
		if self.ser is None:
			return

		try:
			# Writing Serial
			command = SerialCommandData(
				linear=self._linear,
				angular=self._angular,
				servo=self._servo,
				magnet=self._magnet,
			)
			outgoing = format_outgoing_message(command)
			self.ser.write(outgoing.encode('ascii'))

			# Read only bytes already available so a partial line cannot block ROS callbacks.
			if self.ser.in_waiting:
				self._serial_buffer.extend(self.ser.read(self.ser.in_waiting))
			while b'\n' in self._serial_buffer:
				line, _, remaining = self._serial_buffer.partition(b'\n')
				self._serial_buffer = bytearray(remaining)
				try:
					message_from_serial = parse_incoming_message(bytes(line))
					self._print_serial_to_console(message_from_serial)
					self._publish_telemetry(message_from_serial)
				except (UnicodeDecodeError, ValueError) as error:
					# self.get_logger().warning(f'Ignoring invalid serial telemetry: {error}') # Too Annoying
					pass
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
			self._serial_buffer.clear()

	def _publish_telemetry(self, telemetry: TelemetryData) -> None:
		odometry = Odometry()
		odometry.header.stamp = self.get_clock().now().to_msg()
		odometry.header.frame_id = 'odom'
		odometry.child_frame_id = 'base_link'
		odometry.twist.twist.linear.x = telemetry.linear
		odometry.twist.twist.angular.z = telemetry.angular
		odometry.twist.covariance[0] = 0.05
		odometry.twist.covariance[35] = 0.1
		self._odometry_publisher.publish(odometry)

		# Battery Telemetry
		battery = Float32MultiArray()
		battery.layout.dim = [ MultiArrayDimension(label='cell voltage (mV)', size=2, stride=2) ]
		battery.data = [float(telemetry.cell1_mv), float(telemetry.cell2_mv)]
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
