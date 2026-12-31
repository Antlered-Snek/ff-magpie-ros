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



# Configs
SERIAL_RETRY_INTERVAL = 2.0
MAX_LINES_PER_TICK = 20
ANGULAR_ENTER = 0.12	# rad/s: switch into pure turn mode (less than rotate_to_heading_angular_vel)
ANGULAR_EXIT  = 0.05	# rad/s: stay in turn mode until turn slows below this
LINEAR_DEADBAND = 0.3	# m/s


# ANSI Colors
RED		= "\033[91m"
BLUE	= "\033[94m"
MAGENTA	= "\033[95m"
CYAN	= "\033[96m"
YELLOW	= "\033[93m"
GREEN	= "\033[92m"
RESET	= "\033[0m"



@dataclass
class TelemetryData:
	linear: float = 0.0
	angular: float = 0.0
	servo: bool = False
	magnet: bool = False
	cell1_mv: int = 0
	cell2_mv: int = 0
	distance: int = 0

	def to_json(self) -> str:
		return json.dumps(asdict(self))

	@classmethod
	def from_json(cls, raw: str) -> "TelemetryData":
		return cls(**json.loads(raw))


@dataclass
class SerialCommandData:
	linear: float = 0.0
	angular: float = 0.0
	servo: bool = False
	magnet: bool = False

	def to_json(self) -> str:
		return json.dumps(asdict(self))

	@classmethod
	def from_json(cls, raw: str) -> "SerialCommandData":
		return cls(**json.loads(raw))


def format_outgoing_message(command: SerialCommandData) -> str:
	"""Format the command line sent to the Raspberry Pi."""
	linear  = command.linear  if math.isfinite(command.linear) else 0.0
	angular = command.angular if math.isfinite(command.angular) else 0.0
	return f'{linear},{-angular},{1 if command.servo else 0},{1 if command.magnet else 0}\n'


def parse_incoming_message(line: bytes | str) -> TelemetryData:
	"""Parse one comma-separated telemetry line into TelemetryData."""
	if isinstance(line, bytes):
		line = line.decode('ascii')
	fields = line.strip().split(',')
	if len(fields) != 7:
		raise ValueError('Serial telemetry must contain seven comma-separated fields')

	linear = float(fields[0])
	angular = -float(fields[1])
	if not (math.isfinite(linear) and math.isfinite(angular)):
		raise ValueError('Serial telemetry fields must be finite numbers')

	if fields[2] not in ('0', '1') or fields[3] not in ('0', '1'):
		raise ValueError('Serial telemetry servo and magnet fields must be 0 or 1')

	return TelemetryData(
		linear=linear,
		angular=angular,
		servo=fields[2] == '1',
		magnet=fields[3] == '1',
		cell1_mv=int(fields[4]),
		cell2_mv=int(fields[5]),
		distance=int(fields[6]),
	)


format_serial_message = format_outgoing_message
parse_serial_message = parse_incoming_message


class SerialBridge(Node):
	"""Send commands over serial and publish telemetry to ROS 2."""

	def __init__(self) -> None:
		super().__init__('serial_bridge')
		self.declare_parameter('printing_output', False)
		self.declare_parameter('printing_input', False)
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
		self._linear: float = 0.0
		self._angular: float = 0.0
		self._servo: bool = False
		self._magnet: bool = False
		self._serial_buffer = bytearray()
		self.printing_output = bool(self.get_parameter('printing_output').value)
		self.printing_input  = bool(self.get_parameter('printing_input').value)

		self._cmd_dirty = True
		self._last_outgoing_bytes = b'0.0,0.0,0,0\n'
		self._rotating = False

		self._odom_msg = Odometry()
		self._odom_msg.header.frame_id = 'odom'
		self._odom_msg.child_frame_id = 'base_link'
		self._odom_msg.twist.covariance[0] = 0.05
		self._odom_msg.twist.covariance[35] = 0.1

		self._battery_msg = Float32MultiArray()
		self._battery_msg.layout.dim = [MultiArrayDimension(label='cell voltage (mV)', size=2, stride=2)]
		self._battery_msg.data = [0.0, 0.0]

		self._odometry_publisher = self.create_publisher(Odometry, self.odometry_topic, 10)
		self._battery_publisher = self.create_publisher(Float32MultiArray, self.battery_topic, 10)
		self.create_subscription(Twist, self.cmd_vel_topic, self._cmd_vel_callback, 1)
		self.create_subscription(Int8MultiArray, self.grabber_topic, self._grabber_callback, 10)
		self.create_timer(write_period, self._serial_loop)

		self.get_logger().info(
			f'Serial bridge will send to {self.port} at {self.baud} baud '
			f'(TX GPIO {self.tx_pin}, RX GPIO {self.rx_pin})'
		)

	def _cmd_vel_callback(self, message: Twist) -> None:
		raw_linear = float(message.linear.x)
		raw_angular = float(message.angular.z)

		# Track whether we are currently in turn-in-place mode
		if self._rotating:
			if abs(raw_angular) <= ANGULAR_EXIT:
				self._rotating = False
		elif abs(raw_angular) >= ANGULAR_ENTER:
			self._rotating = True

		if self._rotating:
			linear = 0.0
			angular = raw_angular
		elif abs(raw_linear) > LINEAR_DEADBAND:
			linear = raw_linear
			angular = 0.0
		else:
			linear = 0.0
			angular = 0.0

		if linear != self._linear or angular != self._angular:
			self._linear = linear
			self._angular = angular
			self._cmd_dirty = True
		self._print_output(f"{GREEN}Received Updated /cmd_vel{RESET}")

	def _grabber_callback(self, message: Int8MultiArray) -> None:
		if len(message.data) < 2:
			return
		servo = bool(message.data[0])
		magnet = bool(message.data[1])
		if servo != self._servo or magnet != self._magnet:
			self._servo = servo
			self._magnet = magnet
			self._cmd_dirty = True

	def _refresh_outgoing_bytes(self) -> bytes:
		if self._cmd_dirty:
			cmd = SerialCommandData(
				linear=self._linear,
				angular=self._angular,
				servo=self._servo,
				magnet=self._magnet,
			)
			self._last_outgoing_bytes = format_outgoing_message(cmd).encode('ascii')
			self._cmd_dirty = False
			self._print_output(f"{MAGENTA}Refreshed outgoing message!{RESET}")
		return self._last_outgoing_bytes

	def _connect_serial(self) -> bool:
		now = time.monotonic()
		if now - self._last_connection_attempt < SERIAL_RETRY_INTERVAL:
			return False
		self._last_connection_attempt = now

		try:
			self.ser = serial.Serial(self.port, self.baud, timeout=self.timeout)
		except (serial.SerialException, OSError) as error:
			if self._serial_is_connected:
				self._serial_is_connected = False
				self.get_logger().warning(f'Serial device {self.port} disconnected: {error}; retrying.')
			else:
				self.get_logger().info(f'Waiting for serial device {self.port}: {error}')
			return False

		self._serial_is_connected = True
		self.get_logger().info(f'Connected to serial device {self.port} at {self.baud} baud.')
		return True

	def _print_serial_to_console(self, message: TelemetryData) -> None:
		if not self.printing_input:	return
		self.get_logger().info(
			f' Linear Velocity: {message.linear} | '
			f'Angular Velocity: {message.angular} | '
			f'   Battery Cells: {message.cell1_mv} | {message.cell2_mv}'
		)

	def _handle_serial_disconnect(self, error: Exception) -> None:
		self.get_logger().warning(
			f'Lost serial connection to {self.port}: {error}; '
			f'retrying in {SERIAL_RETRY_INTERVAL:g} seconds.'
		)
		if self.ser is not None:
			try:
				self.ser.close()
			except (serial.SerialException, OSError):
				pass
			self.ser = None
		self._serial_buffer.clear()

	def _drain_buffer(self) -> None:
		buf = self._serial_buffer
		start = 0
		parsed = 0
		while parsed < MAX_LINES_PER_TICK:
			nl = buf.find(b'\n', start)
			if nl == -1:
				break
			raw_line = bytes(memoryview(buf)[start:nl])
			start = nl + 1
			parsed += 1
			try:
				msg = parse_incoming_message(raw_line)
			except (UnicodeDecodeError, ValueError):
				continue
			self._print_serial_to_console(msg)
			self._publish_telemetry(msg)
		if start:
			del buf[:start]

	def _serial_loop(self) -> None:
		if self.ser is None and not self._connect_serial():	return
		if self.ser is None:								return

		try:
			output: bytes = self._refresh_outgoing_bytes()
			self.ser.write(output)
			self._print_output(f"Serial Output Written: {BLUE}{output.decode('ascii')}{RESET}")
			available: bool =	self.ser.in_waiting
			if available:		self._serial_buffer.extend(self.ser.read(available))
			self._drain_buffer()
		except (serial.SerialException, OSError) as error:
			self._handle_serial_disconnect(error)

	def _publish_telemetry(self, telemetry: TelemetryData) -> None:
		now_msg = self.get_clock().now().to_msg()

		odom = self._odom_msg
		odom.header.stamp = now_msg
		odom.twist.twist.linear.x  = telemetry.linear
		odom.twist.twist.angular.z = telemetry.angular
		self._odometry_publisher.publish(odom)

		battery = self._battery_msg
		battery.data[0] = float(telemetry.cell1_mv)
		battery.data[1] = float(telemetry.cell2_mv)
		self._battery_publisher.publish(battery)

	def close(self) -> None:
		if self.ser is not None:
			try:
				self.ser.close()
			except (serial.SerialException, OSError):
				pass
			self.ser = None

	def _print_output(self, output: str) -> None:
		if not self.printing_output: return
		self.get_logger().info(output)
		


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