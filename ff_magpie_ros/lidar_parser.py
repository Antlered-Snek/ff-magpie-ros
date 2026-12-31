#!/usr/bin/env python3

"""Publish LiDAR scans received over a configurable serial connection."""

import math
import struct
import time
from dataclasses import dataclass

import rclpy
import serial
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

# ANSI Colors
RED		= "\033[91m"
BLUE	= "\033[94m"
MAGENTA	= "\033[95m"
CYAN	= "\033[96m"
YELLOW	= "\033[93m"
GREEN	= "\033[92m"
RESET	= "\033[0m"


# Configs
PACKET_HEADER = 0x54
PACKET_VERSION_LENGTH = 0x2C
HEADER_BYTES = bytes((PACKET_HEADER, PACKET_VERSION_LENGTH))
POINTS_PER_PACKET = 12
INV_INTERVALS = 1.0 / (POINTS_PER_PACKET - 1)
POINT_FREQUENCY_HZ = 4500
MAX_SPAN_FACTOR = POINTS_PER_PACKET / POINT_FREQUENCY_HZ * 1.5 * 100.0
PACKET_SIZE = 47
SCAN_SIZE = 360
RANGE_MIN = 0.02
RANGE_MAX = 12.0
RANGE_MIN_MM = int(RANGE_MIN * 1000)
RANGE_MAX_MM = int(RANGE_MAX * 1000)
SERIAL_RETRY_INTERVAL = 2.0
POLL_INTERVAL = 0.01
INF = float("inf")
ANGLE_INCREMENT = (2.0 * math.pi) / SCAN_SIZE
ANGLE_MAX = math.radians(SCAN_SIZE - 1)


# Single compiled unpacker for bytes [2:46] (44 bytes total):
# speed_dps, start_angle, 12 * (distance_mm, intensity), end_angle, timestamp_ms
PACKET_STRUCT = struct.Struct("<HH" + "HB" * POINTS_PER_PACKET + "HH")


def _build_crc8_table() -> tuple[int, ...]:
	table = []
	for i in range(256):
		crc = i
		for _ in range(8):
			crc = ((crc << 1) ^ 0x4D) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
		table.append(crc)
	return tuple(table)
CRC8_TABLE = _build_crc8_table()


# Functions and Dataclasses
@dataclass(frozen=True, slots=True)
class LD06Packet:
	speed_dps: int
	start_angle_deg: float
	end_angle_deg: float
	timestamp_ms: int
	points: tuple[tuple[int, int], ...]


def ld06_crc8(buf: memoryview) -> int:
	"""Compute LD06 CRC-8 (poly 0x4D, init 0x00) using a 256-entry lookup table."""
	crc = 0
	table = CRC8_TABLE
	for value in buf:
		crc = table[crc ^ value]
	return crc


def parse_ld06_packet(data: bytes | bytearray | memoryview) -> LD06Packet | None:
	"""Decode a complete, CRC-checked LD06 packet; return None if invalid."""
	if (
		len(data) != PACKET_SIZE
		or data[0] != PACKET_HEADER
		or data[1] != PACKET_VERSION_LENGTH
		or ld06_crc8(data[:-1]) != data[-1]
	):
		return None

	fields = PACKET_STRUCT.unpack_from(data, 2)
	speed_dps = fields[0]
	start_angle = fields[1]
	end_angle = fields[26]
	timestamp_ms = fields[27]

	if start_angle >= 36000 or end_angle >= 36000:
		return None

	angle_span = (end_angle - start_angle) % 36000
	if angle_span > speed_dps * MAX_SPAN_FACTOR:
		return None

	points = tuple(zip(fields[2:26:2], fields[3:26:2]))

	return LD06Packet(
		speed_dps=speed_dps,
		start_angle_deg=start_angle * 0.01,
		end_angle_deg=end_angle * 0.01,
		timestamp_ms=timestamp_ms,
		points=points,
	)


# ROS Node
class LidarParser(Node):
	"""Read LiDAR data from USB or GPIO UART and publish LaserScan."""

	def __init__(self) -> None:
		super().__init__('lidar_parser')
		
		# Declaring Serial Parameters
		self.declare_parameter('serial_port', '/dev/ttyACM0')
		self.declare_parameter('serial_baud', 230400)
		self.declare_parameter('lidarscan_topic', '')
		self.declare_parameter('frame_id', '')
		
		# Getting Serial Parameters as properties
		self.port = str(self.get_parameter('serial_port').value)
		self.baud = int(self.get_parameter('serial_baud').value)
		self.lidarscan_topic = str(self.get_parameter('lidarscan_topic').value)
		self.frame_id		 = str(self.get_parameter("frame_id").value)
		
		# Make sure serial parameters exist
		if not self.port:	raise ValueError('serial_port must not be empty')
		if self.baud <= 0:	raise ValueError('serial_baud must be greater than zero')

		# The device may be connected after startup, so connection attempts happen
		# from the timer instead of failing node construction.
		self.ser: serial.Serial | None = None
		self._last_connection_attempt = -SERIAL_RETRY_INTERVAL
		self._serial_is_connected = False

		# Private Lidar Variables
		self._serial_buffer = bytearray()
		self._ranges = [INF] * SCAN_SIZE
		self._last_angle_deg: float | None = None
		self._has_seen_wrap = False

		# Reuse static fields of LaserScan across publications.
		self._scan_msg = LaserScan()
		self._scan_msg.header.frame_id = self.frame_id
		self._scan_msg.angle_min = 0.0
		self._scan_msg.angle_max = ANGLE_MAX
		self._scan_msg.angle_increment = ANGLE_INCREMENT
		self._scan_msg.range_min = RANGE_MIN
		self._scan_msg.range_max = RANGE_MAX
		
		# ROS Communication
		self.publisher_ = self.create_publisher(LaserScan, self.lidarscan_topic, 10)
		self.timer = self.create_timer(POLL_INTERVAL, self.read_serial_loop)

		# Debug Display
		self.get_logger().info(f'Connecting to serial device {self.port}: ')

	def _connect_serial(self) -> bool:
		"""Open the serial device, retrying later if it is not available yet."""
		now = time.monotonic()
		if now - self._last_connection_attempt < SERIAL_RETRY_INTERVAL:
			return False
		self._last_connection_attempt = now

		try:
			self.ser = serial.Serial(self.port, self.baud, timeout=0)
		except (serial.SerialException, OSError) as error:
			if (self._serial_is_connected):
				self._serial_is_connected = False
				self.get_logger().warning(f'{error}\nSerial device {self.port} disconnected. Reconnecting:...')
			else:
				self.get_logger().info(f"{RED}Waiting for {self.port} ...{RESET}")
			return False

		self._serial_is_connected = True
		self.get_logger().info(f'Connected to serial device {self.port} at {self.baud} baud.')
		return True

	def read_serial_loop(self) -> None:
		"""Read and validate LD06 packets, publishing each completed revolution."""
		if self.ser is None and not self._connect_serial():	return
		if self.ser is None:								return

		try:
			bytes_available = self.ser.in_waiting
			if bytes_available == 0:
				return
			self._serial_buffer.extend(self.ser.read(bytes_available))
		except (serial.SerialException, OSError) as error:
			self.get_logger().warning(
				f'Lost serial connection to {self.port}: {error}; '
				f'retrying in {SERIAL_RETRY_INTERVAL:g} seconds.'
			)
			self.ser.close()
			self.ser = None
			self._last_connection_attempt = time.monotonic()
			self._serial_buffer.clear()
			self._ranges = [INF] * SCAN_SIZE
			self._last_angle_deg = None
			self._has_seen_wrap = False
			return

		# Variables on next step
		buf		= self._serial_buffer
		buf_len = len(buf)
		offset	= 0
		view	= memoryview(buf)
		packet	= None

		# Constant Booleans
		header_has_negative_index	= lambda: (header_index < 0)
		buffer_is_shorter_than_msg	= lambda: (buf_len - offset <  PACKET_SIZE)
		buffer_is_longer_than_msg	= lambda: (buf_len - offset >= PACKET_SIZE)
		packet_is_invalid			= lambda: (packet is None)

		# Iterate through the serial buffer in FIFO order.
		while buffer_is_longer_than_msg():
			# Find the oldest packet header and discard bytes before it.
			header_index = buf.find(HEADER_BYTES, offset)
			if header_has_negative_index():
				offset = buf_len - 1 if buf[-1] == PACKET_HEADER else buf_len
				break

			offset = header_index
			if buffer_is_shorter_than_msg():
				break

			# Validate and process one packet
			packet = parse_ld06_packet(view[offset: offset + PACKET_SIZE])
			if packet_is_invalid():
				offset += 1
				continue

			offset += PACKET_SIZE
			self._process_packet(packet)
		
		# Clean up
		view.release()
		if offset > 0:	del buf[:offset]
		

	def _process_packet(self, packet: LD06Packet) -> None:
		"""Add a packet's interpolated measurements to the current scan."""
		angle_span = (packet.end_angle_deg - packet.start_angle_deg) % 360.0
		step_deg = angle_span * INV_INTERVALS
		last_angle = self._last_angle_deg
		ranges = self._ranges

		for point_index, (distance_mm, _) in enumerate(packet.points):
			angle_deg = (packet.start_angle_deg + step_deg * point_index) % 360.0

			if last_angle is not None and (last_angle - angle_deg) > 180.0:
				if self._has_seen_wrap:
					self._publish_scan(packet.speed_dps)
					ranges = [INF] * SCAN_SIZE
					self._ranges = ranges
				self._has_seen_wrap = True

			if RANGE_MIN_MM <= distance_mm <= RANGE_MAX_MM:
				idx = int(((360.0 - angle_deg) % 360.0) + 0.5) % SCAN_SIZE		# LD06's CW -> ROS CCW, messes up TF if /odometry/serial's angular velocity isn't also flipped
				ranges[idx] = distance_mm * 0.001

			last_angle = angle_deg

		self._last_angle_deg = last_angle


	def _publish_scan(self, speed_dps: int) -> None:
		"""Publish the completed 360-degree scan"""
		scan_msg = self._scan_msg
		scan_msg.header.stamp = self.get_clock().now().to_msg()
		scan_time = 360.0 / speed_dps if speed_dps > 0 else 0.1
		scan_msg.scan_time = scan_time
		scan_msg.time_increment = scan_time / SCAN_SIZE
		scan_msg.ranges = self._ranges
		self.publisher_.publish(scan_msg)


def main(args: list[str] | None = None) -> None:
	rclpy.init(args=args)
	node = LidarParser()
	try:
		rclpy.spin(node)
	except KeyboardInterrupt:
		pass
	finally:
		if node.ser is not None:
			node.ser.close()
		node.destroy_node()
		rclpy.shutdown()


if __name__ == '__main__':
	main()
