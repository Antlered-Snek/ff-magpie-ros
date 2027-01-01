#!/usr/bin/env python3

"""ROS 2 bridge for ff-magpie-cam UDP telemetry and settings."""

import csv
import json
import math
import os
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PointStamped


# ANSI Colors
RED		= "\033[91m"
BLUE	= "\033[94m"
MAGENTA	= "\033[95m"
CYAN	= "\033[96m"
YELLOW	= "\033[93m"
GREEN	= "\033[92m"
RESET	= "\033[0m"


TRACKED_DETECTION_CSV_FIELDS = (
	'id',
	'first_seen',
	'last_seen',
	'frame_id',
	'x',
	'y',
	'conf_avg',
	'conf_highest',
	'observation_count',
)



# Functions and Dataclasses
@dataclass
class TrackedDetections:
	first_seen: datetime
	last_seen: datetime
	frame_id: str
	id: int = 0
	x: float = 0.0
	y: float = 0.0
	conf_avg: float = 0.0
	conf_highest: float = 0.0
	_observation_count: int = field(default=0, repr=False)
	_confidence_sum: float = field(default=0.0, repr=False)
	_weighted_x_sum: float = field(default=0.0, repr=False)
	_weighted_y_sum: float = field(default=0.0, repr=False)
	_coordinate_weight_sum: float = field(default=0.0, repr=False)


def detection_map_coordinates(
	distance_m: float,
	angle_x_deg: float,
	angle_y_deg: float,
	robot_pose: tuple[float, float, float],
) -> tuple[float, float]:
	"""Project a camera detection into map coordinates using the SLAM robot pose."""
	robot_x, robot_y, robot_yaw = robot_pose
	angle_x = math.radians(angle_x_deg)
	angle_y = math.radians(angle_y_deg)
	horizontal_distance = distance_m * math.cos(angle_y)

	# Camera-right maps to negative base_link y in the ROS base_link convention.
	base_x = horizontal_distance * math.cos(angle_x)
	base_y = -horizontal_distance * math.sin(angle_x)
	map_x = robot_x + math.cos(robot_yaw) * base_x - math.sin(robot_yaw) * base_y
	map_y = robot_y + math.sin(robot_yaw) * base_x + math.cos(robot_yaw) * base_y
	return map_x, map_y


def quaternion_yaw(x: float, y: float, z: float, w: float) -> float:
	"""Extract planar yaw from a pose quaternion."""
	return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def format_telemetry(payload: dict[str, Any]) -> str:
	"""Turn one telemetry packet into readable terminal text."""
	detections = payload.get('detections', [])
	fps = payload.get('fps')
	sequence = payload.get('sequence')
	summary = f'seq={sequence} fps={fps}'

	if not detections:
		return f'{summary} detections=none'

	lines = [summary]
	for detection in detections:
		center = detection.get('center', {})
		lines.append(
			'  '
			f"id={detection.get('id')} "
			f"class={detection.get('class_name')} "
			f"conf={detection.get('confidence')} "
			f"distance={detection.get('distance_m')}m "
			f"angle=({detection.get('angle_x_deg')},"
			f"{detection.get('angle_y_deg')})deg "
			f"center=({center.get('x')},{center.get('y')})"
		)
	return '\n'.join(lines)


def parse_command(line: str) -> dict[str, Any] | None:
	"""Convert a text command into an ff-magpie-cam UDP payload."""
	parts = line.strip().split(maxsplit=1)
	if not parts:
		return None

	command = parts[0].lower()
	value = parts[1].strip() if len(parts) == 2 else ''

	if command == 'height':
		try:
			return {'type': 'camera_settings', 'height_m': float(value)}
		except ValueError:
			return None
	if command == 'angle':
		try:
			return {'type': 'camera_settings', 'angle_deg': float(value)}
		except ValueError:
			return None
	if command == 'calibration':
		if value.lower() not in ('on', 'off', 'start', 'true', 'false'):
			return None
		return {
			'type': 'start_calibration',
			'start_calibration': value.lower() in ('on', 'start', 'true'),
		}
	if command == 'streaming':
		if value.lower() not in ('on', 'off', 'start', 'true', 'false'):
			return None
		return {
			'type': 'start_streaming',
			'start_streaming': value.lower() in ('on', 'start', 'true'),
		}
	return None


def save_tracked_detections(
	dataset: dict[int, TrackedDetections],
	output_dir: Path,
	file_prefix: str,
	starting_position: tuple[float, float] | None = None,
	start_exclusion_radius_m: float = 0.0,
) -> Path:
	"""Write tracked detections to a timestamped CSV in the configured directory."""
	# if not output_dir.strip():
	# 	raise ValueError('output_dir must not be empty')
	if not file_prefix.strip() or Path(file_prefix).name != file_prefix:
		raise ValueError('file_prefix must be a non-empty filename prefix')
	if (
		not math.isfinite(start_exclusion_radius_m)
		or start_exclusion_radius_m < 0.0
	):
		raise ValueError('start_exclusion_radius_m must be finite and non-negative')

	if starting_position is not None and not all(
		math.isfinite(coordinate) for coordinate in starting_position
	):
		raise ValueError('starting_position coordinates must be finite')

	excluded_ids: list[int] = []
	if starting_position is not None and start_exclusion_radius_m > 0.0:
		start_x, start_y = starting_position
		excluded_ids = [
			detection_id
			for detection_id, detection in dataset.items()
			if math.hypot(detection.x - start_x, detection.y - start_y)
			<= start_exclusion_radius_m
		]
	excluded_ids_set = set(excluded_ids)
	detections_to_save = {
		detection_id: detection
		for detection_id, detection in dataset.items()
		if detection_id not in excluded_ids_set
	}

	timestamp = datetime.now(UTC)
	filename = f'{file_prefix}_{timestamp.strftime("%Y%m%dT%H%M%S_%fZ")}.csv'
	csv_path = output_dir / filename

	with csv_path.open('w', newline='', encoding='utf-8') as csv_file:
		writer = csv.DictWriter(csv_file, fieldnames=TRACKED_DETECTION_CSV_FIELDS)
		writer.writeheader()
		for detection_id in sorted(detections_to_save):
			detection = detections_to_save[detection_id]
			writer.writerow({
				'id': detection.id,
				'first_seen': detection.first_seen.isoformat(),
				'last_seen': detection.last_seen.isoformat(),
				'frame_id': detection.frame_id,
				'x': detection.x,
				'y': detection.y,
				'conf_avg': detection.conf_avg,
				'conf_highest': detection.conf_highest,
				'observation_count': max(1, detection._observation_count),
			})

	with csv_path.open(newline='', encoding='utf-8') as csv_file:
		written_rows = sum(1 for _ in csv.DictReader(csv_file))
	if written_rows != len(detections_to_save):
		raise csv.Error(
			f'CSV verification failed for {csv_path}: expected '
			f'{len(detections_to_save)} detection rows, found {written_rows}'
		)

	for detection_id in excluded_ids:
		del dataset[detection_id]
	return csv_path


# ROS Node
class VisionBridge(Node):
	"""Receive camera telemetry and send camera settings over UDP."""

	def __init__(self) -> None:
		super().__init__('vision_bridge')
		self.declare_parameter('mission_file', 'config/mission.yaml')

		# Options
		self.declare_parameter('enable_debug', False)
		self.declare_parameter('enable_points', False)

		# Declaring Network Parameters
		self.declare_parameter('listen_host', '0.0.0.0')
		self.declare_parameter('listen_port', 9000)
		self.declare_parameter('command_port', 9001)
		self.declare_parameter('target_ip', '')
		self.declare_parameter('hostname', '')
		self.declare_parameter('password', '')
		self.declare_parameter('ssh_package_name', '')

		# Declaring Dataset Storage Parameters
		self.declare_parameter('output_dir', '')
		self.declare_parameter('file_prefix', '')
		self.declare_parameter('start_exclusion_radius_m', 0.25)

		# Declaring ROS COmmunication Parameters
		self.declare_parameter('camera_data_topic', '')
		self.declare_parameter('camera_debug_topic', '')
		self.declare_parameter('camera_command_topic', '')
		self.declare_parameter('camera_point_topic', '')
		self.declare_parameter('slam_pose_topic', '')

		# Getting Mission Location Directory
		pkg_share = get_package_share_directory('ff_magpie_ros')
		rel_path = str(self.get_parameter('mission_file').value)
		mission_file_path = os.path.join(pkg_share, rel_path)
		with open(mission_file_path, 'r') as f:
			mission_file = yaml.full_load(f)
		location_dir = mission_file.get('location_dir')

		# Options
		self.debug_enabled  = bool(self.get_parameter('enable_debug').value)
		self.points_enabled = bool(self.get_parameter('enable_points').value)
		
		# Getting Network Parameters as properties
		self.listen_host	= str(self.get_parameter('listen_host').get_parameter_value().string_value)
		self.listen_port	= int(self.get_parameter('listen_port').get_parameter_value().integer_value)
		self.command_port	= int(self.get_parameter('command_port').get_parameter_value().integer_value)
		target_ip = str(self.get_parameter('target_ip').get_parameter_value().string_value)

		# Getting Dataset Storage Parameters as properties
		self.csv_output_dir  = Path(str(self.get_parameter('output_dir').value).replace("<LOCATION>", location_dir)).expanduser()
		self.csv_file_prefix = str(self.get_parameter('file_prefix').get_parameter_value().string_value)
		self.start_exclusion_radius_m = float(self.get_parameter('start_exclusion_radius_m').value)
		exclusion_radius_is_faulty: bool = not math.isfinite(self.start_exclusion_radius_m) or self.start_exclusion_radius_m < 0.0
		if exclusion_radius_is_faulty:	raise ValueError('start_exclusion_radius_m must be finite and non-negative')

		# Create directory if they're missing
		self.csv_output_dir.mkdir(parents=True, exist_ok=True)

		# Getting ROS COmmunication Parameters as strings
		camera_data_topic	 :str = str(self.get_parameter('camera_data_topic').get_parameter_value().string_value)
		camera_debug_topic	 :str = str(self.get_parameter('camera_debug_topic').get_parameter_value().string_value)
		camera_command_topic :str = str(self.get_parameter('camera_command_topic').get_parameter_value().string_value)
		camera_point_topic 	 :str = str(self.get_parameter('camera_point_topic').get_parameter_value().string_value)
		slam_pose_topic		 :str = str(self.get_parameter('slam_pose_topic').get_parameter_value().string_value)

		# Other properties
		self.camera_address: tuple[str, int] | None = ((target_ip, self.command_port) if target_ip else None)
		self.paused: bool = True
		self.stop_event = threading.Event()
		self.payload_lock = threading.Lock()
		self.pending_payloads: list[tuple[dict[str, Any], str, int]] = []
		self.dataset: dict[int, TrackedDetections] = {}
		self.robot_pose: tuple[float, float, float] | None = None
		self.robot_pose_frame: str | None = None
		self.capture_started = True
		self.run_start_position: tuple[float, float] | None = None

		# Storage Properties
		self.telemetry_packets_received = 0
		self.telemetry_packets_processed = 0
		self.detections_received = 0
		self.detections_stored = 0
		self.detections_skipped_without_pose = 0
		self.detections_rejected_invalid = 0
		self.detections_rejected_frame_mismatch = 0
		self.invalid_detection_packets = 0
		self.empty_detection_packets = 0

		# ROS Communication
		self.telemetry_publisher 		= self.create_publisher(String, camera_data_topic, 10)
		self.debug_detections_publisher = self.create_publisher(String, camera_debug_topic, 10)
		self.detection_point_publisher 	= self.create_publisher(PointStamped, camera_point_topic, 10)
		self.create_subscription(String, camera_command_topic, self.command_callback, 10)
		self.create_subscription(PoseWithCovarianceStamped, slam_pose_topic, self.pose_callback, 10,)
		self.publish_timer = self.create_timer(0.02, self.process_pending_telemetry)
		self.command_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

		# Thread for receiving high-speed UDP
		self.receive_thread = threading.Thread(
			target=self.receive_telemetry,
			name='ethernet-telemetry-receiver',
			daemon=True,
		)
		self.receive_thread.start()

		# Clean Logging
		self._last_warn_time: dict[str, float] = {}
		self._last_summary_time: float = time.monotonic()
		self._summary_interval_sec: float = 3.0
		self._last_logged_dataset_size: int = 0

		# Debug Display
		self.get_logger().info(f'Listening for telemetry on UDP {self.listen_host}:{self.listen_port}')
		if self.camera_address:
			self.get_logger().info(f'Command target set to {self.camera_address[0]}:{self.camera_address[1]}')

		# Commands
		self.get_logger().info( f"\n\n{YELLOW}Send command to MaixCAM 2:{RESET}\n" \
			f"{CYAN}ros2 topic pub --once /camera/command std_msgs/msg/String {YELLOW}<DATA>{RESET}\n" \
			f"{YELLOW}         <DATA> => \"{{data: \'command value\'}}\"{RESET}\n\n"
			
			f"{GREEN}         Avaliable Commands:{RESET}\n" \
			f"{GREEN}           - height{RESET}\n" \
			f"{GREEN}           - angle{RESET}\n" \
			f"{GREEN}           - target_ip{RESET}\n\n" \
			
			f"{GREEN}          Special Commands:{RESET}\n" \
			f"{GREEN}           - calibration {YELLOW}start | stop{RESET}\n" \
			f"{GREEN}           - streaming {YELLOW}start | stop{RESET}\n" \
			f"{GREEN}           - start{RESET}\n" \
			f"{GREEN}           - quit{RESET}\n" \
			f"{GREEN}           - stop{RESET}\n" \
			f"{GREEN}           - exit{RESET}\n"
		)


	def receive_telemetry(self) -> None:
		"""Receive UDP packets until the node shuts down."""
		receive_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
		try:
			receive_socket.bind((self.listen_host, self.listen_port))
		except OSError as error:
			receive_socket.close()
			self.get_logger().error(f'{RED}Cannot listen for telemetry on {self.listen_host}:{self.listen_port}: {error}{RESET}')
			return

		with receive_socket:
			receive_socket.settimeout(0.5)

			# While still active
			while not self.stop_event.is_set():

				# Getting Address
				try:
					data, address = receive_socket.recvfrom(65535)
				except TimeoutError:
					continue
				except OSError as error:
					if self.stop_event.is_set():
						break
					self.get_logger().error(f'Receive error: {error}')
					continue

				# Getting JSON payload
				try:
					payload = json.loads(data.decode('utf-8'))
				except (UnicodeDecodeError, json.JSONDecodeError) as error:
					self.get_logger().warning(f'Invalid telemetry from {address[0]}:{address[1]}: {error}')
					continue

				# Make sure payload is a dictionary instance
				if not isinstance(payload, dict):
					self.get_logger().warning(f'Invalid telemetry from {address[0]}:{address[1]}: expected a JSON object')
					continue

				# Make sure there's something on that IP address
				if self.camera_address is None:
					self.camera_address = (address[0], self.command_port)
					self.get_logger().info(f'Command target set from telemetry to {address[0]}:{self.command_port}')

				# Storing the previous JSON Payload in a memory-safe manner
				with self.payload_lock:
					self.pending_payloads.append((payload, address[0], address[1]))
					self.telemetry_packets_received += 1

	def pose_callback(self, message: PoseWithCovarianceStamped) -> None:
		"""Keep the latest SLAM pose and its fixed reference frame."""
		position = message.pose.pose.position
		orientation = message.pose.pose.orientation
		self.robot_pose = (
			position.x,
			position.y,
			quaternion_yaw(orientation.x, orientation.y, orientation.z, orientation.w),
		)
		self.robot_pose_frame = message.header.frame_id
		if self.capture_started and self.run_start_position is None:
			self.run_start_position = self.robot_pose[:2]

	def store_telemetry(self, payload: dict[str, Any]) -> int:
		"""Project detections into the SLAM frame and update per-ID aggregates."""
		
		# Make sure Pose is actually populated
		if self.robot_pose is None or not self.robot_pose_frame:
			self.get_logger().warning('Cannot store detections before receiving a framed /slam_toolbox/pose')
			return 0

		detections = payload.get('detections', [])
		if not isinstance(detections, list):
			self.get_logger().warning('Skipping telemetry packet: detections must be a list')
			return 0

		# For every detection in payload
		stored_count = 0
		for detection in detections:

			# Make sure detection is a dictionary
			if not isinstance(detection, dict):
				self.detections_rejected_invalid += 1
				self.get_logger().warning('Skipping telemetry detection that is not an object')
				continue

			try:
				# Get values
				detection_id	=   int(detection['id'])
				distance		= float(detection['distance_m'])
				angle_x			= float(detection['angle_x_deg'])
				angle_y			= float(detection['angle_y_deg'])
				confidence		= float(detection['confidence'])

				# Error Check
				value_is_not_finite: bool = not all(math.isfinite(value) for value in (distance, angle_x, angle_y, confidence))
				if value_is_not_finite:
					raise ValueError('detection values must be finite')
				if (distance < 0 or confidence < 0):
					raise ValueError('distance and confidence must be non-negative')
			except (KeyError, TypeError, ValueError) as error:
				self.detections_rejected_invalid += 1
				self._warn_throttled(
					'invalid_detection',
					f'Skipping invalid telemetry detection: {error}',
				)
				continue

			# Transform from base_link into the pose's fixed map/odom reference frame.
			x, y = detection_map_coordinates(distance, angle_x, angle_y, self.robot_pose)
			detection['x'] = x
			detection['y'] = y
			detection['frame_id'] = self.robot_pose_frame

			# Create new dateset entry if ID is unique
			stored = self.dataset.get(detection_id)
			if stored is None:
				first_seen = datetime.now(UTC)
				stored = TrackedDetections(
					id=detection_id,
					first_seen=first_seen,
					last_seen=first_seen,
					frame_id=self.robot_pose_frame,
				)
				self.dataset[detection_id] = stored
			else:
				# If position is no-longer relative to the same fixed-point
				if stored.frame_id != self.robot_pose_frame:
					self.detections_rejected_frame_mismatch += 1
					self._warn_throttled(
						'frame_mismatch',
						f'Skipping detection ID {detection_id}: pose frame changed '
						f'from {stored.frame_id} to {self.robot_pose_frame}',
					)
					continue
				stored.last_seen = datetime.now(UTC)

			stored_count += 1

			# Averaging Confidence
			stored._observation_count += 1
			stored._confidence_sum += confidence
			stored.conf_avg = stored._confidence_sum / stored._observation_count
			stored.conf_highest = max(stored.conf_highest, confidence)

			# Averaging coordinates weighted by confidence
			stored._weighted_x_sum += x * confidence
			stored._weighted_y_sum += y * confidence
			stored._coordinate_weight_sum += confidence
			if stored._coordinate_weight_sum > 0:
				stored.x = stored._weighted_x_sum / stored._coordinate_weight_sum
				stored.y = stored._weighted_y_sum / stored._coordinate_weight_sum
			else:
				stored.x = (stored.x * (stored._observation_count - 1) + x) / stored._observation_count
				stored.y = (stored.y * (stored._observation_count - 1) + y) / stored._observation_count

			# Send Points to RViZ
			if self.points_enabled:
				msg = PointStamped()
				msg.header.stamp = self.get_clock().now().to_msg()
				msg.header.frame_id = stored.frame_id
				msg.point.x = float(stored.x)
				msg.point.y = float(stored.y)
				msg.point.z = 0.0
				self.detection_point_publisher.publish(msg)

		return stored_count


	def process_pending_telemetry(self, publish: bool = True) -> None:
		"""Publish received packets from the ROS executor thread."""
		with self.payload_lock:
			pending = self.pending_payloads
			self.pending_payloads = []

		# Do nothing when paused of course
		if self.paused:
			return

		# For every payload in pending_payloads
		for payload, sender_ip, sender_port in pending:
			self.telemetry_packets_processed += 1
			detections = payload.get('detections', [])
			if not isinstance(detections, list):
				self.invalid_detection_packets += 1
				self.get_logger().warning(f'[{sender_ip}:{sender_port}] Invalid telemetry: detections must be a list')
				continue

			# If no detections
			if not detections: self.empty_detection_packets += 1
			self.detections_received += len(detections)

			# If no pose updates from /slam_toolbox/pose
			no_pose_received: bool = (self.robot_pose is None or not self.robot_pose_frame)
			if detections and no_pose_received:
				self.detections_skipped_without_pose += len(detections)
				self._warn_throttled(
					'no_pose',
					f'Skipping {len(detections)} detections from '
					f'[{sender_ip}:{sender_port}]: waiting for a framed '
					'/slam_toolbox/pose.',
				)
			elif detections:
				self.detections_stored += self.store_telemetry(payload)

			if publish:
				message = String()
				message.data = json.dumps(payload, separators=(',', ':'))
				self.telemetry_publisher.publish(message)

				# Debug Message published to /camera/debug_detections
				if self.debug_enabled:
					detections = payload.get('detections', [])
					if isinstance(detections, list) and detections:
						entries = []
						for det in detections:
							if isinstance(det, dict):
								det_id = det.get('id', '?')
								dist = det.get('distance_m', '?')
								entries.append(f"ID {det_id}: {dist}m")

						if entries:
							debug_message = String()
							debug_message.data = f"seq={payload.get('sequence', '?')} | " + ", ".join(entries)
							self.debug_detections_publisher.publish(debug_message)

			# self._log_periodic_summary()


	def command_callback(self, message: String) -> None:
		"""Update camera variables via commands received on the camera/command topic"""
		line = message.data.strip()
		parts = line.split(maxsplit=1)
		if not parts:
			return

		command = parts[0].lower()
		value = parts[1].strip() if len(parts) == 2 else ''

		# Execute command for changing targets
		if command == 'target':
			if not value:
				self.get_logger().warning('Usage: target <camera-ip>')
				return
			self.camera_address = (value, self.command_port)
			self.get_logger().info(f'Command target set to {value}:{self.command_port}')
			return

		# Execute command to restart and reset everything
		if command == 'start':
			self.dataset.clear()
			self.run_start_position = (self.robot_pose[:2] if self.robot_pose is not None else None)
			self.capture_started = True
			self._last_logged_dataset_size = 0
			self.detections_received = 0
			self.detections_stored = 0
			self.detections_skipped_without_pose = 0
			self.detections_rejected_invalid = 0
			self.detections_rejected_frame_mismatch = 0
			self.invalid_detection_packets = 0
			self.empty_detection_packets = 0
			self.paused = False
			self.get_logger().info('New run started; telemetry capture active.')
			return

		# Execute command for exiting
		if command in ('stop', 'quit', 'exit'):
			self.paused = True
			self.capture_started = False
			self.get_logger().info('Telemetry paused; saving run to CSV.')
			try:
				self._save_current_dataset()
			except (OSError, ValueError, csv.Error) as error:
				self.get_logger().error(f'Failed to save run CSV: {error}')
			return
		
		# Log warning and safely return if no camera ip address
		if self.camera_address is None:
			self._warn_throttled(
				'no_target',
				'Set a target first with: target <camera-ip>',
			)
			return

		# Turn Line into proper UDP Payload
		payload = parse_command(line)
		if payload is None:
			self._warn_throttled(
				'bad_command',
				'Unknown or invalid command. Usage: height <meters>, angle <degrees>, calibration <on|off|start>, or streaming <on|off|start>',
			)
			return

		# Send commands to MaixCAM2 through UDP
		try:
			self.command_socket.sendto(json.dumps(payload, separators=(',', ':')).encode('utf-8'),self.camera_address,)
			self.get_logger().info(f'Sent {payload} to {self.camera_address[0]}:{self.camera_address[1]}')
		except OSError as error:
			self.get_logger().error(f'Send error: {error}')

	def close(self) -> None:
		"""Stop the UDP receiver and close sockets on process exit."""
		self.stop_event.set()
		self.receive_thread.join(timeout=1.0)
		if self.receive_thread.is_alive():
			self.get_logger().warning('Telemetry receiver thread did not exit within timeout.')
		try:
			self.command_socket.close()
		except OSError:
			pass

	# Functions for clean Logging
	def _warn_throttled(self, key: str, msg: str, interval_sec: float = 3.0) -> None:
		now = time.monotonic()
		if now - self._last_warn_time.get(key, 0.0) >= interval_sec:
			self._last_warn_time[key] = now
			self.get_logger().warning(msg)

	def _log_periodic_summary(self, force: bool = False) -> None:
		now = time.monotonic()
		if not force and (now - self._last_summary_time) < self._summary_interval_sec:
			return
		self._last_summary_time = now

		new_ids = len(self.dataset) - self._last_logged_dataset_size
		self._last_logged_dataset_size = len(self.dataset)
		capture_tag = f'{GREEN}[CAPTURED +{new_ids} IDs]{RESET}' if new_ids > 0 else f'{YELLOW}[NO NEW IDS]{RESET}'

		self.get_logger().info(
			f'{capture_tag} '
			f'pkts={self.telemetry_packets_processed}/{self.telemetry_packets_received} '
			f'det_in={self.detections_received} '
			f'stored={self.detections_stored} '
			f'unique_ids={len(self.dataset)} '
			f'drops=(no_pose:{self.detections_skipped_without_pose}, '
			f'invalid:{self.detections_rejected_invalid}, '
			f'frame_mm:{self.detections_rejected_frame_mismatch})'
		)

	def _save_current_dataset(self) -> Path | None:
		"""Save tracked detections to CSV if storage parameters are configured."""
		# if not self.csv_output_dir.strip() or not self.csv_file_prefix.strip():
		# 	self.get_logger().warning(
		# 		'Skipping CSV save: output_dir or file_prefix parameter is empty.'
		# 	)
		# 	return None

		if self.dataset:
			self.get_logger().info(
				f'Saving {len(self.dataset)} tracked detection IDs '
				f'from {self.detections_stored} observations '
				f'({self.telemetry_packets_received} valid telemetry '
				'packets received).'
			)
		else:
			self.get_logger().warning(
				'The tracking dataset is empty, so the CSV will have '
				'only its header. '
				f'Valid telemetry packets received: '
				f'{self.telemetry_packets_received}; packets '
				f'processed: {self.telemetry_packets_processed}; '
				f'detections received: {self.detections_received}; '
				f'accepted for tracking: {self.detections_stored}; '
				f'skipped without /slam_toolbox/pose: '
				f'{self.detections_skipped_without_pose}; invalid '
				f'detections: {self.detections_rejected_invalid}; '
				f'frame mismatches: '
				f'{self.detections_rejected_frame_mismatch}; malformed '
				f'detection packets: {self.invalid_detection_packets}; '
				f'packets with no detections: '
				f'{self.empty_detection_packets}. See preceding '
				'warnings for per-detection validation details.'
			)

		csv_path = save_tracked_detections(
			self.dataset,
			self.csv_output_dir,
			self.csv_file_prefix,
			self.run_start_position,
			self.start_exclusion_radius_m,
		)
		self.get_logger().info(f'Saved {len(self.dataset)} tracked detection IDs to {csv_path}')
		return csv_path


def main(args: list[str] | None = None) -> None:
	rclpy.init(args=args)
	node = VisionBridge()
	try:
		rclpy.spin(node)
	except KeyboardInterrupt:
		pass
	finally:
		node.close()
		node.destroy_node()
		if rclpy.ok():
			rclpy.shutdown()


if __name__ == '__main__':
	main()
