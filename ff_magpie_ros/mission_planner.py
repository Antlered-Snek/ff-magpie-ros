import math
import numpy as np
import yaml
import cv2
from pathlib import Path
from dataclasses import dataclass
from scipy.ndimage import binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from rclpy.node import Node




# Functions and Dataclasses
@dataclass(frozen=True)
class FieldView:
	row: int
	col: int
	theta_rad: float
	visible_flat_idx: np.ndarray


# Travel Weights
def load_slam_grid(slam_map_path: Path) -> np.ndarray:
	"""
	Function that returns a SLAM grid from .pgm and .yaml pair 
	Grid values: -1 unknown, 0 free, 100 occupied
	"""

	with open(slam_map_path, 'r') as f:
		meta = yaml.safe_load(f)
	img = cv2.imread(meta['image'], cv2.IMREAD_UNCHANGED)
	
	# Normalize pixel brightness to [0, 1] where darker pixels mean higher occupancy
	occ_prob = (255.0 - np.flipud(img).astype(np.float32)) / 255.0
	if meta.get('negate', 0):	occ_prob = 1.0 - occ_prob

	grid = np.full(occ_prob.shape, -1, dtype=np.int8)
	grid[occ_prob > meta['occupied_thresh']] = 100
	grid[occ_prob < meta['free_thresh']    ] = 0
	return grid


def build_free_mask(slam_grid: np.ndarray, resolution_m: float, rover_radius_m: float, obstacle_threshold: int = 50, treat_unknown_as_blocked: bool = True) -> np.ndarray:
	"""
	Return a 2D boolean grid mask
	True means the rover can safely occupy the cell
	"""
	
	is_occupied: bool = (slam_grid >= obstacle_threshold)
	is_unknown:  bool = (slam_grid < 0)
	if treat_unknown_as_blocked:	raw_blocked_mask: bool = (is_occupied | is_unknown)
	else:							raw_blocked_mask: bool = (is_occupied)

	# Check if rover has a radius of 0 within the grid resoultion
	inflation_radius_cells = max(0, int(math.ceil(rover_radius_m / resolution_m)))
	if inflation_radius_cells == 0:	return ~raw_blocked_mask

	# Circular structuring element so corners aren't over-inflated like a square box
	row_grid, col_grid = np.ogrid[
		-inflation_radius_cells : inflation_radius_cells + 1,
		-inflation_radius_cells : inflation_radius_cells + 1,
	]
	dilation_kernel = (row_grid * row_grid + col_grid * col_grid) <= (
		inflation_radius_cells * inflation_radius_cells
	)
	inflated_blocked_mask = binary_dilation(raw_blocked_mask, structure=dilation_kernel)

	return ~inflated_blocked_mask


def build_travel_graph(free_mask: np.ndarray, map_resolution_m: float, allow_diagonal: bool = True) -> tuple[csr_matrix, dict[tuple[int, int], int]]:
	"""Build a sparse undirected graph over free cells weighted by travel distance in meters."""
	grid_height, grid_width = free_mask.shape
	free_coords = np.argwhere(free_mask)
	num_nodes = free_coords.shape[0]

	# Map (row, col) -> compact node index (0 .. num_nodes - 1)
	node_id_grid = np.full((grid_height, grid_width), -1, dtype=np.int32)
	node_id_grid[free_mask] = np.arange(num_nodes, dtype=np.int32)

	cell_to_node: dict[tuple[int, int], int] = {
		(int(row), int(col)): node_idx
		for node_idx, (row, col) in enumerate(free_coords)
	}

	# Only list half the directions because we add symmetric (u -> v) and (v -> u) edges
	if allow_diagonal:
		neighbor_steps = (
			(0, 1, map_resolution_m),
			(1, 0, map_resolution_m),
			(1, 1, map_resolution_m * math.sqrt(2.0)),
			(1, -1, map_resolution_m * math.sqrt(2.0)),
		)
	else:
		neighbor_steps = (
			(0, 1, map_resolution_m),
			(1, 0, map_resolution_m),
		)

	source_nodes_list: list[np.ndarray] = []
	target_nodes_list: list[np.ndarray] = []
	edge_weights_list: list[np.ndarray] = []

	for row_step, col_step, step_cost_m in neighbor_steps:
		src_row_start = max(0, -row_step)
		src_row_end = min(grid_height, grid_height - row_step)
		src_col_start = max(0, -col_step)
		src_col_end = min(grid_width, grid_width - col_step)

		dst_row_start = src_row_start + row_step
		dst_row_end = src_row_end + row_step
		dst_col_start = src_col_start + col_step
		dst_col_end = src_col_end + col_step

		source_slice = node_id_grid[src_row_start:src_row_end, src_col_start:src_col_end]
		target_slice = node_id_grid[dst_row_start:dst_row_end, dst_col_start:dst_col_end]

		both_free = (source_slice >= 0) & (target_slice >= 0)
		if not bool(np.any(both_free)):
			continue

		valid_sources = source_slice[both_free]
		valid_targets = target_slice[both_free]
		weights = np.full(valid_sources.shape, step_cost_m, dtype=np.float32)

		source_nodes_list.append(valid_sources)
		target_nodes_list.append(valid_targets)
		edge_weights_list.append(weights)

		# Reverse edge for undirected symmetry
		source_nodes_list.append(valid_targets)
		target_nodes_list.append(valid_sources)
		edge_weights_list.append(weights)

	if len(source_nodes_list) == 0:
		empty_graph = csr_matrix((num_nodes, num_nodes), dtype=np.float32)
		return empty_graph, cell_to_node

	all_sources = np.concatenate(source_nodes_list)
	all_targets = np.concatenate(target_nodes_list)
	all_weights = np.concatenate(edge_weights_list)

	travel_graph = csr_matrix(
		(all_weights, (all_sources, all_targets)),
		shape=(num_nodes, num_nodes),
		dtype=np.float32,
	)
	return travel_graph, cell_to_node


def compute_pairwise_travel_costs(travel_graph: csr_matrix, cell_to_node: dict[tuple[int, int], int], stop_cells_rc: list[tuple[int, int]]) -> np.ndarray:
	"""Return an (N, N) float matrix of shortest-path distances in meters between stop cells."""
	stop_node_indices = np.asarray(
		[cell_to_node[cell_rc] for cell_rc in stop_cells_rc],
		dtype=np.int32,
	)

	if stop_node_indices.size == 0:
		return np.empty((0, 0), dtype=np.float64)

	distances_from_stops = dijkstra(
		csgraph=travel_graph,
		directed=False,
		indices=stop_node_indices,
	)
	pairwise_costs = distances_from_stops[:, stop_node_indices]
	return pairwise_costs


def build_roi_mask( grid_height: int, grid_width: int, map_resolution_m: float, origin_x_m: float, origin_y_m: float, 
                   roi_bounds_m: tuple[float, float, float, float] | None,) -> np.ndarray:
    """
	Return a 2D boolean ROI mask
	roi_bound_m = None if the entire map is eligible
	"""
    if roi_bounds_m is None:	return np.ones((grid_height, grid_width), dtype=bool)

    min_x_m, max_x_m, min_y_m, max_y_m = roi_bounds_m
    col_indices = np.arange(grid_width, dtype=np.float64)
    row_indices = np.arange(grid_height, dtype=np.float64)

    cell_centers_x_m = origin_x_m + (col_indices + 0.5) * map_resolution_m
    cell_centers_y_m = origin_y_m + (row_indices + 0.5) * map_resolution_m

    inside_x = (cell_centers_x_m >= min_x_m) & (cell_centers_x_m <= max_x_m)
    inside_y = (cell_centers_y_m >= min_y_m) & (cell_centers_y_m <= max_y_m)

    return np.outer(inside_y, inside_x)


# def apply_roi_to_reward(density_grid: np.ndarray, roi_mask: np.ndarray, require_positive_roi_coverage: bool = True) -> np.ndarray:
#     """Zero out coverage reward outside the ROI while preserving map layout."""
#     masked_density = np.where(roi_mask, density_grid, 0.0)
#     reward_flat = masked_density.ravel()
#     if require_positive_roi_coverage and not bool(np.any(reward_flat > 0.0)):
#         return np.zeros_like(reward_flat)
#     return reward_flat


# Observation Weights
def sample_vantage_cells(free_mask: np.ndarray, roi_mask: np.ndarray, stride: int) -> list[tuple[int, int]]:
	"""Function that returns Vantage Cells (cells that are allowed to be travelled through)"""
	# grid_rc		= np.argwhere(free_mask[::stride, ::stride]) * stride
	grid_rc		= np.argwhere(free_mask[::stride, ::stride] & roi_mask[::stride, ::stride]) * stride
	vantage_rc	= [(int(r), int(c)) for r, c in grid_rc]
	return vantage_rc

def wrap_angle_rad(angle: float) -> float:
	return (angle + math.pi) % (2.0 * math.pi) - math.pi

def precompute_fov_cone_offsets(heading_rad: float, resolution_m: float, range_min_m: float, range_max_m: float, fov_rad: float) -> tuple[np.ndarray, np.ndarray]:
	"""Return 1D relative (row_offsets, col_offsets) for every cell inside one FOV cone"""
	half_fov_rad = 0.5 * fov_rad
	max_cell_radius = int(math.ceil(range_max_m / resolution_m))

	row_offsets_list: list[int] = []
	col_offsets_list: list[int] = []

	for row_offset in range(-max_cell_radius, max_cell_radius + 1):
		delta_y_m = row_offset * resolution_m

		for col_offset in range(-max_cell_radius, max_cell_radius + 1):
			if row_offset == 0 and col_offset == 0:	continue

			# A cell at offset (row_offset, col_offset) is a right triangle from the origin, so math.hypot(delta_x_m, delta_y_m) gives its straight-line radius
			delta_x_m = col_offset * resolution_m
			distance_m = math.hypot(delta_x_m, delta_y_m)
			if distance_m < range_min_m or distance_m > range_max_m:	continue
			
			cell_bearing_rad = math.atan2(delta_y_m, delta_x_m)
			angle_error_rad = abs(wrap_angle_rad(cell_bearing_rad - heading_rad))

			if angle_error_rad <= half_fov_rad:
				row_offsets_list.append(row_offset)
				col_offsets_list.append(col_offset)

	return (np.asarray(row_offsets_list, dtype=np.int32), np.asarray(col_offsets_list, dtype=np.int32))


def raycast_for_flat_idx(
	origin_row: int,
	origin_col: int,
	slam_grid: np.ndarray,
	cone_row_offsets: np.ndarray,   # precomputed 1D int array for this heading
	cone_col_offsets: np.ndarray,   # precomputed 1D int array for this heading
	obstacle_threshold: int = 50,
	num_ray_samples: int = 32,
) -> np.ndarray:
	grid_height, grid_width = slam_grid.shape
	target_rows = origin_row + cone_row_offsets
	target_cols = origin_col + cone_col_offsets

	# Drop target cells that fall outside the map boundaries
	inside_map = (
		(target_rows >= 0)
		& (target_rows < grid_height)
		& (target_cols >= 0)
		& (target_cols < grid_width)
	)
	target_rows = target_rows[inside_map]
	target_cols = target_cols[inside_map]

	if target_rows.size == 0: return np.empty(0, dtype=np.int64)

	# Shape: (num_targets, num_samples) — sample every ray in parallel, skipping origin
	ray_fractions = np.linspace(0.0, 1.0, num_ray_samples, endpoint=False)[1:]
	sample_rows = np.rint(origin_row + (target_rows[:, None] - origin_row) * ray_fractions[None, :]).astype(np.int32)
	sample_cols = np.rint(origin_col + (target_cols[:, None] - origin_col) * ray_fractions[None, :]).astype(np.int32)

	is_blocked = (slam_grid[sample_rows, sample_cols] >= obstacle_threshold).any(axis=1)
	is_visible = ~is_blocked

	visible_rows = target_rows[is_visible]
	visible_cols = target_cols[is_visible]
	return (visible_rows * grid_width + visible_cols).astype(np.int64)


def get_valid_views(free_mask: np.ndarray, roi_mask: np.ndarray, stride: int, slam_grid: np.ndarray, cone_offsets: dict[int, tuple[np.ndarray, np.ndarray]], headings_deg: tuple[int, ...]) -> list[FieldView]: 
	"""Function that returns a list of valid FieldViews that the rover can visit"""

	views: list[FieldView] = []
	free_mask_flat = free_mask.ravel()
	vantage_rc = sample_vantage_cells(free_mask, roi_mask, stride)
	def _free_cell_exists(vis_idx: np.ndarray) -> bool: 	return bool(np.any(free_mask_flat[vis_idx]))

	for r, c in vantage_rc:
		for theta in headings_deg:
			cone_r, cone_c = cone_offsets[theta]
			vis_idx = raycast_for_flat_idx(r, c, slam_grid, cone_r, cone_c)
			if vis_idx.size > 0 and _free_cell_exists(vis_idx):		views.append(FieldView(r, c, theta, vis_idx))
	return views



# ROS Node
class MissionPlanner(Node):
	"""Receive camera telemetry and send camera settings over UDP."""

	def __init__(self) -> None:
		super().__init__('mission_planner')
		self.declare_parameter('mission_file', 'config/mission.yaml')

		# # Declaring Network Parameters
		# self.declare_parameter('listen_host', '0.0.0.0')
		# self.declare_parameter('listen_port', 9000)
		# self.declare_parameter('command_port', 9001)
		# self.declare_parameter('target_ip', '')
		# self.declare_parameter('hostname', '')
		# self.declare_parameter('password', '')
		# self.declare_parameter('ssh_package_name', '')

		# # Declaring Dataset Storage Parameters
		# self.declare_parameter('output_dir', '')
		# self.declare_parameter('file_prefix', '')

		# # Declaring ROS COmmunication Parameters
		# self.declare_parameter('camera_data_topic', '')
		# self.declare_parameter('camera_debug_topic', '')
		# self.declare_parameter('camera_command_topic', '')
		# self.declare_parameter('slam_pose_topic', '')

		# # Getting Mission Location Directory
		# pkg_share = get_package_share_directory('ff_magpie_ros')
		# rel_path = str(self.get_parameter('mission_file').value)
		# mission_file_path = os.path.join(pkg_share, rel_path)
		# with open(mission_file_path, 'r') as f:
		# 	mission_file = yaml.full_load(f)
		# location_dir = mission_file.get('location_dir')
		
		# # Getting Network Parameters as properties
		# self.listen_host	= str(self.get_parameter('listen_host').get_parameter_value().string_value)
		# self.listen_port	= int(self.get_parameter('listen_port').get_parameter_value().integer_value)
		# self.command_port	= int(self.get_parameter('command_port').get_parameter_value().integer_value)
		# target_ip = str(self.get_parameter('target_ip').get_parameter_value().string_value)

		# # Getting Dataset Storage Parameters as properties
		# self.csv_output_dir  = Path(str(self.get_parameter('output_dir').value).replace("<LOCATION>", location_dir)).expanduser()
		# self.csv_file_prefix = str(self.get_parameter('file_prefix').get_parameter_value().string_value)

		# # Create directory if they're missing
		# self.csv_output_dir.mkdir(parents=True, exist_ok=True)

		# # Getting ROS COmmunication Parameters as strings
		# # camera_data_topic 	 :str = str(self.get_parameter('camera_data_topic').get_parameter_value().string_value)
		# camera_debug_topic	 :str = str(self.get_parameter('camera_debug_topic').get_parameter_value().string_value)
		# camera_command_topic :str = str(self.get_parameter('camera_command_topic').get_parameter_value().string_value)
		# slam_pose_topic		 :str = str(self.get_parameter('slam_pose_topic').get_parameter_value().string_value)

		# # Other properties
		# self.camera_address: tuple[str, int] | None = ((target_ip, self.command_port) if target_ip else None)
		# self.paused: bool = False
		# self.stop_event = threading.Event()
		# self.payload_lock = threading.Lock()
		# self.pending_payloads: list[tuple[dict[str, Any], str, int]] = []
		# self.dataset: dict[int, TrackedDetections] = {}
		# self.robot_pose: tuple[float, float, float] | None = None
		# self.robot_pose_frame: str | None = None

		# # Storage Properties
		# self.telemetry_packets_received = 0
		# self.telemetry_packets_processed = 0
		# self.detections_received = 0
		# self.detections_stored = 0
		# self.detections_skipped_without_pose = 0
		# self.detections_rejected_invalid = 0
		# self.detections_rejected_frame_mismatch = 0
		# self.invalid_detection_packets = 0
		# self.empty_detection_packets = 0

		# # ROS Communication
		# # self.telemetry_publisher = self.create_publisher(String, camera_data_topic, 10)
		# self.debug_detections_publisher = self.create_publisher(String, camera_debug_topic, 10)
		# self.command_subscription = self.create_subscription(String, camera_command_topic, self.command_callback, 10)
		# self.pose_subscription = self.create_subscription(PoseWithCovarianceStamped, slam_pose_topic, self.pose_callback, 10,)
		# self.publish_timer = self.create_timer(0.02, self.process_pending_telemetry)
		# self.command_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

		# # Thread for receiving high-speed UDP
		# self.receive_thread = threading.Thread(
		# 	target=self.receive_telemetry,
		# 	name='ethernet-telemetry-receiver',
		# 	daemon=True,
		# )
		# self.receive_thread.start()

		# # Clean Logging
		# self._last_warn_time: dict[str, float] = {}
		# self._last_summary_time: float = time.monotonic()
		# self._summary_interval_sec: float = 3.0
		# self._last_logged_dataset_size: int = 0

		# # Debug Display
		# self.get_logger().info(f'Listening for telemetry on UDP {self.listen_host}:{self.listen_port}')
		# if self.camera_address:
		# 	self.get_logger().info(f'Command target set to {self.camera_address[0]}:{self.camera_address[1]}')

		# # Commands
		# self.get_logger().info( f"\n\n{YELLOW}Send command to MaixCAM 2:{RESET}\n" \
		# 	f"{CYAN}ros2 topic pub --once /camera/command std_msgs/msg/String {YELLOW}<DATA>{RESET}\n" \
		# 	f"{YELLOW}         <DATA> => \"{{data: \'command value\'}}\"{RESET}\n\n"
			
		# 	f"{GREEN}         Avaliable Commands:{RESET}\n" \
		# 	f"{GREEN}           - height{RESET}\n" \
		# 	f"{GREEN}           - angle{RESET}\n" \
		# 	f"{GREEN}           - target_ip{RESET}\n\n" \
			
		# 	f"{GREEN}          Special Commands:{RESET}\n" \
		# 	f"{GREEN}           - calibration {YELLOW}start | stop{RESET}\n" \
		# 	f"{GREEN}           - streaming {YELLOW}start | stop{RESET}\n" \
		# 	f"{GREEN}           - start{RESET}\n" \
		# 	f"{GREEN}           - quit{RESET}\n" \
		# 	f"{GREEN}           - stop{RESET}\n" \
		# 	f"{GREEN}           - exit{RESET}\n"
		# )

		# Placeholder
		self.resolution_m
		self.range_min
		self.range_max
		self.fov

		# Precompute cone offsets
		self.heading_deg: tuple[int, ...] = (0, 45, 90, 135, 180, 225, 270, 315)
		self.cone_offsets: dict[int, tuple[np.ndarray, np.ndarray]] = {
			precompute_fov_cone_offsets(math.radians(deg), self.resolution, self.range_min, self.range_max, self.fov_rad)
			for deg in self.heading_deg
		}



		
def main() -> None:
	
	
	pass