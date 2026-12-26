import math
import numpy as np
import yaml
import cv2
from pathlib import Path
from dataclasses import dataclass
from scipy.ndimage import binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import rclpy
from ament_index_python.packages import get_package_share_directory
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Path as NavPath
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String




# Functions and Dataclasses
@dataclass(frozen=True)
class FieldView:
	row: int
	col: int
	heading_deg: int
	visible_flat_indices: np.ndarray

@dataclass
class CoverageWaypoint:
    row: int
    col: int
    heading_deg: int
    world_x_m: float
    world_y_m: float
    yaw_rad: float
    marginal_gain: float


# Travel Weights
def get_latest_map_path(map_path: Path, slam_map_name: str) -> Path | None:
	candidates = list(map_path.glob(f"{slam_map_name}_*.yaml"))
	if not candidates:	return None
	return max(candidates, key=lambda path: path.stem)


def load_slam_grid(slam_map_path: Path) -> np.ndarray:
	"""
	Function that returns a SLAM grid from .pgm and .yaml pair 
	Grid values: -1 unknown, 0 free, 100 occupied
	"""

	with open(slam_map_path, 'r') as f:
		meta = yaml.safe_load(f)
	image_path = Path(meta['image'])
	if not image_path.is_absolute():
		image_path = slam_map_path.parent / image_path
	img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
	if img is None:
		raise FileNotFoundError(f"SLAM map image not found: {image_path}")
	
	# Normalize pixel brightness to [0, 1] where darker pixels mean higher occupancy
	occ_prob = (255.0 - np.flipud(img).astype(np.float32)) / 255.0
	if meta.get('negate', 0):	occ_prob = 1.0 - occ_prob

	grid = np.full(occ_prob.shape, -1, dtype=np.int8)
	grid[occ_prob > meta['occupied_thresh']] = 100
	grid[occ_prob < meta['free_thresh']    ] = 0
	return grid


def load_slam_map_metadata(slam_map_path: Path) -> dict:
	"""Load the YAML metadata for a SLAM map."""
	with open(slam_map_path, 'r') as f:
		meta = yaml.safe_load(f)
	if not isinstance(meta, dict):
		raise ValueError(f"Invalid SLAM map metadata: {slam_map_path}")
	return meta


def load_density_map(
	density_dir: Path | str | None	= None,
	density_map_name: 	str | None	= None,
	density_map_path: 	str | None	= None,
) -> tuple[str, np.ndarray, float, float, float]:
	"""Load an NPZ density map using a density directory and map name."""

	using_path: bool = (density_dir is None) and (density_map_name is None) and not (density_map_path is None)
	if using_path:
		density_path = Path(density_map_path).expanduser()
		if not density_path.is_absolute():
			density_path = density_path.resolve()
	else:
		density_dir = Path(density_dir).expanduser()
		density_map_name = density_map_name.strip()
		candidates = list(density_dir.glob(f'{density_map_name}_*.npz'))
		if not candidates:
			raise FileNotFoundError(
				f'No density map named {density_map_name!r} found in {density_dir}'
			)
		density_path = max(candidates, key=lambda path: path.stem)

	# Load Density Map
	with np.load(density_path) as density_file:
		for key in ('density', 'origin_x', 'origin_y', 'resolution'):
			if key not in density_file:
				raise ValueError(f'Density map {density_path} is missing {key!r}')
		density_grid = np.asarray(density_file['density'], dtype=np.float64)
		origin_x_m = float(density_file['origin_x'].item())
		origin_y_m = float(density_file['origin_y'].item())
		resolution_m = float(density_file['resolution'].item())

	if (
		density_grid.ndim != 2
		or density_grid.size == 0
		or not np.all(np.isfinite(density_grid))
		or not all(math.isfinite(value) for value in (origin_x_m, origin_y_m, resolution_m))
		or resolution_m <= 0.0
	):
		raise ValueError(f'Density map has invalid data or geometry: {density_path}')
	return (
		str(density_path.resolve()),
		density_grid,
		origin_x_m,
		origin_y_m,
		resolution_m,
	)


def align_reward_grid(
	reward_grid: np.ndarray,
	reward_resolution_m: float,
	reward_origin_x_m: float,
	reward_origin_y_m: float,
	target_height: int,
	target_width: int,
	target_resolution_m: float,
	target_origin_x_m: float,
	target_origin_y_m: float,
) -> np.ndarray:
	"""Resample a reward grid into the target SLAM grid by nearest world position."""
	aligned = np.zeros((target_height, target_width), dtype=np.float64)
	if reward_grid.size == 0 or reward_resolution_m <= 0.0 or target_resolution_m <= 0.0:
		return aligned

	reward_height, reward_width = reward_grid.shape
	for row in range(target_height):
		world_y_m = target_origin_y_m + (row + 0.5) * target_resolution_m
		source_row = int(math.floor((world_y_m - reward_origin_y_m) / reward_resolution_m))
		if source_row < 0 or source_row >= reward_height:
			continue

		for col in range(target_width):
			world_x_m = target_origin_x_m + (col + 0.5) * target_resolution_m
			source_col = int(math.floor((world_x_m - reward_origin_x_m) / reward_resolution_m))
			if 0 <= source_col < reward_width:
				aligned[row, col] = reward_grid[source_row, source_col]

	return aligned


def build_free_mask(slam_grid: np.ndarray, resolution_m: float, rover_radius_m: float, obstacle_threshold: int = 50, treat_unknown_as_blocked: bool = True) -> np.ndarray:
	"""
	Return a 2D boolean grid mask
	True means the rover can safely occupy the cell
	"""
	
	is_occupied: np.ndarray = (slam_grid >= obstacle_threshold)
	is_unknown:  np.ndarray = (slam_grid < 0)
	if treat_unknown_as_blocked:	raw_blocked_mask: np.ndarray = (is_occupied | is_unknown)
	else:							raw_blocked_mask: np.ndarray = (is_occupied)

	# Check if rover has a radius of 0 within the grid resoultion
	inflation_radius_cells = max(0, int(math.ceil(rover_radius_m / resolution_m)))
	if inflation_radius_cells == 0:	return np.logical_not(raw_blocked_mask)

	# Circular structuring element so corners aren't over-inflated like a square box
	row_grid, col_grid = np.ogrid[
		-inflation_radius_cells : inflation_radius_cells + 1,
		-inflation_radius_cells : inflation_radius_cells + 1,
	]
	dilation_kernel = (row_grid * row_grid + col_grid * col_grid) <= (
		inflation_radius_cells * inflation_radius_cells
	)
	inflated_blocked_mask = binary_dilation(raw_blocked_mask, structure=dilation_kernel)

	return np.logical_not(inflated_blocked_mask)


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
		if row_step != 0 and col_step != 0:
			horizontal_mid = node_id_grid[
				src_row_start:src_row_end,
				dst_col_start:dst_col_end,
			]
			vertical_mid = node_id_grid[
				dst_row_start:dst_row_end,
				src_col_start:src_col_end,
			]
			both_free &= (horizontal_mid >= 0) & (vertical_mid >= 0)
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


def build_roi_mask(grid_height: int, grid_width: int, map_resolution_m: float, origin_x_m: float, origin_y_m: float,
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
	if stride <= 0:
		raise ValueError("stride must be greater than zero.")

	grid_rc = np.argwhere(
		free_mask[::stride, ::stride]
		& roi_mask[::stride, ::stride]
	)
	grid_rc *= stride
	vantage_rc = [(int(r), int(c)) for r, c in grid_rc]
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

	is_blocked = (
		(slam_grid[sample_rows, sample_cols] >= obstacle_threshold)
		| (slam_grid[sample_rows, sample_cols] < 0)
	).any(axis=1)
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
			if vis_idx.size > 0 and _free_cell_exists(vis_idx):
				views.append(FieldView(r, c, theta, vis_idx))
	return views


# Plan Sequence
def select_views_greedy(candidate_views: list[FieldView], reward_flat: np.ndarray, max_waypoints: int, min_marginal_gain: float = 1e-6) -> list[FieldView]:
    """Select views by highest uncovered reward inside the ROI until budget or gain limit."""
    if max_waypoints <= 0 or len(candidate_views) == 0:
        return []

    remaining_reward = reward_flat.astype(np.float64, copy=True)
    selected_views: list[FieldView] = []
    used_view_flags = [False] * len(candidate_views)

    for _ in range(max_waypoints):
        best_view_index = -1
        best_gain = 0.0

        for view_index, view in enumerate(candidate_views):
            if used_view_flags[view_index]:
                continue

            visible_indices = view.visible_flat_indices
            if visible_indices.size == 0:
                continue

            view_gain = float(np.sum(remaining_reward[visible_indices]))
            if view_gain > best_gain:
                best_gain = view_gain
                best_view_index = view_index

        has_meaningful_gain = best_view_index >= 0 and best_gain >= min_marginal_gain
        if not has_meaningful_gain:
            break

        chosen_view = candidate_views[best_view_index]
        selected_views.append(chosen_view)
        used_view_flags[best_view_index] = True
        remaining_reward[chosen_view.visible_flat_indices] = 0.0

    return selected_views


def compute_pairwise_travel_matrix(travel_graph: csr_matrix, cell_to_node: dict[tuple[int, int], int], stop_cells_rc: list[tuple[int, int]]) -> np.ndarray:
    """Compute shortest-path travel distances in meters between selected stop cells."""
    num_stops = len(stop_cells_rc)
    if num_stops == 0:
        return np.empty((0, 0), dtype=np.float64)

    stop_node_ids = np.asarray(
        [cell_to_node[cell_rc] for cell_rc in stop_cells_rc],
        dtype=np.int32,
    )
    distances_from_stops = dijkstra(csgraph=travel_graph, directed=False, indices=stop_node_ids)
    return distances_from_stops[:, stop_node_ids]


def order_views_nearest_neighbor(selected_views: list[FieldView], travel_graph: csr_matrix, cell_to_node: dict[tuple[int, int], int],
                                 start_cell_rc: tuple[int, int] | None = None) -> list[FieldView]:
    """Order selected views using nearest-neighbor routing over the Dijkstra cost matrix."""
    num_views = len(selected_views)
    if num_views <= 1:
        return list(selected_views)

    stop_cells_rc = [(view.row, view.col) for view in selected_views]
    pairwise_costs = compute_pairwise_travel_matrix(
        travel_graph=travel_graph,
        cell_to_node=cell_to_node,
        stop_cells_rc=stop_cells_rc,
    )

    visited = [False] * num_views
    ordered_indices: list[int] = []

    if start_cell_rc is not None and start_cell_rc in cell_to_node:
        start_node_id = cell_to_node[start_cell_rc]
        start_node_array = np.asarray([start_node_id], dtype=np.int32)
        stop_node_ids = np.asarray(
            [cell_to_node[cell_rc] for cell_rc in stop_cells_rc],
            dtype=np.int32,
        )
        distances_from_start = dijkstra(
            csgraph=travel_graph,
            directed=False,
            indices=start_node_array,
        )[0, stop_node_ids]

        reachable_mask = np.isfinite(distances_from_start)
        if bool(np.any(reachable_mask)):
            current_index = int(np.where(reachable_mask, distances_from_start, np.inf).argmin())
        else:
            current_index = 0
    else:
        current_index = 0

    ordered_indices.append(current_index)
    visited[current_index] = True

    while len(ordered_indices) < num_views:
        row_costs = pairwise_costs[current_index].copy()
        for idx, was_visited in enumerate(visited):
            if was_visited:
                row_costs[idx] = np.inf

        next_index = int(np.argmin(row_costs))
        next_cost = float(row_costs[next_index])

        if not math.isfinite(next_cost):
            # Fallback for disconnected components so no selected view is silently dropped
            next_index = next(idx for idx, was_visited in enumerate(visited) if not was_visited)

        ordered_indices.append(next_index)
        visited[next_index] = True
        current_index = next_index

    return [selected_views[idx] for idx in ordered_indices]


def build_ordered_waypoints(
    candidate_views: list[FieldView],
    density_grid: np.ndarray,
    roi_mask: np.ndarray,
    travel_graph: csr_matrix,
    cell_to_node: dict[tuple[int, int], int],
    map_resolution_m: float,
    origin_x_m: float,
    origin_y_m: float,
    max_waypoints: int,
    start_cell_rc: tuple[int, int] | None = None,
    min_marginal_gain: float = 1e-6,
) -> list[CoverageWaypoint]:
    """Return ROI-filtered, greedily selected, travel-ordered world-frame waypoints."""
    if roi_mask.shape != density_grid.shape:
        raise ValueError("roi_mask shape must match density_grid shape.")

    reward_flat = np.where(roi_mask, density_grid, 0.0).ravel().astype(np.float64)
    if not bool(np.any(reward_flat > 0.0)):
        return []

    selected_views = select_views_greedy(
        candidate_views=candidate_views,
        reward_flat=reward_flat,
        max_waypoints=max_waypoints,
        min_marginal_gain=min_marginal_gain,
    )
    if len(selected_views) == 0:
        return []

    ordered_views = order_views_nearest_neighbor(
        selected_views=selected_views,
        travel_graph=travel_graph,
        cell_to_node=cell_to_node,
        start_cell_rc=start_cell_rc,
    )

    covered_so_far = np.zeros(reward_flat.shape, dtype=bool)
    waypoints: list[CoverageWaypoint] = []

    for view in ordered_views:
        unseen_mask = ~covered_so_far[view.visible_flat_indices]
        marginal_gain = float(np.sum(reward_flat[view.visible_flat_indices[unseen_mask]]))
        covered_so_far[view.visible_flat_indices] = True

        world_x_m = origin_x_m + (view.col + 0.5) * map_resolution_m
        world_y_m = origin_y_m + (view.row + 0.5) * map_resolution_m
        yaw_rad = math.radians(view.heading_deg)

        waypoints.append(
            CoverageWaypoint(
                row=view.row,
                col=view.col,
                heading_deg=view.heading_deg,
                world_x_m=world_x_m,
                world_y_m=world_y_m,
                yaw_rad=yaw_rad,
                marginal_gain=marginal_gain,
            )
        )

    return waypoints





# ROS Node
class MissionPlanner(Node):
	"""Create and execute an ordered coverage mission with Nav2."""

	def __init__(self) -> None:
		super().__init__('mission_planner')

		# Declaring Mission Parameters
		self.declare_parameter('mission_file', '')

		# Declaring Map Parameters
		self.declare_parameter('map_path', '')
		self.declare_parameter('slam_map_name', 'slam_map')
		self.declare_parameter('density_dir', '~/.ros/ff_magpie/<LOCATION>/dataset_histogram')
		self.declare_parameter('density_map_name', 'detection_prize_histogram')

		# Declaring ROS Communication Parameters
		self.declare_parameter('slam_pose_topic', '')
		self.declare_parameter('density_update_topic', '')
		self.declare_parameter('command_topic', '')
		self.declare_parameter('status_topic', '')
		self.declare_parameter('waypoints_topic', '')
		self.declare_parameter('navigate_action_name', '')
		self.declare_parameter('map_frame_id', 'map')

		# Declaring Mission Planning Parameters
		self.declare_parameter('map_resolution_m', 	0.10)
		self.declare_parameter('rover_radius_m', 0.20)
		self.declare_parameter('camera_range_min_m', 0.05)
		self.declare_parameter('camera_range_max_m', 0.40)
		self.declare_parameter('camera_fov_deg', 60.0)
		self.declare_parameter('observation_stride', 10)
		self.declare_parameter('obstacle_threshold', 50)
		self.declare_parameter('treat_unknown_as_blocked', True)
		self.declare_parameter('allow_diagonal', True)
		self.declare_parameter('headings_deg', [0, 45, 90, 135, 180, 225, 270, 315])
		self.declare_parameter('max_waypoints', 50)
		self.declare_parameter('min_marginal_gain', 1e-6)
		self.declare_parameter('action_wait_timeout_sec', 2.0)

		# Getting Mission Location and ROI from the Mission File
		location_dir = '~/.ros/ff_magpie'
		mission_file_value = str(self.get_parameter('mission_file').value).strip()
		if mission_file_value:
			mission_file_path = Path(mission_file_value).expanduser()
			if not mission_file_path.is_absolute():
				mission_file_path = (
					Path(get_package_share_directory('ff_magpie_ros')) / mission_file_path
				)
			with open(mission_file_path, 'r') as f:
				mission_config = yaml.safe_load(f)
			if not isinstance(mission_config, dict):
				raise ValueError(f'Invalid mission file: {mission_file_path}')
			location_dir = str(mission_config.get('location_dir', location_dir))

			roi = mission_config.get('roi_limits_m')
		else:
			roi = None

		self.roi_bounds_m = None
		if isinstance(roi, dict):
			limits = (
				float(roi.get('min_x', 0.0)),
				float(roi.get('max_x', 0.0)),
				float(roi.get('min_y', 0.0)),
				float(roi.get('max_y', 0.0)),
			)
			if limits != (0.0, 0.0, 0.0, 0.0):
				if limits[0] > limits[1] or limits[2] > limits[3]:
					raise ValueError('ROI minimum values must not exceed maximum values')
				self.roi_bounds_m = limits

		# Getting Map Parameters as properties
		self.map_dir = Path(
			str(self.get_parameter('map_path').value).replace('<LOCATION>', location_dir)
		).expanduser()
		self.slam_map_name = str(self.get_parameter('slam_map_name').value)
		
		# Initialize density map
		density_dir		 = str(self.get_parameter('density_dir').value).replace('<LOCATION>', location_dir)
		density_map_name = str(self.get_parameter('density_map_name').value)
		try:
			self.density_map_path, _, _, _, _ = load_density_map(density_dir, density_map_name)
		except FileNotFoundError:
			self.density_map_path = ''

		# Getting Mission Planning Parameters as properties
		self.resolution_m = float(self.get_parameter('map_resolution_m').value)
		self.rover_radius_m = float(self.get_parameter('rover_radius_m').value)
		self.range_min_m = float(self.get_parameter('camera_range_min_m').value)
		self.range_max_m = float(self.get_parameter('camera_range_max_m').value)
		self.fov_rad = math.radians(float(self.get_parameter('camera_fov_deg').value))
		self.observation_stride = int(self.get_parameter('observation_stride').value)
		self.obstacle_threshold = int(self.get_parameter('obstacle_threshold').value)
		self.treat_unknown_as_blocked = bool(
			self.get_parameter('treat_unknown_as_blocked').value
		)
		self.allow_diagonal = bool(self.get_parameter('allow_diagonal').value)
		self.heading_deg = tuple(
			int(degree) for degree in self.get_parameter('headings_deg').value
		)
		self.max_waypoints = int(self.get_parameter('max_waypoints').value)
		self.min_marginal_gain = float(self.get_parameter('min_marginal_gain').value)
		self.action_wait_timeout_sec = float(
			self.get_parameter('action_wait_timeout_sec').value
		)

		# Getting ROS Communication Parameters as properties
		self.map_frame_id = str(self.get_parameter('map_frame_id').value)

		if not math.isfinite(self.resolution_m) or self.resolution_m <= 0.0:
			raise ValueError('map_resolution_m must be greater than zero')
		if not math.isfinite(self.rover_radius_m) or self.rover_radius_m < 0.0:
			raise ValueError('rover_radius_m must be non-negative')
		if not math.isfinite(self.range_min_m) or self.range_min_m < 0.0:
			raise ValueError('camera_range_min_m must be non-negative')
		if not math.isfinite(self.range_max_m) or self.range_max_m < self.range_min_m:
			raise ValueError('camera_range_max_m must cover camera_range_min_m')
		if not math.isfinite(self.fov_rad) or self.fov_rad <= 0.0:
			raise ValueError('camera_fov_deg must be greater than zero')
		if self.observation_stride <= 0:
			raise ValueError('observation_stride must be greater than zero')
		if self.max_waypoints < 0:
			raise ValueError('max_waypoints must be non-negative')
		if (
			not math.isfinite(self.action_wait_timeout_sec)
			or self.action_wait_timeout_sec <= 0.0
		):
			raise ValueError('action_wait_timeout_sec must be greater than zero')
		if not self.heading_deg:
			raise ValueError('headings_deg must contain at least one heading')

		self.cone_offsets = {
			degree: precompute_fov_cone_offsets(
				math.radians(degree),
				self.resolution_m,
				self.range_min_m,
				self.range_max_m,
				self.fov_rad,
			)
			for degree in self.heading_deg
		}

		self.waypoints: list[CoverageWaypoint] = []
		self._latest_pose: PoseStamped | None = None
		self._running = False
		self._paused = False
		self._pause_pending = False
		self._active_index = -1
		self._goal_handle = None

		slam_pose_topic = str(self.get_parameter('slam_pose_topic').value)
		density_update_topic = str(self.get_parameter('density_update_topic').value)
		command_topic = str(self.get_parameter('command_topic').value)
		status_topic = str(self.get_parameter('status_topic').value)
		waypoints_topic = str(self.get_parameter('waypoints_topic').value)
		self.navigate_action_name = str(self.get_parameter('navigate_action_name').value)

		self.create_subscription(PoseWithCovarianceStamped, slam_pose_topic, self.pose_callback, 10)
		self.create_subscription(String, density_update_topic, self.density_map_update, 10)
		self.create_subscription(String, command_topic, self.command_callback, 10)
		self.status_publisher = self.create_publisher(String, status_topic, 10)
		self.waypoints_publisher = self.create_publisher(NavPath, waypoints_topic, 10)
		self._navigate_client = ActionClient(self, NavigateToPose, self.navigate_action_name)

		# Shared interface names are included so a user can operate the node
		# without first reading the source.
		self.get_logger().info(
			f'\n\nMission Planner is ready.\n'
			f'Command topic: {command_topic}\n'
			f'Status topic:  {status_topic}\n'
			f'Waypoints:     {waypoints_topic}\n'
			f'Density updates: {density_update_topic}\n'
			f'Nav2 action:   {self.navigate_action_name}\n\n'
			f'Commands:\n'
			f'  create - rebuild the ordered waypoint plan\n'
			f'  start  - create if needed, then navigate every waypoint\n'
			f'  pause  - cancel the active Nav2 goal and hold position\n'
			f'  resume - resend the paused waypoint\n'
			f'  stop   - cancel navigation and stop the mission\n'
			f'  status - report the current mission state\n\n'
			f'Example:\n'
			f'ros2 topic pub --once {command_topic} std_msgs/msg/String '
			f'{{data: create}}\n'
		)

		# Create directories if they're missing
		self.map_dir.mkdir(parents=True, exist_ok=True)

	def density_map_update(self, message: String) -> None:
		"""Remember the absolute path of the newest density map."""
		self.density_map_path = message.data.strip()

	def pose_callback(self, message: PoseWithCovarianceStamped) -> None:
		"""Convert the covariance pose message into the pose format used for planning."""
		pose = PoseStamped()
		pose.header = message.header
		pose.pose = message.pose.pose
		self._latest_pose = pose

	def _publish_status(self, status: str) -> None:
		message = String()
		message.data = status
		self.status_publisher.publish(message)
		self.get_logger().info(status)

	def _publish_waypoints(self) -> None:
		path = NavPath()
		path.header.stamp = self.get_clock().now().to_msg()
		path.header.frame_id = self.map_frame_id
		for waypoint in self.waypoints:
			pose = PoseStamped()
			pose.header = path.header
			pose.pose.position.x = waypoint.world_x_m
			pose.pose.position.y = waypoint.world_y_m
			pose.pose.orientation.z = math.sin(waypoint.yaw_rad * 0.5)
			pose.pose.orientation.w = math.cos(waypoint.yaw_rad * 0.5)
			path.poses.append(pose)
		self.waypoints_publisher.publish(path)

	def create_waypoints(self) -> None:
		"""
		Build the mission plan:
		1. Load the newest saved SLAM map.
		2. Inflate obstacles and build a travel graph.
		3. Align reward data to the SLAM grid.
		4. Find valid camera views and greedily maximize reward.
		5. Order views and publish them as Nav2 poses.
		"""
		if self._running:
			self._cancel_active_goal()
			self._running = False
			self._paused = False
			self._pause_pending = False
			self._active_index = -1

		slam_map_path = get_latest_map_path(self.map_dir, self.slam_map_name)
		if slam_map_path is None:
			raise FileNotFoundError(
				f"No SLAM map named {self.slam_map_name!r} found in {self.map_dir}"
			)

		meta = load_slam_map_metadata(slam_map_path)
		origin = meta.get('origin')
		if not isinstance(origin, list) or len(origin) < 2:
			raise ValueError(f"SLAM map metadata lacks an origin: {slam_map_path}")

		# The map's own resolution is authoritative: using it prevents a
		# parameterized resolution from being out of step with every saved
		# map cell. Rebuild the field-of-view offsets for that resolution.
		map_resolution_m = float(meta.get('resolution', self.resolution_m))
		if not math.isfinite(map_resolution_m) or map_resolution_m <= 0.0:
			raise ValueError(f"SLAM map has invalid resolution: {slam_map_path}")
		self.resolution_m = map_resolution_m
		self.cone_offsets = {
			degree: precompute_fov_cone_offsets(
				math.radians(degree),
				self.resolution_m,
				self.range_min_m,
				self.range_max_m,
				self.fov_rad,
			)
			for degree in self.heading_deg
		}

		slam_grid = load_slam_grid(slam_map_path)
		free_mask = build_free_mask(
			slam_grid,
			self.resolution_m,
			self.rover_radius_m,
			self.obstacle_threshold,
			self.treat_unknown_as_blocked,
		)
		travel_graph, cell_to_node = build_travel_graph(
			free_mask, self.resolution_m, self.allow_diagonal
		)

		grid_height, grid_width = slam_grid.shape
		origin_x_m = float(origin[0])
		origin_y_m = float(origin[1])
		roi_mask = build_roi_mask(
			grid_height,
			grid_width,
			self.resolution_m,
			origin_x_m,
			origin_y_m,
			self.roi_bounds_m,
		)

		if not self.density_map_path:
			raise ValueError('No density map is available yet')
		(
			self.density_map_path,
			reward_grid,
			reward_origin_x_m,
			reward_origin_y_m,
			reward_resolution_m,
		) = load_density_map(density_map_path=self.density_map_path)
		density_grid = align_reward_grid(
			reward_grid,
			reward_resolution_m,
			reward_origin_x_m,
			reward_origin_y_m,
			grid_height,
			grid_width,
			self.resolution_m,
			origin_x_m,
			origin_y_m,
		)

		candidate_views = get_valid_views(
			free_mask,
			roi_mask,
			self.observation_stride,
			slam_grid,
			self.cone_offsets,
			self.heading_deg,
		)

		start_cell_rc = None
		if self._latest_pose is not None:
			pose = self._latest_pose.pose
			pose_col = int(math.floor((pose.position.x - origin_x_m) / self.resolution_m))
			pose_row = int(math.floor((pose.position.y - origin_y_m) / self.resolution_m))
			pose_cell = (pose_row, pose_col)
			if pose_cell in cell_to_node:
				start_cell_rc = pose_cell

		self.waypoints = build_ordered_waypoints(
			candidate_views=candidate_views,
			density_grid=density_grid,
			roi_mask=roi_mask,
			travel_graph=travel_graph,
			cell_to_node=cell_to_node,
			map_resolution_m=self.resolution_m,
			origin_x_m=origin_x_m,
			origin_y_m=origin_y_m,
			max_waypoints=self.max_waypoints,
			start_cell_rc=start_cell_rc,
			min_marginal_gain=self.min_marginal_gain,
		)
		self._publish_waypoints()
		self._publish_status(f'created {len(self.waypoints)} waypoints')

	def _send_waypoint(self, index: int) -> None:
		
		# End if final index has been reached
		if (index < 0) or (index >= len(self.waypoints)):
			self._running = False
			self._publish_status('mission complete')
			return

		# Avoid silently submitting goals when Nav2 is not launched or ready.
		if not self._navigate_client.wait_for_server(timeout_sec=self.action_wait_timeout_sec):
			self._running = False
			self._publish_status(f'Nav2 action server unavailable: {self.navigate_action_name}')
			return

		# Create Goal
		self._active_index = index
		waypoint = self.waypoints[index]
		goal = NavigateToPose.Goal()
		goal.pose.header.stamp = self.get_clock().now().to_msg()
		goal.pose.header.frame_id = self.map_frame_id
		goal.pose.pose.position.x = waypoint.world_x_m
		goal.pose.pose.position.y = waypoint.world_y_m
		goal.pose.pose.orientation.z = math.sin(waypoint.yaw_rad * 0.5)
		goal.pose.pose.orientation.w = math.cos(waypoint.yaw_rad * 0.5)

		# Send Waypoint
		goal_future = self._navigate_client.send_goal_async(goal)
		goal_future.add_done_callback(self._goal_response_callback)
		self._publish_status(f'sending waypoint {index + 1}/{len(self.waypoints)}')

	def _goal_response_callback(self, future) -> None:
		"""Method that runs on Nav2's service response"""
		goal_handle = future.result()
		if not goal_handle.accepted:
			self._running = False
			self._publish_status('Nav2 rejected the waypoint goal')
			return
		self._goal_handle = goal_handle
		result_future = goal_handle.get_result_async()
		result_future.add_done_callback(self._goal_result_callback)

	def _goal_result_callback(self, future) -> None:
		self._goal_handle = None
		if self._pause_pending:
			self._pause_pending = False
			if self._running and not self._paused:	self._send_waypoint(self._active_index)
			else:									self._publish_status(f'paused at waypoint {self._active_index + 1}')
			return
		if self._paused:
			self._publish_status(f'paused at waypoint {self._active_index + 1}')
			return
		if not self._running:
			return

		result = future.result()
		if result.status == GoalStatus.STATUS_SUCCEEDED:
			self._send_waypoint(self._active_index + 1)
		else:
			self._running = False
			self._publish_status(f'Nav2 waypoint failed with status {result.status}')

	def _cancel_active_goal(self) -> None:
		if self._goal_handle is not None:	self._goal_handle.cancel_goal_async()
		self._goal_handle = None

	def command_callback(self, message: String) -> None:
		"""
		Method that handles commands
		"""
		command = message.data.strip().lower()
		try:
			if   command == 'create':		self.create_waypoints()
			elif command == 'start':
				if not self.waypoints:		self.create_waypoints()
				if not self.waypoints:		self._publish_status('cannot start: no waypoints'); return	# Second shot in-case create_waypoints fails
				self._running = True
				self._paused = False
				self._pause_pending = False
				self._active_index = -1
				self._send_waypoint(0)
			elif command == 'pause':
				if not self._running:		self._publish_status('mission is not running'); return
				self._paused = True
				self._pause_pending = True
				self._cancel_active_goal()
				self._publish_status(f'paused at waypoint {self._active_index + 1}')
			elif command == 'resume':
				if not self._running:		self._publish_status('mission is not running'); return
				self._paused = False
				if not self._pause_pending:	self._send_waypoint(self._active_index)
			elif command in ('stop', 'quit', 'exit'):
				self._cancel_active_goal()
				self._running = False
				self._paused = False
				self._pause_pending = False
				self._active_index = -1
				self._publish_status('mission stopped')
			elif command == 'status':
				state = 'paused' if self._paused else ('running' if self._running else 'idle')
				self._publish_status(f'{state}: {len(self.waypoints)} waypoints, active={self._active_index + 1}')
			else:
				self._publish_status(f'unknown command {message.data!r}; expected create, start, pause, resume, stop, or status')
		except (OSError, ValueError, KeyError) as error:
			self._running = False
			self._paused = False
			self._publish_status(f'mission planner error: {error}')


def main() -> None:
	rclpy.init()
	node = MissionPlanner()
	try:
		rclpy.spin(node)
	finally:
		node.destroy_node()
		rclpy.shutdown()