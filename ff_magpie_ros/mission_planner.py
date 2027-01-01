from collections import deque
from dataclasses import dataclass
from pathlib import Path

import json
import math
import cv2
import numpy as np
import yaml
from scipy.ndimage import binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import rclpy
from ament_index_python.packages import get_package_share_directory
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped
from visualization_msgs.msg import Marker
from nav_msgs.msg import Path as NavPath
from nav2_msgs.action import NavigateToPose, Spin
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Int8MultiArray, String



# ANSI Colors
RED		= "\033[91m"
BLUE	= "\033[94m"
MAGENTA	= "\033[95m"
CYAN	= "\033[96m"
YELLOW	= "\033[93m"
GREEN	= "\033[92m"
RESET	= "\033[0m"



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


@dataclass(frozen=True)
class DetectedObject:
	id: int
	x: float
	y: float
	frame_id: str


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


def build_free_mask(slam_grid: np.ndarray, resolution_m: float, rover_radius_m: float, obstacle_threshold: int = 50, treat_unknown_as_blocked: bool = True, padding_m: float = 0.2) -> np.ndarray:
	"""
	Return a 2D boolean grid mask
	True means the rover can safely occupy the cell
	"""
	
	is_occupied: np.ndarray = (slam_grid >= obstacle_threshold)
	is_unknown:  np.ndarray = (slam_grid < 0)
	if treat_unknown_as_blocked:	raw_blocked_mask: np.ndarray = (is_occupied | is_unknown)
	else:							raw_blocked_mask: np.ndarray = (is_occupied)

	# Check if rover has a radius of 0 within the grid resoultion
	effective_radius_m = rover_radius_m + padding_m
	inflation_radius_cells = max(0, int(math.ceil(effective_radius_m / resolution_m)))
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
		# remaining_reward[chosen_view.visible_flat_indices] *= reduction_multiplier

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


def _views_to_waypoints(
	ordered_views: list[FieldView],
	reward_flat: np.ndarray,
	map_resolution_m: float,
	origin_x_m: float,
	origin_y_m: float,
) -> list[CoverageWaypoint]:
	covered_so_far = np.zeros(reward_flat.shape, dtype=bool)
	waypoints: list[CoverageWaypoint] = []
	for view in ordered_views:
		unseen_mask = ~covered_so_far[view.visible_flat_indices]
		marginal_gain = float(np.sum(reward_flat[view.visible_flat_indices[unseen_mask]]))
		covered_so_far[view.visible_flat_indices] = True
		waypoints.append(
			CoverageWaypoint(
				row=view.row,
				col=view.col,
				heading_deg=view.heading_deg,
				world_x_m=origin_x_m + (view.col + 0.5) * map_resolution_m,
				world_y_m=origin_y_m + (view.row + 0.5) * map_resolution_m,
				yaw_rad=math.radians(view.heading_deg),
				marginal_gain=marginal_gain,
			)
		)
	return waypoints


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
	coverage_target_ratio: float | None = None,
) -> list[CoverageWaypoint]:
	"""Return ROI-filtered, greedily selected, travel-ordered world-frame waypoints."""
	if roi_mask.shape != density_grid.shape:
		raise ValueError("roi_mask shape must match density_grid shape.")

	reward_flat = np.where(roi_mask, density_grid, 0.0).ravel().astype(np.float64)
	total_reward = float(np.sum(np.maximum(reward_flat, 0.0)))
	if not bool(np.any(reward_flat > 0.0)):	return []
	selected_views = select_views_greedy(candidate_views, reward_flat, max_waypoints, min_marginal_gain)
	if not selected_views:					return []

	# For Tuning number of chosen waypoints
	if coverage_target_ratio is not None:
		covered_reward = np.zeros(reward_flat.shape, dtype=np.float64)
		capped_views: list[FieldView] = []
		for view in selected_views:
			vis = view.visible_flat_indices
			covered_reward[vis] = reward_flat[vis]
			capped_views.append(view)
			if (float(np.sum(covered_reward)) / total_reward) >= coverage_target_ratio:	break
		selected_views = capped_views

	ordered_views = order_views_nearest_neighbor(selected_views, travel_graph, cell_to_node, start_cell_rc)
	return _views_to_waypoints(ordered_views, reward_flat, map_resolution_m, origin_x_m, origin_y_m)


def _two_opt_order(order: list[int], costs: np.ndarray) -> list[int]:
	n = len(order)
	if n < 4:
		return order
	best = list(order)
	improved = True
	while improved:
		improved = False
		for i in range(1, n - 2):
			for j in range(i + 1, n):
				if j - i == 1:
					continue
				a, b = best[i - 1], best[i]
				c, d = best[j - 1], best[j % n]
				dab, cdd = float(costs[a, b]), float(costs[c, d])
				dac, bdd = float(costs[a, c]), float(costs[b, d])
				if not (math.isfinite(dab) and math.isfinite(cdd) and math.isfinite(dac) and math.isfinite(bdd)):
					continue
				if (dac + bdd) + 1e-9 < (dab + cdd):
					best[i:j] = reversed(best[i:j])
					improved = True
	return best


def build_coverage_waypoints(
	free_mask: np.ndarray,
	candidate_views: list[FieldView],
	roi_mask: np.ndarray,
	travel_graph: csr_matrix,
	cell_to_node: dict[tuple[int, int], int],
	map_resolution_m: float,
	origin_x_m: float,
	origin_y_m: float,
	max_waypoints: int,
	start_cell_rc: tuple[int, int] | None = None,
	min_marginal_gain: float = 1e-6,
	min_waypoint_separation_m: float = 0.8,
	coverage_target_ratio: float = 1.00,
	novelty_boost: float = 2.0,
	novelty_mult: float = 1.05,
) -> list[CoverageWaypoint]:
	"""
	Build broad coverage waypoints across free_mask inside roi_mask
	
	1. Builds a flat reward map free_mask & roi_mask is worth 1.0, and everything else is worth 0.0.
	2. Pick the best next view (greedy): For each round (up to max_waypoints), it scores every unused FieldView by summing the reward of the uncovered eligible cells inside its FOV cone.
	3. Apply a spacing penalty. Score is halved if close to another waypoint.
	4. Mark cells covered & repeat: The winning view is added to the list, and all cells it sees are zeroed out in remaining_reward so the next round only rewards new area. It stops early if no view beats min_marginal_gain.

	Order farthest-first: Using Dijkstra travel distances over travel_graph, it starts at the selected view closest to the rover's current pose, then repeatedly picks the next unvisited view that is farthest away from all already-ordered views (max-min distance). This forces the rover to sweep across the whole free area instead of hugging the closest cluster.
	"""
	if max_waypoints <= 0 or not candidate_views:
		return []

	if roi_mask.shape != free_mask.shape:
		raise ValueError("roi_mask shape must match free_mask shape.")

	eligible_flat = (free_mask & roi_mask).ravel()
	total_eligible = int(np.count_nonzero(eligible_flat))
	if total_eligible == 0:	return []

	reward_flat = eligible_flat.astype(np.float64)
	remaining_reward = reward_flat.copy()
	covered_mask = np.zeros_like(eligible_flat, dtype=bool)

	selected_views: list[FieldView] = []
	used_flags = [False] * len(candidate_views)
	min_sep_sq = (min_waypoint_separation_m / map_resolution_m) ** 2

	# For increasing covering new area
	novelty_weight	= np.ones_like(remaining_reward, dtype=np.float64)
	novelty_boost	= 6.0	# Maximum novelty value
	novelty_mult	= 1.12	# How much it increases every cycle, caped by novelty_boost

	# Greedy max Coverage
	for _ in range(max_waypoints):
		if (np.count_nonzero(covered_mask) / total_eligible) >= coverage_target_ratio:	break	# Tuning
		best_idx = -1
		best_score = 0.0

		for idx, view in enumerate(candidate_views):
			if used_flags[idx] or view.visible_flat_indices.size == 0:
				continue

			# Only count cells that are actually in free_mask & roi_mask
			vis = view.visible_flat_indices
			new_cells = remaining_reward[vis] > 0.0
			if not np.any(new_cells):
				continue

			new_vis = vis[new_cells]
			gain = float(np.sum(remaining_reward[new_vis]))
			novelty = float(np.mean(novelty_weight[new_vis]))

			# Gentle spacing factor so vantage points spread across the free area
			spacing_factor = 1.0
			if min_sep_sq > 0.0:
				for chosen in selected_views:
					dist_sq = (view.row - chosen.row) ** 2 + (view.col - chosen.col) ** 2
					if dist_sq < min_sep_sq:
						spacing_factor *= 0.5

			# Calculate Score
			score = gain * novelty * spacing_factor
			if score > best_score:
				best_score = score
				best_idx = idx

		if best_idx < 0 or best_score < min_marginal_gain:
			break

		chosen_view = candidate_views[best_idx]
		selected_views.append(chosen_view)
		used_flags[best_idx] = True
		vis = chosen_view.visible_flat_indices
		newly_covered = (remaining_reward[vis] > 0.0)
		remaining_reward[vis] = 0.0
		covered_mask[vis[newly_covered]] = True
		
		# Slightly prioritize uncovered cells outside the current pick's footprint
		uncovered_eligible = (~covered_mask) & eligible_flat
		novelty_weight[uncovered_eligible] = np.minimum(novelty_weight[uncovered_eligible] * novelty_mult, novelty_boost)
		novelty_weight[vis] = 1.0

	if not selected_views:
		return []

	# Farthest-first ordering over Dijkstra distances to sweep across regions
	stop_cells_rc = [(v.row, v.col) for v in selected_views]
	pairwise_costs = compute_pairwise_travel_matrix(travel_graph, cell_to_node, stop_cells_rc)
	n = len(selected_views)
	visited = [False] * n
	ordered_indices: list[int] = []

	if start_cell_rc is not None and start_cell_rc in cell_to_node:
		start_node = np.asarray([cell_to_node[start_cell_rc]], dtype=np.int32)
		stop_nodes = np.asarray([cell_to_node[rc] for rc in stop_cells_rc], dtype=np.int32)
		dists = dijkstra(csgraph=travel_graph, directed=False, indices=start_node)[0, stop_nodes]
		finite = np.isfinite(dists)
		current = int(np.where(finite, dists, np.inf).argmin()) if np.any(finite) else 0
	else:
		current = 0

	ordered_indices.append(current)
	visited[current] = True

	while len(ordered_indices) < n:
		best_next = -1
		best_min_dist = -1.0
		for cand in range(n):
			if visited[cand]:
				continue
			dists_from_chosen = [
				float(pairwise_costs[chosen, cand])
				for chosen in ordered_indices
				if math.isfinite(float(pairwise_costs[chosen, cand]))
			]
			min_dist = min(dists_from_chosen) if dists_from_chosen else -1.0
			if min_dist > best_min_dist:
				best_min_dist = min_dist
				best_next = cand

		if best_next < 0:
			best_next = next(i for i, v in enumerate(visited) if not v)
		ordered_indices.append(best_next)
		visited[best_next] = True

	ordered_indices = _two_opt_order(ordered_indices, pairwise_costs)
	ordered_views	= [selected_views[i] for i in ordered_indices]
	return _views_to_waypoints(
		ordered_views=ordered_views,
		reward_flat=reward_flat,
		map_resolution_m=map_resolution_m,
		origin_x_m=origin_x_m,
		origin_y_m=origin_y_m,
	)





# ROS Node
class MissionPlanner(Node):
	"""Plan coverage and optionally prioritize vision-guided object pickup."""

	def __init__(self) -> None:
		super().__init__('mission_planner')

		# Declaring Mission Parameters
		self.declare_parameter('mission_file', '')

		# Options
		self.declare_parameter('pickup_mode_enabled', False)
		self.declare_parameter('go_home_after_waypoints', False)
		self.declare_parameter('full_rotation_on_waypoint', False)
		self.declare_parameter('use_ratio_on_density', False)

		# Declaring Map Parameters
		self.declare_parameter('map_path', '')
		self.declare_parameter('slam_map_name', 'slam_map')
		self.declare_parameter('nav2_map_name', 'nav2_map')
		self.declare_parameter('density_dir', '<LOCATION>/dataset_histogram')
		self.declare_parameter('density_map_name', 'detection_prize_histogram')

		# Declaring ROS Communication Parameters
		self.declare_parameter('slam_pose_topic', '')
		self.declare_parameter('density_update_topic', '')
		self.declare_parameter('command_topic', '')
		self.declare_parameter('status_topic', '')
		self.declare_parameter('waypoints_topic', '')
		self.declare_parameter('navigate_action_name', '')
		self.declare_parameter('spin_action_name', 'spin')
		self.declare_parameter('vision_topic', '')
		self.declare_parameter('grabber_topic', '')
		self.declare_parameter('map_frame_id', 'map')

		# Declaring Mission Planning Parameters
		self.declare_parameter('map_resolution_m', 	0.10)
		self.declare_parameter('rover_radius_m', 0.20)
		self.declare_parameter('inflation_padding_m', 0.20)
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
		self.declare_parameter('pickup_batch_size', 5)
		self.declare_parameter('pickup_servo_duration_sec', 1.0)
		self.declare_parameter('detected_object_queue_limit', 100)
		self.declare_parameter('rotation_speed_on_waypoint_deg', 50)
		self.declare_parameter('greedy_coverage_ratio', 1.0)
		self.declare_parameter('novelty_boost', 2.0)
		self.declare_parameter('novelty_mult', 1.05)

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

		self.roi_bounds_m = None	# None by default if every value is 0.0
		if isinstance(roi, dict):
			limits = (
				float(roi.get('min_x', 0.0)),
				float(roi.get('max_x', 0.0)),
				float(roi.get('min_y', 0.0)),
				float(roi.get('max_y', 0.0)),
			)
			if limits != (0.0, 0.0, 0.0, 0.0):
				if limits[0] > limits[1] or limits[2] > limits[3]:	raise ValueError('ROI minimum values must not exceed maximum values')
				self.roi_bounds_m = limits

		# Getting Map Parameters as properties
		self.map_dir = Path(
			str(self.get_parameter('map_path').value).replace('<LOCATION>', location_dir)
		).expanduser()
		self.nav2_map_name = str(self.get_parameter('nav2_map_name').value)
		
		# Initialize density map
		density_dir		 = str(self.get_parameter('density_dir').value).replace('<LOCATION>', location_dir)
		density_map_name = str(self.get_parameter('density_map_name').value)
		try:
			self.density_map_path, _, _, _, _ = load_density_map(density_dir, density_map_name)
		except FileNotFoundError:
			self.density_map_path = ''

		# Options
		self.pickup_mode_enabled 		= bool(self.get_parameter('pickup_mode_enabled').value)
		self.go_home_after_waypoints 	= bool(self.get_parameter('go_home_after_waypoints').value)
		self.full_rotation_on_waypoint 	= bool(self.get_parameter('full_rotation_on_waypoint').value)
		self.use_ratio_on_density 		= bool(self.get_parameter('use_ratio_on_density').value)


		# Getting Mission Planning Parameters as properties
		self.resolution_m					= float(self.get_parameter('map_resolution_m').value)
		self.rover_radius_m 				= float(self.get_parameter('rover_radius_m').value)
		self.inflation_padding_m 			= float(self.get_parameter('inflation_padding_m').value)
		self.range_min_m 					= float(self.get_parameter('camera_range_min_m').value)
		self.range_max_m 					= float(self.get_parameter('camera_range_max_m').value)
		self.fov_rad 						= math.radians(float(self.get_parameter('camera_fov_deg').value))
		self.observation_stride 			= int(self.get_parameter('observation_stride').value)
		self.obstacle_threshold 			= int(self.get_parameter('obstacle_threshold').value)
		self.treat_unknown_as_blocked 		= bool(self.get_parameter('treat_unknown_as_blocked').value)
		self.allow_diagonal 				= bool(self.get_parameter('allow_diagonal').value)
		self.heading_deg 					= tuple(int(degree) for degree in self.get_parameter('headings_deg').value)
		self.max_waypoints 					= int(self.get_parameter('max_waypoints').value)
		self.min_marginal_gain 				= float(self.get_parameter('min_marginal_gain').value)
		self.action_wait_timeout_sec 		= float(self.get_parameter('action_wait_timeout_sec').value)
		self.pickup_batch_size 				= int(self.get_parameter('pickup_batch_size').value)
		self.pickup_servo_duration_sec 		= float(self.get_parameter('pickup_servo_duration_sec').value)
		self.detected_object_queue_limit 	= int(self.get_parameter('detected_object_queue_limit').value)
		self.rotation_speed_on_waypoint_rad = float(self.get_parameter('rotation_speed_on_waypoint_deg').value) * math.pi / 180.0
		self.greedy_coverage_ratio			= float(self.get_parameter('greedy_coverage_ratio').value)
		self.novelty_boost					= float(self.get_parameter('novelty_boost').value)
		self.novelty_mult					= float(self.get_parameter('novelty_mult').value)
		self.map_frame_id = str(self.get_parameter('map_frame_id').value)

		if not math.isfinite(self.resolution_m) or self.resolution_m <= 0.0:			raise ValueError('map_resolution_m must be greater than zero')
		if not math.isfinite(self.rover_radius_m) or self.rover_radius_m < 0.0:			raise ValueError('rover_radius_m must be non-negative')
		if not math.isfinite(self.range_min_m) or self.range_min_m < 0.0:				raise ValueError('camera_range_min_m must be non-negative')
		if not math.isfinite(self.range_max_m) or self.range_max_m < self.range_min_m:	raise ValueError('camera_range_max_m must cover camera_range_min_m')
		if not math.isfinite(self.fov_rad) or self.fov_rad <= 0.0:						raise ValueError('camera_fov_deg must be greater than zero')
		if self.observation_stride <= 0:												raise ValueError('observation_stride must be greater than zero')
		if self.max_waypoints < 0:														raise ValueError('max_waypoints must be non-negative')
		if self.pickup_batch_size <= 0:													raise ValueError('pickup_batch_size must be greater than zero')
		if self.detected_object_queue_limit <= 0:										raise ValueError('detected_object_queue_limit must be greater than zero')
		if not self.heading_deg:														raise ValueError('headings_deg must contain at least one heading')
		if (not math.isfinite(self.action_wait_timeout_sec) or self.action_wait_timeout_sec <= 0.0):		raise ValueError('action_wait_timeout_sec must be greater than zero')
		if (not math.isfinite(self.pickup_servo_duration_sec) or self.pickup_servo_duration_sec <= 0.0):	raise ValueError('pickup_servo_duration_sec must be greater than zero')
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

		# Getting ROS Communication Parameters as properties
		vision_topic 				= str(self.get_parameter('vision_topic').value)
		slam_pose_topic 			= str(self.get_parameter('slam_pose_topic').value)
		density_update_topic 		= str(self.get_parameter('density_update_topic').value)
		command_topic 				= str(self.get_parameter('command_topic').value)
		status_topic 				= str(self.get_parameter('status_topic').value)
		waypoints_topic 			= str(self.get_parameter('waypoints_topic').value)
		self.navigate_action_name 	= str(self.get_parameter('navigate_action_name').value)
		self.spin_action_name 		= str(self.get_parameter('spin_action_name').value)

		self.create_subscription(PoseWithCovarianceStamped, slam_pose_topic, self.pose_callback, 10)
		if vision_topic:	self.create_subscription(String, vision_topic, self.vision_callback, 10)
		self.create_subscription(String, density_update_topic, self.density_map_update, 10)
		self.create_subscription(String, command_topic, self.command_callback, 10)
		self.status_publisher 	 = self.create_publisher(String, status_topic, 10)
		self.waypoints_publisher = self.create_publisher(NavPath, waypoints_topic, 10)
		self.grabber_publisher 	 = self.create_publisher(Int8MultiArray, str(self.get_parameter('grabber_topic').value), 10)
		self._navigate_client 	 = ActionClient(self, NavigateToPose, self.navigate_action_name)
		self._publish_grabber(False, False)

		# Other
		self.waypoints: list[CoverageWaypoint] = []
		self._latest_pose: PoseStamped | None = None
		self._running = False
		self._paused = False
		self._pause_pending = False
		self._active_index = -1
		self._goal_handle = None
		self._goal_generation = 0
		self._goal_kind: str | None = None
		self._goal_target: tuple[float, float, float] | None = None
		self._next_waypoint_index = 0
		self._home_pose: tuple[float, float, float] | None = None
		self._at_home = False
		self._return_reason: str | None = None
		self._detected_queue: deque[DetectedObject] = deque()
		self._detection_states: dict[int, str] = {}
		self._active_detection: DetectedObject | None = None
		self._held_objects: list[DetectedObject] = []
		self._found_count = 0
		self._retrieved_count = 0
		self._dropped_count = 0
		self._servo_active = False
		self._magnet_active = False
		self._pickup_timer = None
		self._pickup_motion_interrupted = False
		self._nav_wait_started_at = None
		self._phase = 'idle'
		self._phase_before_pause = 'idle'
		self._spin_client = ActionClient(self, Spin, self.spin_action_name)
		self._spin_wait_started_at = None
		self._spin_remaining_yaw_rad = 0.0
		self._spin_interrupted = False

		# Shared interface names are included so a user can operate the node
		# without first reading the source.
		self.get_logger().info(
			f'\n\nMission Planner is ready.\n'
			f'Command topic: {command_topic}\n'
			f'Status topic:  {status_topic}\n'
			f'Waypoints:     {waypoints_topic}\n'
			f'Density updates: {density_update_topic}\n'
			f'Vision detections: {vision_topic}\n'
			f'Nav2 action:   {self.navigate_action_name}\n\n'
			f'Commands:\n'
			f'  create - rebuild the ordered waypoint plan\n'
			f'  start  - create if needed, then run the mission\n'
			f'  pause  - pause navigation or pickup motion\n'
			f'  resume - resume the paused mission action\n'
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

	def vision_callback(self, message: String) -> None:
		"""Queue each new, map-framed detection once for pickup."""
		if not self.pickup_mode_enabled:
			return
		try:
			payload = json.loads(message.data)
		except json.JSONDecodeError as error:
			self.get_logger().warning(f'Ignoring invalid vision JSON: {error}')
			return
		if not isinstance(payload, dict) or not isinstance(payload.get('detections', []), list):
			self.get_logger().warning('Ignoring vision payload with invalid detections')
			return

		for detection in payload.get('detections', []):
			if not isinstance(detection, dict):	continue
			try:
				detection_id = int(detection['id'])
				x = float(detection['x'])
				y = float(detection['y'])
				frame_id = str(detection['frame_id'])
				if not math.isfinite(x) or not math.isfinite(y):
					raise ValueError('coordinates must be finite')
			except (KeyError, TypeError, ValueError) as error:
				self.get_logger().warning(
					f'Ignoring invalid vision detection: {error}'
				)
				continue
			if frame_id != self.map_frame_id:
				self.get_logger().warning(
					f'Ignoring detection {detection_id}: expected frame '
					f'{self.map_frame_id!r}, got {frame_id!r}'
				)
				continue
			if detection_id in self._detection_states:
				continue
			if len(self._detected_queue) >= self.detected_object_queue_limit:
				self.get_logger().warning(
					f'Detection queue is full; ignoring detection {detection_id}'
				)
				continue

			detected_object = DetectedObject(detection_id, x, y, frame_id)
			self._detected_queue.append(detected_object)
			self._detection_states[detection_id] = 'found'
			self._found_count += 1
			self._publish_status(
				f'found detection {detection_id}; '
				f'queued={len(self._detected_queue)}'
			)

	def _publish_grabber(self, servo: bool, magnet: bool) -> None:
		"""Publish servo and magnet states as [servo, magnet]."""
		self._servo_active = servo
		self._magnet_active = magnet
		message = Int8MultiArray()
		message.data = [int(servo), int(magnet)]
		self.grabber_publisher.publish(message)

	def _publish_status(self, status: str, color: str = GREEN) -> None:
		message = String()
		message.data = status
		self.status_publisher.publish(message)
		self.get_logger().info(f"{color}{status}{RESET}")

	def _publish_waypoints(self) -> None:
		RADIUS = 0.30	# Ideally same size as xy_goal_tolerance
		msg = Marker()
		msg.header.stamp = self.get_clock().now().to_msg()
		msg.header.frame_id = self.map_frame_id
		msg.ns = 'explore_waypoints'
		msg.id = 0
		msg.type = Marker.SPHERE_LIST
		msg.action = Marker.ADD
		msg.pose.orientation.w = 1.0
		msg.scale.x = RADIUS;	msg.scale.y = RADIUS;	msg.scale.z = RADIUS
		msg.color.r = 0.1	;	msg.color.g = 0.6	;	msg.color.b = 1.0	;	msg.color.a = 1.0

		# Every waypoint is a Point in the Marker Object
		for waypoint in self.waypoints[:50]:
			pt = Point()
			pt.x = float(waypoint.world_x_m)	;	pt.y = float(waypoint.world_y_m)	;	pt.z = 0.05
			msg.points.append(pt)
		self.waypoints_publisher.publish(msg)

	def create_waypoints(self) -> None:
		"""
		Build the mission plan:
		1. Load the newest saved SLAM map.
		2. Inflate obstacles and build a travel graph.
		3. Align reward data to the SLAM grid, or use uniform coverage if unavailable.
		4. Find valid camera views and greedily maximize reward.
		5. Order views and publish them as Nav2 poses.
		"""
		if self._running:
			self._stop_mission(publish_status=False)

		slam_map_path = get_latest_map_path(self.map_dir, self.nav2_map_name)
		if slam_map_path is None:
			raise FileNotFoundError(
				f"No SLAM map named {self.nav2_map_name!r} found in {self.map_dir}"
			)

		meta = load_slam_map_metadata(slam_map_path)
		origin = meta.get('origin')
		if not isinstance(origin, list) or len(origin) < 2:
			raise ValueError(f"SLAM map metadata lacks an origin: {slam_map_path}")

		# The map's own resolution is authoritative: using it prevents a
		# parameterized resolution from being out of step with every saved
		# map cell. Rebuild the field-of-view offsets for that resolution.
		map_resolution_m = float(meta.get('resolution', self.resolution_m))
		if not math.isfinite(map_resolution_m) or map_resolution_m <= 0.0:	raise ValueError(f"SLAM map has invalid resolution: {slam_map_path}")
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
		free_mask = build_free_mask(slam_grid, self.resolution_m, self.rover_radius_m, self.obstacle_threshold, self.treat_unknown_as_blocked, self.inflation_padding_m)
		travel_graph, cell_to_node = build_travel_graph(free_mask, self.resolution_m, self.allow_diagonal)

		grid_height, grid_width = slam_grid.shape
		origin_x_m = float(origin[0])
		origin_y_m = float(origin[1])
		roi_mask = build_roi_mask(grid_height, grid_width, self.resolution_m, origin_x_m, origin_y_m, self.roi_bounds_m)
		has_density_map = False
		if self.density_map_path:
			try:
				self.density_map_path, reward_grid, reward_origin_x_m, reward_origin_y_m, reward_resolution_m = load_density_map(density_map_path=self.density_map_path)
				density_grid = align_reward_grid(reward_grid, reward_resolution_m, reward_origin_x_m, reward_origin_y_m, grid_height, grid_width, self.resolution_m, origin_x_m, origin_y_m)
				has_density_map = True
			except FileNotFoundError:
				self.density_map_path = ''

		candidate_views = get_valid_views(free_mask, roi_mask, self.observation_stride, slam_grid, self.cone_offsets, self.heading_deg)

		start_cell_rc = None
		if self._latest_pose is not None:
			pose = self._latest_pose.pose
			pose_col = int(math.floor((pose.position.x - origin_x_m) / self.resolution_m))
			pose_row = int(math.floor((pose.position.y - origin_y_m) / self.resolution_m))
			pose_cell = (pose_row, pose_col)
			if pose_cell in cell_to_node: start_cell_rc = pose_cell

		self.waypoints = build_coverage_waypoints(free_mask, candidate_views, roi_mask, travel_graph, cell_to_node, self.resolution_m, origin_x_m, origin_y_m, self.max_waypoints, start_cell_rc, self.min_marginal_gain, 1e-6, self.greedy_coverage_ratio, self.novelty_boost, self.novelty_mult)
		self._publish_waypoints()
		self._publish_status(f'Created {len(self.waypoints)} waypoints')

		# Determine waypoint building type (removed due to time constraints)
		# if has_density_map:
		# 	ratio = self.greedy_coverage_ratio if self.use_ratio_on_density else None
		# 	self.waypoints = build_ordered_waypoints(candidate_views, density_grid, roi_mask, travel_graph, cell_to_node, self.resolution_m, origin_x_m, origin_y_m, self.max_waypoints, start_cell_rc, self.min_marginal_gain, ratio)
		# 	mode_label = 'density-guided'
		# else:
		# 	self.waypoints = build_coverage_waypoints(free_mask, candidate_views, roi_mask, travel_graph, cell_to_node, self.resolution_m, origin_x_m, origin_y_m, self.max_waypoints, start_cell_rc, self.min_marginal_gain, 1e-6, self.greedy_coverage_ratio, self.novelty_boost, self.novelty_mult)
		# 	mode_label = 'coverage'
		# self._publish_status(f'Created {len(self.waypoints)} {mode_label} waypoints')

	def _send_waypoint(self, index: int) -> None:
		if index < 0 or index >= len(self.waypoints):
			self._waypoints_complete()
			return

		self._active_index = index
		waypoint = self.waypoints[index]
		self._send_navigation_goal(
			waypoint.world_x_m,
			waypoint.world_y_m,
			waypoint.yaw_rad,
			'waypoint',
			f'waypoint {index + 1}/{len(self.waypoints)}',
		)

	def _send_spin_goal(self, yaw_rad: float, description: str) -> None:
		if not self._spin_client.server_is_ready():
			now = self.get_clock().now()
			if self._spin_wait_started_at is None:
				self._spin_wait_started_at = now
				self._phase = 'waiting_for_spin'
				self._publish_status(f'Waiting for Nav2 Spin action server: {self.spin_action_name}')
				return
			if (now - self._spin_wait_started_at).nanoseconds / 1e9 < self.action_wait_timeout_sec:
				return
			self._spin_wait_started_at = None
			self._running = False
			self._phase = 'error'
			self._publish_status(f'Nav2 Spin action server unavailable: {self.spin_action_name}')
			return

		self._spin_wait_started_at = None
		self._goal_kind = 'spin'
		self._spin_remaining_yaw_rad = yaw_rad
		self._spin_interrupted = False
		self._phase = 'rotating_on_waypoint'
		self._goal_generation += 1
		generation = self._goal_generation

		goal = Spin.Goal()
		goal.target_yaw = float(yaw_rad)
		allowance_sec = max(5.0, (2.0 * math.pi / max(self.rotation_speed_on_waypoint_rad, 0.1)) * 3.0)
		sec = int(allowance_sec)
		goal.time_allowance = Duration(sec=sec, nanosec=int((allowance_sec - sec) * 1e9))
		goal.disable_collision_checks = False

		future = self._spin_client.send_goal_async(goal)
		future.add_done_callback(lambda f: self._goal_response_callback(f, generation))
		self._publish_status(f'sending {description}')

	def _send_navigation_goal(self, x: float, y: float, yaw: float, kind: str, description: str) -> None:
		# if not self._navigate_client.wait_for_server(timeout_sec=self.action_wait_timeout_sec):
		# 	if kind == 'pickup':	self._requeue_active_detection()
		# 	self._running = False
		# 	self._phase = 'error'
		# 	self._publish_status(f'Nav2 action server unavailable: {self.navigate_action_name}')
		# 	return

		if not self._navigate_client.server_is_ready():
			now = self.get_clock().now()
			if self._nav_wait_started_at is None:
				self._nav_wait_started_at = now
				self._phase = 'waiting_for_nav2'
				self._publish_status(f'Waiting for Nav2 action server: {self.navigate_action_name}', YELLOW)
				return

			elapsed = (now - self._nav_wait_started_at).nanoseconds / 1e9
			if elapsed < self.action_wait_timeout_sec:
				# Let the executor keep spinning and try again on the next timer tick
				return

			# Timed out cleanly without blocking the node
			if kind == 'pickup':
				self._requeue_active_detection()
			self._nav_wait_started_at = None
			self._running = False
			self._phase = 'error'
			self._publish_status(f'Nav2 action server unavailable: {self.navigate_action_name}', RED)
			return

		# Server is ready — clear the timer and send the goal immediately
		self._nav_wait_started_at = None

		self._goal_kind = kind
		self._goal_target = (x, y, yaw)
		if kind != 'home':	self._at_home = False
		self._phase = {
			'waypoint': 'navigating_waypoint',
			'pickup': 'navigating_to_pickup',
			'home': 'returning_home',
		}[kind]
		self._goal_generation += 1
		generation = self._goal_generation

		goal = NavigateToPose.Goal()
		goal.pose.header.stamp = self.get_clock().now().to_msg()
		goal.pose.header.frame_id = self.map_frame_id
		goal.pose.pose.position.x = x
		goal.pose.pose.position.y = y
		goal.pose.pose.orientation.z = math.sin(yaw * 0.5)
		goal.pose.pose.orientation.w = math.cos(yaw * 0.5)
		goal_future = self._navigate_client.send_goal_async(goal)
		goal_future.add_done_callback(lambda future: self._goal_response_callback(future, generation))
		self._publish_status(f'Sending {description}')

	def _goal_response_callback(self, future, generation: int) -> None:
		goal_handle = future.result()
		if generation != self._goal_generation:
			if goal_handle.accepted:			goal_handle.cancel_goal_async()
			return
		if not goal_handle.accepted:			self._navigation_failed('Nav2 rejected the active goal'); return

		self._goal_handle = goal_handle
		result_future = goal_handle.get_result_async()
		result_future.add_done_callback(lambda result: self._goal_result_callback(result, generation))
		if self._paused or self._pause_pending:	goal_handle.cancel_goal_async()

	def _goal_result_callback(self, future, generation: int) -> None:
		if generation != self._goal_generation:
			return
		self._goal_handle = None
		if self._pause_pending:
			self._pause_pending = False
			if self._running and not self._paused:	self._resend_active_goal()
			else:									self._publish_status(f'paused during {self._phase_before_pause}', YELLOW)
			return
		if self._paused:							self._publish_status(f'paused during {self._phase_before_pause}', YELLOW); return
		if not self._running:						return

		result = future.result()
		if result.status != GoalStatus.STATUS_SUCCEEDED:
			self._navigation_failed(f'Nav2 {self._goal_kind or "active"} goal failed with status {result.status}')
			return

		completed_kind = self._goal_kind
		self._goal_kind = None
		self._goal_target = None
		if   completed_kind == 'waypoint':
			if self.full_rotation_on_waypoint:
				self._send_spin_goal(2.0 * math.pi, f'full rotation at waypoint {self._active_index + 1}/{len(self.waypoints)}')
			else:
				self._next_waypoint_index = self._active_index + 1
				self._process_queue_or_waypoints()
		elif completed_kind == 'spin':
			self._spin_remaining_yaw_rad = 0.0
			self._next_waypoint_index = self._active_index + 1
			self._process_queue_or_waypoints()
		elif completed_kind == 'pickup':
			self._start_pickup_motion()
		elif completed_kind == 'home':
			self._at_home = True
			return_reason = self._return_reason or 'mission'
			self._return_reason = None
			self._drop_held_objects()
			self._publish_status(f'returned home ({return_reason})')
			self._process_queue_or_waypoints()

	def _navigation_failed(self, reason: str) -> None:
		if self._goal_kind == 'pickup':
			self._requeue_active_detection()
		self._goal_kind = None
		self._goal_target = None
		self._running = False
		self._phase = 'error'
		self._publish_grabber(False, bool(self._held_objects))
		self._publish_status(reason)

	def _resend_active_goal(self) -> None:
		if self._goal_kind == 'spin':
			self._send_spin_goal(self._spin_remaining_yaw_rad, 'resume spin')
			return
		if self._goal_kind is None or self._goal_target is None:
			self._process_queue_or_waypoints()
			return
		kind = self._goal_kind
		description = (
			f'waypoint {self._active_index + 1}/{len(self.waypoints)}'
			if kind == 'waypoint'
			else ('pickup target' if kind == 'pickup' else 'home')
		)
		self._send_navigation_goal(*self._goal_target, kind, description)

	def _cancel_active_goal(self) -> None:
		if self._goal_handle is not None:
			self._goal_handle.cancel_goal_async()

	def _cancel_pickup_timer(self) -> None:
		if self._pickup_timer is not None:
			self._pickup_timer.cancel()
			self.destroy_timer(self._pickup_timer)
			self._pickup_timer = None

	def _start_pickup_motion(self) -> None:
		if self._active_detection is None:
			self._navigation_failed('Pickup target was lost before grabber activation')
			return
		self._phase = 'pickup_motion'
		self._pickup_motion_interrupted = False
		self._publish_grabber(True, True)
		self._pickup_timer = self.create_timer(self.pickup_servo_duration_sec, self._complete_pickup_motion)
		self._publish_status(f'grabbing detection {self._active_detection.id}')

	def _complete_pickup_motion(self) -> None:
		self._cancel_pickup_timer()
		detected_object = self._active_detection
		if detected_object is None:								self._navigation_failed('Pickup target was lost during grabber motion'); return
		self._held_objects.append(detected_object)
		self._detection_states[detected_object.id] = 'retrieved'
		self._retrieved_count += 1
		self._active_detection = None
		self._publish_grabber(False, True)
		self._publish_status(f'retrieved detection {detected_object.id} | holding={len(self._held_objects)}')
		if len(self._held_objects) >= self.pickup_batch_size:	self._begin_return_home('batch')
		else:													self._process_queue_or_waypoints()

	def _requeue_active_detection(self) -> None:
		if self._active_detection is not None:
			self._detected_queue.appendleft(self._active_detection)
			self._active_detection = None

	def _process_queue_or_waypoints(self) -> None:
		if not self._running or self._paused:	return
		if len(self._held_objects) >= self.pickup_batch_size:	self._begin_return_home('batch'); return
		if self.pickup_mode_enabled and self._detected_queue:
			self._active_detection = self._detected_queue.popleft()
			pose = self._latest_pose.pose if self._latest_pose is not None else None
			yaw = 0.0
			if pose is not None:
				yaw = math.atan2(
					self._active_detection.y - pose.position.y,
					self._active_detection.x - pose.position.x,
				)
			self._send_navigation_goal(
				self._active_detection.x,
				self._active_detection.y,
				yaw,
				'pickup',
				f'detection {self._active_detection.id}',
			)
			return
		self._send_waypoint(self._next_waypoint_index)

	def _begin_return_home(self, reason: str) -> None:
		if self._home_pose is None:
			self._running = False
			self._phase = 'error'
			self._publish_status('cannot return home: mission start pose is unavailable')
			return
		self._return_reason = reason
		self._send_navigation_goal(*self._home_pose, 'home', 'home to drop off')

	def _drop_held_objects(self) -> None:
		if not self._held_objects:
			self._publish_grabber(False, False)
			return
		for detected_object in self._held_objects:
			self._detection_states[detected_object.id] = 'dropped'
		dropped_now = len(self._held_objects)
		self._dropped_count += dropped_now
		self._held_objects.clear()
		self._publish_grabber(False, False)
		self._publish_status(
			f'dropped off {dropped_now} objects; '
			f'total dropped={self._dropped_count}'
		)

	def _waypoints_complete(self) -> None:
		if self._held_objects or (self.go_home_after_waypoints and not self._at_home):
			self._begin_return_home('complete')
			return
		self._finish_mission()

	def _finish_mission(self) -> None:
		self._running = False
		self._paused = False
		self._phase = 'complete'
		self._publish_grabber(False, bool(self._held_objects))
		self._publish_status(
			f'mission complete: found={self._found_count}, '
			f'retrieved={self._retrieved_count}, dropped={self._dropped_count}, '
			f'queued={len(self._detected_queue)}, holding={len(self._held_objects)}'
		)

	def _start_mission(self) -> None:
		if self._running:
			self._publish_status('mission is already running')
			return
		if not self.waypoints and (
			self.density_map_path
			or not (self.pickup_mode_enabled and self._detected_queue)
		):
			self.create_waypoints()
		if not self.waypoints and not (
			self.pickup_mode_enabled and self._detected_queue
		):
			self._publish_status('cannot start: no waypoints or queued detections')
			return
		if self.pickup_mode_enabled or self.go_home_after_waypoints:
			if self._latest_pose is None:
				self._publish_status('cannot start: waiting for the mission start pose')
				return
			if self._latest_pose.header.frame_id != self.map_frame_id:
				self._publish_status(
					f'cannot start: mission start pose is not in {self.map_frame_id!r}'
				)
				return
			pose = self._latest_pose.pose
			orientation = pose.orientation
			self._home_pose = (
				pose.position.x,
				pose.position.y,
				math.atan2(
					2.0 * (
						orientation.w * orientation.z
						+ orientation.x * orientation.y
					),
					1.0 - 2.0 * (
						orientation.y * orientation.y
						+ orientation.z * orientation.z
					),
				),
			)
			self._at_home = True
		self._running = True
		self._paused = False
		self._pause_pending = False
		self._active_index = -1
		self._next_waypoint_index = 0
		self._phase = 'running'
		self._process_queue_or_waypoints()

	def _stop_mission(self, publish_status: bool = True) -> None:
		self._goal_generation += 1
		self._cancel_active_goal()
		self._cancel_pickup_timer()
		self._requeue_active_detection()
		self._goal_handle = None
		self._goal_kind = None
		self._goal_target = None
		self._running = False
		self._paused = False
		self._pause_pending = False
		self._pickup_motion_interrupted = False
		self._active_index = -1
		self._phase = 'stopped'
		self._spin_interrupted = False
		self._spin_remaining_yaw_rad = 0.0
		self._publish_grabber(False, bool(self._held_objects))
		if publish_status:
			self._publish_status('mission stopped')

	def command_callback(self, message: String) -> None:
		command = message.data.strip().lower()
		try:
			if   command == 'create':	self.create_waypoints()
			elif command == 'start':	self._start_mission()
			elif command == 'pause':
				if not self._running:			self._publish_status('mission is not running'); return
				if self._goal_kind == 'spin':	self._spin_interrupted = True
				self._phase_before_pause = self._phase
				self._paused = True
				self._phase = 'paused'
				if self._pickup_timer is not None:
					self._cancel_pickup_timer()
					self._pickup_motion_interrupted = True
					self._publish_grabber(False, bool(self._held_objects))
				self._pause_pending = self._goal_kind is not None
				self._cancel_active_goal()
				self._publish_status(f'paused during {self._phase_before_pause}')
			elif command == 'resume':
				if not self._running:	self._publish_status('mission is not running'); return
				self._paused = False
				self._phase = self._phase_before_pause
				if self._pause_pending:		return
				if self._pickup_motion_interrupted:		self._start_pickup_motion()
				elif self._spin_interrupted:			self._send_spin_goal(self._spin_remaining_yaw_rad, 'resume spin')
				else:									self._resend_active_goal()
			elif command in ('stop', 'quit', 'exit'):	self._stop_mission()
			elif command == 'status':
				state = 'paused' if self._paused else ('running' if self._running else self._phase)
				self._publish_status(
					f'{state}: phase={self._phase}, '
					f'waypoints={len(self.waypoints)}, '
					f'active={self._active_index + 1}, '
					f'found={self._found_count}, '
					f'retrieved={self._retrieved_count}, '
					f'dropped={self._dropped_count}, '
					f'queued={len(self._detected_queue)}, '
					f'holding={len(self._held_objects)}'
				)
			else:	self._publish_status(f'unknown command {message.data!r}; expected create, start, pause, resume, stop, or status')
		except (OSError, ValueError, KeyError) as error:
			self._running = False
			self._paused = False
			self._phase = 'error'
			self._publish_status(f'mission planner error: {error}')


def main() -> None:
	rclpy.init()
	node = MissionPlanner()
	try:
		rclpy.spin(node)
	finally:
		node.destroy_node()
		rclpy.shutdown()