"""Choose and visualize safe fastener test locations on a ROS SLAM map."""

# Tutorial:
# Set roi_limits_m in config/mission.yaml to min/max world coordinates. The
# rectangle is treated as walls; set every bound to 0 to disable the ROI.
# Set origin_exclusion_radius_m to keep fasteners outside a circle centered at
# world coordinate (0, 0). CLI options can override both settings.
#
# Examples:
# 1. Use mission defaults, show the map, and save an interactive HTML copy:
#    python3 ff_magpie_ros/scripts/place_test_fasteners.py --save-html \
#      /tmp/fasteners.html
# 2. Override ROI and origin exclusion radius for one run:
#    python3 ff_magpie_ros/scripts/place_test_fasteners.py \
#      --roi 1 5 -2 3 --origin-exclusion-radius 1.5

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2

import numpy as np

import plotly.graph_objects as go

from scipy.ndimage import binary_dilation, distance_transform_edt

import yaml

# Configs
DEFAULT_MAP_PREFIX = 'nav2_map'
DEFAULT_OBSTACLE_THRESHOLD = 50
DEFAULT_WALL_CLEARANCE_M = 0.0
DEFAULT_PADDING_M = 0.15
DEFAULT_MIN_SPACING_M = 0.3
DEFAULT_TARGET_AREA_M2 = 0.3
DEFAULT_ORIGIN_EXCLUSION_RADIUS_M = 0.8


@dataclass(frozen=True)
class SlamMap:
    occupancy: np.ndarray
    origin_x: float
    origin_y: float
    resolution: float
    frame_id: str


@dataclass(frozen=True)
class FastenerPlacement:
    row: int
    col: int
    x: float
    y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Automatically place safe, spaced fastener test points '
            'on a SLAM map.'
        )
    )
    map_group = parser.add_argument_group('map input')
    map_group.add_argument(
        '--map',
        dest='map_yaml',
        type=Path,
        help=(
            'SLAM map YAML path; defaults to the latest map in the mission '
            'location.'
        ),
    )
    map_group.add_argument(
        '--mission-file',
        type=Path,
        help=(
            'Mission YAML containing location_dir '
            '(auto-detected by default).'
        ),
    )
    map_group.add_argument(
        '--map-prefix',
        default=DEFAULT_MAP_PREFIX,
        help=(
            'Filename prefix for automatic map resolution '
            f'(default: {DEFAULT_MAP_PREFIX}).'
        ),
    )

    placement_group = parser.add_argument_group('placement')
    placement_group.add_argument(
        '--fastener-count',
        type=int,
        help=(
            'Requested number of fasteners; by default it is estimated from '
            'safe area.'
        ),
    )
    placement_group.add_argument(
        '--target-area-per-fastener',
        type=float,
        default=DEFAULT_TARGET_AREA_M2,
        metavar='M2',
        help='Safe map area represented by each automatically chosen fastener '
        f'(default: {DEFAULT_TARGET_AREA_M2:g} m^2).',
    )
    placement_group.add_argument(
        '--min-spacing',
        type=float,
        default=DEFAULT_MIN_SPACING_M,
        metavar='METERS',
        help=(
            'Minimum distance between fasteners '
            f'(default: {DEFAULT_MIN_SPACING_M:g} m).'
        ),
    )
    placement_group.add_argument(
        '--wall-clearance',
        type=float,
        default=DEFAULT_WALL_CLEARANCE_M,
        metavar='METERS',
        help=(
            'Minimum clearance from occupied/unknown cells '
            f'(default: {DEFAULT_WALL_CLEARANCE_M:g} m).'
        ),
    )
    placement_group.add_argument(
        '--padding',
        type=float,
        default=DEFAULT_PADDING_M,
        metavar='METERS',
        help=(
            'Extra map clearance added to wall-clearance '
            f'(default: {DEFAULT_PADDING_M:g} m).'
        ),
    )
    placement_group.add_argument(
        '--obstacle-threshold',
        type=int,
        default=DEFAULT_OBSTACLE_THRESHOLD,
        help=(
            'Occupancy values at or above this value are blocked '
            f'(default: {DEFAULT_OBSTACLE_THRESHOLD}).'
        ),
    )
    placement_group.add_argument(
        '--unknown-as-free',
        action='store_true',
        help=(
            'Allow placement in unknown map cells; unknown cells are blocked '
            'by default.'
        ),
    )
    placement_group.add_argument(
        '--roi',
        type=float,
        nargs=4,
        metavar=('MIN_X', 'MAX_X', 'MIN_Y', 'MAX_Y'),
        help=(
            'Override configured ROI bounds in map-frame meters; four zero '
            'values disable the ROI.'
        ),
    )
    placement_group.add_argument(
        '--origin-exclusion-radius',
        type=float,
        metavar='METERS',
        help=(
            'Override the no-spawn radius centered at world (0, 0); '
            'defaults to mission config.'
        ),
    )

    display_group = parser.add_argument_group('display')
    display_group.add_argument(
        '--save-html',
        type=Path,
        help='Save the interactive map and coordinates to this HTML file.',
    )
    display_group.add_argument(
        '--no-show',
        action='store_true',
        help='Do not open the figure (requires --save-html).',
    )
    display_group.add_argument(
        '--label-precision',
        type=int,
        default=2,
        help='Decimal places shown in coordinate labels (default: 2).',
    )
    return parser.parse_args()


def resolve_mission_file(
    script_path: Path, explicit_path: Path | None
) -> Path:
    if explicit_path is not None:
        path = explicit_path.expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'Mission file does not exist: {path}')
        return path

    for parent in script_path.resolve().parents:
        candidate = parent / 'config' / 'mission.yaml'
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f'Could not locate config/mission.yaml from {script_path}; '
        'use --mission-file.'
    )


def load_mission_config(mission_file: Path) -> dict[str, object]:
    mission = yaml.safe_load(mission_file.read_text(encoding='utf-8'))
    if not isinstance(mission, dict):
        raise ValueError(f'Invalid mission file: {mission_file}')
    return mission


def resolve_map_path(
    explicit_path: Path | None,
    mission_config: dict[str, object],
    map_prefix: str,
) -> Path:
    if explicit_path is not None:
        path = explicit_path.expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'Map YAML does not exist: {path}')
        return path

    location_dir = mission_config.get('location_dir')
    if not isinstance(location_dir, str):
        raise ValueError(
            'Mission file must define a string location_dir to resolve a map.'
        )
    map_dir = Path(location_dir).expanduser() / 'map'
    candidates = sorted(map_dir.glob(f'{map_prefix}_*.yaml'))
    if not candidates:
        raise FileNotFoundError(
            f'No {map_prefix}_*.yaml map found in {map_dir}; '
            'use --map to select a map.'
        )
    return candidates[-1]


def resolve_roi_bounds(
    mission_config: dict[str, object],
    roi_override: list[float] | None,
) -> tuple[float, float, float, float] | None:
    if roi_override is not None:
        if len(roi_override) != 4:
            raise ValueError('ROI override must contain four bounds.')
        limits = (
            roi_override[0],
            roi_override[1],
            roi_override[2],
            roi_override[3],
        )
    else:
        roi = mission_config.get('roi_limits_m')
        if roi is None:
            return None
        if not isinstance(roi, dict):
            raise ValueError('Mission roi_limits_m must be a mapping.')
        limits = (
            float(roi.get('min_x', 0.0)),
            float(roi.get('max_x', 0.0)),
            float(roi.get('min_y', 0.0)),
            float(roi.get('max_y', 0.0)),
        )

    if not all(math.isfinite(value) for value in limits):
        raise ValueError('ROI bounds must be finite.')
    if limits == (0.0, 0.0, 0.0, 0.0):
        return None
    if limits[0] > limits[1] or limits[2] > limits[3]:
        raise ValueError('ROI minimum bounds must not exceed maximum bounds.')
    return limits


def resolve_origin_exclusion_radius(
    mission_config: dict[str, object],
    radius_override: float | None,
) -> float:
    configured_radius = DEFAULT_ORIGIN_EXCLUSION_RADIUS_M
    try:
        radius = float(
            radius_override
            if radius_override is not None
            else configured_radius
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            'origin_exclusion_radius_m must be a number.'
        ) from error
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError(
            'Origin exclusion radius must be finite and non-negative.'
        )
    return radius


def build_roi_mask(
    grid_height: int,
    grid_width: int,
    resolution_m: float,
    origin_x_m: float,
    origin_y_m: float,
    roi_bounds_m: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Mark cell centers inside configured world-coordinate ROI bounds."""
    if roi_bounds_m is None or roi_bounds_m == (0.0, 0.0, 0.0, 0.0):
        return np.ones((grid_height, grid_width), dtype=bool)
    min_x, max_x, min_y, max_y = roi_bounds_m
    cols_x = origin_x_m + (np.arange(grid_width) + 0.5) * resolution_m
    rows_y = origin_y_m + (np.arange(grid_height) + 0.5) * resolution_m
    inside_x = (cols_x >= min_x) & (cols_x <= max_x)
    inside_y = (rows_y >= min_y) & (rows_y <= max_y)
    return np.outer(inside_y, inside_x)


def build_origin_exclusion_mask(
    grid_height: int,
    grid_width: int,
    resolution_m: float,
    origin_x_m: float,
    origin_y_m: float,
    exclusion_radius_m: float,
) -> np.ndarray:
    """Exclude cell centers within a radius of world coordinate (0, 0)."""
    if not math.isfinite(exclusion_radius_m) or exclusion_radius_m < 0.0:
        raise ValueError(
            'Origin exclusion radius must be finite and non-negative.'
        )
    cols_x = origin_x_m + (np.arange(grid_width) + 0.5) * resolution_m
    rows_y = origin_y_m + (np.arange(grid_height) + 0.5) * resolution_m
    distance_squared = rows_y[:, None] ** 2 + cols_x[None, :] ** 2
    return distance_squared >= exclusion_radius_m**2


def load_slam_map(map_yaml: Path) -> SlamMap:
    """Load Nav2 YAML/PGM using mission_planner's occupancy conversion."""
    map_yaml = map_yaml.expanduser().resolve()
    metadata = yaml.safe_load(map_yaml.read_text(encoding='utf-8'))
    if not isinstance(metadata, dict):
        raise ValueError(f'Invalid SLAM map metadata: {map_yaml}')

    required = (
        'image',
        'resolution',
        'origin',
        'occupied_thresh',
        'free_thresh',
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(
            f'Map metadata {map_yaml} is missing: {", ".join(missing)}'
        )

    image_path = Path(str(metadata['image']))
    if not image_path.is_absolute():
        image_path = map_yaml.parent / image_path
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f'SLAM map image not found: {image_path}')
    if image.ndim != 2:
        raise ValueError(f'Expected a single-channel PGM image: {image_path}')

    resolution = float(metadata['resolution'])
    origin = metadata['origin']
    free_threshold = float(metadata['free_thresh'])
    occupied_threshold = float(metadata['occupied_thresh'])
    if (
        not math.isfinite(resolution)
        or resolution <= 0.0
        or not isinstance(origin, (list, tuple))
        or len(origin) < 2
        or not 0.0 <= free_threshold <= 1.0
        or not 0.0 <= occupied_threshold <= 1.0
        or free_threshold >= occupied_threshold
    ):
        raise ValueError(
            f'Map metadata has invalid geometry or thresholds: {map_yaml}'
        )
    origin_x, origin_y = float(origin[0]), float(origin[1])
    if not math.isfinite(origin_x) or not math.isfinite(origin_y):
        raise ValueError(f'Map origin must be finite: {map_yaml}')

    occupancy_probability = (
        255.0 - np.flipud(image).astype(np.float32)
    ) / 255.0
    if bool(metadata.get('negate', 0)):
        occupancy_probability = 1.0 - occupancy_probability

    occupancy = np.full(occupancy_probability.shape, -1, dtype=np.int8)
    occupancy[occupancy_probability > occupied_threshold] = 100
    occupancy[occupancy_probability < free_threshold] = 0
    return SlamMap(
        occupancy=occupancy,
        origin_x=origin_x,
        origin_y=origin_y,
        resolution=resolution,
        frame_id=str(metadata.get('frame_id', 'map')),
    )


def build_free_mask(
    occupancy: np.ndarray,
    resolution_m: float,
    wall_clearance_m: float,
    padding_m: float,
    obstacle_threshold: int = DEFAULT_OBSTACLE_THRESHOLD,
    unknown_as_free: bool = False,
    roi_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build safe cells using mission_planner's circular inflation."""
    if occupancy.ndim != 2 or occupancy.size == 0:
        raise ValueError('Occupancy grid must be a non-empty 2D array.')
    if (
        not math.isfinite(resolution_m)
        or resolution_m <= 0.0
        or not math.isfinite(wall_clearance_m)
        or wall_clearance_m < 0.0
        or not math.isfinite(padding_m)
        or padding_m < 0.0
    ):
        raise ValueError(
            'Resolution must be positive and clearances must be non-negative.'
        )
    if not 0 <= obstacle_threshold <= 100:
        raise ValueError('Obstacle threshold must be between 0 and 100.')
    if roi_mask is not None and roi_mask.shape != occupancy.shape:
        raise ValueError('ROI mask shape must match the occupancy grid.')

    occupied = occupancy >= obstacle_threshold
    unknown = occupancy < 0
    blocked = occupied | (unknown & (not unknown_as_free))
    if roi_mask is not None:
        blocked |= np.logical_not(roi_mask)
    inflation_radius = int(
        math.ceil((wall_clearance_m + padding_m) / resolution_m)
    )
    if inflation_radius == 0:
        return np.logical_not(blocked)

    row_grid, col_grid = np.ogrid[
        -inflation_radius:inflation_radius + 1,
        -inflation_radius:inflation_radius + 1,
    ]
    kernel = (
        row_grid * row_grid + col_grid * col_grid
        <= inflation_radius * inflation_radius
    )
    expanded_blocked = np.pad(blocked, inflation_radius, constant_values=True)
    inflated = binary_dilation(expanded_blocked, structure=kernel)
    return np.logical_not(
        inflated[
            inflation_radius:inflation_radius + occupancy.shape[0],
            inflation_radius:inflation_radius + occupancy.shape[1],
        ]
    )


def choose_fastener_locations(
    free_mask: np.ndarray,
    origin_x: float,
    origin_y: float,
    resolution_m: float,
    min_spacing_m: float,
    target_area_per_fastener_m2: float,
    fastener_count: int | None = None,
) -> tuple[list[FastenerPlacement], int]:
    """Spread points over safe cells, starting in the clearest area."""
    if free_mask.ndim != 2 or free_mask.size == 0:
        raise ValueError('Free mask must be a non-empty 2D array.')
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        raise ValueError('Map resolution must be positive and finite.')
    if not math.isfinite(min_spacing_m) or min_spacing_m < 0.0:
        raise ValueError('Minimum spacing must be non-negative and finite.')
    if (
        not math.isfinite(target_area_per_fastener_m2)
        or target_area_per_fastener_m2 <= 0.0
    ):
        raise ValueError(
            'Target area per fastener must be positive and finite.'
        )
    if fastener_count is not None and fastener_count <= 0:
        raise ValueError('Fastener count must be a positive integer.')

    candidate_cells = np.argwhere(free_mask)
    if candidate_cells.size == 0:
        raise ValueError(
            'No safe fastener locations remain; reduce wall clearance/padding '
            'or check the map.'
        )

    estimated_count = max(
        1,
        int(
            math.ceil(
                candidate_cells.shape[0]
                * resolution_m**2
                / target_area_per_fastener_m2
            )
        ),
    )
    requested_count = (
        fastener_count if fastener_count is not None else estimated_count
    )
    count = min(requested_count, candidate_cells.shape[0])

    cell_clearance = distance_transform_edt(free_mask, sampling=resolution_m)
    clearance_scores = cell_clearance[
        candidate_cells[:, 0], candidate_cells[:, 1]
    ]
    selected_indices = [int(np.argmax(clearance_scores))]
    candidate_rows = candidate_cells[:, 0].astype(np.float64)
    candidate_cols = candidate_cells[:, 1].astype(np.float64)
    nearest_distance_squared = (
        candidate_rows - candidate_rows[selected_indices[0]]
    ) ** 2 + (candidate_cols - candidate_cols[selected_indices[0]]) ** 2
    spacing_cells = min_spacing_m / resolution_m

    while len(selected_indices) < count:
        eligible = nearest_distance_squared >= spacing_cells**2
        eligible[selected_indices] = False
        if not np.any(eligible):
            break
        scores = np.where(eligible, nearest_distance_squared, -1.0)
        selected = int(np.argmax(scores))
        selected_indices.append(selected)
        distance_squared = (candidate_rows - candidate_rows[selected]) ** 2 + (
            candidate_cols - candidate_cols[selected]
        ) ** 2
        nearest_distance_squared = np.minimum(
            nearest_distance_squared, distance_squared
        )

    placements = []
    for index in selected_indices:
        row, col = map(int, candidate_cells[index])
        placements.append(
            FastenerPlacement(
                row=row,
                col=col,
                x=origin_x + (col + 0.5) * resolution_m,
                y=origin_y + (row + 0.5) * resolution_m,
            )
        )
    return placements, requested_count


def build_figure(
    slam_map: SlamMap,
    free_mask: np.ndarray,
    placements: list[FastenerPlacement],
    label_precision: int = 2,
    obstacle_threshold: int = DEFAULT_OBSTACLE_THRESHOLD,
    roi_bounds_m: tuple[float, float, float, float] | None = None,
    origin_exclusion_radius_m: float = DEFAULT_ORIGIN_EXCLUSION_RADIUS_M,
) -> go.Figure:
    rows, cols = slam_map.occupancy.shape
    x = slam_map.origin_x + (np.arange(cols) + 0.5) * slam_map.resolution
    y = slam_map.origin_y + (np.arange(rows) + 0.5) * slam_map.resolution
    display_grid = np.where(
        slam_map.occupancy < 0,
        0.5,
        np.where(slam_map.occupancy >= obstacle_threshold, 1.0, 0.0),
    )
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=x,
            y=y,
            z=display_grid,
            zmin=0,
            zmax=1,
            colorscale=[
                [0.0, '#f4f4f4'],
                [0.499, '#f4f4f4'],
                [0.5, '#999999'],
                [0.75, '#999999'],
                [0.751, '#202020'],
                [1.0, '#202020'],
            ],
            showscale=False,
            name='SLAM map',
            hovertemplate=(
                'X: %{x:.2f} m<br>Y: %{y:.2f} m<extra>SLAM map</extra>'
            ),
        )
    )
    fig.add_trace(
        go.Heatmap(
            x=x,
            y=y,
            z=np.where(free_mask, 1.0, np.nan),
            colorscale=[[0, '#47b881'], [1, '#47b881']],
            opacity=0.28,
            showscale=False,
            name='Safe area',
            hoverinfo='skip',
        )
    )
    if roi_bounds_m is not None and roi_bounds_m != (0.0, 0.0, 0.0, 0.0):
        min_x, max_x, min_y, max_y = roi_bounds_m
        fig.add_trace(
            go.Scatter(
                x=[min_x, max_x, max_x, min_x, min_x],
                y=[min_y, min_y, max_y, max_y, min_y],
                mode='lines',
                fill='toself',
                fillcolor='rgba(124, 58, 237, 0.08)',
                line={'color': '#7c3aed', 'width': 2, 'dash': 'dash'},
                name='ROI',
                hoverinfo='skip',
            )
        )
    if origin_exclusion_radius_m > 0.0:
        angles = np.linspace(0.0, 2.0 * math.pi, 65)
        fig.add_trace(
            go.Scatter(
                x=origin_exclusion_radius_m * np.cos(angles),
                y=origin_exclusion_radius_m * np.sin(angles),
                mode='lines',
                fill='toself',
                fillcolor='rgba(229, 72, 77, 0.10)',
                line={'color': '#e5484d', 'width': 1, 'dash': 'dot'},
                name='Origin no-spawn radius',
                hoverinfo='skip',
            )
        )
    if placements:
        labels = [
            f'#{index}<br>({placement.x:.{label_precision}f}, '
            f'{placement.y:.{label_precision}f})'
            for index, placement in enumerate(placements, start=1)
        ]
        fig.add_trace(
            go.Scatter(
                x=[placement.x for placement in placements],
                y=[placement.y for placement in placements],
                mode='markers+text',
                text=labels,
                textposition='top right',
                textfont={'size': 11, 'color': '#9f2d2d'},
                marker={
                    'size': 10,
                    'color': '#e5484d',
                    'line': {'width': 1, 'color': 'white'},
                },
                name='Fasteners',
                hovertemplate='Fastener: %{text}<extra></extra>',
            )
        )

    fig.update_yaxes(scaleanchor='x', scaleratio=1)
    fig.update_layout(
        title=(
            f'{len(placements)} fastener test locations '
            f'({slam_map.frame_id} frame)'
        ),
        xaxis_title='X (m)',
        yaxis_title='Y (m)',
        template='plotly_white',
        hovermode='closest',
    )
    return fig


def main() -> None:
    args = parse_args()
    if args.no_show and args.save_html is None:
        raise ValueError(
            '--no-show requires --save-html so the result is not discarded.'
        )
    if args.label_precision < 0:
        raise ValueError('--label-precision must be non-negative.')

    mission_file = resolve_mission_file(Path(__file__), args.mission_file)
    mission_config = load_mission_config(mission_file)
    map_path = resolve_map_path(
        args.map_yaml,
        mission_config,
        args.map_prefix,
    )
    slam_map = load_slam_map(map_path)
    roi_bounds = resolve_roi_bounds(mission_config, args.roi)
    origin_exclusion_radius = resolve_origin_exclusion_radius(
        mission_config,
        args.origin_exclusion_radius,
    )
    roi_mask = build_roi_mask(
        *slam_map.occupancy.shape,
        slam_map.resolution,
        slam_map.origin_x,
        slam_map.origin_y,
        roi_bounds,
    )
    free_mask = build_free_mask(
        slam_map.occupancy,
        slam_map.resolution,
        args.wall_clearance,
        args.padding,
        obstacle_threshold=args.obstacle_threshold,
        unknown_as_free=args.unknown_as_free,
        roi_mask=roi_mask,
    )
    free_mask &= build_origin_exclusion_mask(
        *slam_map.occupancy.shape,
        slam_map.resolution,
        slam_map.origin_x,
        slam_map.origin_y,
        origin_exclusion_radius,
    )
    placements, requested_count = choose_fastener_locations(
        free_mask,
        slam_map.origin_x,
        slam_map.origin_y,
        slam_map.resolution,
        args.min_spacing,
        args.target_area_per_fastener,
        args.fastener_count,
    )
    if len(placements) < requested_count:
        print(
            f'Placed {len(placements)} of {requested_count} '
            'requested fasteners: '
            'the remaining safe area cannot satisfy the minimum spacing.'
        )
    print(f'Map: {map_path}')
    print(f'Placed {len(placements)} fasteners (x, y in meters):')
    for index, placement in enumerate(placements, start=1):
        print(
            f'  #{index}: '
            f'({placement.x:.{args.label_precision}f}, '
            f'{placement.y:.{args.label_precision}f})'
        )

    figure = build_figure(
        slam_map,
        free_mask,
        placements,
        args.label_precision,
        args.obstacle_threshold,
        roi_bounds,
        origin_exclusion_radius,
    )
    if args.save_html is not None:
        output_path = args.save_html.expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(str(output_path), include_plotlyjs=True)
        print(f'Interactive map saved to {output_path}')
    if not args.no_show:
        figure.show()


if __name__ == '__main__':
    main()
