"""View an NPZ density histogram as a 3D surface or 2D overlay with SLAM map and poses."""

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
import re

import numpy as np
import plotly.graph_objects as go
import yaml

# Config
HISTOGRAM_HEIGHT	= 14.0
HISTOGRAM_OPACITY	= 1.0
MAP_WALL_HEIGHT		= 0.2
MAP_OPACITY			= 1.0
# MAP_OCCUPIED_THRESHOLD = 50

HISTOGRAM_DIR 	 = 'dataset_histogram'
MAP_DIR 		 = 'map'
HISTOGRAM_PREFIX = 'detection_prize_histogram_'
MAP_PREFIX 		 = 'nav2_map_'

LOCATION_DIR_NAME = 'location_dir'
TIMESTAMP_PATTERN = re.compile(r'^\d{8}T\d{6}_\d{6}Z$')

# Colors
SLAM_WALL_COLOR = "#95e47f"
SLAM_MAP_COLORSCALE = 'Whites'
HISTOGRAM_COLORSCALE = 'Viridis'


@dataclass
class Grid2D:
    values: np.ndarray
    origin_x: float
    origin_y: float
    resolution: float
    frame_id: str

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = self.values.shape
        x_coords = self.origin_x + np.arange(cols) * self.resolution
        y_coords = self.origin_y + np.arange(rows) * self.resolution
        return x_coords, y_coords

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = self.values.shape
        x_edges = self.origin_x + (np.arange(cols + 1) - 0.5) * self.resolution
        y_edges = self.origin_y + (np.arange(rows + 1) - 0.5) * self.resolution
        return x_edges, y_edges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='View an NPZ histogram and optional SLAM map/poses in 2D or 3D.'
    )
    parser.add_argument(
        '--mode',
        required=True,
        choices=('3d', '2d'),
        help='Visualization mode.',
    )
    parser.add_argument(
        '--histogram',
        dest='histogram_path',
        type=Path,
        help='Explicit NPZ histogram path; if omitted, resolves latest in mission dir.',
    )
    parser.add_argument(
        '--map',
        dest='map_yaml',
        type=Path,
        help='Explicit ROS map YAML path; if omitted, resolves latest in mission dir.',
    )
    parser.add_argument(
        '--threshold',
        dest='threshold',
        required=True,
        type=float,
        help='Minimum density value shown in 2D overlay.',
    )
    return parser.parse_args()


def resolve_mission_dir(script_path: Path) -> Path:
    config_directory = next(
        (
            parent / 'config'
            for parent in script_path.parents
            if (parent / 'config' / 'mission.yaml').is_file()
        ),
        None,
    )
    if config_directory is None:
        raise FileNotFoundError(f'Could not locate config/mission.yaml from {script_path}')
    with (config_directory / 'mission.yaml').open(encoding='utf-8') as mission_file:
        mission = yaml.safe_load(mission_file)
    return Path(mission[LOCATION_DIR_NAME]).expanduser()


def format_timestamped_filename(prefix: str, extension: str, timestamp: datetime | None = None) -> str:
    ext = extension if extension.startswith('.') else f'.{extension}'
    ts = (timestamp or datetime.now(UTC)).strftime('%Y%m%dT%H%M%S_%fZ')
    return f'{prefix}{ts}{ext}'


def resolve_artifact_path(
    explicit_path: Path | None,
    mission_dir: Path,
    directory_name: str,
    prefix: str,
    extension: str,
    *,
    required: bool = True,
) -> Path | None:
    if explicit_path is not None:
        return explicit_path.expanduser()

    ext = extension if extension.startswith('.') else f'.{extension}'
    artifact_dir = mission_dir / directory_name
    if not artifact_dir.is_dir():
        if not required:
            return None
        raise FileNotFoundError(f'Artifact directory does not exist: {artifact_dir}')

    candidates = sorted(
        (
            path
            for path in artifact_dir.glob(f'{prefix}*{ext}')
            if TIMESTAMP_PATTERN.match(path.stem.removeprefix(prefix))
        ),
        key=lambda p: p.name,
    )
    if not candidates:
        if not required:
            return None
        sample = format_timestamped_filename(prefix, ext)
        raise FileNotFoundError(f'No file matching {sample} found in {artifact_dir}')
    return candidates[-1]


def load_grid_npz(path: Path, value_key: str = 'density') -> Grid2D:
    required = {value_key, 'origin_x', 'origin_y', 'resolution', 'frame_id'}
    with np.load(path) as data:
        missing = required.difference(data.files)
        if missing:
            raise KeyError(f'Missing keys in {path}: {sorted(missing)}')
        return Grid2D(
            values=np.asarray(data[value_key], dtype=np.float64),
            origin_x=float(data['origin_x'].item()),
            origin_y=float(data['origin_y'].item()),
            resolution=float(data['resolution'].item()),
            frame_id=str(data['frame_id'].item()),
        )


def load_grid_pgm(yaml_path: Path) -> Grid2D:
    yaml_resolved = yaml_path.expanduser().resolve()
    cfg = yaml.safe_load(yaml_resolved.read_text(encoding='utf-8'))
    pgm_path = (yaml_resolved.parent / cfg['image']).resolve()

    with pgm_path.open('rb') as handle:
        magic = handle.readline().strip()
        if magic != b'P5':
            raise ValueError(f'Unsupported PGM format {magic!r} in {pgm_path}')
        line = handle.readline()
        while line.startswith(b'#'):
            line = handle.readline()
        cols, rows = map(int, line.split())
        maxval = int(handle.readline().strip())
        dtype = np.uint8 if maxval < 256 else np.uint16
        raw = np.frombuffer(handle.read(rows * cols * np.dtype(dtype).itemsize), dtype=dtype)

    grid = np.flipud(raw.reshape((rows, cols))).astype(np.float64) / float(maxval)
    origin_x, origin_y, *_ = cfg['origin']
    return Grid2D(
        values=grid,
        origin_x=float(origin_x),
        origin_y=float(origin_y),
        resolution=float(cfg['resolution']),
        frame_id=str(cfg.get('frame_id', 'map')),
    )


def add_pose_traces_2d(fig: go.Figure, poses: np.ndarray, arrow_len: float) -> None:
    fig.add_trace(go.Scatter(x=poses[:, 0], y=poses[:, 1], mode='lines', name='Trajectory'))
    px, py = poses[-1, 0], poses[-1, 1]
    fig.add_trace(
        go.Scatter(x=[px], y=[py], mode='markers', marker=dict(size=10), name='Current Pose')
    )
    if poses.shape[1] == 3:
        yaw = poses[-1, 2]
        fig.add_annotation(
            x=px + arrow_len * np.cos(yaw),
            y=py + arrow_len * np.sin(yaw),
            ax=px,
            ay=py,
            xref='x',
            yref='y',
            axref='x',
            ayref='y',
            showarrow=True,
            arrowhead=2,
        )


def add_pose_traces_3d(fig: go.Figure, poses: np.ndarray, z_offset: float) -> None:
    z_vals = np.full(len(poses), z_offset, dtype=np.float64)
    fig.add_trace(
        go.Scatter3d(
            x=poses[:, 0],
            y=poses[:, 1],
            z=z_vals,
            mode='lines',
            name='Trajectory',
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[poses[-1, 0]],
            y=[poses[-1, 1]],
            z=[z_offset],
            mode='markers',
            marker=dict(size=5),
            name='Current Pose',
        )
    )


def build_wall_mesh_trace(
    occupied: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    height: float,
    opacity: float = 0.7,
    name: str = 'SLAM Walls',
    include_bottom: bool = False,
) -> go.Mesh3d:
    """Build solid wall prisms: exposed vertical sides + top cap (and optional bottom)."""
    rows, cols = occupied.shape
    vertices: list[tuple[float, float, float]] = []
    i_idx: list[int] = []
    j_idx: list[int] = []
    k_idx: list[int] = []

    def add_quad(p0, p1, p2, p3) -> None:
        base = len(vertices)
        vertices.extend([p0, p1, p2, p3])
        i_idx.extend([base, base])
        j_idx.extend([base + 1, base + 2])
        k_idx.extend([base + 2, base + 3])

    for r in range(rows):
        for c in range(cols):
            if not occupied[r, c]:
                continue
            x0, x1 = float(x_edges[c]), float(x_edges[c + 1])
            y0, y1 = float(y_edges[r]), float(y_edges[r + 1])

            # Vertical side walls (exposed boundaries only)
            if r == 0 or not occupied[r - 1, c]:
                add_quad((x0, y0, 0.0), (x1, y0, 0.0), (x1, y0, height), (x0, y0, height))
            if r == rows - 1 or not occupied[r + 1, c]:
                add_quad((x1, y1, 0.0), (x0, y1, 0.0), (x0, y1, height), (x1, y1, height))
            if c == 0 or not occupied[r, c - 1]:
                add_quad((x0, y1, 0.0), (x0, y0, 0.0), (x0, y0, height), (x0, y1, height))
            if c == cols - 1 or not occupied[r, c + 1]:
                add_quad((x1, y0, 0.0), (x1, y1, 0.0), (x1, y1, height), (x1, y0, height))

            # Top cap (fills the inside of the wall when viewed from above)
            add_quad((x0, y0, height), (x1, y0, height), (x1, y1, height), (x0, y1, height))

            # Optional bottom cap (if inspecting from below)
            if include_bottom:
                add_quad((x0, y1, 0.0), (x1, y1, 0.0), (x1, y0, 0.0), (x0, y0, 0.0))

    if not vertices:
        return go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], name=name)

    arr = np.asarray(vertices, dtype=np.float64)
    return go.Mesh3d(
        x=arr[:, 0],
        y=arr[:, 1],
        z=arr[:, 2],
        i=i_idx,
        j=j_idx,
        k=k_idx,
        color=SLAM_WALL_COLOR,
        opacity=opacity,
        flatshading=False,
        lighting=dict(
            ambient=0.45,
            diffuse=0.75,
            specular=0.15,
            roughness=0.85,
            fresnel=0.05,
        ),
        lightposition=dict(x=10, y=-15, z=40),
        name=name,
    )

def build_figure(
    mode: str,
    hist: Grid2D,
    slam_map: Grid2D | None = None,
    threshold: float = 1e-6,
) -> go.Figure:
    fig = go.Figure()
    hx, hy = hist.axes()

    if mode == '2d':
        if slam_map is not None:
            sx, sy = slam_map.axes()
            fig.add_trace(
                go.Heatmap(
                    x=sx,
                    y=sy,
                    z=slam_map.values,
                    colorscale=SLAM_MAP_COLORSCALE,
                    showscale=False,
                    opacity=MAP_OPACITY,
                    name=f'SLAM ({slam_map.frame_id})',
                    hovertemplate='Map X: %{x:.2f} m<br>Y: %{y:.2f} m<br>Val: %{z:.2f}<extra></extra>',
                )
            )

        masked = np.where(hist.values > threshold, hist.values, np.nan)
        fig.add_trace(
            go.Heatmap(
                x=hx,
                y=hy,
                z=masked,
                colorscale=HISTOGRAM_COLORSCALE,
                opacity=HISTOGRAM_OPACITY if slam_map is not None else 1.0,
                colorbar=dict(title='Density (%)'),
                name=f'Histogram ({hist.frame_id})',
                hovertemplate='Hist X: %{x:.2f} m<br>Y: %{y:.2f} m<br>Density: %{z:.4f}<extra></extra>',
            )
        )
        # if poses is not None:
        #     add_pose_traces_2d(fig, poses, arrow_len=max(hist.resolution * 10.0, 0.5))

        fig.update_yaxes(scaleanchor='x', scaleratio=1)
        fig.update_layout(
            title=f'2D Viewer ({hist.frame_id})',
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
        )
        return fig

    if slam_map is not None:
        sx_edges, sy_edges = slam_map.edges()
        occupied = slam_map.values < threshold
        fig.add_trace(
            build_wall_mesh_trace(
                occupied=occupied,
                x_edges=sx_edges,
                y_edges=sy_edges,
                height=MAP_WALL_HEIGHT,
                opacity=MAP_OPACITY,
                name=f'SLAM Walls ({slam_map.frame_id})',
            )
        )

    fig.add_trace(
        go.Surface(
            x=hx,
            y=hy,
            z=hist.values * HISTOGRAM_HEIGHT,
            customdata=hist.values,
            colorscale=HISTOGRAM_COLORSCALE,
            opacity=HISTOGRAM_OPACITY if slam_map is not None else 1.0,
            name=f'Histogram ({hist.frame_id})',
            hovertemplate=(
                'X: %{x:.2f} m<br>Y: %{y:.2f} m<br>'
                'Density: %{customdata:.4f}<extra></extra>'
            ),
        )
    )
    # if poses is not None:
    #     add_pose_traces_3d(fig, poses, z_offset=MAP_WALL_HEIGHT)

    fig.update_layout(
        title=f'3D Viewer ({hist.frame_id})',
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Height / Density',
            aspectmode='data',
        ),
    )
    return fig


def main() -> None:
    args = parse_args()
    mission_dir = resolve_mission_dir(Path(__file__).resolve())

	# Get Paths
    hist_path = resolve_artifact_path(args.histogram_path, mission_dir, HISTOGRAM_DIR, HISTOGRAM_PREFIX, '.npz', required=True)
    map_path  = resolve_artifact_path(args.map_yaml, mission_dir, MAP_DIR, MAP_PREFIX, '.yaml', required=False)

	# Load Files
    hist	 = load_grid_npz(hist_path, value_key='density')
    slam_map = load_grid_pgm(map_path) if map_path is not None else None

	# Display Figure
    fig = build_figure(args.mode, hist, slam_map, args.threshold)
    fig.show()


if __name__ == '__main__':
    main()