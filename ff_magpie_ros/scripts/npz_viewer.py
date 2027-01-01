"""View an NPZ histogram as an interactive 3D surface."""

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import yaml

# NPZ viewer tutorial:
# Run `python3 ff_magpie_ros/scripts/npz_viewer.py` to load the default histogram,
# found under ~/.ros/ff_magpie/<mission location>/dataset_histogram.
# To view another file, pass its path as the optional first argument, for example:
# `python3 ff_magpie_ros/scripts/npz_viewer.py /path/to/histogram.npz`.
# The file must contain a 2D `density` array and scalar `origin_x`, `origin_y`,
# `resolution`, and `frame_id` values. The viewer rebuilds the meter-based axes
# from the origin and resolution, then opens an interactive Plotly 3D surface.


# Config
HEIGHT_MULT = 20.0





parser = argparse.ArgumentParser(description='View an NPZ histogram as a 3D surface.')
parser.add_argument(
    'npz_path',
    nargs='?',
    type=Path,
    help='NPZ file to view (defaults to the configured histogram).',
)
args = parser.parse_args()

if args.npz_path is None:
    script_path = Path(__file__).resolve()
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
    file_directory = (
        Path.home() / '.ros' / 'ff_magpie' / mission['location'] / 'dataset_histogram'
    )
    file_name = 'detection_prize_histogram_20261201T070705_937661Z.npz'
    file_path = file_directory / file_name
else:
    file_path = args.npz_path.expanduser()

data = np.load(file_path)

# 2. Extract the 2D density grid and scalar metadata (.item() extracts 0D scalars)
density = data['density']
origin_x = float(data['origin_x'].item())
origin_y = float(data['origin_y'].item())
resolution = float(data['resolution'].item())
frame_id = str(data['frame_id'].item())

# 3. Reconstruct real-world X and Y axis coordinates from origin & resolution
rows, cols = density.shape	# Shape: (rows/y, cols/x)
x_coords = origin_x + np.arange(cols) * resolution
y_coords = origin_y + np.arange(rows) * resolution

# 4. Plot the 3D Surface
fig = go.Figure(
    data=[
        go.Surface(
            z=density*HEIGHT_MULT,  # Plotly maps rows to Y and cols to X automatically
            x=x_coords,
            y=y_coords,
            colorscale='Viridis',
        )
    ]
)

fig.update_layout(
    title=f'3D Density Histogram (Frame: {frame_id})',
    scene=dict(
        xaxis_title='X (m)',
        yaxis_title='Y (m)',
        zaxis_title='Density (%)',
        # Keep X and Y proportions accurate to real-world meters (44 vs 14)
        aspectmode='data',
    ),
)

fig.show()
