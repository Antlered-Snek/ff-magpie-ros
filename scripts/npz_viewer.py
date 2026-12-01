import numpy as np
import plotly.graph_objects as go

# 1. Load the NPZ file
file_directory = "/home/anteleredsnek/.ros/ff_magpie/dataset_histogram/"
file_name = "detection_prize_histogram_20261201T064040_243561Z.npz"
data = np.load(file_directory + file_name)

# 2. Extract the 2D density grid and scalar metadata (.item() extracts 0D scalars)
density = data['density']  # Shape: (14, 44) -> (rows/Y, cols/X)
origin_x = float(data['origin_x'].item())
origin_y = float(data['origin_y'].item())
resolution = float(data['resolution'].item())
frame_id = str(data['frame_id'].item())

# 3. Reconstruct real-world X and Y axis coordinates from origin & resolution
rows, cols = density.shape  # rows = 14 (Y), cols = 44 (X)
x_coords = origin_x + np.arange(cols) * resolution
y_coords = origin_y + np.arange(rows) * resolution

# 4. Plot the 3D Surface
fig = go.Figure(
    data=[
        go.Surface(
            z=density*100,  # Plotly maps rows to Y and cols to X automatically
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
