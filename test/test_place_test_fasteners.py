import cv2

from ff_magpie_ros.scripts.place_test_fasteners import (
    FastenerPlacement,
    SlamMap,
    build_figure,
    build_free_mask,
    build_origin_exclusion_mask,
    build_roi_mask,
    choose_fastener_locations,
    load_slam_map,
    resolve_origin_exclusion_radius,
    resolve_roi_bounds,
)

import numpy as np

import pytest


def test_load_slam_map_converts_pgm_to_flipped_occupancy_grid(
    tmp_path,
) -> None:
    image = np.array([[255, 0], [127, 255]], dtype=np.uint8)
    image_path = tmp_path / 'map.pgm'
    map_path = tmp_path / 'map.yaml'
    assert cv2.imwrite(str(image_path), image)
    map_path.write_text(
        'image: map.pgm\n'
        'resolution: 0.5\n'
        'origin: [-2.0, 3.0, 0.0]\n'
        'occupied_thresh: 0.65\n'
        'free_thresh: 0.2\n',
        encoding='utf-8',
    )

    slam_map = load_slam_map(map_path)

    np.testing.assert_array_equal(
        slam_map.occupancy,
        np.array([[-1, 0], [0, 100]], dtype=np.int8),
    )
    assert (slam_map.origin_x, slam_map.origin_y, slam_map.resolution) == (
        -2.0,
        3.0,
        0.5,
    )


def test_free_mask_inflates_walls_and_map_boundary() -> None:
    occupancy = np.zeros((9, 9), dtype=np.int8)
    occupancy[4, 4] = 100

    free_mask = build_free_mask(
        occupancy,
        resolution_m=1.0,
        wall_clearance_m=2.0,
        padding_m=0.0,
    )

    assert not free_mask[4, 4]
    assert not free_mask[4, 2]
    assert not free_mask[3, 3]
    assert free_mask[2, 2]
    assert not free_mask[0, 4]


def test_roi_mask_uses_world_cell_centers_and_zero_disables_roi() -> None:
    all_map = build_roi_mask(3, 3, 1.0, -1.5, -1.5, (0.0, 0.0, 0.0, 0.0))
    center_only = build_roi_mask(
        3,
        3,
        1.0,
        -1.5,
        -1.5,
        (-0.1, 0.1, -0.1, 0.1),
    )

    assert np.all(all_map)
    np.testing.assert_array_equal(
        center_only,
        np.array(
            [
                [False, False, False],
                [False, True, False],
                [False, False, False],
            ]
        ),
    )


def test_roi_edges_are_inflated_as_walls() -> None:
    occupancy = np.zeros((8, 8), dtype=np.int8)
    roi_mask = build_roi_mask(
        8,
        8,
        1.0,
        0.0,
        0.0,
        (2.0, 5.0, 2.0, 5.0),
    )

    free_mask = build_free_mask(
        occupancy,
        resolution_m=1.0,
        wall_clearance_m=1.0,
        padding_m=0.0,
        roi_mask=roi_mask,
    )

    assert not free_mask[2, 3]
    assert free_mask[3, 3]
    assert not free_mask[3, 1]


def test_origin_exclusion_mask_rejects_nearby_cell_centers() -> None:
    mask = build_origin_exclusion_mask(
        3,
        3,
        resolution_m=1.0,
        origin_x_m=-1.5,
        origin_y_m=-1.5,
        exclusion_radius_m=0.6,
    )

    assert not mask[1, 1]
    assert mask[0, 0]


def test_roi_and_origin_defaults_resolve_from_mission_config() -> None:
    mission_config = {
        'roi_limits_m': {
            'min_x': -2.0,
            'max_x': 3.0,
            'min_y': -1.0,
            'max_y': 4.0,
        },
        'origin_exclusion_radius_m': 1.25,
    }

    assert resolve_roi_bounds(mission_config, None) == (
        -2.0,
        3.0,
        -1.0,
        4.0,
    )
    assert resolve_origin_exclusion_radius(mission_config, None) == 1.25


def test_fastener_locations_are_spaced_and_use_cell_centers() -> None:
    free_mask = np.ones((15, 15), dtype=bool)

    placements, requested_count = choose_fastener_locations(
        free_mask,
        origin_x=-2.0,
        origin_y=1.0,
        resolution_m=0.5,
        min_spacing_m=2.0,
        target_area_per_fastener_m2=1000.0,
        fastener_count=5,
    )

    assert requested_count == 5
    assert len(placements) == 5
    assert all(placement.x % 0.5 == 0.25 for placement in placements)
    assert all(placement.y % 0.5 == 0.25 for placement in placements)
    for index, first in enumerate(placements):
        for second in placements[index + 1:]:
            assert np.hypot(first.x - second.x, first.y - second.y) >= 2.0


def test_fastener_count_is_estimated_from_safe_area() -> None:
    placements, requested_count = choose_fastener_locations(
        np.ones((4, 4), dtype=bool),
        origin_x=0.0,
        origin_y=0.0,
        resolution_m=0.5,
        min_spacing_m=0.0,
        target_area_per_fastener_m2=1.0,
    )

    assert requested_count == 4
    assert len(placements) == 4


def test_placement_rejects_an_empty_safe_area() -> None:
    with pytest.raises(ValueError, match='No safe fastener locations'):
        choose_fastener_locations(
            np.zeros((3, 3), dtype=bool),
            origin_x=0.0,
            origin_y=0.0,
            resolution_m=1.0,
            min_spacing_m=1.0,
            target_area_per_fastener_m2=1.0,
        )


def test_figure_labels_fasteners_with_world_coordinates() -> None:
    slam_map = SlamMap(
        occupancy=np.zeros((2, 2), dtype=np.int8),
        origin_x=1.0,
        origin_y=-1.0,
        resolution=0.5,
        frame_id='map',
    )
    placement = FastenerPlacement(row=0, col=0, x=1.25, y=-0.75)

    figure = build_figure(
        slam_map,
        np.ones((2, 2), dtype=bool),
        [placement],
        roi_bounds_m=(0.0, 2.0, -1.0, 1.0),
        origin_exclusion_radius_m=0.5,
    )

    assert figure.data[-1].text == ('#1<br>(1.25, -0.75)',)
    assert list(figure.data[-1].x) == [1.25]
    assert list(figure.data[-1].y) == [-0.75]
    assert [trace.name for trace in figure.data] == [
        'SLAM map',
        'Safe area',
        'ROI',
        'Origin no-spawn radius',
        'Fasteners',
    ]
