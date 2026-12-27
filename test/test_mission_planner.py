from collections import deque
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

import ff_magpie_ros.mission_planner as mission_planner
from ff_magpie_ros.mission_planner import DetectedObject, MissionPlanner


def _bare_planner() -> MissionPlanner:
    planner = MissionPlanner.__new__(MissionPlanner)
    planner.pickup_mode_enabled = True
    planner.map_frame_id = 'map'
    planner._detected_queue = deque()
    planner._detection_states = {}
    planner._found_count = 0
    planner.detected_object_queue_limit = 10
    planner.get_logger = lambda: SimpleNamespace(warning=lambda message: None)
    planner._publish_status = lambda message: None
    return planner


def test_vision_callback_queues_only_new_map_detections() -> None:
    planner = _bare_planner()
    payload = {
        'detections': [
            {'id': 7, 'x': 1.25, 'y': -0.5, 'frame_id': 'map'},
            {'id': 7, 'x': 1.25, 'y': -0.5, 'frame_id': 'map'},
            {'id': 8, 'x': 2.0, 'y': 1.0, 'frame_id': 'odom'},
        ],
    }

    planner.vision_callback(SimpleNamespace(data=json.dumps(payload)))

    assert list(planner._detected_queue) == [
        DetectedObject(id=7, x=1.25, y=-0.5, frame_id='map'),
    ]
    assert planner._found_count == 1


@pytest.mark.parametrize('density_map_path', ['', '/missing/density.npz'])
def test_create_waypoints_falls_back_to_slam_when_density_map_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    density_map_path: str,
) -> None:
    planner = MissionPlanner.__new__(MissionPlanner)
    planner._running = False
    planner.map_dir = Path('/tmp/maps')
    planner.nav2_map_name = 'slam'
    planner.resolution_m = 1.0
    planner.range_min_m = 0.0
    planner.range_max_m = 1.0
    planner.fov_rad = 1.0
    planner.heading_deg = []
    planner.rover_radius_m = 0.1
    planner.obstacle_threshold = 50
    planner.treat_unknown_as_blocked = True
    planner.allow_diagonal = False
    planner.roi_bounds_m = (0.0, 0.0, 0.0, 0.0)
    planner.observation_stride = 1
    planner.cone_offsets = {}
    planner._latest_pose = None
    planner.max_waypoints = 10
    planner.min_marginal_gain = 1e-6
    planner.density_map_path = density_map_path
    planner._publish_waypoints = lambda: None
    planner._publish_status = lambda message: None

    slam_grid = np.array([[0, 0], [0, 0]], dtype=np.int8)
    free_mask = np.ones((2, 2), dtype=bool)
    roi_mask = np.ones((2, 2), dtype=bool)
    captured_density: list[np.ndarray] = []

    monkeypatch.setattr(
        mission_planner,
        'get_latest_map_path',
        lambda map_dir, map_name: Path('/tmp/maps/slam_001.yaml'),
    )
    monkeypatch.setattr(
        mission_planner,
        'load_slam_map_metadata',
        lambda path: {'origin': [0.0, 0.0], 'resolution': 1.0},
    )
    monkeypatch.setattr(mission_planner, 'load_slam_grid', lambda path: slam_grid)
    monkeypatch.setattr(mission_planner, 'build_free_mask', lambda *args: free_mask)
    monkeypatch.setattr(
        mission_planner,
        'build_travel_graph',
        lambda *args: (None, {(0, 0): 0, (0, 1): 1, (1, 0): 2, (1, 1): 3}),
    )
    monkeypatch.setattr(mission_planner, 'build_roi_mask', lambda *args: roi_mask)
    monkeypatch.setattr(mission_planner, 'get_valid_views', lambda *args: [])

    def missing_density(*args: object, **kwargs: object) -> tuple:
        raise FileNotFoundError

    monkeypatch.setattr(mission_planner, 'load_density_map', missing_density)

    def build_waypoints(*args: object, **kwargs: object) -> list[object]:
        captured_density.append(np.asarray(args[1]))
        return [object()]

    monkeypatch.setattr(mission_planner, 'build_ordered_waypoints', build_waypoints)

    planner.create_waypoints()

    assert len(captured_density) == 1
    np.testing.assert_array_equal(
        captured_density[0],
        np.ones((2, 2), dtype=np.float64),
    )
    assert len(planner.waypoints) == 1


def test_pickup_queue_is_serviced_before_the_next_waypoint() -> None:
    planner = _bare_planner()
    planner._running = True
    planner._paused = False
    planner._held_objects = []
    planner.pickup_batch_size = 3
    planner._latest_pose = None
    detection = DetectedObject(id=9, x=2.0, y=3.0, frame_id='map')
    planner._detected_queue.append(detection)
    goals: list[tuple[object, ...]] = []
    planner._send_navigation_goal = lambda *args: goals.append(args)
    planner._send_waypoint = lambda index: goals.append(('waypoint', index))

    planner._process_queue_or_waypoints()

    assert goals == [(2.0, 3.0, 0.0, 'pickup', 'detection 9')]


def test_pickup_completion_tracks_retrieval_and_triggers_batch_return() -> None:
    planner = _bare_planner()
    detection = DetectedObject(id=11, x=1.0, y=1.0, frame_id='map')
    planner._active_detection = detection
    planner._held_objects = []
    planner._detection_states = {11: 'found'}
    planner._retrieved_count = 0
    planner.pickup_batch_size = 1
    planner._pickup_timer = None
    grabber_states: list[tuple[bool, bool]] = []
    return_reasons: list[str] = []
    planner._cancel_pickup_timer = lambda: None
    planner._publish_grabber = lambda servo, magnet: grabber_states.append(
        (servo, magnet)
    )
    planner._publish_status = lambda message: None
    planner._begin_return_home = return_reasons.append

    planner._complete_pickup_motion()

    assert planner._held_objects == [detection]
    assert planner._detection_states[11] == 'retrieved'
    assert planner._retrieved_count == 1
    assert grabber_states == [(False, True)]
    assert return_reasons == ['batch']


def test_drop_off_clears_magnet_and_marks_objects_dropped() -> None:
    planner = _bare_planner()
    detection = DetectedObject(id=12, x=0.0, y=0.0, frame_id='map')
    planner._held_objects = [detection]
    planner._detection_states = {12: 'retrieved'}
    planner._dropped_count = 0
    grabber_states: list[tuple[bool, bool]] = []
    planner._publish_grabber = lambda servo, magnet: grabber_states.append(
        (servo, magnet)
    )
    planner._publish_status = lambda message: None

    planner._drop_held_objects()

    assert planner._held_objects == []
    assert planner._detection_states[12] == 'dropped'
    assert planner._dropped_count == 1
    assert grabber_states == [(False, False)]
