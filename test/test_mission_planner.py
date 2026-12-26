from collections import deque
import json
from types import SimpleNamespace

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
