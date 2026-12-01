# Copyright 2025 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import cast

from ff_magpie_ros import ethernet_reader as ethernet_reader_module
from ff_magpie_ros.ethernet_reader import (
    detection_map_coordinates,
    EthernetReader,
    save_tracked_detections,
    TrackedDetections,
)

import pytest

from std_msgs.msg import String


def test_detection_map_coordinates_applies_robot_pose() -> None:
    x, y = detection_map_coordinates(2.0, 0.0, 0.0, (1.0, 2.0, math.pi / 2))

    assert x == pytest.approx(1.0)
    assert y == pytest.approx(4.0)


def test_store_telemetry_aggregates_same_id_by_confidence() -> None:
    reader = EthernetReader.__new__(EthernetReader)
    reader.robot_pose = (1.0, 2.0, 0.0)
    reader.robot_pose_frame = 'map'
    reader.dataset = {}
    payloads = [
        {
            'detections': [{
                'id': 7,
                'distance_m': 1.0,
                'angle_x_deg': 0.0,
                'angle_y_deg': 0.0,
                'confidence': 0.25,
            }],
        },
        {
            'detections': [{
                'id': 7,
                'distance_m': 3.0,
                'angle_x_deg': 0.0,
                'angle_y_deg': 0.0,
                'confidence': 0.75,
            }],
        },
    ]

    for payload in payloads:
        EthernetReader.store_telemetry(reader, payload)

    stored = reader.dataset[7]
    assert stored.x == pytest.approx(3.5)
    assert stored.y == pytest.approx(2.0)
    assert stored.conf_avg == pytest.approx(0.5)
    assert stored.conf_highest == pytest.approx(0.75)
    assert stored.frame_id == 'map'
    assert payloads[0]['detections'][0]['frame_id'] == 'map'
    assert stored.first_seen.tzinfo == timezone.utc
    assert stored.last_seen >= stored.first_seen
    assert payloads[0]['detections'][0]['x'] == pytest.approx(2.0)
    assert payloads[0]['detections'][0]['y'] == pytest.approx(2.0)


def test_process_pending_telemetry_counts_detections_without_pose() -> None:
    warnings: list[str] = []
    reader = EthernetReader.__new__(EthernetReader)
    reader.pending_payloads = [(
        {
            'detections': [{
                'id': 42,
                'distance_m': 2.0,
                'angle_x_deg': 0.0,
                'angle_y_deg': 0.0,
                'confidence': 0.8,
            }],
        },
        'camera',
        9000,
    )]
    reader.payload_lock = threading.Lock()
    reader.robot_pose = None
    reader.robot_pose_frame = None
    reader.dataset = {}
    reader.telemetry_packets_received = 1
    reader.telemetry_packets_processed = 0
    reader.detections_received = 0
    reader.detections_stored = 0
    reader.detections_skipped_without_pose = 0
    reader.empty_detection_packets = 0
    reader._last_warn_time = {}
    reader._log_periodic_summary = lambda: None
    setattr(
        reader,
        'get_logger',
        lambda: SimpleNamespace(
            warning=warnings.append,
            info=lambda message: None,
        ),
    )
    setattr(
        reader,
        'telemetry_publisher',
        SimpleNamespace(publish=lambda message: None),
    )

    EthernetReader.process_pending_telemetry(
        cast(EthernetReader, reader),
        publish=False,
    )

    assert reader.dataset == {}
    assert reader.detections_received == 1
    assert reader.detections_stored == 0
    assert reader.detections_skipped_without_pose == 1
    assert any('waiting for a framed /slam_toolbox/pose' in msg
               for msg in warnings)


def test_process_pending_telemetry_publishes_processed_debug_detections() -> None:
    debug_messages: list[String] = []
    reader = EthernetReader.__new__(EthernetReader)
    reader.pending_payloads = [(
        {
            'detections': [{
                'id': 42,
                'distance_m': 2.0,
                'angle_x_deg': 0.0,
                'angle_y_deg': 0.0,
                'confidence': 0.8,
            }],
        },
        'camera',
        9000,
    )]
    reader.payload_lock = threading.Lock()
    reader.robot_pose = (1.0, 2.0, 0.0)
    reader.robot_pose_frame = 'map'
    reader.dataset = {}
    reader.telemetry_packets_received = 1
    reader.telemetry_packets_processed = 0
    reader.detections_received = 0
    reader.detections_stored = 0
    reader.detections_skipped_without_pose = 0
    reader.empty_detection_packets = 0
    reader._last_warn_time = {}
    reader._log_periodic_summary = lambda: None
    reader.telemetry_publisher = SimpleNamespace(publish=lambda message: None)
    reader.debug_detections_publisher = SimpleNamespace(
        publish=debug_messages.append,
    )

    EthernetReader.process_pending_telemetry(
        cast(EthernetReader, reader),
    )

    assert len(debug_messages) == 1
    published = json.loads(debug_messages[0].data)
    assert published['detections'][0]['frame_id'] == 'map'
    assert published['detections'][0]['x'] == pytest.approx(3.0)
    assert published['detections'][0]['y'] == pytest.approx(2.0)


def test_main_flushes_pending_telemetry_before_saving(
    monkeypatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    dataset: dict[int, TrackedDetections] = {}
    logger = SimpleNamespace(
        info=lambda message: None,
        warning=lambda message: None,
    )
    reader = EthernetReader.__new__(EthernetReader)
    reader.pending_payloads = [(
        {
            'detections': [{
                'id': 7,
                'distance_m': 1.0,
                'angle_x_deg': 0.0,
                'angle_y_deg': 0.0,
                'confidence': 0.8,
            }],
        },
        'camera',
        9000,
    )]
    reader.payload_lock = threading.Lock()
    reader.robot_pose = (0.0, 0.0, 0.0)
    reader.robot_pose_frame = 'map'
    reader.dataset = dataset
    reader.telemetry_packets_received = 1
    reader.telemetry_packets_processed = 0
    reader.detections_received = 0
    reader.detections_stored = 0
    reader.detections_skipped_without_pose = 0
    reader.empty_detection_packets = 0
    reader._log_periodic_summary = lambda: None
    setattr(reader, 'get_logger', lambda: logger)
    setattr(
        reader,
        'telemetry_publisher',
        SimpleNamespace(publish=lambda message: None),
    )
    setattr(
        reader,
        'debug_detections_publisher',
        SimpleNamespace(publish=lambda message: None),
    )
    setattr(reader, 'close', lambda: events.append('close'))
    setattr(reader, 'destroy_node', lambda: events.append('destroy'))

    def save_dataset(
        saved_dataset: dict[int, TrackedDetections],
        output_dir: str,
        prefix: str,
    ) -> Path:
        assert 7 in saved_dataset
        events.append('save')
        return tmp_path / 'tracked.csv'

    reader.csv_output_dir = str(tmp_path)
    reader.csv_file_prefix = 'tracked'

    def interrupt_spin(_node) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ethernet_reader_module.rclpy, 'init', lambda args: None)
    monkeypatch.setattr(
        ethernet_reader_module.rclpy,
        'spin',
        interrupt_spin,
    )
    monkeypatch.setattr(ethernet_reader_module.rclpy, 'ok', lambda: False)
    monkeypatch.setattr(
        ethernet_reader_module,
        'EthernetReader',
        lambda: reader,
    )
    monkeypatch.setattr(
        ethernet_reader_module,
        'save_tracked_detections',
        save_dataset,
    )

    ethernet_reader_module.main()

    assert events.index('close') < events.index('save')
    assert events[-1] == 'destroy'
    assert list(dataset) == [7]
    assert reader.telemetry_packets_processed == 1
    assert reader.detections_stored == 1


def test_save_to_csv_writes_timestamped_dataset(tmp_path: Path) -> None:
    timestamp = datetime(2026, 11, 25, 4, 0, tzinfo=timezone.utc)
    dataset = {
        7: TrackedDetections(
            id=7,
            first_seen=timestamp,
            last_seen=timestamp,
            frame_id='map',
            x=1.5,
            y=2.5,
            conf_avg=0.7,
            conf_highest=0.9,
        ),
    }

    csv_path = save_tracked_detections(dataset, str(tmp_path), 'detections')

    assert csv_path.parent == tmp_path
    assert csv_path.name.startswith('detections_')
    with csv_path.open(newline='', encoding='utf-8') as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert rows == [{
        'id': '7',
        'first_seen': timestamp.isoformat(),
        'last_seen': timestamp.isoformat(),
        'frame_id': 'map',
        'x': '1.5',
        'y': '2.5',
        'conf_avg': '0.7',
        'conf_highest': '0.9',
        'observation_count': '1',
    }]


def test_save_to_csv_raises_if_written_rows_do_not_verify(
    monkeypatch,
    tmp_path: Path,
) -> None:
    timestamp = datetime(2026, 11, 25, 4, 0, tzinfo=timezone.utc)
    dataset = {
        7: TrackedDetections(
            id=7,
            first_seen=timestamp,
            last_seen=timestamp,
            frame_id='map',
            x=1.5,
            y=2.5,
            conf_avg=0.7,
            conf_highest=0.9,
        ),
    }
    monkeypatch.setattr(
        ethernet_reader_module.csv,
        'DictReader',
        lambda csv_file: iter(()),
    )

    with pytest.raises(
        csv.Error,
        match='expected 1 detection rows, found 0',
    ):
        save_tracked_detections(dataset, str(tmp_path), 'detections')


@pytest.mark.parametrize('command', ['quit', 'exit'])
def test_exit_command_requests_context_shutdown(
    monkeypatch,
    command: str,
) -> None:
    context = object()
    reader = SimpleNamespace(
        context=context,
        get_logger=lambda: SimpleNamespace(info=lambda message: None),
    )
    shutdown_calls: list[object] = []
    monkeypatch.setattr(
        'ff_magpie_ros.ethernet_reader.rclpy.try_shutdown',
        lambda context: shutdown_calls.append(context),
    )

    EthernetReader.command_callback(
        cast(EthernetReader, reader),
        cast(String, SimpleNamespace(data=command)),
    )

    assert shutdown_calls == [context]
