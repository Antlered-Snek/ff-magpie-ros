"""Tests for the map-saving command contract."""

from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, call

import ff_magpie_ros.map_saver as map_saver

import pytest


def test_save_maps_runs_existing_slam_and_nav2_commands(
    monkeypatch, tmp_path: Path
) -> None:
    class FixedDateTime:
        @staticmethod
        def now(tz):
            return datetime(2025, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(map_saver, 'datetime', FixedDateTime)
    run = Mock()
    monkeypatch.setattr(map_saver.subprocess, 'run', run)

    messages = []
    map_saver.save_maps(tmp_path, 'slam_map', 'nav2_map', messages.append)

    timestamp = '20250102T030405_000000Z'
    slam_map_path = tmp_path / f'slam_map_{timestamp}'
    nav2_map_path = tmp_path / f'nav2_map_{timestamp}'
    assert run.call_args_list == [
        call([
            'ros2', 'service', 'call', '/slam_toolbox/serialize_map',
            'slam_toolbox/srv/SerializePoseGraph',
            f'{{filename: "{slam_map_path}"}}',
        ], capture_output=True, check=True),
        call([
            'ros2', 'run', 'nav2_map_server', 'map_saver_cli',
            '-f', str(nav2_map_path),
        ], capture_output=True, check=True),
    ]
    assert any(str(tmp_path) in message for message in messages)
    assert any(str(slam_map_path) in message for message in messages)
    assert any(str(nav2_map_path) in message for message in messages)
    assert any('1/2' in message for message in messages)
    assert any('2/2' in message for message in messages)


def test_save_maps_reports_and_propagates_command_failure(
    monkeypatch, tmp_path: Path
) -> None:
    run = Mock(
        side_effect=map_saver.subprocess.CalledProcessError(
            1, ['ros2', 'service', 'call'], stderr=b'service unavailable'
        )
    )
    monkeypatch.setattr(map_saver.subprocess, 'run', run)
    messages = []

    with pytest.raises(map_saver.subprocess.CalledProcessError):
        map_saver.save_maps(
            tmp_path, 'slam_map', 'nav2_map', messages.append, messages.append
        )

    assert any('Map save failed' in message for message in messages)
    assert any('service unavailable' in message for message in messages)
