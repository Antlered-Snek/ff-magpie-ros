# Copyright 2026 Antlered-Snek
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

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from launch.events.process import ProcessExited
from launch_ros.actions import Node

from ff_magpie_ros.scripts import launch_helpers
from ff_magpie_ros.scripts.launch_helpers import (
    launch_maixcam_ssh,
    load_mapping_map_path,
    load_storage_parameter_overrides,
)


class _LaunchConfig:

    def __init__(self, params_file: Path) -> None:
        self.params_file = params_file

    def perform(self, context: object) -> str:
        return str(self.params_file)


def test_launch_maixcam_ssh_reads_password(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    params_file = tmp_path / 'params.yaml'
    params_file.write_text(yaml.safe_dump({
        'vision_bridge': {
            'ros__parameters': {
                'hostname': 'root',
                'password': 'camera-pass',
                'target_ip': '10.96.240.1',
                'ssh_package_name': '/maixapp/apps/ff_magpie_cam',
            },
        },
    }), encoding='utf-8')
    monkeypatch.setattr(
        launch_helpers,
        'LaunchConfiguration',
        lambda name: _LaunchConfig(params_file),
    )
    monkeypatch.setattr(
        launch_helpers,
        'ExecuteProcess',
        lambda cmd, output: SimpleNamespace(cmd=cmd),
    )

    reader_action = Node(package='example', executable='example')
    actions = launch_maixcam_ssh(object(), reader_action, 'params_file')

    command = actions[0].cmd
    assert 'camera-pass' in command
    assert 'root@10.96.240.1' in command
    assert '-tt' in command
    assert 'systemctl stop launcher &&' in command[-1]
    assert 'trap cleanup EXIT' in command[-1]
    assert "trap 'exit 130' INT" in command[-1]
    assert 'systemctl start launcher' in command[-1]
    assert 'python3 /maixapp/apps/ff_magpie_cam/main.py' in command[-1]
    process_exit_handler = actions[1].event_handler
    assert process_exit_handler.matches(
        ProcessExited(
            action=reader_action,
            name='camera',
            cmd=['camera'],
            cwd='.',
            env={},
            pid=1,
            returncode=0,
        )
    )
    assert not process_exit_handler.matches(
        ProcessExited(
            action=Node(package='other', executable='other'),
            name='other',
            cmd=['other'],
            cwd='.',
            env={},
            pid=2,
            returncode=0,
        )
    )


def test_load_storage_parameter_overrides_uses_mission_location(
    tmp_path: Path,
) -> None:
    mission_file = tmp_path / 'mission.yaml'
    mission_file.write_text('location: test_room\n', encoding='utf-8')

    overrides = load_storage_parameter_overrides(mission_file)

    expected_root = Path.home() / '.ros' / 'ff_magpie' / 'test_room'
    assert overrides['camera']['ros__parameters']['output_dir'] == str(
        expected_root / 'dataset_tracked'
    )
    assert overrides['histogram_generator']['ros__parameters'] == {
        'tracked_dir': str(expected_root / 'dataset_tracked'),
        'filtered_dir': str(expected_root / 'dataset_filtered'),
        'histogram_dir': str(expected_root / 'dataset_histogram'),
    }


def test_load_mapping_map_path_uses_mission_location(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mission_file = tmp_path / 'mission.yaml'
    mission_file.write_text('location: test_room\n', encoding='utf-8')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)

    assert load_mapping_map_path(mission_file) == (
        tmp_path / '.ros' / 'ff_magpie' / 'test_room' / 'map' / 'map'
    )


@pytest.mark.parametrize('location', ['../outside', '/tmp', ''])
def test_load_storage_parameter_overrides_rejects_invalid_location(
    tmp_path: Path,
    location: str,
) -> None:
    mission_file = tmp_path / 'mission.yaml'
    mission_file.write_text(f'location: {location!r}\n', encoding='utf-8')

    with pytest.raises(ValueError, match='single directory name'):
        load_storage_parameter_overrides(mission_file)
