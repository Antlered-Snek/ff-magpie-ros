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

from launch.events.process import ProcessExited
from launch_ros.actions import Node

import pytest
import scripts.launch_helpers as launch_helpers
from scripts.launch_helpers import launch_maixcam_ssh
import yaml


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
        'ethernet_reader': {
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
    actions = launch_maixcam_ssh(object(), reader_action)

    command = actions[0].cmd
    assert 'camera-pass' in command
    assert 'root@10.96.240.1' in command
    process_exit_handler = actions[1].event_handler
    assert process_exit_handler.matches(
        ProcessExited(
            action=reader_action,
            name='ethernet_reader',
            cmd=['ethernet_reader'],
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
