"""Tests for ROS-to-MQTT serialization and configuration."""

from pathlib import Path
from types import SimpleNamespace

from ff_magpie_ros.mqtt_bridge import (
    MQTTBridge,
    _json_safe,
    _parse_subscription,
)

import pytest

from std_msgs.msg import String


def test_parse_subscription() -> None:
    assert _parse_subscription(
        ' std_msgs/msg/String | /camera/telemetry | /camera/telemetry '
    ) == (
        'std_msgs/msg/String',
        '/camera/telemetry',
        '/camera/telemetry',
    )


def test_parse_subscription_rejects_missing_values() -> None:
    with pytest.raises(ValueError, match='subscriptions entry'):
        _parse_subscription('std_msgs/msg/String|/camera/telemetry')


def test_message_callback_publishes_json() -> None:
    published: list[tuple[str, str, int]] = []
    bridge = MQTTBridge.__new__(MQTTBridge)
    bridge._mqtt_client = SimpleNamespace(
        publish=lambda topic, payload, qos: (
            published.append((topic, payload, qos))
            or SimpleNamespace(rc=0)
        )
    )

    callback = MQTTBridge._make_callback(bridge, '/camera/telemetry', 1)
    callback(String(data='{"detections":1}'))

    assert published == [
        ('/camera/telemetry', '{"detections":1}', 1),
    ]


def test_json_safe_replaces_non_finite_values() -> None:
    assert _json_safe({'ranges': [float('inf'), 1.0]}) == {
        'ranges': [None, 1.0],
    }


def test_load_credentials_reads_expected_fields(tmp_path: Path) -> None:
    credentials_file = tmp_path / 'mqtt_credentials.yaml'
    credentials_file.write_text(
        'mqtt_bridge:\n'
        '  ros__parameters:\n'
        '    hivemq_host: broker.example\n'
        '    hivemq_port: 8883\n'
        '    username: user\n'
        '    password: secret\n',
        encoding='utf-8',
    )

    assert MQTTBridge._load_credentials(credentials_file) == {
        'host': 'broker.example',
        'port': 8883,
        'username': 'user',
        'password': 'secret',
    }
