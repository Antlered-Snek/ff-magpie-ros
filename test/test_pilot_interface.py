"""Tests for pilot interface key mappings."""

from types import SimpleNamespace
from unittest.mock import Mock

import ff_magpie_ros.pilot_interface as pilot_interface
from ff_magpie_ros.pilot_interface import PilotInterface, velocity_for_key
from std_msgs.msg import Empty


def test_velocity_for_key_updates_only_its_axis() -> None:
    assert velocity_for_key('w', 0.3, 0.7) == (0.3, None)
    assert velocity_for_key('S', 0.3, 0.7) == (-0.3, None)
    assert velocity_for_key('a', 0.3, 0.7) == (None, 0.7)
    assert velocity_for_key('d', 0.3, 0.7) == (None, -0.7)


def test_velocity_for_key_stops_both_axes() -> None:
    assert velocity_for_key('x', 0.3, 0.7) == (0.0, 0.0)
    assert velocity_for_key(' ', 0.3, 0.7) == (None, None)


def test_poll_keyboard_waits_for_repeat_timeout(monkeypatch) -> None:
    node = PilotInterface.__new__(PilotInterface)
    node.linear_speed = 0.3
    node.angular_speed = 0.7
    node._linear = 0.0
    node._angular = 0.0
    node._servo = False
    node._saving_map = False
    node._last_move_time = 0.0
    node._key_timeout = 0.75
    node._velocity_publisher = SimpleNamespace(messages=[])
    node._velocity_publisher.publish = node._velocity_publisher.messages.append
    node._grabber_publisher = Mock()
    logger = Mock()
    monkeypatch.setattr(PilotInterface, 'get_logger', Mock(return_value=logger), raising=False)

    fake_stdin = SimpleNamespace(fileno=Mock(return_value=0))
    monkeypatch.setattr(pilot_interface.sys, 'stdin', fake_stdin)
    monkeypatch.setattr(pilot_interface.time, 'monotonic', Mock(side_effect=[0.0, 0.5, 0.76]))
    monkeypatch.setattr(
        pilot_interface.select,
        'select',
        Mock(side_effect=[([fake_stdin], [], []), ([], [], []), ([], [], []), ([], [], [])]),
    )
    monkeypatch.setattr(pilot_interface.os, 'read', Mock(return_value=b'w'))

    node._poll_keyboard()
    node._poll_keyboard()

    assert node._linear == 0.3
    assert len(node._velocity_publisher.messages) == 1

    node._poll_keyboard()

    assert node._linear == 0.0
    assert len(node._velocity_publisher.messages) == 2


def test_m_key_publishes_map_save_request_when_mapping(monkeypatch) -> None:
    node = PilotInterface.__new__(PilotInterface)
    node._linear = 0.0
    node._angular = 0.0
    node._map_save_publisher = Mock()
    node._velocity_publisher = Mock()
    node._grabber_publisher = Mock()
    monkeypatch.setattr(pilot_interface, 'is_slam_mapping', Mock(return_value=True))

    fake_stdin = SimpleNamespace(fileno=Mock(return_value=0))
    monkeypatch.setattr(pilot_interface.sys, 'stdin', fake_stdin)
    monkeypatch.setattr(pilot_interface.time, 'monotonic', Mock(return_value=0.0))
    monkeypatch.setattr(
        pilot_interface.select,
        'select',
        Mock(side_effect=[([fake_stdin], [], []), ([], [], [])]),
    )
    monkeypatch.setattr(pilot_interface.os, 'read', Mock(return_value=b'm'))

    node._poll_keyboard()

    request = node._map_save_publisher.publish.call_args.args[0]
    assert isinstance(request, Empty)
