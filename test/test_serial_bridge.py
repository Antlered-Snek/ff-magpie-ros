"""Tests for serial command formatting and telemetry parsing."""

from ff_magpie_ros.serial_bridge import (
    format_outgoing_message,
    parse_incoming_message,
)


def test_format_outgoing_message() -> None:
    assert format_outgoing_message(1.25, -0.5, True) == '1.25,-0.5,1\n'
    assert format_outgoing_message(0.0, 0.0, False) == '0.0,0.0,0\n'


def test_format_outgoing_message_sanitizes_non_finite_values() -> None:
    assert (
        format_outgoing_message(float('inf'), float('nan'), True)
        == '0.0,0.0,1\n'
    )


def test_parse_incoming_message() -> None:
    assert parse_incoming_message(
        b'0.5,-0.25,1,4200,4100,1.75\n'
    ) == (0.5, -0.25, True, 4200.0, 4100.0, 1.75)


def test_parse_incoming_message_rejects_bad_field_count() -> None:
    try:
        parse_incoming_message('1,2,3\n')
        assert False, 'expected ValueError'
    except ValueError:
        pass
