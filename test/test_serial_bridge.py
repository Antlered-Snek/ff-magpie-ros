"""Tests for serial command formatting and telemetry parsing."""

from unittest.mock import Mock

from ff_magpie_ros.serial_bridge import (
    SerialBridge,
    SerialCommandData,
    TelemetryData,
    format_outgoing_message,
    parse_incoming_message,
)


def test_format_outgoing_message() -> None:
    command = SerialCommandData(
        linear=1.25,
        angular=-0.5,
        servo=True,
        magnet=False,
    )
    assert format_outgoing_message(command) == '1.25,-0.5,1,0\n'
    assert (
        format_outgoing_message(SerialCommandData())
        == '0.0,0.0,0,0\n'
    )


def test_format_outgoing_message_sanitizes_non_finite_values() -> None:
    command = SerialCommandData(
        linear=float('inf'),
        angular=float('nan'),
        servo=True,
        magnet=True,
    )
    assert (
        format_outgoing_message(command)
        == '0.0,0.0,1,1\n'
    )


def test_parse_incoming_message() -> None:
    assert parse_incoming_message(
        b'0.5,-0.25,1,0,4200,4100,175\n'
    ) == TelemetryData(
        linear=0.5,
        angular=-0.25,
        servo=True,
        magnet=False,
        cell1_mv=4200,
        cell2_mv=4100,
        distance=175,
    )


def test_parse_incoming_message_rejects_bad_field_count() -> None:
    try:
        parse_incoming_message('1,2,3\n')
        assert False, 'expected ValueError'
    except ValueError:
        pass


def test_serial_loop_buffers_partial_telemetry_without_dropping_it() -> None:
    class FakeSerial:
        def __init__(self) -> None:
            self.pending = bytearray(b'0.5,-0.25,1,0,4200,')

        @property
        def in_waiting(self) -> int:
            return len(self.pending)

        def write(self, _data: bytes) -> int:
            return 0

        def read(self, size: int) -> bytes:
            data = self.pending[:size]
            del self.pending[:size]
            return bytes(data)

    node = SerialBridge.__new__(SerialBridge)
    node.ser = FakeSerial()
    node._linear = 0.0
    node._angular = 0.0
    node._servo = False
    node._magnet = False
    node._serial_buffer = bytearray()
    node._print_serial_to_console = Mock()
    node._publish_telemetry = Mock()
    node.get_logger = Mock()

    node._serial_loop()

    assert node._publish_telemetry.call_count == 0
    assert node._serial_buffer == b'0.5,-0.25,1,0,4200,'

    node.ser.pending.extend(b'4100,175\n')
    node._serial_loop()

    node._publish_telemetry.assert_called_once_with(
        TelemetryData(
            linear=0.5,
            angular=-0.25,
            servo=True,
            magnet=False,
            cell1_mv=4200,
            cell2_mv=4100,
            distance=175,
        )
    )
