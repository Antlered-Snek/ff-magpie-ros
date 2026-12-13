"""Tests for pilot interface key mappings."""

from ff_magpie_ros.pilot_interface import velocity_for_key


def test_velocity_for_key_updates_only_its_axis() -> None:
    assert velocity_for_key('w', 0.3, 0.7) == (0.3, None)
    assert velocity_for_key('S', 0.3, 0.7) == (-0.3, None)
    assert velocity_for_key('a', 0.3, 0.7) == (None, 0.7)
    assert velocity_for_key('d', 0.3, 0.7) == (None, -0.7)


def test_velocity_for_key_stops_both_axes() -> None:
    assert velocity_for_key('x', 0.3, 0.7) == (0.0, 0.0)
    assert velocity_for_key(' ', 0.3, 0.7) == (None, None)
