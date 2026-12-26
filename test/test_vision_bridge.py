import csv
from datetime import datetime, UTC
from pathlib import Path

from ff_magpie_ros.vision_bridge import (
    save_tracked_detections,
    TrackedDetections,
)


def test_save_tracked_detections_excludes_objects_near_mission_start(
    tmp_path: Path,
) -> None:
    timestamp = datetime(2026, 12, 26, tzinfo=UTC)
    dataset = {
        1: TrackedDetections(
            id=1,
            first_seen=timestamp,
            last_seen=timestamp,
            frame_id='map',
            x=0.1,
            y=0.1,
        ),
        2: TrackedDetections(
            id=2,
            first_seen=timestamp,
            last_seen=timestamp,
            frame_id='map',
            x=1.0,
            y=0.0,
        ),
    }

    csv_path = save_tracked_detections(
        dataset,
        tmp_path,
        'tracked',
        starting_position=(0.0, 0.0),
        start_exclusion_radius_m=0.25,
    )

    with csv_path.open(newline='', encoding='utf-8') as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert [row['id'] for row in rows] == ['2']
    assert list(dataset) == [2]
