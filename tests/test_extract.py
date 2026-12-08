import pytest

from receipts.config import Config
from receipts.extract import (
    find_cached_detections,
    sample_times,
    shot_times_from_detections,
    times_to_frames,
)
from receipts.io import save_run
from tests.synthetic import MAKE_KEYS, flight_run


def test_uniform_grid_and_shot_oversample():
    cfg = Config(shot_oversample_window_s=1.0, shot_oversample_every_s=0.5)
    uniform = sample_times(10.0, 2.0, shot_times=[], cfg=cfg)
    assert uniform == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]

    oversampled = sample_times(10.0, 2.0, shot_times=[5.0], cfg=cfg)
    for time_s in (4.0, 4.5, 5.0, 5.5, 6.0):
        assert time_s in oversampled
    assert 3.5 not in oversampled
    assert 1.0 not in oversampled
    # The uniform frames are still there.
    assert set(uniform) <= set(oversampled)


def test_negative_oversample_times_are_clipped():
    cfg = Config(shot_oversample_window_s=1.0, shot_oversample_every_s=0.25)
    times = sample_times(10.0, 2.0, shot_times=[0.2], cfg=cfg)
    assert all(time_s >= 0 for time_s in times)
    assert 0.2 in times


def test_duration_lands_on_the_last_frame():
    frames = times_to_frames([0.0, 2.0, 10.0], fps=10, frame_count=100)
    assert frames[0] == 0
    assert 20 in frames
    assert frames[-1] == 99


def test_cached_detections_feed_shot_times(tmp_path):
    run = flight_run(MAKE_KEYS)
    path = tmp_path / "game" / "detections.json.gz"
    save_run(path, run)
    video = tmp_path / "game.mp4"
    video.write_bytes(b"")
    # The cache next to a sibling run directory named like the video.
    sibling = tmp_path / "game" / "detections.json.gz"
    assert sibling.exists()
    assert find_cached_detections(video) == sibling

    times = shot_times_from_detections(path)
    assert len(times) == 1
    assert times[0] > 1.0

    with pytest.raises(FileNotFoundError):
        find_cached_detections(video, explicit=tmp_path / "missing.json.gz")
