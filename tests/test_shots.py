import pytest

from receipts.analyze import AnalysisError, analyze
from receipts.schema import Box, Frame, Run
from receipts.shots import detect_shots, fixed_rim
from tests.synthetic import (
    DROP_IN_KEYS,
    HOP_KEYS,
    MAKE_KEYS,
    MISS_KEYS,
    PASS_KEYS,
    RIM,
    RIM_OUT_KEYS,
    flight_run,
    track_from_keys,
)


def _shots(keys, blank=None):
    return detect_shots(track_from_keys(keys, blank=blank), RIM)


def test_make_goes_through_the_cylinder():
    shots = _shots(MAKE_KEYS)
    assert len(shots) == 1, shots
    assert shots[0].made
    assert shots[0].uncertain is False


def test_wide_miss_and_rim_out_are_misses():
    wide = _shots(MISS_KEYS)
    assert len(wide) == 1 and wide[0].made is False and wide[0].uncertain is False

    rattled = _shots(RIM_OUT_KEYS)
    assert len(rattled) == 1, rattled
    assert rattled[0].made is False


def test_pass_drop_in_and_rim_hop_are_not_shots():
    assert _shots(PASS_KEYS) == []
    assert _shots(DROP_IN_KEYS) == []
    assert _shots(HOP_KEYS) == []


def test_hole_through_the_finish_flags_the_make_uncertain():
    shots = _shots(MAKE_KEYS, blank=(1.25, 1.70))
    assert len(shots) == 1, shots
    assert shots[0].made
    assert shots[0].uncertain


def test_second_make_is_not_swallowed_by_the_cooldown():
    later = [(time_s + 4.0, x, y) for time_s, x, y in MAKE_KEYS]
    shots = _shots(MAKE_KEYS + later)
    assert len(shots) == 2
    assert all(shot.made and not shot.uncertain for shot in shots)


def test_fixed_rim_is_the_median_and_needs_enough_boxes():
    stable = Box(400, 200, 480, 230)
    wild = Box(10, 10, 40, 40)
    frames = [Frame(index=i, time_s=i / 20, rim=stable) for i in range(6)]
    frames.append(Frame(index=6, time_s=6 / 20, rim=wild))
    rim = fixed_rim(frames)
    assert rim is not None
    assert rim.x1 == pytest.approx(400)
    assert rim.y1 == pytest.approx(200)

    too_few = [Frame(index=i, time_s=i / 20, rim=stable) for i in range(3)]
    assert fixed_rim(too_few) is None


def test_analyze_wires_a_clean_make():
    events = analyze(flight_run(MAKE_KEYS))
    shots = [event for event in events if event.type == "shot"]
    assert len(shots) == 1 and shots[0].made and shots[0].uncertain is False
    assert [event for event in events if event.type == "rebound"] == []


def test_analyze_refuses_a_clip_with_no_rim():
    run = flight_run(MAKE_KEYS)
    run.frames = [Frame(index=frame.index, time_s=frame.time_s, ball=frame.ball) for frame in run.frames]
    with pytest.raises(AnalysisError):
        analyze(Run(fps=run.fps, width=run.width, height=run.height, frames=run.frames))
