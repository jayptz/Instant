from receipts.config import Config
from receipts.render import highlight_windows, representative_tracks
from receipts.schema import Box, Event, Frame, Player


def _shot(time_s, made) -> Event:
    return Event(type="shot", time_s=time_s, frame=0, made=made)


def test_highlights_are_makes_only_and_overlaps_merge():
    cfg = Config(highlight_pre_s=2.0, highlight_post_s=1.5)
    events = [_shot(5.0, True), _shot(6.0, False), _shot(6.5, True)]
    assert highlight_windows(events, duration_s=20, cfg=cfg) == [(3.0, 8.0)]


def test_tagging_sheet_uses_the_largest_box_per_track():
    small = Box(0, 0, 10, 20)
    large = Box(0, 0, 40, 80)
    frames = [
        Frame(index=0, time_s=0.0, players=(Player(3, small),)),
        Frame(index=4, time_s=0.2, players=(Player(3, large), Player(8, small))),
    ]
    reps = representative_tracks(frames)
    assert reps[3][0] == 4
    assert reps[3][1] == large
    assert reps[8][0] == 4
