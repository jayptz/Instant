from receipts.analyze import analyze
from receipts.attribution import holder
from receipts.ball import BallPoint
from receipts.schema import Box, Player
from tests.synthetic import (
    DEFENDER_BOX,
    MAKE_KEYS,
    MISS_KEYS,
    REBOUNDER_BOX,
    RIM,
    SHOOTER_BOX,
    Span,
    flight_run,
)


def test_closer_player_holds_the_ball():
    point = BallPoint(frame=0, time_s=0.0, x=100, y=100)
    near = Player(1, Box(70, 70, 130, 160))
    far = Player(2, Box(60, 40, 180, 200))
    assert holder(point, (near, far), rim_width=RIM.width) == 1
    assert holder(point, (Player(3, Box(400, 400, 500, 500)),), rim_width=RIM.width) is None


def test_shooter_is_the_last_holder_below_the_rim_not_the_player_under_the_basket():
    run = flight_run(
        MAKE_KEYS,
        players=[
            Span(0.0, 0.75, 5, SHOOTER_BOX),
            Span(0.0, 1.8, 9, DEFENDER_BOX),
            # Catches the ball after it drops through. A make has no rebounder.
            Span(1.5, 1.8, 8, Box(380, 300, 520, 500)),
        ],
    )
    events = analyze(run)
    shots = [event for event in events if event.type == "shot"]
    assert len(shots) == 1 and shots[0].made
    assert shots[0].shooter_track_id == 5
    assert [event for event in events if event.type == "rebound"] == []


def test_rebounder_is_the_first_holder_after_a_miss():
    run = flight_run(
        MISS_KEYS,
        players=[
            Span(0.0, 0.75, 5, SHOOTER_BOX),
            Span(1.45, 1.70, 8, REBOUNDER_BOX),
        ],
    )
    events = analyze(run)
    shots = [event for event in events if event.type == "shot"]
    rebounds = [event for event in events if event.type == "rebound"]
    assert len(shots) == 1 and shots[0].made is False
    assert shots[0].shooter_track_id == 5
    assert len(rebounds) == 1
    assert rebounds[0].rebounder_track_id == 8
    assert rebounds[0].time_s > shots[0].time_s
