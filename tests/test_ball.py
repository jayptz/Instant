from receipts.ball import BallPoint, interpolate_gaps, remove_outliers
from receipts.config import Config


def _point(frame: int, time_s: float, x: float, y: float = 0.0) -> BallPoint:
    return BallPoint(frame=frame, time_s=time_s, x=x, y=y)


def test_spike_is_removed_and_a_real_fast_move_is_kept():
    # 500px out and back in 0.2s is a spike when the rim is 80px wide,
    # and a legal move when the rim is 400px wide (the threshold is rim widths).
    spike = [_point(0, 0.0, 0), _point(1, 0.1, 500), _point(2, 0.2, 0)]
    assert [point.frame for point in remove_outliers(spike, rim_width=80)] == [0, 2]
    assert [point.frame for point in remove_outliers(spike, rim_width=400)] == [0, 1, 2]


def test_endpoint_leap_is_trimmed():
    calm_then_leap = [_point(0, 0.0, 0), _point(1, 0.1, 10), _point(2, 0.2, 900)]
    assert [point.frame for point in remove_outliers(calm_then_leap, rim_width=80)] == [0, 1]


def test_short_gap_is_filled_in_seconds_and_lands_on_frames():
    cfg = Config()
    points = [_point(0, 0.0, 0, 0), _point(4, 0.2, 40, 0)]
    clock_20 = [(index, index / 20) for index in range(5)]
    filled = interpolate_gaps(points, clock_20, cfg)
    interpolated = [point for point in filled if point.interpolated]
    assert [point.frame for point in interpolated] == [1, 2, 3]
    assert interpolated[1].x == 20

    # Same 0.3s hole is past the fill window, at either frame rate.
    longer = [_point(0, 0.0, 0), _point(3, 0.3, 30)]
    clock_10 = [(index, index / 10) for index in range(4)]
    assert all(not point.interpolated for point in interpolate_gaps(longer, clock_10, cfg))
