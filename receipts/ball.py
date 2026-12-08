"""Clean the raw ball detections before anyone looks for shots.

The detector emits at most one ball box per frame (the most confident).
That series still has spikes — a background light, a shoe, a second ball
on the sideline — and short holes where the ball passes a hand or the rim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from receipts.config import Config, DEFAULTS
from receipts.schema import Frame, Run


@dataclass(frozen=True)
class BallPoint:
    frame: int
    time_s: float
    x: float
    y: float
    interpolated: bool = False
    conf: float = 1.0


def points_from_run(run: Run, cfg: Config = DEFAULTS) -> list[BallPoint]:
    points: list[BallPoint] = []
    for frame in run.frames:
        if frame.ball is None or frame.ball.conf < cfg.ball_min_conf:
            continue
        points.append(
            BallPoint(
                frame=frame.index,
                time_s=frame.time_s,
                x=frame.ball.cx,
                y=frame.ball.cy,
                conf=frame.ball.conf,
            )
        )
    return points


def remove_outliers(points: list[BallPoint], rim_width: float, cfg: Config = DEFAULTS) -> list[BallPoint]:
    """Drop detections that teleport and then return.

    A real pass keeps going, so the shortcut across the suspect point is
    also fast. A spike is fast on both legs and slow if you skip it.
    Speed is in rim widths per second.
    """
    kept = _dedupe(points)
    if rim_width <= 0 or len(kept) < 3:
        return kept
    changed = True
    while changed and len(kept) >= 3:
        changed = False
        drop = [
            index
            for index in range(1, len(kept) - 1)
            if _is_spike(kept[index - 1], kept[index], kept[index + 1], rim_width, cfg)
        ]
        if drop:
            kept = [point for index, point in enumerate(kept) if index not in drop]
            changed = True
    return _trim_endpoints(kept, rim_width, cfg)


def interpolate_gaps(
    points: list[BallPoint],
    clock: list[tuple[int, float]],
    cfg: Config = DEFAULTS,
) -> list[BallPoint]:
    """Fill holes shorter than ``ball_gap_fill_s``. Longer holes stay empty.

    ``clock`` is the video's frames as ``(frame_index, time_s)``. Filling is
    decided in seconds, then samples land on real frames, so a 0.2s hole
    becomes more points at 60fps than at 30fps and the threshold does not move.
    """
    ordered = _dedupe(points)
    if len(ordered) < 2:
        return ordered
    times = {frame: time_s for frame, time_s in clock}
    filled: list[BallPoint] = []
    for left, right in zip(ordered, ordered[1:]):
        filled.append(left)
        gap_s = right.time_s - left.time_s
        if gap_s <= 0 or right.frame <= left.frame + 1 or gap_s > cfg.ball_gap_fill_s:
            continue
        for frame in range(left.frame + 1, right.frame):
            if frame not in times:
                continue
            time_s = times[frame]
            frac = (time_s - left.time_s) / gap_s
            filled.append(
                BallPoint(
                    frame=frame,
                    time_s=time_s,
                    x=left.x + (right.x - left.x) * frac,
                    y=left.y + (right.y - left.y) * frac,
                    interpolated=True,
                    conf=min(left.conf, right.conf),
                )
            )
    filled.append(ordered[-1])
    return filled


def align(frame_count: int, points: list[BallPoint]) -> list[BallPoint | None]:
    track: list[BallPoint | None] = [None] * frame_count
    for point in points:
        if 0 <= point.frame < frame_count:
            track[point.frame] = point
    return track


def clock_from_frames(frames: list[Frame]) -> list[tuple[int, float]]:
    return [(frame.index, frame.time_s) for frame in frames]


def _dedupe(points: list[BallPoint]) -> list[BallPoint]:
    ordered = sorted(points, key=lambda point: (point.frame, -point.conf))
    kept: list[BallPoint] = []
    for point in ordered:
        if kept and kept[-1].frame == point.frame:
            continue
        kept.append(point)
    return kept


def _speed(left: BallPoint, right: BallPoint, rim_width: float) -> float:
    dt = right.time_s - left.time_s
    distance = math.hypot(right.x - left.x, right.y - left.y)
    if rim_width <= 0:
        return math.inf
    if dt <= 1e-9:
        return 0.0 if distance < 1e-6 else math.inf
    return (distance / rim_width) / dt


def _is_spike(a: BallPoint, b: BallPoint, c: BallPoint, rim_width: float, cfg: Config) -> bool:
    limit = cfg.max_ball_speed_rim_widths_per_s
    return _speed(a, b, rim_width) > limit and _speed(b, c, rim_width) > limit and _speed(a, c, rim_width) <= limit


def _trim_endpoints(kept: list[BallPoint], rim_width: float, cfg: Config) -> list[BallPoint]:
    """Drop a first or last detection that leaps away from an otherwise calm track."""
    limit = cfg.max_ball_speed_rim_widths_per_s
    if len(kept) >= 3 and _speed(kept[-2], kept[-1], rim_width) > limit and _speed(kept[-3], kept[-2], rim_width) <= limit:
        kept = kept[:-1]
    if len(kept) >= 3 and _speed(kept[0], kept[1], rim_width) > limit and _speed(kept[1], kept[2], rim_width) <= limit:
        kept = kept[1:]
    return kept
