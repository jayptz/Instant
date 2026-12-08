"""Decide which trips to the rim were shots, and which of those went in.

Image y grows downward. The ball rises when y gets smaller.

An attempt starts when the ball enters the zone above the rim while rising,
and it came from below the rim on that same rise. A make is a later downward
crossing of the rim line (the vertical center of the rim box) whose x is
inside the rim, followed by the ball clearing the bottom of the rim. Crossing
the line and kicking back out is a miss. Anything we had to guess — a hole
in the track, an interpolated crossing, a ball on the edge of the rim — is
flagged uncertain.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from receipts.ball import BallPoint
from receipts.config import Config, DEFAULTS
from receipts.schema import Box, Frame


@dataclass(frozen=True)
class Shot:
    release_frame: int
    release_time_s: float
    frame: int
    time_s: float
    made: bool
    uncertain: bool


def fixed_rim(frames: list[Frame], cfg: Config = DEFAULTS) -> Box | None:
    """One rim for the whole clip. The camera does not move, so the median box wins."""
    boxes = [frame.rim for frame in frames if frame.rim is not None and frame.rim.conf >= cfg.rim_min_conf]
    if len(boxes) < cfg.rim_min_detections:
        return None
    return Box(
        x1=float(median(box.x1 for box in boxes)),
        y1=float(median(box.y1 for box in boxes)),
        x2=float(median(box.x2 for box in boxes)),
        y2=float(median(box.y2 for box in boxes)),
        conf=float(median(box.conf for box in boxes)),
    )


def detect_shots(track: list[BallPoint | None], rim: Box, cfg: Config = DEFAULTS) -> list[Shot]:
    if rim.width <= 1.0:
        return []
    shots: list[Shot] = []
    cooldown_until = -1.0
    index = 0
    while index < len(track):
        point = track[index]
        if point is None or point.time_s < cooldown_until:
            index += 1
            continue
        if not _enters_zone(track, index, rim, cfg):
            index += 1
            continue
        if not _is_rising(track, index, rim, cfg):
            index += 1
            continue
        if not _approached_from_below(track, index, rim, cfg):
            index += 1
            continue
        shot = _resolve(track, index, rim, cfg)
        if shot is None:
            index += 1
            continue
        shots.append(shot)
        cooldown_until = shot.time_s + cfg.shot_cooldown_s
        index = max(shot.frame, index) + 1
    return shots


def _zone(rim: Box, cfg: Config) -> tuple[float, float, float, float]:
    rw = rim.width
    top = rim.y1 - cfg.shot_zone_height_rim_widths * rw
    bottom = rim.y1
    half = cfg.shot_zone_half_width_rim_widths * rw
    return rim.cx - half, top, rim.cx + half, bottom


def _in_zone(point: BallPoint, rim: Box, cfg: Config) -> bool:
    left, top, right, bottom = _zone(rim, cfg)
    return left <= point.x <= right and top <= point.y <= bottom


def _previous(track: list[BallPoint | None], index: int) -> BallPoint | None:
    cursor = index - 1
    while cursor >= 0:
        if track[cursor] is not None:
            return track[cursor]
        cursor -= 1
    return None


def _enters_zone(track: list[BallPoint | None], index: int, rim: Box, cfg: Config) -> bool:
    point = track[index]
    if point is None or not _in_zone(point, rim, cfg):
        return False
    previous = _previous(track, index)
    return previous is None or not _in_zone(previous, rim, cfg)


def _is_rising(track: list[BallPoint | None], index: int, rim: Box, cfg: Config) -> bool:
    point = track[index]
    if point is None:
        return False
    oldest: BallPoint | None = None
    cursor = index - 1
    while cursor >= 0:
        earlier = track[cursor]
        if earlier is not None:
            if point.time_s - earlier.time_s > cfg.velocity_window_s:
                break
            oldest = earlier
        cursor -= 1
    if oldest is None:
        return False
    dt = point.time_s - oldest.time_s
    if dt <= 1e-9:
        return False
    # Negative vy is upward. Require a real rise, not a one-pixel wobble.
    vy = (point.y - oldest.y) / dt
    return vy <= -cfg.min_rise_rim_widths_per_s * rim.width


def _approached_from_below(track: list[BallPoint | None], index: int, rim: Box, cfg: Config) -> bool:
    """The rise that entered the zone has to start below the rim.

    Walking backward, stop when the ball was moving downward (that is the
    previous flight, a dribble, or a rim rattle). The lowest point on the
    remaining rise is the release neighborhood. A bounce off the iron never
    gets ``min_approach_below_rim_widths`` under the rim on that short hop.
    """
    point = track[index]
    if point is None:
        return False
    rw = rim.width
    depth = rim.y1 + cfg.min_approach_below_rim_widths * rw
    noise = cfg.approach_reverse_rim_widths * rw
    earliest = point.time_s - cfg.approach_window_s
    lowest = point.y
    newer = point
    cursor = index - 1
    while cursor >= 0:
        older = track[cursor]
        if older is not None:
            if older.time_s < earliest:
                break
            if older.y < newer.y - noise:
                break
            lowest = max(lowest, older.y)
            newer = older
        cursor -= 1
    return lowest >= depth


def _resolve(track: list[BallPoint | None], start: int, rim: Box, cfg: Config) -> Shot | None:
    origin = track[start]
    if origin is None:
        return None
    rim_line = (rim.y1 + rim.y2) / 2.0
    edge = cfg.rim_edge_margin_rim_widths * rim.width
    deadline = origin.time_s + cfg.attempt_timeout_s
    last = origin
    uncertain = False
    descended = False
    for cursor in range(start + 1, len(track)):
        current = track[cursor]
        if current is None:
            continue
        if last.time_s > deadline:
            break
        if current.time_s - last.time_s > cfg.uncertain_gap_s:
            uncertain = True
        if current.y > last.y:
            descended = True
        if last.y < rim_line <= current.y:
            return _classify_crossing(track, cursor, last, current, rim, rim_line, edge, origin, uncertain, cfg)
        last = current
        if current.time_s > deadline:
            break
    # Still going up, or it left the top of the zone: a pass, not a shot.
    if not descended:
        return None
    # It came back down and we never saw a clean result.
    return Shot(
        release_frame=origin.frame,
        release_time_s=origin.time_s,
        frame=last.frame,
        time_s=last.time_s,
        made=False,
        uncertain=True,
    )


def _classify_crossing(
    track: list[BallPoint | None],
    index: int,
    last: BallPoint,
    current: BallPoint,
    rim: Box,
    rim_line: float,
    edge: float,
    origin: BallPoint,
    uncertain: bool,
    cfg: Config,
) -> Shot:
    dy = current.y - last.y
    frac = 0.0 if dy == 0 else (rim_line - last.y) / dy
    frac = min(1.0, max(0.0, frac))
    cross_x = last.x + (current.x - last.x) * frac
    cross_t = last.time_s + (current.time_s - last.time_s) * frac
    if last.interpolated or current.interpolated:
        uncertain = True
    inside = rim.x1 <= cross_x <= rim.x2
    near_edge = abs(cross_x - rim.x1) <= edge or abs(cross_x - rim.x2) <= edge
    if inside:
        made, drop_uncertain = _confirm_drop(track, index, rim, cfg)
        uncertain = uncertain or drop_uncertain or near_edge
    else:
        made = False
        # Just outside the cylinder is as doubtful as just inside it.
        uncertain = uncertain or near_edge
    return Shot(
        release_frame=origin.frame,
        release_time_s=origin.time_s,
        frame=current.frame,
        time_s=cross_t,
        made=made,
        uncertain=uncertain,
    )


def _confirm_drop(track: list[BallPoint | None], index: int, rim: Box, cfg: Config) -> tuple[bool, bool]:
    """True only if the ball clears the bottom of the rim before bouncing up.

    Crossing the rim line is not enough. A ball that hits the front iron
    and kicks out crossed the line and never went through.
    """
    start = track[index]
    if start is None:
        return False, True
    bounce = cfg.bounce_up_rim_widths * rim.width
    uncertain = start.interpolated
    if start.y >= rim.y2:
        return True, uncertain
    lowest = start.y
    for cursor in range(index + 1, len(track)):
        point = track[cursor]
        if point is None:
            continue
        if point.time_s - start.time_s > cfg.drop_through_s:
            break
        if point.interpolated:
            uncertain = True
        if lowest - point.y >= bounce and point.y < rim.y2:
            return False, uncertain
        if point.y >= rim.y2:
            return True, uncertain
        lowest = max(lowest, point.y)
    return False, True
