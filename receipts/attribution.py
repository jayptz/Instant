"""Name the shooter and, on a miss, the rebounder.

The shooter is the last player holding the ball before release. Release is
the rise into the shot zone, so the ball is already at the rim when the
attempt opens. Touches while the ball is still up at the rim — within
``hold_below_rim_widths`` of the rim — belong to whoever is standing under
the basket, not to the person who let it go. Possession for the shot only
counts once the ball is back down at hand height.

The rebounder is the first player to hold the ball below the rim after a
miss. Makes do not have a rebounder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from receipts.ball import BallPoint
from receipts.config import Config, DEFAULTS
from receipts.schema import Box, Frame
from receipts.shots import Shot


@dataclass(frozen=True)
class AttributedShot:
    shot: Shot
    shooter_track_id: int | None
    rebounder_track_id: int | None = None
    rebound_frame: int | None = None
    rebound_time_s: float | None = None


def attribute(
    shots: list[Shot],
    frames: list[Frame],
    track: list[BallPoint | None],
    rim: Box,
    cfg: Config = DEFAULTS,
) -> list[AttributedShot]:
    attributed: list[AttributedShot] = []
    for shot in shots:
        shooter = _last_holder(track, frames, shot.release_frame, rim, cfg)
        rebound_id = None
        rebound_frame = None
        rebound_time = None
        if not shot.made:
            found = _first_holder_after(track, frames, shot.frame, shot.time_s, rim, cfg)
            if found is not None:
                rebound_id, rebound_frame, rebound_time = found
        attributed.append(
            AttributedShot(
                shot=shot,
                shooter_track_id=shooter,
                rebounder_track_id=rebound_id,
                rebound_frame=rebound_frame,
                rebound_time_s=rebound_time,
            )
        )
    return attributed


def holder(point: BallPoint, players: tuple, rim_width: float, cfg: Config = DEFAULTS) -> int | None:
    """The player whose box contains the ball. The closest torso wins ties."""
    pad = cfg.hold_pad_rim_widths * rim_width
    hits: list[tuple[float, int]] = []
    for player in players:
        box: Box = player.box
        if box.x1 - pad <= point.x <= box.x2 + pad and box.y1 - pad <= point.y <= box.y2 + pad:
            hits.append((math.hypot(point.x - box.cx, point.y - box.cy), player.track_id))
    if not hits:
        return None
    hits.sort()
    return hits[0][1]


def _last_holder(
    track: list[BallPoint | None],
    frames: list[Frame],
    release_frame: int,
    rim: Box,
    cfg: Config,
) -> int | None:
    origin = track[release_frame] if 0 <= release_frame < len(track) else None
    if origin is None:
        return None
    earliest = origin.time_s - cfg.release_lookback_s
    for index in range(release_frame, -1, -1):
        point = track[index]
        if point is None:
            continue
        if point.time_s < earliest:
            break
        # Still up at the rim. Whoever the ball overlaps here is standing
        # under the basket, not releasing the shot.
        if point.y < rim.y1 + cfg.hold_below_rim_widths * rim.width:
            continue
        if index >= len(frames) or frames[index] is None:
            continue
        found = holder(point, frames[index].players, rim.width, cfg)
        if found is not None:
            return found
    return None


def _first_holder_after(
    track: list[BallPoint | None],
    frames: list[Frame],
    shot_frame: int,
    shot_time_s: float,
    rim: Box,
    cfg: Config,
) -> tuple[int, int, float] | None:
    deadline = shot_time_s + cfg.rebound_window_s
    for index in range(max(0, shot_frame), len(track)):
        point = track[index]
        if point is None:
            continue
        if point.time_s > deadline:
            break
        if point.y < rim.y2:
            continue
        if index >= len(frames):
            continue
        found = holder(point, frames[index].players, rim.width, cfg)
        if found is not None:
            return found, point.frame, point.time_s
    return None
