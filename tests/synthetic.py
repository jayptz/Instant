"""Scripted ball flights. No footage, no GPU."""

from __future__ import annotations

from dataclasses import dataclass

from receipts.ball import BallPoint
from receipts.schema import Box, Frame, Player, Run

FPS = 20.0
# Width 80. Rim line y = 215. Bottom y = 230. Zone bottom is the rim's top edge, y = 200.
RIM = Box(400, 200, 480, 230)

# Rises from a hand well below the rim, apex in the zone, falls through the cylinder.
MAKE_KEYS = [
    (0.00, 440, 500),
    (0.60, 440, 320),
    (0.95, 440, 170),
    (1.15, 440, 130),
    (1.35, 440, 190),
    (1.55, 440, 260),
    (1.80, 440, 360),
]

# Same rise, then the ball drifts left and crosses the rim line outside the cylinder.
MISS_KEYS = [
    (0.00, 440, 500),
    (0.60, 440, 320),
    (0.95, 440, 170),
    (1.15, 400, 140),
    (1.40, 280, 260),
    (1.70, 260, 420),
]

# Crosses the rim line inside the cylinder, then kicks back up before clearing the bottom.
RIM_OUT_KEYS = [
    (0.00, 440, 500),
    (0.60, 440, 320),
    (0.95, 440, 170),
    (1.15, 440, 130),
    (1.32, 440, 210),
    (1.42, 440, 224),
    (1.62, 440, 150),
    (1.90, 440, 140),
]

# Climbs through the zone and keeps going up. A pass, not a shot.
PASS_KEYS = [
    (0.00, 200, 500),
    (0.40, 320, 300),
    (0.70, 440, 160),
    (1.00, 560, 80),
    (1.30, 700, 40),
]

# Already above the rim and falling through it. We never saw a release.
DROP_IN_KEYS = [
    (0.00, 440, 80),
    (0.30, 440, 180),
    (0.50, 440, 250),
    (0.80, 440, 400),
]

# A short hop off the iron: it enters the zone while rising, but it never
# came from below the rim on this rise.
HOP_KEYS = [
    (0.00, 440, 220),
    (0.30, 440, 150),
    (0.60, 440, 220),
]

# Hands below the rim, not the body standing under the basket.
SHOOTER_BOX = Box(380, 280, 520, 560)
# Overlaps the ball while it is up at the rim.
DEFENDER_BOX = Box(400, 140, 500, 250)
# Catches the wide miss after it falls.
REBOUNDER_BOX = Box(180, 360, 340, 520)


@dataclass(frozen=True)
class Span:
    t0: float
    t1: float
    track_id: int
    box: Box


def sample_polyline(keys: list[tuple[float, float, float]], fps: float = FPS) -> list[BallPoint]:
    t_end = keys[-1][0]
    count = int(round(t_end * fps)) + 1
    points: list[BallPoint] = []
    for index in range(count):
        time_s = index / fps
        x, y = _at(keys, time_s)
        points.append(BallPoint(frame=index, time_s=time_s, x=x, y=y))
    return points


def track_from_keys(
    keys: list[tuple[float, float, float]],
    fps: float = FPS,
    blank: tuple[float, float] | None = None,
) -> list[BallPoint | None]:
    track: list[BallPoint | None] = []
    for point in sample_polyline(keys, fps):
        if blank is not None and blank[0] <= point.time_s <= blank[1]:
            track.append(None)
        else:
            track.append(point)
    return track


def flight_run(
    keys: list[tuple[float, float, float]],
    players: list[Span] | None = None,
    fps: float = FPS,
    rim: Box = RIM,
    blank: tuple[float, float] | None = None,
) -> Run:
    points = sample_polyline(keys, fps)
    frames: list[Frame] = []
    for point in points:
        hidden = blank is not None and blank[0] <= point.time_s <= blank[1]
        ball = None if hidden else Box(point.x - 6, point.y - 6, point.x + 6, point.y + 6)
        present: list[Player] = []
        for span in players or []:
            if span.t0 <= point.time_s <= span.t1:
                present.append(Player(span.track_id, span.box))
        frames.append(Frame(index=point.frame, time_s=point.time_s, players=tuple(present), ball=ball, rim=rim))
    return Run(fps=fps, width=1280, height=720, frames=frames, model="synthetic")


def _at(keys: list[tuple[float, float, float]], time_s: float) -> tuple[float, float]:
    if time_s <= keys[0][0]:
        return keys[0][1], keys[0][2]
    if time_s >= keys[-1][0]:
        return keys[-1][1], keys[-1][2]
    for (t0, x0, y0), (t1, x1, y1) in zip(keys, keys[1:]):
        if t0 <= time_s <= t1:
            if t1 == t0:
                return x1, y1
            frac = (time_s - t0) / (t1 - t0)
            return x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac
    return keys[-1][1], keys[-1][2]
