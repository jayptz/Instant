"""Play-by-play. A shot, and a rebound only when the shot missed."""

from __future__ import annotations

from receipts.attribution import AttributedShot
from receipts.schema import Event


def to_events(shots: list[AttributedShot]) -> list[Event]:
    events: list[Event] = []
    for item in shots:
        shot = item.shot
        events.append(
            Event(
                type="shot",
                time_s=shot.time_s,
                frame=shot.frame,
                made=shot.made,
                uncertain=shot.uncertain,
                shooter_track_id=item.shooter_track_id,
                release_time_s=shot.release_time_s,
            )
        )
        if not shot.made and item.rebounder_track_id is not None and item.rebound_time_s is not None:
            events.append(
                Event(
                    type="rebound",
                    time_s=item.rebound_time_s,
                    frame=item.rebound_frame if item.rebound_frame is not None else shot.frame,
                    rebounder_track_id=item.rebounder_track_id,
                    shot_time_s=shot.time_s,
                )
            )
    events.sort(key=lambda event: (event.time_s, 0 if event.type == "shot" else 1))
    return events
