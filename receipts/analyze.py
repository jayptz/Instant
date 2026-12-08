"""The fast pass: cached detections in, play-by-play out. No model, no video."""

from __future__ import annotations

from receipts.attribution import attribute
from receipts.ball import align, clock_from_frames, interpolate_gaps, points_from_run, remove_outliers
from receipts.config import Config, DEFAULTS
from receipts.events import to_events
from receipts.schema import Event, Run
from receipts.shots import detect_shots, fixed_rim


class AnalysisError(Exception):
    """The clip cannot be scored from the detections we have."""


def analyze(run: Run, cfg: Config = DEFAULTS) -> list[Event]:
    if not run.frames:
        raise AnalysisError("detections have no frames")
    indexes = [frame.index for frame in run.frames]
    if indexes != list(range(len(run.frames))):
        raise AnalysisError("detections must include every frame from 0, in order")

    rim = fixed_rim(run.frames, cfg)
    if rim is None:
        raise AnalysisError(
            "no stable rim in the detections. Train a model with a rim class "
            f"(need at least {cfg.rim_min_detections} rim boxes) and re-run frame."
        )

    raw = points_from_run(run, cfg)
    cleaned = remove_outliers(raw, rim.width, cfg)
    filled = interpolate_gaps(cleaned, clock_from_frames(run.frames), cfg)
    track = align(len(run.frames), filled)
    shots = detect_shots(track, rim, cfg)
    return to_events(attribute(shots, run.frames, track, rim, cfg))
