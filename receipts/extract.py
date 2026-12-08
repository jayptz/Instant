"""Save frames for labeling. Shots are oversampled when a detection cache exists.

This pass does not run the detector. If ``detections.json.gz`` is already
on disk, shot times come from the same analyze pass as the box score, and
frames near those times are kept more densely. The ball at the rim is the
hard, important case.
"""

from __future__ import annotations

from pathlib import Path

from receipts.analyze import AnalysisError, analyze
from receipts.config import Config, DEFAULTS
from receipts.io import load_run


def sample_times(duration_s: float, every_s: float, shot_times: list[float], cfg: Config = DEFAULTS) -> list[float]:
    if every_s <= 0:
        raise ValueError("--every must be positive")
    times = _uniform_times(duration_s, every_s)
    times.extend(_shot_times(duration_s, shot_times, cfg))
    # Stable unique, rounded just enough to collapse 1.0000001 with 1.0.
    unique = sorted({round(time_s, 4) for time_s in times if 0.0 <= time_s <= duration_s + 1e-6})
    return [min(time_s, duration_s) for time_s in unique]


def times_to_frames(times: list[float], fps: float, frame_count: int) -> list[int]:
    if fps <= 0 or frame_count <= 0:
        return []
    last = frame_count - 1
    frames: list[int] = []
    for time_s in times:
        index = int(round(time_s * fps))
        # The sample at exactly ``duration`` rounds to one past the last frame.
        index = min(max(index, 0), last)
        frames.append(index)
    return sorted(set(frames))


def cached_detection_candidates(video: Path) -> list[Path]:
    stem = video.stem
    return [
        video.parent / stem / "detections.json.gz",
        video.with_name(stem + ".detections.json.gz"),
        video.parent / "detections.json.gz",
        Path("runs") / stem / "detections.json.gz",
    ]


def find_cached_detections(video: Path, explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"detections not found: {explicit}")
        return explicit
    for candidate in cached_detection_candidates(video):
        if candidate.exists():
            return candidate
    return None


def shot_times_from_detections(path: Path, cfg: Config = DEFAULTS) -> list[float]:
    run = load_run(path)
    try:
        events = analyze(run, cfg)
    except AnalysisError:
        return []
    return [event.time_s for event in events if event.type == "shot"]


def extract_frames(
    video: Path,
    out_dir: Path,
    every_s: float,
    cfg: Config = DEFAULTS,
    detections: Path | None = None,
) -> int:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("extract-frames needs the cv extra: pip install -e \".[cv]\"") from exc

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or cfg.default_fps
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = (frame_count / fps) if frame_count and fps else 0.0

    cache = find_cached_detections(video, detections)
    shot_times: list[float] = []
    if cache is not None:
        shot_times = shot_times_from_detections(cache, cfg)
        print(f"using {cache} ({len(shot_times)} shots) to oversample")
    else:
        print("no cached detections; sampling uniformly. Run `receipts frame` first to oversample shots.")

    count = frame_count or 1
    times = sample_times(duration_s, every_s, shot_times, cfg)
    wanted = set(times_to_frames(times, fps, count))
    # The manifest marks every frame the shot oversampler asked for, including
    # times that also sit on the uniform grid. Those are the rim frames.
    shot_frames = set(times_to_frames(_shot_times(duration_s, shot_times, cfg), fps, count))

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    manifest_lines = ["frame,time_s,source"]
    index = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if index in wanted:
            name = f"frame_{index:06d}.jpg"
            cv2.imwrite(str(out_dir / name), image)
            source = "shot" if index in shot_frames else "uniform"
            manifest_lines.append(f"{index},{index / fps:.4f},{source}")
            saved += 1
        index += 1
    cap.release()
    (out_dir / "manifest.csv").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"wrote {saved} frames to {out_dir}")
    return saved


def _uniform_times(duration_s: float, every_s: float) -> list[float]:
    times: list[float] = []
    time_s = 0.0
    while time_s <= duration_s + 1e-9:
        times.append(time_s)
        time_s += every_s
    return times


def _shot_times(duration_s: float, shot_times: list[float], cfg: Config) -> list[float]:
    if cfg.shot_oversample_every_s <= 0:
        return []
    times: list[float] = []
    half = cfg.shot_oversample_window_s
    step = cfg.shot_oversample_every_s
    for shot_time in shot_times:
        time_s = shot_time - half
        last = shot_time + half
        while time_s <= last + 1e-9:
            if 0.0 <= time_s <= duration_s + 1e-6:
                times.append(time_s)
            time_s += step
    return times
