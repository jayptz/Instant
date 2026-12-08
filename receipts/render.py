"""Draw the clip a person can check: overlay, make reel, tagging sheet.

Identity is the track id printed on ``players.jpg``. There is no face
recognition. Someone looks at the crop and types the name into players.json.
"""

from __future__ import annotations

from pathlib import Path

from receipts.config import Config, DEFAULTS
from receipts.schema import Box, Event, Frame, Run
from receipts.shots import fixed_rim


def representative_tracks(frames: list[Frame]) -> dict[int, tuple[int, Box]]:
    """The largest box per track id. Closest to the camera, easiest to name."""
    best: dict[int, tuple[float, int, Box]] = {}
    for frame in frames:
        for player in frame.players:
            area = player.box.width * player.box.height
            current = best.get(player.track_id)
            if current is None or area > current[0]:
                best[player.track_id] = (area, frame.index, player.box)
    return {track_id: (index, box) for track_id, (_, index, box) in best.items()}


def highlight_windows(events: list[Event], duration_s: float, cfg: Config = DEFAULTS) -> list[tuple[float, float]]:
    """Clips around makes only. Overlapping makes become one clip."""
    spans: list[tuple[float, float]] = []
    for event in events:
        if event.type != "shot" or not event.made:
            continue
        start = max(0.0, event.time_s - cfg.highlight_pre_s)
        end = min(duration_s, event.time_s + cfg.highlight_post_s)
        if end > start:
            spans.append((start, end))
    spans.sort()
    merged: list[tuple[float, float]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def render_run(
    video: Path,
    run: Run,
    events: list[Event],
    players: dict[int, str],
    out_dir: Path,
    cfg: Config = DEFAULTS,
) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("render needs the cv extra: pip install -e \".[cv]\"") from exc

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video}")
    fps = run.fps or float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or cfg.default_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or run.width
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or run.height
    rim = fixed_rim(run.frames, cfg)
    by_frame = {frame.index: frame for frame in run.frames}
    reps = representative_tracks(run.frames)
    crops: dict[int, object] = {}

    out_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_dir / "overlay.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    index = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        time_s = index / fps
        _draw_overlay(cv2, image, by_frame.get(index), rim, events, players, time_s, cfg)
        _collect_crop(cv2, image, index, reps, crops)
        writer.write(image)
        index += 1
    writer.release()
    cap.release()
    duration_s = index / fps if fps else 0.0
    _write_highlights(cv2, video, events, fps, width, height, duration_s, out_dir / "highlights.mp4", cfg)
    if crops:
        sheet = _compose_sheet(cv2, crops, players)
        cv2.imwrite(str(out_dir / "players.jpg"), sheet)
    print(f"wrote {out_dir / 'overlay.mp4'}")


def _draw_overlay(cv2, image, frame: Frame | None, rim: Box | None, events, players, time_s: float, cfg: Config) -> None:
    if rim is not None:
        _rect(cv2, image, rim, (255, 180, 0), 2)
    if frame is not None:
        if frame.ball is not None:
            center = (int(frame.ball.cx), int(frame.ball.cy))
            cv2.circle(image, center, 8, (0, 140, 255), -1)
        for player in frame.players:
            _rect(cv2, image, player.box, (40, 180, 40), 2)
            label = players.get(player.track_id) or f"#{player.track_id}"
            cv2.putText(
                image,
                label,
                (int(player.box.x1), max(16, int(player.box.y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (40, 180, 40),
                2,
                cv2.LINE_AA,
            )
    for event in events:
        if event.type != "shot":
            continue
        if not (event.time_s <= time_s <= event.time_s + cfg.overlay_banner_s):
            continue
        text = "MAKE" if event.made else "MISS"
        if event.uncertain:
            text += "?"
        color = (40, 180, 40) if event.made else (40, 40, 220)
        cv2.putText(image, text, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3, cv2.LINE_AA)


def _rect(cv2, image, box: Box, color, thickness: int) -> None:
    cv2.rectangle(image, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), color, thickness)


def _collect_crop(cv2, image, index: int, reps: dict[int, tuple[int, Box]], crops: dict) -> None:
    height, width = image.shape[:2]
    for track_id, (frame_index, box) in reps.items():
        if frame_index != index or track_id in crops:
            continue
        pad_x = 0.08 * box.width
        pad_y = 0.08 * box.height
        x1 = max(0, int(box.x1 - pad_x))
        y1 = max(0, int(box.y1 - pad_y))
        x2 = min(width, int(box.x2 + pad_x))
        y2 = min(height, int(box.y2 + pad_y))
        if x2 <= x1 or y2 <= y1:
            continue
        crops[track_id] = image[y1:y2, x1:x2].copy()


def _compose_sheet(cv2, crops: dict, players: dict[int, str]):
    import numpy as np

    thumb_w, thumb_h = 180, 240
    label_h = 28
    cols = 4
    ids = sorted(crops)
    rows = (len(ids) + cols - 1) // cols
    sheet = np.full((rows * (thumb_h + label_h) + 16, cols * thumb_w + 16, 3), 245, dtype=np.uint8)
    for position, track_id in enumerate(ids):
        row, col = divmod(position, cols)
        crop = cv2.resize(crops[track_id], (thumb_w - 12, thumb_h - 12))
        x = 8 + col * thumb_w
        y = 8 + row * (thumb_h + label_h)
        sheet[y : y + crop.shape[0], x : x + crop.shape[1]] = crop
        name = players.get(track_id) or ""
        text = f"#{track_id} {name}".strip()
        cv2.putText(sheet, text, (x, y + thumb_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return sheet


def _write_highlights(cv2, video: Path, events, fps: float, width: int, height: int, duration_s: float, out_path: Path, cfg: Config) -> None:
    windows = highlight_windows(events, duration_s, cfg)
    if not windows:
        print("no makes, so no highlights.mp4")
        return
    cap = cv2.VideoCapture(str(video))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    index = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        time_s = index / fps
        if any(start <= time_s <= end for start, end in windows):
            writer.write(image)
        index += 1
    writer.release()
    cap.release()
    print(f"wrote {out_path}")
