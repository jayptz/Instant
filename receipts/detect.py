"""The slow pass. YOLO once per frame, ByteTrack on players, ball left raw.

Class ids are not a contract. A box counts as a player, ball, or rim when
its class name matches ``Config`` (``player`` / ``ball`` / ``rim`` on a
fine-tuned model, with COCO aliases so a stock checkpoint still finds
people and the ball). The ball is the single best detection that frame.
Players go through ByteTrack so a person keeps one id while they are visible.
"""

from __future__ import annotations

from pathlib import Path

from receipts.config import Config, DEFAULTS
from receipts.io import save_run
from receipts.schema import Box, Frame, Player, Run


def normalize_names(names: dict | list) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    return {index: str(name) for index, name in enumerate(names)}


def class_ids_by_role(names: dict | list, cfg: Config = DEFAULTS) -> dict[str, set[int]]:
    folded = {
        "player": {name.casefold() for name in cfg.player_class_names},
        "ball": {name.casefold() for name in cfg.ball_class_names},
        "rim": {name.casefold() for name in cfg.rim_class_names},
    }
    found = {role: set() for role in folded}
    for index, name in normalize_names(names).items():
        label = name.casefold()
        for role, aliases in folded.items():
            if label in aliases:
                found[role].add(index)
    return found


def best_box(boxes: list[Box]) -> Box | None:
    if not boxes:
        return None
    return max(boxes, key=lambda box: box.conf)


def split_boxes(
    xyxy,
    conf,
    cls,
    roles: dict[str, set[int]],
    cfg: Config = DEFAULTS,
) -> tuple[list[tuple[Box, int]], list[Box], list[Box]]:
    players: list[tuple[Box, int]] = []
    balls: list[Box] = []
    rims: list[Box] = []
    for box, score, kind in zip(xyxy, conf, cls):
        class_id = int(kind)
        parsed = Box(float(box[0]), float(box[1]), float(box[2]), float(box[3]), conf=float(score))
        if class_id in roles["player"]:
            players.append((parsed, class_id))
        elif class_id in roles["ball"] and parsed.conf >= cfg.ball_min_conf:
            balls.append(parsed)
        elif class_id in roles["rim"] and parsed.conf >= cfg.rim_min_conf:
            rims.append(parsed)
    return players, balls, rims


def tracked_players(tracked) -> list[Player]:
    """Keep confirmed ByteTrack ids. ``-1`` is a track that is not real yet."""
    ids = getattr(tracked, "tracker_id", None)
    if ids is None or len(tracked) == 0:
        return []
    players: list[Player] = []
    confidences = tracked.confidence
    for xyxy, score, track_id in zip(tracked.xyxy, confidences, ids):
        if track_id is None or int(track_id) < 0:
            continue
        players.append(
            Player(
                track_id=int(track_id),
                box=Box(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]), conf=float(score)),
            )
        )
    return players


def detect_video(
    video: Path,
    out_dir: Path,
    cfg: Config = DEFAULTS,
    model_path: str | None = None,
    device: str | None = None,
) -> Path:
    """Run the detector and write ``detections.json.gz``. Does not analyze."""
    cv2, model, roles = _load_model(model_path or cfg.detect_model, cfg)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or cfg.default_fps
    tracker = _tracker(fps, cfg)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    frames: list[Frame] = []
    index = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        predict_kwargs = {"source": image, "imgsz": cfg.detect_imgsz, "conf": cfg.detect_conf, "verbose": False}
        if device:
            predict_kwargs["device"] = device
        result = model.predict(**predict_kwargs)[0]
        players, ball, rim = _read_result(result, roles, tracker, cfg)
        frames.append(Frame(index=index, time_s=index / fps, players=tuple(players), ball=ball, rim=rim))
        index += 1
        if cfg.detect_log_every and index % cfg.detect_log_every == 0:
            total = f"/{frame_count}" if frame_count else ""
            print(f"frame {index}{total}", flush=True)
    cap.release()

    run = Run(
        fps=fps,
        width=width,
        height=height,
        frames=frames,
        video=str(video.resolve()),
        model=model_path or cfg.detect_model,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "detections.json.gz"
    save_run(path, run)
    print(f"wrote {path} ({len(frames)} frames)")
    return path


def _load_model(model_path: str, cfg: Config):
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("frame needs the cv extra: pip install -e \".[cv]\"") from exc
    model = YOLO(model_path)
    roles = class_ids_by_role(model.names, cfg)
    if not roles["player"] and not roles["ball"] and not roles["rim"]:
        raise RuntimeError(
            "the model has none of the classes player/person, ball/sports ball, or rim. "
            f"class names: {normalize_names(model.names)}"
        )
    return cv2, model, roles


def _tracker(fps: float, cfg: Config):
    try:
        from trackers import ByteTrackTracker
    except ImportError as exc:
        raise RuntimeError("frame needs the cv extra: pip install -e \".[cv]\"") from exc
    # A player has to show up on consecutive frames before they earn an id,
    # which keeps one-frame false people out of the box score. frame_rate
    # scales how long a hidden player keeps their id.
    return ByteTrackTracker(
        frame_rate=fps,
        minimum_consecutive_frames=cfg.track_min_frames,
        track_activation_threshold=cfg.track_activation_threshold,
    )


def _read_result(result, roles: dict[str, set[int]], tracker, cfg: Config):
    import supervision as sv

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        tracked = tracker.update(_empty_detections(sv))
        return tracked_players(tracked), None, None
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy()
    players, balls, rims = split_boxes(xyxy, conf, cls, roles, cfg)
    tracked = tracker.update(_player_detections(sv, players))
    return tracked_players(tracked), best_box(balls), best_box(rims)


def _empty_detections(sv):
    import numpy as np

    if hasattr(sv.Detections, "empty"):
        return sv.Detections.empty()
    return sv.Detections(
        xyxy=np.zeros((0, 4), dtype=np.float32),
        confidence=np.zeros((0,), dtype=np.float32),
        class_id=np.zeros((0,), dtype=int),
    )


def _player_detections(sv, players: list[tuple[Box, int]]):
    import numpy as np

    if not players:
        return _empty_detections(sv)
    return sv.Detections(
        xyxy=np.array([[box.x1, box.y1, box.x2, box.y2] for box, _ in players], dtype=np.float32),
        confidence=np.array([box.conf for box, _ in players], dtype=np.float32),
        class_id=np.array([class_id for _, class_id in players], dtype=int),
    )
