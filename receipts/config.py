"""Thresholds for Receipts.

Times are seconds and distances are rim widths, so the same numbers hold
at a different frame rate or from a different seat in the gym. The rim
width is the fixed rim box, in pixels.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # --- ball track -------------------------------------------------------
    # A detection that jumps faster than this, then comes back, is a
    # detector spike rather than a real flight. Measured in rim widths
    # per second so a close camera and a wide camera share one number.
    max_ball_speed_rim_widths_per_s: float = 25.0
    # Gaps shorter than this are filled by linear interpolation. Longer
    # gaps stay empty: the ball was hidden, and a made-up path would
    # invent shots.
    ball_gap_fill_s: float = 0.20
    ball_min_conf: float = 0.15

    # --- fixed rim --------------------------------------------------------
    # The camera is on a tripod or a chair. One rim box is the median of
    # the per-frame detections, after dropping weak ones.
    rim_min_conf: float = 0.25
    rim_min_detections: int = 5

    # --- shot geometry ----------------------------------------------------
    # The shot zone sits above the rim. Height and half-width are rim widths.
    shot_zone_height_rim_widths: float = 3.0
    shot_zone_half_width_rim_widths: float = 1.5
    # How fast the ball must be traveling upward, in rim widths per second,
    # to count as "rising" when it enters the zone.
    min_rise_rim_widths_per_s: float = 1.0
    velocity_window_s: float = 0.15
    # The ball has to have come from below the rim on this rise. A rattle
    # that pops back up off the iron never gets this far below the rim,
    # so it does not start a second attempt.
    min_approach_below_rim_widths: float = 0.5
    approach_window_s: float = 1.0
    # Jitter allowed while walking backward along the rise, in rim widths.
    approach_reverse_rim_widths: float = 0.2
    # Crossing within this distance of either edge of the rim is a make or
    # a miss we are not sure about. The rim box is noisy at the edges.
    rim_edge_margin_rim_widths: float = 0.08
    # After the ball crosses the rim line, this is how long we wait to see
    # it clear the bottom of the rim. An upward reversal before that is a
    # rim-out, not a make.
    drop_through_s: float = 0.40
    bounce_up_rim_widths: float = 0.25
    attempt_timeout_s: float = 1.5
    # Do not open another attempt on the same trip through the rim.
    shot_cooldown_s: float = 0.30
    # A hole this long during an attempt means we guessed the path.
    uncertain_gap_s: float = 0.15

    # --- possession -------------------------------------------------------
    # Expand each player box by this many rim widths. The ball in a hand
    # often sits just outside the torso box.
    hold_pad_rim_widths: float = 0.35
    # A shot is credited only if the ball was this far below the top of the
    # rim while someone had it. The ball flies through the bodies standing
    # under the basket on its way in; those overlaps are not the release.
    hold_below_rim_widths: float = 1.0
    release_lookback_s: float = 1.5
    rebound_window_s: float = 2.5

    # Every make counts as two points until a three-point line exists.
    points_per_make: int = 2

    # --- eval -------------------------------------------------------------
    # A detected shot and a labeled shot are the same trip to the rim when
    # their timestamps are at most this far apart. The logged time is the
    # moment the ball crosses the rim line.
    shot_match_tolerance_s: float = 1.0

    # --- labeling frames --------------------------------------------------
    extract_every_s: float = 2.0
    # Extra frames around each detected shot. Those frames are where the
    # ball is small, fast, and in front of the rim.
    shot_oversample_window_s: float = 1.0
    shot_oversample_every_s: float = 0.25

    # --- render -----------------------------------------------------------
    highlight_pre_s: float = 2.0
    highlight_post_s: float = 1.5
    overlay_banner_s: float = 1.5
    default_fps: float = 30.0

    # --- detector ---------------------------------------------------------
    detect_model: str = "yolo11s.pt"
    detect_conf: float = 0.15
    detect_imgsz: int = 1280
    track_min_frames: int = 2
    track_activation_threshold: float = 0.5
    detect_log_every: int = 100

    # Class names, matched case-insensitively. A fine-tuned model whose
    # classes are literally player / ball / rim drops in. The extra names
    # let a stock COCO checkpoint find people and the ball before that.
    player_class_names: tuple[str, ...] = ("player", "person")
    ball_class_names: tuple[str, ...] = ("ball", "sports ball", "basketball")
    rim_class_names: tuple[str, ...] = ("rim", "hoop", "basket")

    # --- training ---------------------------------------------------------
    # Small-object defaults: a large image, and an augmentation preset that
    # does not mirror or overturn the court. A flipped gym teaches the
    # model a rim that hangs the wrong way and a floor that is the ceiling.
    train_base_model: str = "yolo11s.pt"
    train_imgsz: int = 1280
    train_epochs: int = 80
    train_batch: int = 8
    train_patience: int = 20
    train_fliplr: float = 0.0
    train_flipud: float = 0.0
    train_degrees: float = 5.0
    train_translate: float = 0.1
    train_scale: float = 0.5
    train_shear: float = 0.0
    train_perspective: float = 0.0
    train_mosaic: float = 1.0
    train_mixup: float = 0.0
    train_hsv_h: float = 0.015
    train_hsv_s: float = 0.5
    train_hsv_v: float = 0.3
    models_dir: str = "models"


DEFAULTS = Config()
