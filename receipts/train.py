"""Thin wrapper around Ultralytics training.

Defaults live in ``Config``: image size 1280 so the ball is more than a few
pixels, and no flips. Horizontal and vertical flips turn the court over.
A phone looking at one basket should not teach the model an upside-down rim.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from receipts.config import Config, DEFAULTS


def train_kwargs(
    data_yaml: str,
    cfg: Config = DEFAULTS,
    epochs: int | None = None,
    batch: int | None = None,
) -> dict:
    return {
        "data": data_yaml,
        "imgsz": cfg.train_imgsz,
        "epochs": cfg.train_epochs if epochs is None else epochs,
        "batch": cfg.train_batch if batch is None else batch,
        "patience": cfg.train_patience,
        "fliplr": cfg.train_fliplr,
        "flipud": cfg.train_flipud,
        "degrees": cfg.train_degrees,
        "translate": cfg.train_translate,
        "scale": cfg.train_scale,
        "shear": cfg.train_shear,
        "perspective": cfg.train_perspective,
        "mosaic": cfg.train_mosaic,
        "mixup": cfg.train_mixup,
        "hsv_h": cfg.train_hsv_h,
        "hsv_s": cfg.train_hsv_s,
        "hsv_v": cfg.train_hsv_v,
        "project": cfg.models_dir,
        "name": "train",
        "exist_ok": True,
    }


def train(
    data_yaml: Path,
    cfg: Config = DEFAULTS,
    model_path: str | None = None,
    epochs: int | None = None,
    batch: int | None = None,
    device: str | None = None,
) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("train needs the cv extra: pip install -e \".[cv]\"") from exc

    weights = model_path or cfg.train_base_model
    model = YOLO(weights)
    kwargs = train_kwargs(str(data_yaml), cfg, epochs=epochs, batch=batch)
    if device:
        kwargs["device"] = device
    results = model.train(**kwargs)
    save_dir = Path(getattr(results, "save_dir", Path(cfg.models_dir) / "train"))
    best = save_dir / "weights" / "best.pt"
    dest_dir = Path(cfg.models_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "best.pt"
    if not best.exists():
        raise RuntimeError(f"training finished but {best} is missing")
    shutil.copyfile(best, dest)
    print(f"wrote {dest}")
    return dest
