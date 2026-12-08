"""Command line. Three passes, and the tools that measure the model.

    receipts frame VIDEO --out RUN_DIR     detect, cached
    receipts process RUN_DIR               analyze, then render
    receipts stats RUN_DIR                 box score from events.jsonl
    receipts extract-frames VIDEO --out DIR
    receipts train DATA_YAML
    receipts eval RUN_DIR truth.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from receipts.analyze import AnalysisError, analyze
from receipts.config import DEFAULTS
from receipts.evaluation import evaluate_run, format_report
from receipts.extract import extract_frames
from receipts.io import load_events, load_players, load_run, save_events, update_player_template
from receipts.stats import box_score, format_box_score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="receipts", description="Makes, misses, and a box score from phone footage.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    frame = sub.add_parser("frame", help="Detect players, the ball, and the rim. Slow, cached, GPU.")
    frame.add_argument("video", type=Path)
    frame.add_argument("--out", type=Path, required=True, help="Run directory. Writes detections.json.gz.")
    frame.add_argument("--model", default=None, help=f"Ultralytics weights (default {DEFAULTS.detect_model}).")
    frame.add_argument("--device", default=None, help="Passed through to Ultralytics, e.g. cpu or 0.")

    process = sub.add_parser("process", help="Analyze cached detections and render. Does not re-run the detector.")
    process.add_argument("run_dir", type=Path)
    process.add_argument("--no-render", action="store_true", help="Write events.jsonl only.")

    stats = sub.add_parser("stats", help="Box score from events.jsonl and players.json.")
    stats.add_argument("run_dir", type=Path)

    extract = sub.add_parser("extract-frames", help="Save frames for labeling. Oversample shots when detections exist.")
    extract.add_argument("video", type=Path)
    extract.add_argument("--every", type=float, default=None, help=f"Seconds between uniform frames (default {DEFAULTS.extract_every_s}).")
    extract.add_argument("--out", type=Path, required=True)
    extract.add_argument("--detections", type=Path, default=None, help="detections.json.gz. Otherwise a cache next to the video is used if it exists.")

    train = sub.add_parser("train", help="Train a player/ball/rim detector. Saves models/best.pt.")
    train.add_argument("data_yaml", type=Path)
    train.add_argument("--model", default=None, help=f"Base weights (default {DEFAULTS.train_base_model}).")
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--batch", type=int, default=None)
    train.add_argument("--device", default=None)

    evaluate = sub.add_parser("eval", help="Score events.jsonl against a labeled CSV. Writes eval.json.")
    evaluate.add_argument("run_dir", type=Path)
    evaluate.add_argument("truth_csv", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "frame":
            return _frame(args)
        if args.cmd == "process":
            return _process(args)
        if args.cmd == "stats":
            return _stats(args)
        if args.cmd == "extract-frames":
            return _extract(args)
        if args.cmd == "train":
            return _train(args)
        if args.cmd == "eval":
            return _eval(args)
    except (AnalysisError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"unknown command {args.cmd}", file=sys.stderr)
    return 2


def _frame(args) -> int:
    from receipts.detect import detect_video

    if not args.video.exists():
        raise FileNotFoundError(f"video not found: {args.video}")
    detect_video(args.video, args.out, DEFAULTS, model_path=args.model, device=args.device)
    return 0


def _process(args) -> int:
    run_dir: Path = args.run_dir
    detections = run_dir / "detections.json.gz"
    if not detections.exists():
        raise FileNotFoundError(f"no detections at {detections}. Run: receipts frame VIDEO --out {run_dir}")
    run = load_run(detections)
    events = analyze(run, DEFAULTS)
    save_events(run_dir / "events.jsonl", events)
    track_ids = {player.track_id for frame in run.frames for player in frame.players}
    update_player_template(run_dir / "players.json", track_ids)
    shots = sum(1 for event in events if event.type == "shot")
    print(f"wrote {run_dir / 'events.jsonl'} ({shots} shots)")
    if args.no_render:
        return 0
    if not run.video:
        print("detections have no video path; skipped render", file=sys.stderr)
        return 0
    from receipts.render import render_run

    render_run(Path(run.video), run, events, load_players(run_dir / "players.json"), run_dir, DEFAULTS)
    return 0


def _stats(args) -> int:
    events_path = args.run_dir / "events.jsonl"
    if not events_path.exists():
        raise FileNotFoundError(f"no events at {events_path}. Run: receipts process {args.run_dir}")
    events = load_events(events_path)
    players = load_players(args.run_dir / "players.json")
    print(format_box_score(box_score(events, players, DEFAULTS)))
    return 0


def _extract(args) -> int:
    if not args.video.exists():
        raise FileNotFoundError(f"video not found: {args.video}")
    every = DEFAULTS.extract_every_s if args.every is None else args.every
    extract_frames(args.video, args.out, every, DEFAULTS, detections=args.detections)
    return 0


def _train(args) -> int:
    from receipts.train import train

    if not args.data_yaml.exists():
        raise FileNotFoundError(f"data yaml not found: {args.data_yaml}")
    train(args.data_yaml, DEFAULTS, model_path=args.model, epochs=args.epochs, batch=args.batch, device=args.device)
    return 0


def _eval(args) -> int:
    if not args.truth_csv.exists():
        raise FileNotFoundError(f"truth csv not found: {args.truth_csv}")
    report = evaluate_run(args.run_dir, args.truth_csv, DEFAULTS)
    print(format_report(report))
    print(f"\nwrote {args.run_dir / 'eval.json'}")
    return 0
