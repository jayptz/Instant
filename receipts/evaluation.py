"""Compare events.jsonl to a hand-labeled shot list.

Ground truth is a CSV with columns ``time_s, made, shooter_name``. A detected
shot matches a labeled shot when their timestamps are within
``shot_match_tolerance_s`` (a second, by default). Matching is one-to-one and
greedy by closest time, so one make cannot cover two labels.

Shot recall and precision count whether the trip to the rim was found.
Make/miss accuracy and shooter accuracy are scored only on the matched pairs.
Shooter names come from players.json, the same map the box score uses, so
two track ids that share a name count as that player.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from receipts.config import Config, DEFAULTS
from receipts.io import load_events, load_players
from receipts.schema import Event
from receipts.stats import display_name


_MADE_TRUE = {"1", "true", "t", "yes", "y", "make", "made"}
_MADE_FALSE = {"0", "false", "f", "no", "n", "miss", "missed"}


@dataclass(frozen=True)
class TruthShot:
    time_s: float
    made: bool
    shooter_name: str


@dataclass(frozen=True)
class DetectedShot:
    time_s: float
    made: bool
    shooter_name: str | None
    uncertain: bool = False


@dataclass(frozen=True)
class Match:
    truth: TruthShot
    detected: DetectedShot
    dt_s: float

    @property
    def make_miss_correct(self) -> bool:
        return self.truth.made == self.detected.made

    @property
    def shooter_correct(self) -> bool:
        return names_match(self.detected.shooter_name, self.truth.shooter_name)


@dataclass(frozen=True)
class EvalReport:
    tolerance_s: float
    matches: tuple[Match, ...]
    misses: tuple[TruthShot, ...]
    false_positives: tuple[DetectedShot, ...]

    @property
    def truth_count(self) -> int:
        return len(self.matches) + len(self.misses)

    @property
    def detected_count(self) -> int:
        return len(self.matches) + len(self.false_positives)

    @property
    def shot_recall(self) -> float | None:
        if self.truth_count == 0:
            return None
        return len(self.matches) / self.truth_count

    @property
    def shot_precision(self) -> float | None:
        if self.detected_count == 0:
            return None
        return len(self.matches) / self.detected_count

    @property
    def make_miss_accuracy(self) -> float | None:
        if not self.matches:
            return None
        correct = sum(1 for match in self.matches if match.make_miss_correct)
        return correct / len(self.matches)

    @property
    def shooter_accuracy(self) -> float | None:
        if not self.matches:
            return None
        correct = sum(1 for match in self.matches if match.shooter_correct)
        return correct / len(self.matches)

    def to_dict(self) -> dict:
        return {
            "tolerance_s": self.tolerance_s,
            "counts": {
                "truth": self.truth_count,
                "detected": self.detected_count,
                "matched": len(self.matches),
                "misses": len(self.misses),
                "false_positives": len(self.false_positives),
            },
            "shot_recall": self.shot_recall,
            "shot_precision": self.shot_precision,
            "make_miss_accuracy": self.make_miss_accuracy,
            "shooter_accuracy": self.shooter_accuracy,
            "matches": [
                {
                    "truth_time_s": match.truth.time_s,
                    "detected_time_s": match.detected.time_s,
                    "dt_s": match.dt_s,
                    "truth_made": match.truth.made,
                    "detected_made": match.detected.made,
                    "make_miss_correct": match.make_miss_correct,
                    "truth_shooter": match.truth.shooter_name,
                    "detected_shooter": match.detected.shooter_name,
                    "shooter_correct": match.shooter_correct,
                    "uncertain": match.detected.uncertain,
                }
                for match in self.matches
            ],
            "misses": [_truth_dict(shot) for shot in self.misses],
            "false_positives": [_detected_dict(shot) for shot in self.false_positives],
        }


def names_match(predicted: str | None, truth: str) -> bool:
    if predicted is None or not predicted.strip() or not truth.strip():
        return False
    return predicted.strip().casefold() == truth.strip().casefold()


def match_shots(
    detected: list[DetectedShot],
    truth: list[TruthShot],
    tolerance_s: float,
) -> EvalReport:
    """Greedy one-to-one match. A pair at exactly ``tolerance_s`` still matches."""
    pairs: list[tuple[float, int, int]] = []
    for det_index, det in enumerate(detected):
        for truth_index, labeled in enumerate(truth):
            dt = abs(det.time_s - labeled.time_s)
            if dt <= tolerance_s:
                pairs.append((dt, det_index, truth_index))
    pairs.sort()
    used_det: set[int] = set()
    used_truth: set[int] = set()
    matches: list[Match] = []
    for dt, det_index, truth_index in pairs:
        if det_index in used_det or truth_index in used_truth:
            continue
        used_det.add(det_index)
        used_truth.add(truth_index)
        matches.append(Match(truth=truth[truth_index], detected=detected[det_index], dt_s=dt))
    matches.sort(key=lambda match: match.truth.time_s)
    misses = tuple(shot for index, shot in enumerate(truth) if index not in used_truth)
    false_positives = tuple(shot for index, shot in enumerate(detected) if index not in used_det)
    return EvalReport(
        tolerance_s=tolerance_s,
        matches=tuple(matches),
        misses=misses,
        false_positives=false_positives,
    )


def shots_from_events(events: list[Event], players: dict[int, str]) -> list[DetectedShot]:
    detected: list[DetectedShot] = []
    for event in events:
        if event.type != "shot":
            continue
        name = None
        if event.shooter_track_id is not None:
            # "#4" when the id was never named. That will not match "Maya".
            name = display_name(event.shooter_track_id, players)
        detected.append(
            DetectedShot(
                time_s=event.time_s,
                made=bool(event.made),
                shooter_name=name,
                uncertain=event.uncertain,
            )
        )
    return detected


def load_truth_csv(path: Path) -> list[TruthShot]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is empty")
        fields = {name.strip() for name in reader.fieldnames}
        missing = {"time_s", "made", "shooter_name"} - fields
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        shots: list[TruthShot] = []
        for row in reader:
            if not (row.get("time_s") or "").strip():
                continue
            shots.append(
                TruthShot(
                    time_s=float(row["time_s"]),
                    made=parse_made(row["made"]),
                    shooter_name=(row.get("shooter_name") or "").strip(),
                )
            )
    shots.sort(key=lambda shot: shot.time_s)
    return shots


def parse_made(value: str) -> bool:
    text = value.strip().casefold()
    if text in _MADE_TRUE:
        return True
    if text in _MADE_FALSE:
        return False
    raise ValueError(f"made must be 1/0, true/false, or make/miss, got {value!r}")


def score_events(
    events: list[Event],
    truth: list[TruthShot],
    players: dict[int, str] | None = None,
    cfg: Config = DEFAULTS,
) -> EvalReport:
    return match_shots(shots_from_events(events, players or {}), truth, cfg.shot_match_tolerance_s)


def evaluate_run(run_dir: Path, truth_csv: Path, cfg: Config = DEFAULTS) -> EvalReport:
    events_path = run_dir / "events.jsonl"
    if not events_path.exists():
        raise FileNotFoundError(f"no events at {events_path}. Run: receipts process {run_dir}")
    events = load_events(events_path)
    players = load_players(run_dir / "players.json")
    truth = load_truth_csv(truth_csv)
    report = score_events(events, truth, players, cfg)
    payload = report.to_dict()
    payload["run_dir"] = str(run_dir)
    payload["truth_csv"] = str(truth_csv)
    (run_dir / "eval.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return report


def format_report(report: EvalReport) -> str:
    lines = [
        _ratio_line("Shot recall", report.shot_recall, len(report.matches), report.truth_count),
        _ratio_line("Shot precision", report.shot_precision, len(report.matches), report.detected_count),
        _ratio_line(
            "Make/miss accuracy",
            report.make_miss_accuracy,
            sum(1 for match in report.matches if match.make_miss_correct),
            len(report.matches),
        ),
        _ratio_line(
            "Shooter accuracy",
            report.shooter_accuracy,
            sum(1 for match in report.matches if match.shooter_correct),
            len(report.matches),
        ),
        "",
        "Missed shots (in the CSV, not matched in events.jsonl) — check overlay.mp4:",
    ]
    if report.misses:
        lines.extend(f"  {_stamp(shot.time_s)}  {_made_word(shot.made):<4}  {shot.shooter_name}" for shot in report.misses)
    else:
        lines.append("  none")
    lines.append("")
    lines.append("False positives (in events.jsonl, not matched in the CSV) — check overlay.mp4:")
    if report.false_positives:
        for shot in report.false_positives:
            flag = "  uncertain" if shot.uncertain else ""
            who = shot.shooter_name or "Unknown"
            lines.append(f"  {_stamp(shot.time_s)}  {_made_word(shot.made):<4}  {who}{flag}")
    else:
        lines.append("  none")
    return "\n".join(lines)


def _ratio_line(label: str, value: float | None, numerator: int, denominator: int) -> str:
    if value is None:
        return f"{label}: n/a"
    return f"{label}: {value:.3f} ({numerator}/{denominator})"


def _stamp(time_s: float) -> str:
    return f"{time_s:8.2f}s"


def _made_word(made: bool) -> str:
    return "MAKE" if made else "MISS"


def _truth_dict(shot: TruthShot) -> dict:
    return {"time_s": shot.time_s, "made": shot.made, "shooter_name": shot.shooter_name}


def _detected_dict(shot: DetectedShot) -> dict:
    return {
        "time_s": shot.time_s,
        "made": shot.made,
        "shooter_name": shot.shooter_name,
        "uncertain": shot.uncertain,
    }
