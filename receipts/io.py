"""Read and write the cached artifacts. Analysis never re-runs detection."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from receipts.schema import Event, Run


def save_run(path: Path, run: Run) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(run.to_dict(), handle)


def load_run(path: Path) -> Run:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    return Run.from_dict(data)


def save_events(path: Path, events: list[Event]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(event.to_dict()) for event in events]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_events(path: Path) -> list[Event]:
    events: list[Event] = []
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(Event.from_dict(json.loads(line)))
    return events


def load_players(path: Path) -> dict[int, str]:
    """Map track id -> name. Blank names are unmapped. Several ids may share a name."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a JSON object of track id -> name")
    players: dict[int, str] = {}
    for key, value in raw.items():
        name = "" if value is None else str(value).strip()
        if not name:
            continue
        players[int(key)] = name
    return players


def update_player_template(path: Path, track_ids: set[int]) -> None:
    """Add newly seen track ids without overwriting names the user already typed."""
    raw: dict[str, str] = {}
    if path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"{path} must be a JSON object of track id -> name")
        raw = {str(key): "" if value is None else str(value) for key, value in loaded.items()}
    for track_id in track_ids:
        raw.setdefault(str(track_id), "")
    ordered = {key: raw[key] for key in sorted(raw, key=lambda item: int(item))}
    path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
