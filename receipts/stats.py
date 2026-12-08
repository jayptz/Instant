"""Box score derived from the play-by-play.

Nothing in here is a counter that gets incremented during detection.
Give it the event log and the name map and it adds up the game. Track ids
that share a name are one player.
"""

from __future__ import annotations

from dataclasses import dataclass

from receipts.config import Config, DEFAULTS
from receipts.schema import Event


@dataclass
class Line:
    name: str
    fgm: int = 0
    fga: int = 0
    reb: int = 0
    uncertain: int = 0

    def fg_pct(self) -> float | None:
        if self.fga == 0:
            return None
        return self.fgm / self.fga

    def points(self, points_per_make: int) -> int:
        return self.fgm * points_per_make


@dataclass
class BoxScore:
    lines: list[Line]
    uncertain_shots: int
    points_per_make: int

    def to_dict(self) -> dict:
        return {
            "points_per_make": self.points_per_make,
            "uncertain_shots": self.uncertain_shots,
            "players": [
                {
                    "name": line.name,
                    "fgm": line.fgm,
                    "fga": line.fga,
                    "fg_pct": line.fg_pct(),
                    "reb": line.reb,
                    "pts": line.points(self.points_per_make),
                    "uncertain": line.uncertain,
                }
                for line in self.lines
            ],
        }


def display_name(track_id: int | None, players: dict[int, str]) -> str:
    if track_id is None:
        return "Unknown"
    name = players.get(track_id)
    if name is None or not name.strip():
        return f"#{track_id}"
    return name.strip()


def box_score(events: list[Event], players: dict[int, str] | None = None, cfg: Config = DEFAULTS) -> BoxScore:
    names = players or {}
    rows: dict[str, Line] = {}
    uncertain_shots = 0

    def row(name: str) -> Line:
        return rows.setdefault(name, Line(name))

    for event in events:
        if event.type == "shot":
            line = row(display_name(event.shooter_track_id, names))
            line.fga += 1
            if event.made:
                line.fgm += 1
            if event.uncertain:
                line.uncertain += 1
                uncertain_shots += 1
        elif event.type == "rebound":
            row(display_name(event.rebounder_track_id, names)).reb += 1

    ordered = sorted(rows.values(), key=lambda line: (-line.fga, -line.reb, line.name))
    return BoxScore(lines=ordered, uncertain_shots=uncertain_shots, points_per_make=cfg.points_per_make)


def format_box_score(score: BoxScore) -> str:
    header = f"{'Player':<16}{'FGM':>5}{'FGA':>5}{'FG%':>7}{'REB':>5}{'PTS':>5}"
    body = [header]
    totals = Line("TOTAL")
    for line in score.lines:
        body.append(_format_line(line, score.points_per_make))
        totals.fgm += line.fgm
        totals.fga += line.fga
        totals.reb += line.reb
        totals.uncertain += line.uncertain
    body.append(_format_line(totals, score.points_per_make))
    if score.uncertain_shots:
        body.append(f"{score.uncertain_shots} uncertain shot(s) included above.")
    note = f"PTS counts every make as {score.points_per_make}. Threes are not split out yet."
    body.append(note)
    return "\n".join(body)


def _format_line(line: Line, points_per_make: int) -> str:
    pct = "—" if line.fg_pct() is None else f"{100.0 * line.fg_pct():.1f}"
    return f"{line.name:<16}{line.fgm:>5}{line.fga:>5}{pct:>7}{line.reb:>5}{line.points(points_per_make):>5}"
