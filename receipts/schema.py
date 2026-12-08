"""Shared records. The detector writes a Run; everything later reads it."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    def to_dict(self) -> dict:
        return {
            "xyxy": [self.x1, self.y1, self.x2, self.y2],
            "conf": self.conf,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "Box | None":
        if not data:
            return None
        x1, y1, x2, y2 = data["xyxy"]
        return cls(float(x1), float(y1), float(x2), float(y2), float(data.get("conf", 1.0)))


@dataclass(frozen=True)
class Player:
    track_id: int
    box: Box

    def to_dict(self) -> dict:
        return {"track_id": self.track_id, "xyxy": [self.box.x1, self.box.y1, self.box.x2, self.box.y2], "conf": self.box.conf}

    @classmethod
    def from_dict(cls, data: dict) -> "Player":
        x1, y1, x2, y2 = data["xyxy"]
        return cls(int(data["track_id"]), Box(float(x1), float(y1), float(x2), float(y2), float(data.get("conf", 1.0))))


@dataclass(frozen=True)
class Frame:
    index: int
    time_s: float
    players: tuple[Player, ...] = ()
    ball: Box | None = None
    rim: Box | None = None

    def to_dict(self) -> dict:
        return {
            "frame": self.index,
            "time_s": self.time_s,
            "players": [p.to_dict() for p in self.players],
            "ball": None if self.ball is None else self.ball.to_dict(),
            "rim": None if self.rim is None else self.rim.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Frame":
        return cls(
            index=int(data["frame"]),
            time_s=float(data["time_s"]),
            players=tuple(Player.from_dict(p) for p in data.get("players", [])),
            ball=Box.from_dict(data.get("ball")),
            rim=Box.from_dict(data.get("rim")),
        )


@dataclass
class Run:
    fps: float
    width: int
    height: int
    frames: list[Frame]
    video: str | None = None
    model: str = ""
    version: int = 1

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "video": self.video,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "model": self.model,
            "frames": [f.to_dict() for f in self.frames],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Run":
        return cls(
            fps=float(data["fps"]),
            width=int(data["width"]),
            height=int(data["height"]),
            frames=[Frame.from_dict(f) for f in data["frames"]],
            video=data.get("video"),
            model=str(data.get("model", "")),
            version=int(data.get("version", 1)),
        )


@dataclass(frozen=True)
class Event:
    """One line of the play-by-play. Stats are computed from these, never stored beside them."""

    type: str
    time_s: float
    frame: int
    made: bool | None = None
    uncertain: bool = False
    shooter_track_id: int | None = None
    rebounder_track_id: int | None = None
    release_time_s: float | None = None
    shot_time_s: float | None = None

    def to_dict(self) -> dict:
        if self.type == "shot":
            return {
                "type": "shot",
                "time_s": self.time_s,
                "frame": self.frame,
                "made": self.made,
                "uncertain": self.uncertain,
                "shooter_track_id": self.shooter_track_id,
                "release_time_s": self.release_time_s,
            }
        if self.type == "rebound":
            return {
                "type": "rebound",
                "time_s": self.time_s,
                "frame": self.frame,
                "rebounder_track_id": self.rebounder_track_id,
                "shot_time_s": self.shot_time_s,
            }
        raise ValueError(f"unknown event type {self.type!r}")

    @classmethod
    def from_dict(cls, data: dict) -> "Event":
        kind = data["type"]
        if kind == "shot":
            return cls(
                type="shot",
                time_s=float(data["time_s"]),
                frame=int(data["frame"]),
                made=bool(data["made"]) if data.get("made") is not None else None,
                uncertain=bool(data.get("uncertain", False)),
                shooter_track_id=_optional_int(data.get("shooter_track_id")),
                release_time_s=_optional_float(data.get("release_time_s")),
            )
        if kind == "rebound":
            return cls(
                type="rebound",
                time_s=float(data["time_s"]),
                frame=int(data["frame"]),
                rebounder_track_id=_optional_int(data.get("rebounder_track_id")),
                shot_time_s=_optional_float(data.get("shot_time_s")),
            )
        raise ValueError(f"unknown event type {kind!r}")


def _optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    return int(value)  # type: ignore[arg-type]


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    return float(value)  # type: ignore[arg-type]
