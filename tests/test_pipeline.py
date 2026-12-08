"""The file passes stay separate: detections in, events out, stats from the log."""

import json

from receipts.cli import main
from receipts.io import load_events, save_run
from tests.synthetic import MAKE_KEYS, MISS_KEYS, SHOOTER_BOX, Span, flight_run


def test_process_and_stats_do_not_need_the_detector(tmp_path, capsys):
    later_keys = [(time_s + 4.0, x, y) for time_s, x, y in MISS_KEYS]
    run = flight_run(
        MAKE_KEYS + later_keys,
        players=[Span(0.0, 0.75, 5, SHOOTER_BOX), Span(4.0, 4.75, 5, SHOOTER_BOX)],
    )
    save_run(tmp_path / "detections.json.gz", run)

    assert main(["process", str(tmp_path), "--no-render"]) == 0
    events = load_events(tmp_path / "events.jsonl")
    shots = [event for event in events if event.type == "shot"]
    assert len(shots) == 2
    assert shots[0].made and shots[0].shooter_track_id == 5
    assert shots[1].made is False and shots[1].shooter_track_id == 5
    template = json.loads((tmp_path / "players.json").read_text(encoding="utf-8"))
    assert template["5"] == ""

    template["5"] = "Jay"
    (tmp_path / "players.json").write_text(json.dumps(template), encoding="utf-8")
    assert main(["stats", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert "Jay" in printed
    assert "50.0" in printed
