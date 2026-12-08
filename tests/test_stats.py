import json

from receipts.io import load_players, update_player_template
from receipts.schema import Event
from receipts.stats import box_score, format_box_score


def _shot(time_s, made, shooter, uncertain=False) -> Event:
    return Event(type="shot", time_s=time_s, frame=int(time_s * 20), made=made, shooter_track_id=shooter, uncertain=uncertain)


def _rebound(time_s, rebounder) -> Event:
    return Event(type="rebound", time_s=time_s, frame=int(time_s * 20), rebounder_track_id=rebounder, shot_time_s=time_s - 0.4)


def test_box_score_is_derived_from_events_and_merges_track_ids():
    events = [
        _shot(1.0, True, 1),
        _shot(5.0, False, 4),
        _rebound(5.4, 4),
        _shot(9.0, True, 2),
        _shot(12.0, False, None, uncertain=True),
    ]
    # Track 1 and track 4 are the same person. The box score must add them.
    score = box_score(events, {1: "Maya", 4: "Maya", 2: "Chris"})
    by_name = {line.name: line for line in score.lines}

    assert by_name["Maya"].fgm == 1
    assert by_name["Maya"].fga == 2
    assert by_name["Maya"].reb == 1
    assert by_name["Maya"].points(score.points_per_make) == 2

    assert by_name["Chris"].fgm == 1 and by_name["Chris"].fga == 1 and by_name["Chris"].reb == 0
    assert by_name["Unknown"].fga == 1 and by_name["Unknown"].uncertain == 1
    assert score.uncertain_shots == 1

    # A rebound is not a field goal attempt. Re-adding the log changes nothing
    # because the score is a pure function of the events.
    again = box_score(events, {1: "Maya", 4: "Maya", 2: "Chris"})
    assert again.to_dict() == score.to_dict()
    assert "Maya" in format_box_score(score)


def test_unmapped_track_keeps_its_id_and_template_does_not_clobber_names(tmp_path):
    score = box_score([_shot(1.0, True, 7)], {})
    assert score.lines[0].name == "#7"

    path = tmp_path / "players.json"
    path.write_text(json.dumps({"2": "Ada"}), encoding="utf-8")
    update_player_template(path, {2, 5})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["2"] == "Ada"
    assert saved["5"] == ""
    assert load_players(path) == {2: "Ada"}
