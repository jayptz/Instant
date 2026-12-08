"""Matching a detected shot log to a hand-labeled CSV."""

import json

from receipts.cli import main
from receipts.evaluation import (
    DetectedShot,
    TruthShot,
    evaluate_run,
    format_report,
    load_truth_csv,
    match_shots,
    score_events,
)
from receipts.io import save_events
from receipts.schema import Event


def _det(time_s, made=True, name="Jay", uncertain=False) -> DetectedShot:
    return DetectedShot(time_s=time_s, made=made, shooter_name=name, uncertain=uncertain)


def _truth(time_s, made=True, name="Jay") -> TruthShot:
    return TruthShot(time_s=time_s, made=made, shooter_name=name)


def test_exact_match():
    report = match_shots([_det(10.0)], [_truth(10.0)], tolerance_s=0.5)
    assert report.shot_recall == 1
    assert report.shot_precision == 1
    assert report.make_miss_accuracy == 1
    assert report.shooter_accuracy == 1
    assert report.misses == ()
    assert report.false_positives == ()


def test_off_by_tolerance():
    tolerance = 0.5
    on_the_line = match_shots([_det(10.5)], [_truth(10.0)], tolerance_s=tolerance)
    assert len(on_the_line.matches) == 1
    assert on_the_line.matches[0].dt_s == 0.5
    assert on_the_line.shot_recall == 1

    past_the_line = match_shots([_det(10.51)], [_truth(10.0)], tolerance_s=tolerance)
    assert past_the_line.matches == ()
    assert len(past_the_line.misses) == 1
    assert len(past_the_line.false_positives) == 1
    assert past_the_line.shot_recall == 0
    assert past_the_line.shot_precision == 0


def test_extra_detected_shot():
    report = match_shots([_det(10.0), _det(14.0, made=False, name="Alex")], [_truth(10.0)], tolerance_s=0.5)
    assert report.shot_recall == 1
    assert report.shot_precision == 0.5
    assert len(report.false_positives) == 1
    assert report.false_positives[0].time_s == 14.0
    assert report.misses == ()


def test_missed_shot():
    report = match_shots([_det(10.0)], [_truth(10.0), _truth(18.2, made=False, name="Alex")], tolerance_s=0.5)
    assert report.shot_recall == 0.5
    assert report.shot_precision == 1
    assert len(report.misses) == 1
    assert report.misses[0].time_s == 18.2
    assert report.false_positives == ()
    text = format_report(report)
    assert "18.20s" in text
    assert "Alex" in text


def test_closer_candidate_wins():
    report = match_shots([_det(9.6), _det(10.1)], [_truth(10.0)], tolerance_s=1.0)
    assert len(report.matches) == 1
    assert report.matches[0].detected.time_s == 10.1
    assert [shot.time_s for shot in report.false_positives] == [9.6]


def test_make_miss_accuracy_is_only_on_matched_shots():
    report = match_shots([_det(10.0, made=False)], [_truth(10.0, made=True)], tolerance_s=0.5)
    assert report.shot_recall == 1
    assert report.make_miss_accuracy == 0
    assert report.shooter_accuracy == 1


def test_shooter_accuracy_uses_players_json_and_merges_ids():
    events = [
        Event(type="shot", time_s=10.0, frame=200, made=True, shooter_track_id=4),
        Event(type="shot", time_s=20.0, frame=400, made=False, shooter_track_id=2),
    ]
    truth = [_truth(10.0, True, "Maya"), _truth(20.0, False, "Maya")]
    # Track 4 is Maya. Track 2 is Chris, so the second shot is the wrong shooter.
    report = score_events(events, truth, {1: "Maya", 4: "Maya", 2: "Chris"})
    assert report.shot_recall == 1
    assert report.make_miss_accuracy == 1
    assert report.shooter_accuracy == 0.5
    assert report.matches[0].shooter_correct
    assert report.matches[1].shooter_correct is False
    assert report.matches[1].detected.shooter_name == "Chris"


def test_eval_command_writes_misses_and_false_positives(tmp_path):
    events = [
        Event(type="shot", time_s=10.0, frame=200, made=True, shooter_track_id=1),
        Event(type="shot", time_s=22.05, frame=441, made=True, shooter_track_id=1, uncertain=True),
    ]
    save_events(tmp_path / "events.jsonl", events)
    (tmp_path / "players.json").write_text(json.dumps({"1": "Jay"}), encoding="utf-8")
    truth = tmp_path / "truth.csv"
    truth.write_text("time_s,made,shooter_name\n10.0,1,Jay\n18.2,0,Alex\n", encoding="utf-8")

    assert load_truth_csv(truth)[1].made is False
    assert main(["eval", str(tmp_path), str(truth)]) == 0

    payload = json.loads((tmp_path / "eval.json").read_text(encoding="utf-8"))
    assert payload["shot_recall"] == 0.5
    assert payload["shot_precision"] == 0.5
    assert payload["make_miss_accuracy"] == 1
    assert payload["shooter_accuracy"] == 1
    assert payload["misses"] == [{"time_s": 18.2, "made": False, "shooter_name": "Alex"}]
    assert payload["false_positives"][0]["time_s"] == 22.05
    assert payload["false_positives"][0]["uncertain"] is True

    report = evaluate_run(tmp_path, truth)
    text = format_report(report)
    assert "18.20s" in text
    assert "22.05s" in text
