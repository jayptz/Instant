from receipts.detect import best_box, class_ids_by_role, normalize_names, split_boxes, tracked_players
from receipts.schema import Box


def test_classes_match_by_name_for_a_fine_tuned_model_and_for_coco():
    fine = class_ids_by_role({0: "player", 1: "ball", 2: "rim"})
    assert fine == {"player": {0}, "ball": {1}, "rim": {2}}

    coco = class_ids_by_role(["person", "bicycle", "sports ball"])
    assert coco["player"] == {0}
    assert coco["ball"] == {2}
    assert coco["rim"] == set()

    assert normalize_names(["rim", "Player"])[1] == "Player"
    folded = class_ids_by_role({3: "Player", 4: "Hoop"})
    assert folded["player"] == {3}
    assert folded["rim"] == {4}


def test_ball_is_the_best_box_and_players_are_split_out():
    roles = {"player": {0}, "ball": {1}, "rim": {2}}
    xyxy = [[0, 0, 10, 10], [0, 0, 4, 4], [0, 0, 8, 8], [100, 100, 140, 130]]
    conf = [0.4, 0.9, 0.2, 0.8]
    cls = [1, 1, 0, 2]
    players, balls, rims = split_boxes(xyxy, conf, cls, roles)
    assert best_box(balls).conf == 0.9
    assert len(players) == 1
    assert rims[0].x1 == 100


def test_unconfirmed_tracks_are_dropped():
    class Fake:
        tracker_id = [7, -1, None]
        xyxy = [[0, 0, 10, 40], [0, 0, 10, 40], [0, 0, 10, 40]]
        confidence = [0.95, 0.95, 0.95]

        def __len__(self):
            return 3

    players = tracked_players(Fake())
    assert [player.track_id for player in players] == [7]
    assert isinstance(players[0].box, Box)
