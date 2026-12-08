# Receipts

Phone footage of a pickup game goes in. A highlight reel of every make, and a box score, come out.

The slow part is the detector. It runs once and is cached. Shot logic, the box score, and eval are plain Python on that cache, so you can change a threshold and re-score a game without a GPU. Identity is a JSON file you edit while looking at a contact sheet. There is no face recognition.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[cv,dev]"

# 1. Detect. Slow, cached. Re-run only when the video or the weights change.
receipts frame game.mp4 --out runs/game

# 2. Name people. Open runs/game/players.jpg and edit runs/game/players.json.
#    Several track ids can share one name. The box score adds them together.

# 3. Analyze and render. This does not re-run the detector.
receipts process runs/game

# 4. Box score, computed from events.jsonl.
receipts stats runs/game
```

`runs/game/` then holds:

| file | what it is |
| --- | --- |
| `detections.json.gz` | one YOLO pass, ByteTrack ids on players, raw ball and rim |
| `events.jsonl` | the play-by-play. The only input to the box score |
| `players.json` | track id to name |
| `overlay.mp4` | boxes, ids, and a MAKE / MISS banner |
| `highlights.mp4` | a clip around every make |
| `players.jpg` | one crop per track id, for naming |

To measure a model and train the next one:

```bash
receipts extract-frames game.mp4 --every 2.0 --out frames/ --detections runs/game/detections.json.gz
# label the frames (below), export YOLO, then:
receipts train data.yaml
receipts frame game.mp4 --model models/best.pt --out runs/game
receipts process runs/game
receipts eval runs/game truth.csv
```

`pytest` runs the shot logic, the box score, and eval matching on scripted ball flights. No footage and no GPU.

## The three passes

`receipts frame` is the only pass that touches the model. Players are tracked with ByteTrack (`trackers.ByteTrackTracker`). The ball is the best detection in that frame, not a track. Classes are matched by name, so a checkpoint whose classes are `player`, `ball`, and `rim` drops in. A stock COCO checkpoint still finds `person` and `sports ball`; it will not find a rim, and `process` will say so.

`receipts process` reads `detections.json.gz` and writes `events.jsonl`. It locks one rim box (the median detection — the camera is sitting still), drops ball detections that teleport and come back, and fills gaps shorter than a fifth of a second. An attempt starts when the ball enters the zone above the rim while rising, having come from below the rim on that rise. A make is a downward crossing of the rim line inside the rim, followed by the ball clearing the bottom of the rim. A ball that crosses the line and kicks out is a miss. Holes, interpolated crossings, and balls on the edge of the rim are marked `uncertain`. The shooter is the last player holding the ball down at hand height before the rise. The rebounder is the first player to hold it after a miss.

`receipts stats` adds up `events.jsonl`. Field goals and rebounds are not stored anywhere else. Until a three-point line exists, every make is two points.

Thresholds live in `receipts/config.py`, in seconds or rim widths, so they travel with the frame rate and with how far the camera is from the hoop.

## Labeling

Classes, matched by name at inference, not by index:

1. `player`
2. `ball`
3. `rim`

Draw the ball tight. The rim is the hoop, not the whole backboard. `frames/manifest.csv` marks which frames were saved because a shot was nearby (`source=shot`). Those are the ones worth getting right.

`receipts extract-frames` never runs the detector. If a detection cache is already on disk it reuses it, finds the shot times with the same code as the box score, and keeps extra frames in a window around each shot (`shot_oversample_window_s` and `shot_oversample_every_s` in config). It looks for the cache at `<video_dir>/<stem>/detections.json.gz`, next to the video, or under `runs/<stem>/`. `--detections` points at a file directly.

### Roboflow

1. New project, type Object Detection.
2. Upload the JPEGs from `frames/`.
3. Add the three classes above. The order does not matter to Receipts.
4. Annotate, generate a version, and export **YOLOv8** (or any YOLO txt export). You get `data.yaml`, `images/`, and `labels/`.

### CVAT

1. New project. Labels: `player`, `ball`, `rim`.
2. New task. Upload the JPEGs.
3. Export the task as **YOLO 1.1**.
4. If the export has no `data.yaml`, write one. The numeric ids have to match the ids in the label txt files. Receipts reads the names back out of the trained weights, so this order is for Ultralytics, not for the box score.

```yaml
path: /absolute/path/to/dataset
train: images/train
val: images/val
names:
  0: player
  1: ball
  2: rim
```

Put a handful of clips in `val`. A split that is all one gym angle will not tell you if the ball detector survived a different phone.

## Training

```bash
receipts train data.yaml
```

This is a thin Ultralytics wrapper. The defaults are for a small ball and a rim, and they refuse to flip the court:

- `imgsz` 1280, so the ball is more than a few pixels
- `fliplr` 0 and `flipud` 0, so the floor stays the floor and the rim stays above the lane
- rotation capped at 5 degrees, no shear, no perspective
- scale jitter on, so a hoop filmed from the baseline and from the stands both show up

Weights land in `models/best.pt`. The Ultralytics run directory is `models/train/`. Override the base checkpoint or the length with `--model`, `--epochs`, and `--batch`. The starting point is `yolo11s.pt`.

```bash
receipts frame game.mp4 --model models/best.pt --out runs/game
```

## Eval

Label shots by hand. The time is the moment the ball reaches the rim — the same moment `overlay.mp4` puts up MAKE or MISS. `shot_match_tolerance_s` in config (1 second) is how far off that stamp can be.

```csv
time_s,made,shooter_name
12.40,1,Jay
18.10,0,Alex
```

`made` may be `1`/`0`, `true`/`false`, or `make`/`miss`. Names are compared case-insensitively through `players.json`, so two track ids that both say Jay count as Jay.

```bash
receipts eval runs/game truth.csv
```

The report is shot recall, shot precision, make/miss accuracy on the matched shots, and shooter accuracy on the matched shots. Misses and false positives are listed with timestamps so you can scrub `overlay.mp4`. The same report is written to `runs/game/eval.json`.

Matching is one-to-one and greedy by closest time. A pair exactly at the tolerance still matches. One detected make cannot cover two labeled shots.

## Tests

```bash
pytest
```

Synthetic games in `tests/` script the ball. They cover a make, a miss, a rim-out, a pass, a dropped-in ball, outlier removal, gap fill, shooter and rebounder, merged track ids, and the eval matcher (exact time, a pair on the tolerance boundary, an extra detection, a missed shot).

## Roadmap

- [x] Detect, track, call makes and misses, box score from the event log, overlay and highlights
- [x] Frames for labeling, a training wrapper, eval against a labeled CSV
- [ ] A three-point line, so a make from outside is worth three
- [ ] Jersey numbers or a roster you type once, in place of stitching track ids by hand
- [ ] Badminton as a second sport, on the same detect / analyze / render split
- [ ] The slow pass in the cloud. Phones only capture
