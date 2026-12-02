# osu-enhanced-match-decision-support-system
OSU Men's Soccer backed project for automated timestamping of match footage utilizing AI tools.

This README covers the ball detection and tracking block (`ball_tracker.py`): how to run it, how to check it, and how to train the model.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

A plain `pip install torch` gives the CPU build. If you have an NVIDIA GPU, install the CUDA build of torch first (see pytorch.org, "Get Started"), otherwise the tracker is far too slow, since it doesn't utilize your NVIDIA GPU.

Not in git: match videos, `test_videos/*.mp4` (too big), `yolo26*.pt` weights (when you run `ball_tracker` it will install automatically), `AI_training/ball_dataset/` (training data). 

## Use the ball tracker

```python
from ball_tracker import track_ball

records = track_ball("clip.mp4", start_time = 600.0)   # start_time = where the clip starts in the full match (s)
for r in records:
    print(r.frame, r.t, r.x, r.y, r.conf, r.status)
```

It gives 1 record per frame: frame number, time in the match (s), ball x and y in pixels, confidence, and a status (`detected`, `interpolated` or `missing`, x and y are NaN when missing).

To see what it does on a clip, set `TEST_DIR`, `TEST_VIDEO`, and `TEST_CANDS` at the top of `ball_tracker.py` and run `python ball_tracker.py`. It writes `<clip>_out.mp4` with the ball drawn on it (green = detected, yellow = interpolated, red = lost, gray = other candidates).

Settings you will touch are at the top of the file: `MODEL`, `CONF` and the scoring weights.

## Verify it

Verification lives in `verification/`. There is one test per interface, and each prints 1 PASS or FAIL per interface property.

1. Put a clip in `verification/`, for example `test_1.mp4`.
2. Make frames to label: `python AI_training/extract_frames.py verification/test_1.mp4 --out verification/frames`
3. Label them in Label Studio (it has its own venv so it cannot break this one):
   ```powershell
   cd verification
   python -m venv ls_venv
   .\labelS_venv\Scripts\Activate.ps1
   pip install label-studio
   label-studio
   ```
   Make a project, import `verification/frames`,  set Labeling Setup to:
   ```
   <View>
      <Image name="image" value="$image" zoom="true"/>
      <RectangleLabels name="label" toName="image">
         <Label value="ball"/>
      </RectangleLabels>
   </View>
   ```
   Then use a single rectangle label `ball` and box the ball in play on each frame. If it is not visible, submit with no box. Export as **JSON** and save it as `verification/test_1_labels.json` (the video name + `_labels.json`).
4. Run the tests from the repo root, in `.venv`:
   ```powershell
   python verification/test_chunk_ball_interface.py
   python verification/test_ball_map_interface.py
   ```
   Add `--video verification/<clip>.mp4 --start <seconds>` for another clip.

Both tests use `record_cache.py` which on the first run runs the tracker and saves `<clip>_records.csv`, `<clip>_records.json`, and `<clip>_out.mp4` next to the clip. In later test runs `record_cache.py` reuses them until the clip, the start time or `ball_tracker.py` changes.

## Train the model

1. Extract frames from your clips: `python AI_training/extract_frames.py test_videos/<clip>.mp4 --out AI_training/frames`
2. Label them in Label Studio the same way but also label spare balls, and export in **YOLO** format into `AI_training/ball_dataset/` (`images/train`, `images/val`, `labels/train`, `labels/val`). Use different clips for train and val. Do not train on the frames in `verification/`, or the verification numbers mean nothing.
3. Train:
   ```powershell
   cd AI_training
   python train.py
   ```
   Settings (model, image size, epochs) are in `train.py`, the dataset is described in `ball.yaml`. You can also modify folder name for training run in `train.py` via `name=` as well as base model via `model = YOLO("<model>")`.
4. The trained weights are saved under `AI_training/runs/detect/runs/<name=>/weights/best.pt`. To use them, set `MODEL` to that path in `ball_tracker.py` and set `BALL_CLASS = 0` (the fine-tuned model has one class, the pretrained one uses the COCO "sports ball" class 32).
5. Run the verification tests again to see if it got better.
