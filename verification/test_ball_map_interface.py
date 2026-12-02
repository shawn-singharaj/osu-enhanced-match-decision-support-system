# version: 8
# test for the ball_field_data interface (ball tracker -> map), TABLE V in the block documentation
# 1 function per interface property, 1 PASS or FAIL per property, 7 properties in total:
#   1. ball pixel coordinates: inside the frame, at most 1 per frame, >= 90% of picks within 15 px of the label
#   2. tracking rate: >= 90% of frames detected or interpolated
#   3. detection confidence: >= 0.1 on detected, exactly 0 on interpolated and missing
#   4. timestamp: within half a frame of start + n / fps, strictly increasing
#   5. status: detected / interpolated / missing, gap rule, straight line, missing = NaN
#   6. record count: 1 record per input frame
#   7. throughput: >= 15 frames per second
# labels come from the Label Studio JSON export of verification/frames, saved next to the video as <video name>_labels.json
#   (test_1.mp4 -> test_1_labels.json)
# the frame number is read from the image name suffix, e.g. 0001de19-test_1_000960.jpg -> frame 960
# usage: python verification/test_ball_map_interface.py --video test_1.mp4 --start 600  

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root, so ball_tracker imports
os.chdir(Path(__file__).resolve().parent.parent)                  # model path is relative to repo root
import ball_tracker as bt
import records_cache

TOL_PX = 15.0          # pick is correct inside this distance of the label
MIN_CORRECT = 0.90
MIN_TRACKED = 0.90
MIN_CONF = 0.1
MIN_SPEED = 15.0
LINE_TOL_PX = 1.0      # interpolated points must sit on the straight line
STATUSES = ("detected", "interpolated", "missing")
FRAME_RE = re.compile(r"_(\d+)\.[A-Za-z0-9]+$")


# Function: frame_from_name
# Description: reads the frame number from the end of an image name (name_000960.jpg -> 960)
# Parameters: name - image file name or path
# Return: frame number or None
def frame_from_name(name):
    m = FRAME_RE.search(str(name).replace("\\", "/").split("/")[-1])
    return int(m.group(1)) if m else None


# Function: load_labels
# Description: reads a Label Studio JSON export. a task with an annotation but no box = ball not visible.
#   tasks with no annotation (or skipped) are left out, they are not labeled.
# Parameters: path - json file, w, h - video size in px
# Return: {frame: (x, y) or None}
def load_labels(path, w, h):
    labels = {}
    for task in json.loads(Path(path).read_text(encoding = "utf-8")):
        frame = frame_from_name(task.get("data", {}).get("image", ""))
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if frame is None or not anns:
            continue
        pick = None
        for item in anns[0].get("result", []):
            v = item.get("value", {})
            if "width" in v:                          # rectangle, percent of the image
                cx, cy = v["x"] + v["width"] / 2, v["y"] + v["height"] / 2
            elif "x" in v and "y" in v:               # keypoint
                cx, cy = v["x"], v["y"]
            else:
                continue
            pick = (cx / 100.0 * w, cy / 100.0 * h)   # percent -> video pixels
            break
        labels[frame] = pick
    return labels


# Function: count_frames
# Description: number of frames in the video, counted by reading it to the end
# Parameters: path - video file
# Return: frame count
def count_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


# Function: pixel_coordinates
# Description: property 1, every x, y is inside the frame, there is at most 1 position per frame,
#   and at least 90% of the picks are within 15 px of the hand label (on labeled frames where the ball is visible).
# Parameters: recs - list of BallRecord, w, h - frame size, labels - {frame: (x, y) or None}
# Return: (passed, detail)
# Side-Effects: prints extra numbers about wrong picks, missed frames and picks on not-visible frames
def pixel_coordinates(recs, w, h, labels):
    found = [r for r in recs if r.status != "missing"]
    inside = all(0 <= r.x < w and 0 <= r.y < h for r in found)
    one_per_frame = len({r.frame for r in recs}) == len(recs)

    by_frame = {r.frame: r for r in recs}
    visible = {f: p for f, p in labels.items() if p is not None and f in by_frame}
    hidden = [f for f, p in labels.items() if p is None and f in by_frame]
    picks = {f: by_frame[f] for f in visible if by_frame[f].status != "missing"}
    dist = {f: math.hypot(r.x - visible[f][0], r.y - visible[f][1]) for f, r in picks.items()}
    correct = sum(d <= TOL_PX for d in dist.values())
    rate = correct / len(picks) if picks else 0.0

    wrong = sorted(f for f, d in dist.items() if d > TOL_PX)
    false_pos = [f for f in hidden if by_frame[f].status != "missing"]
    print(f"  labels: {len(labels)} frames, {len(visible)} ball visible, {len(hidden)} not visible; "
          f"wrong picks {len(wrong)}, missed {len(visible) - len(picks)}, picks on not-visible frames {len(false_pos)}/{len(hidden)}")
    if wrong:
        print("  wrong pick frames (distance px):", ", ".join(f"{f} ({dist[f]:.0f})" for f in wrong[:20]))

    ok = inside and one_per_frame and len(picks) > 0 and rate >= MIN_CORRECT
    return ok, f"inside frame: {inside}, 1 per frame: {one_per_frame}, within 15 px: {rate:.1%} ({correct}/{len(picks)})"


# Function: tracking_rate
# Description: property 2, at least 90% of the frames have the status detected or interpolated
# Parameters: recs - list of BallRecord
# Return: (passed, detail)
def tracking_rate(recs):
    tracked = sum(r.status in ("detected", "interpolated") for r in recs)
    rate = tracked / len(recs) if recs else 0.0
    return rate >= MIN_TRACKED, f"{rate:.1%} ({tracked}/{len(recs)})"


# Function: detection_confidence
# Description: property 3, conf is 0.1 to 1 on detected frames and exactly 0 on interpolated and missing frames
# Parameters: recs - list of BallRecord
# Return: (passed, detail)
def detection_confidence(recs):
    bad = sum((r.status == "detected" and not MIN_CONF <= r.conf <= 1.0) or
              (r.status != "detected" and r.conf != 0) for r in recs)
    return bad == 0, f"{bad} records with a wrong conf"


# Function: timestamp
# Description: property 4, every timestamp is within half a frame of start + n / fps and they strictly increase
# Parameters: recs - list of BallRecord, start - chunk start time (s), fps - video frame rate
# Return: (passed, detail)
def timestamp(recs, start, fps):
    if not recs:
        return False, "no records"
    worst = max(abs(r.t - (start + r.frame / fps)) for r in recs)
    increasing = all(b.t > a.t for a, b in zip(recs, recs[1:]))
    return worst <= 0.5 / fps and increasing, \
        f"worst error {worst * 1000:.2f} ms (limit {500 / fps:.2f} ms), increasing: {increasing}"


# Function: status
# Description: property 5, status is detected, interpolated or missing. every run of interpolated frames is at most 0.5 s long,
#   sits between 2 detected frames and lies on the straight line between them within 1 px. missing frames have x, y = NaN.
# Parameters: recs - list of BallRecord, fps - video frame rate
# Return: (passed, detail)
def status(recs, fps):
    valid = all(r.status in STATUSES for r in recs)
    nan_ok = all(math.isnan(r.x) and math.isnan(r.y) for r in recs if r.status == "missing")
    max_fill = round(bt.MAX_FILL_SEC * fps)
    bad_runs, off_line, i = 0, 0, 0
    while i < len(recs):
        if recs[i].status != "interpolated":
            i += 1
            continue
        j = i
        while j < len(recs) and recs[j].status == "interpolated":
            j += 1
        a, b = (recs[i - 1] if i > 0 else None), (recs[j] if j < len(recs) else None)
        if a is None or b is None or a.status != "detected" or b.status != "detected" or j - i > max_fill:
            bad_runs += 1
        else:
            for k in range(i, j):
                u = (k - a.frame) / (b.frame - a.frame)
                if math.hypot(recs[k].x - (a.x + u * (b.x - a.x)), recs[k].y - (a.y + u * (b.y - a.y))) > LINE_TOL_PX:
                    off_line += 1
        i = j
    return valid and nan_ok and bad_runs == 0 and off_line == 0, \
        f"valid values: {valid}, missing = NaN: {nan_ok}, bad gap runs: {bad_runs}, points off the line: {off_line}"


# Function: record_count
# Description: property 6, 1 record per input frame (N records for N frames)
# Parameters: recs - list of BallRecord, n - number of frames counted by reading the video
# Return: (passed, detail)
def record_count(recs, n):
    return len(recs) == n, f"{len(recs)} records, {n} frames"


# Function: throughput
# Description: property 7, at least 15 frames of input per second, measured on the tracker run that made the records
# Parameters: speed - frames per second of that run
# Return: (passed, detail)
def throughput(speed):
    return speed >= MIN_SPEED, f"{speed:.2f} fps"


def main():
    ap = argparse.ArgumentParser(description = "ball_field_data interface test")
    ap.add_argument("--video", default = str(Path(__file__).resolve().parent / "test_1.mp4"))
    ap.add_argument("--start", required = True, type = float, help = "chunk start time (s)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print("setup: counting frames and loading labels...", flush = True)
    n = count_frames(args.video)
    labels_path = Path(args.video).with_name(Path(args.video).stem + "_labels.json")
    if not labels_path.exists():
        sys.exit(f"labels not found: {labels_path} (export the Label Studio project as JSON to this file)")
    labels = load_labels(labels_path, w, h)

    start = args.start
    recs, speed = records_cache.get_records(args.video, start)
    print(f"setup: done ({args.video}, {w}x{h} @ {fps:.2f} fps, {n} frames, start {start} s)\n", flush = True)

    props = [
        ("ball pixel coordinates", pixel_coordinates(recs, w, h, labels)),
        ("tracking rate >= 90%", tracking_rate(recs)),
        ("detection confidence", detection_confidence(recs)),
        ("timestamp", timestamp(recs, start, fps)),
        ("status and gap rule", status(recs, fps)),
        ("record count", record_count(recs, n)),
        ("throughput >= 15 fps", throughput(speed)),
    ]
    for name, (ok, detail) in props:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")

    passed = sum(ok for _, (ok, _) in props)
    print(f"\n{passed}/{len(props)} interface properties passed")
    sys.exit(0 if passed == len(props) else 1)


if __name__ == "__main__":
    main()
