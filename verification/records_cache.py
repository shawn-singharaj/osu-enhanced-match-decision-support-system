# shared by the 2 interface tests in this folder, so the ball tracker runs once per clip and start time.
# the records are saved next to the video as <video>_records.csv, with <video>_records.json holding the speed of the run
# and what it was made from. they are used again only if the video, the start time and ball_tracker.py are all unchanged
# and the debug video of that run still exists, otherwise the tracker runs again and the files are replaced.
# the debug video <video>_out.mp4 (all candidates in gray, the picked ball in color) is drawn when the tracker runs,
# because only then every candidate is available, the saved csv has just the picked ball (ball records).

import csv
import json
import time
from pathlib import Path

import ball_tracker as bt


# Function: fingerprint
# Description: what the saved records depend on: the video file (name and size), the chunk start time and ball_tracker.py (last modified time).
# Parameters: video - video file, start - chunk start time (s)
# Return: dict, saved in the json and compared on the next run
# Side-Effects: none
def fingerprint(video, start):
    video = Path(video)
    return {"video": video.name, "size": video.stat().st_size, "start": start,
            "tracker_modified": Path(bt.__file__).stat().st_mtime_ns}


# Function: get_records
# Description: gives the ball tracker records for the video, from the saved csv when it is still valid, else runs the tracker,
#   draws the debug video with all candidates and saves everything.
# Parameters: video - video file, start - chunk start time (s)
# Return: (records, speed) speed is frames per second of the tracker run that made the records (drawing the video is not counted)
# Side-Effects: prints what it does, may run the tracker and write <video>_records.csv, .json and _out.mp4
def get_records(video, start):
    video = Path(video)
    csv_path = video.with_name(video.stem + "_records.csv")
    meta_path = csv_path.with_suffix(".json")
    out_path = bt.debug_out_path(video)
    now = fingerprint(video, start)

    if csv_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("fingerprint") != now:
            print("setup: saved records are out of date (video, start time or ball_tracker.py changed)", flush = True)
        elif not out_path.exists():
            print(f"setup: debug video {out_path.name} is missing, running again to make it", flush = True)
        else:
            print(f"setup: using saved records {csv_path.name} and debug video {out_path.name}", flush = True)
            with open(csv_path, newline = "") as f:
                recs = [bt.BallRecord(int(r["frame"]), float(r["t"]), float(r["x"]), float(r["y"]),
                                      float(r["conf"]), r["status"]) for r in csv.DictReader(f)]
            return recs, meta["speed"]

    print("setup: running ball tracker...", flush = True)
    t0 = time.time()
    recs, cands = bt.run_pipeline(str(video), start, bt.YOLO(bt.MODEL))
    speed = len(recs) / (time.time() - t0)

    print(f"setup: drawing debug video {out_path.name}...", flush = True)
    bt.render_debug(video, recs, out_path, candidates = cands)

    with open(csv_path, "w", newline = "") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "t", "x", "y", "conf", "status"])
        for r in recs:
            wr.writerow([r.frame, repr(r.t), repr(r.x), repr(r.y), repr(r.conf), r.status])
    meta_path.write_text(json.dumps({"fingerprint": now, "speed": speed}))
    print(f"setup: records saved to {csv_path.name}", flush = True)
    return recs, speed
