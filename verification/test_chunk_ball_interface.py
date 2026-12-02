# test for the chunk_ball_video interface (chunk -> ball tracker), TABLE IV in the block documentation
# 1 function per interface property, 1 PASS or FAIL per property, 4 properties in total:
#   1. file type: .mp4
#   2. frame size and rate: up to 1920 x 1080, 24 to 60 fps
#   3. chunk start time: 0 or more, resolution of 1 ms
#   4. original frame order: frame numbers 0 to N-1, timestamps strictly increasing
# usage: python verification/test_chunk_ball_interface.py
#        python verification/test_chunk_ball_interface.py --video verification/test_1.mp4 --start 600

import argparse
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root, so ball_tracker imports
os.chdir(Path(__file__).resolve().parent.parent)                  # model path is relative to repo root
import records_cache

MAX_W, MAX_H = 1920, 1080
FPS_MIN, FPS_MAX = 24.0, 60.0
START_TOL = 0.001      # chunk start resolution tolerance (s)


# Function: read_video_info
# Description: opens the chunk and reads width, height, fps and the frame count (counted by decoding to the end, not from the header metadata)
# Parameters: path - video file
# Return: (w, h, fps, n) or None when it does not open
def read_video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return w, h, fps, n


# Function: file_type
# Description: property 1, the chunk is an .mp4 that opens, has a frame rate above 0 and at least 1 frame
# Parameters: path - video file, info - read_video_info() result
# Return: (passed, detail)
def file_type(path, info):
    if path.suffix.lower() != ".mp4":
        return False, f"{path.name} is not .mp4"
    if info is None:
        return False, "does not open"
    w, h, fps, n = info
    return fps > 0 and n >= 1, f"fps {fps:.2f}, {n} frames"


# Function: frame_size_and_rate
# Description: property 2, up to 1920 x 1080 and 24 to 60 fps
# Parameters: info - read_video_info() result
# Return: (passed, detail)
def frame_size_and_rate(info):
    if info is None:
        return False, "does not open"
    w, h, fps, n = info
    return w <= MAX_W and h <= MAX_H and FPS_MIN <= fps <= FPS_MAX, f"{w}x{h} @ {fps:.2f} fps"


# Function: chunk_start_time
# Description: property 3, the first timestamp is the chunk start time (0 or more) within 1 ms
# Parameters: recs - tracker records for the chunk, start - chunk start time given to the tracker (s)
# Return: (passed, detail)
def chunk_start_time(recs, start):
    if not recs:
        return False, "no records"
    return start >= 0 and abs(recs[0].t - start) <= START_TOL, f"start {start:.3f}, first t = {recs[0].t:.4f}"


# Function: frame_order
# Description: property 4, frame numbers are 0 to N-1 without gaps and the timestamps increase for every pair of frames
# Parameters: recs - tracker records for the chunk, n - number of frames in the chunk
# Return: (passed, detail)
def frame_order(recs, n):
    numbers = [r.frame for r in recs] == list(range(n))
    increasing = all(b.t > a.t for a, b in zip(recs, recs[1:]))
    return numbers and increasing, f"frame numbers 0..N-1: {numbers}, timestamps increasing: {increasing}"


def main():
    ap = argparse.ArgumentParser(description = "chunk_ball_video interface test")
    ap.add_argument("--video", default = str(Path(__file__).resolve().parent / "test_1.mp4"))
    ap.add_argument("--start", required = True, type = float, help = "chunk start time (s)")
    args = ap.parse_args()

    path = Path(args.video)
    print(f"clip: {path}, chunk start {args.start} s\n")

    print("setup: reading video...", flush = True)
    info = read_video_info(path)
    n = info[3] if info else 0
    recs, _ = records_cache.get_records(path, args.start) if info else ([], None)
    print("setup: done\n", flush = True)

    props = [
        ("file type: .mp4", file_type(path, info)),
        ("frame size and rate: up to 1920x1080, 24-60 fps", frame_size_and_rate(info)),
        ("chunk start time: 0 or more, 1 ms", chunk_start_time(recs, args.start)),
        ("original frame order: 0..N-1, timestamps increasing", frame_order(recs, n)),
    ]
    for name, (ok, detail) in props:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")

    passed = sum(ok for _, (ok, _) in props)
    print(f"\n{passed}/{len(props)} interface properties passed")
    sys.exit(0 if passed == len(props) else 1)


if __name__ == "__main__":
    main()
