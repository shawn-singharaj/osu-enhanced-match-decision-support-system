
# to run do .\.venv\Scripts\python.exe software/player_tracking/detect_players.py

import argparse
import json
from pathlib import Path
import sys

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.field_mapping.detect_field import PitchTracker

INPUT_DIR = PROJECT_ROOT / "data" / "sample_videos"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "videos" / "player_detection"
MODEL_WEIGHTS = PROJECT_ROOT / "yolo26n.pt"
PITCH_CALIBRATION = PROJECT_ROOT / "shared" / "config" / "oregon_state_seattle_pitch.json"


def keep_on_pitch(result, polygon):
    """Use the bottom center of each detection as the person's ground position."""
    if polygon is None:
        return result[:0]

    inside = []
    for index, (left, _, right, bottom) in enumerate(result.boxes.xyxy.cpu().tolist()):
        foot = ((left + right) / 2, bottom)
        if cv2.pointPolygonTest(polygon, foot, False) >= 0:
            inside.append(index)
    return result[inside]


def main():
    parser = argparse.ArgumentParser(description="Detect people in match video chunks.")
    parser.add_argument(
        "video", type=Path, nargs="?", help="Process one video instead of all chunks"
    )
    args = parser.parse_args()

    if args.video is None:
        videos = sorted(path for path in INPUT_DIR.rglob("chunk_*.mp4") if path.is_file())
        if not videos:
            print(f"No video chunks found in {INPUT_DIR}")
            return
    else:
        if not args.video.is_file():
            parser.error(f"Video not found: {args.video}")
        videos = [args.video]

    calibration = json.loads(PITCH_CALIBRATION.read_text(encoding="utf-8"))
    source_video = INPUT_DIR / calibration["source_video"]
    pitch_tracker = None
    active_tracker = None
    unmapped_frames = 0

    def filter_before_drawing(predictor):
        nonlocal unmapped_frames
        if active_tracker is None:
            return
        for index, result in enumerate(predictor.results):
            frame = result.orig_img
            pitch = active_tracker.update(frame)
            if pitch is None:
                unmapped_frames += 1
            else:
                active_tracker.draw(frame, pitch)
            predictor.results[index] = keep_on_pitch(result, pitch)

    model = YOLO(str(MODEL_WEIGHTS))
    model.add_callback("on_predict_postprocess_end", filter_before_drawing)
    for clip_number, video in enumerate(videos, start=1):
        project = OUTPUT_DIR
        if args.video is None:
            project = project / video.parent.relative_to(INPUT_DIR)

        active_tracker = None
        unmapped_frames = 0
        if video.resolve() == source_video.resolve() or video.parent.name == f"{source_video.name}_chunks":
            if pitch_tracker is None:
                if not source_video.is_file():
                    parser.error(f"Original match video required for pitch calibration: {source_video}")
                pitch_tracker = PitchTracker(calibration, source_video)
            pitch_tracker.reset()
            active_tracker = pitch_tracker
        else:
            print(f"No pitch calibration for {video.name}. Showing all person detections.", flush=True)

        print(f"[{clip_number}/{len(videos)}] Processing {video.name}", flush=True)
        results = model.predict(
            source=str(video.resolve()),
            classes=[0],  # COCO class 0 is "person"
            conf=0.10,
            stream=True,
            save=True,
            line_width=1,
            project=str(project),
            name=video.stem,
            verbose=False,
        )

        # Iterating runs detection and saves the annotated frames.
        for frame_number, _ in enumerate(results, start=1):
            if frame_number % 300 == 0:
                print(f"Processed {frame_number} frames", flush=True)
        if unmapped_frames:
            print(f"Suppressed detections on {unmapped_frames} frames where the pitch could not be aligned.")


if __name__ == "__main__":
    main()
