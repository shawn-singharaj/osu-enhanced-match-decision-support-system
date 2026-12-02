import argparse
import cv2
from pathlib import Path

# Function: extract_frames
# Description: saves every Nth frame of a video as {prefix}_{frame:06d}.jpg, the number is the real frame index.
# Parameters:
#   video: path to the video
#   out_dir: folder for the images, made if it does not exist (existing images with the same name are overwritten)
#   prefix: start of every image name, ex: test_1
#   every_n: save every Nth frame, starting at frame 0
#   quality: jpg quality 0-100
# Return: number of images saved
def extract_frames(video, out_dir, prefix, every_n = 15, quality = 95):
    out = Path(out_dir)
    out.mkdir(parents = True, exist_ok = True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot read video: {video}")
    i = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every_n == 0:
            cv2.imwrite(str(out / f"{prefix}_{i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            saved += 1
        i += 1
    cap.release()
    return saved


# usage: python AI_training/extract_frames.py verification/test_1.mp4 --out verification/frames
#        python AI_training/extract_frames.py test_videos/test_2.mp4 --out AI_training/frames --every 30
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "save every Nth frame of a video as jpg")
    ap.add_argument("video", help = "input video")
    ap.add_argument("--out", required = True, help = "output folder")
    ap.add_argument("--prefix", default = None, help = "image name prefix, default is the video name")
    ap.add_argument("--every", type = int, default = 15, help = "save every Nth frame")
    ap.add_argument("--quality", type = int, default = 100, help = "jpg quality 0-100")
    args = ap.parse_args()

    prefix = args.prefix or Path(args.video).stem
    n = extract_frames(args.video, args.out, prefix, args.every, args.quality)
    print(f"saved {n} frames to {args.out}")
