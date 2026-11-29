import cv2
from pathlib import Path

def extract_frames(video, out_dir, prefix, every_n = 15):
    out = Path(out_dir); 
    out.mkdir(parents = True, exist_ok = True)

    cap = cv2.VideoCapture(str(video))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every_n == 0:
            cv2.imwrite(str(out / f"{prefix}_{i:06d}.jpg"), frame)
        i += 1
    cap.release()

from ultralytics import YOLO
if __name__ == "__main__":
    model = YOLO("yolo26l.pt")
    model.train(
        data="ball.yaml",
        imgsz=1920,       
        epochs=50,
        batch=4,       
        device=0,
        project="runs",
        name="ball_l",
    )