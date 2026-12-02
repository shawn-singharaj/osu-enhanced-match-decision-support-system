from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo26s.pt")
    model.train(
        data="ball.yaml",
        imgsz=1920,       
        epochs=30,
        patience=10,
        batch=4,
        workers=4,       
        device=0,
        project="runs",
        name="ball_s",
    )