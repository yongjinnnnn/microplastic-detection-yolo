from ultralytics import YOLO


def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data="dataset.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        workers=2,
        device=0,
        project="runs",
        name="baseline_640",
        pretrained=True,
        seed=42,
        patience=15,
        amp=True,
        plots=True,
    )


if __name__ == "__main__":
    main()