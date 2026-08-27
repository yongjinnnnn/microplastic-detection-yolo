from ultralytics import YOLO

MODEL = r"C:\Users\User\microplastic-detection-yolo\yolo11n.pt"
DATASET = r"C:\Users\User\microplastic-detection-yolo\dataset.yaml"
def main():
    model = YOLO(r"yolo11n.pt")

    model.train(
        data=r"dataset.yaml",
        imgsz=960,
        epochs=50,
        batch=8,
        device=0,
        workers=0,
        project=r"runs",
        name="resolution_960",
        patience=15,
        amp=True,
        plots=True,
        seed=42
    )

if __name__ == "__main__":
    main()