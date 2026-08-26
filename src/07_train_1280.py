from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    PROJECT_ROOT
    / "dataset.yaml"
)

MODEL_PATH = PROJECT_ROOT / "yolo11n.pt"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Pretrained model not found: {MODEL_PATH}")


model = YOLO(
    str(MODEL_PATH)
)


model.train(

    data=str(DATASET),

    epochs=50,

    imgsz=1280,

    batch=4,

    workers=2,

    project=str(
        PROJECT_ROOT / "runs"
    ),

    name="resolution_1280",

    pretrained=True,

    seed=42,

    patience=15,

    save=True,

    plots=True,

    val=True,
)
