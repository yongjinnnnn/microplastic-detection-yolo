from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    PROJECT_ROOT
    / "dataset.yaml"
)


# ============================================================
# BASE MODEL
# ============================================================

model = YOLO(
    "yolo11n.pt"
)


# ============================================================
# BASELINE TRAINING
# ============================================================

model.train(

    data=str(DATASET),

    epochs=50,

    imgsz=640,

    batch=16,

    workers=2,

    project=str(
        PROJECT_ROOT / "runs"
    ),

    name="baseline_640",

    pretrained=True,

    seed=42,

    patience=15,

    save=True,

    plots=True,

    val=True,
)