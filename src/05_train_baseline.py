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


# ============================================================
# BASE MODEL
# ============================================================

model = YOLO(
    str(MODEL_PATH)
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
