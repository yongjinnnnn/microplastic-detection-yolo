from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


MODEL_PATH = (
    PROJECT_ROOT
    / "runs"
    / "baseline_640"
    / "weights"
    / "best.pt"
)


IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "yolo"
    / "images"
    / "val"
)


if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


model = YOLO(
    str(MODEL_PATH)
)


model.predict(

    source=str(IMAGE_DIR),

    imgsz=640,

    conf=0.25,

    save=True,

    save_txt=True,

    save_conf=True,

    project=str(
        PROJECT_ROOT / "runs"
    ),

    name="baseline_predictions",

    exist_ok=True,
)


print(
    "\nPrediction completed."
)

print(
    "Check runs/baseline_predictions/"
)