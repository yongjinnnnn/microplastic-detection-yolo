from pathlib import Path
from PIL import Image, ImageDraw
from ultralytics import YOLO

MODEL = r"runs\resolution_960-3\weights\best.pt"
DATASET = Path(r"data\yolo")

IMAGE_DIR = DATASET / "images" / "val"
LABEL_DIR = DATASET / "labels" / "val"

OUT_DIR = Path(r"runs\fn_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL)

# Get validation images
images = list(IMAGE_DIR.glob("*.jpg"))

print(f"Validation images: {len(images)}")

for img_path in images:
    label_path = LABEL_DIR / f"{img_path.stem}.txt"

    if not label_path.exists():
        continue

    # Read GT
    gt_boxes = []

    img = Image.open(img_path).convert("RGB")
    W, H = img.size

    for line in label_path.read_text().splitlines():
        parts = line.split()

        if len(parts) < 5:
            continue

        cls, xc, yc, w, h = map(float, parts[:5])

        x1 = int((xc - w / 2) * W)
        y1 = int((yc - h / 2) * H)
        x2 = int((xc + w / 2) * W)
        y2 = int((yc + h / 2) * H)

        gt_boxes.append((x1, y1, x2, y2))

    # Prediction
    result = model.predict(
        source=str(img_path),
        imgsz=960,
        conf=0.25,
        device=0,
        verbose=False
    )[0]

    pred_boxes = []

    if result.boxes is not None:
        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            pred_boxes.append((x1, y1, x2, y2))

    # Draw
    draw = ImageDraw.Draw(img)

    # GT = green
    for box in gt_boxes:
        draw.rectangle(box, outline="green", width=2)

    # Predictions = blue
    for box in pred_boxes:
        draw.rectangle(box, outline="blue", width=2)

    # Save
    out = OUT_DIR / img_path.name
    img.save(out)

print(f"\nSaved visualizations to:")
print(OUT_DIR)