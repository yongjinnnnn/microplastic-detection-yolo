from pathlib import Path
from PIL import Image
import numpy as np

IMAGE_DIR = Path(r"data\yolo\images\val")
LABEL_DIR = Path(r"data\yolo\labels\val")

small = []
medium = []
large = []

for label_file in LABEL_DIR.glob("*.txt"):

    image_file = IMAGE_DIR / f"{label_file.stem}.jpg"

    if not image_file.exists():
        continue

    with Image.open(image_file) as img:
        W, H = img.size

    for line in label_file.read_text().splitlines():

        parts = line.split()

        if len(parts) < 5:
            continue

        _, xc, yc, w, h = map(float, parts[:5])

        pixel_w = w * W
        pixel_h = h * H

        area = pixel_w * pixel_h

        if area < 32 * 32:
            small.append(area)
        elif area < 96 * 96:
            medium.append(area)
        else:
            large.append(area)

print("=" * 60)
print("GROUND-TRUTH OBJECT SIZE ANALYSIS")
print("=" * 60)

total = len(small) + len(medium) + len(large)

print(f"Total objects : {total}")
print()

print(f"Small  (<32x32)   : {len(small):5d} ({len(small)/total*100:.2f}%)")
print(f"Medium (<96x96)   : {len(medium):5d} ({len(medium)/total*100:.2f}%)")
print(f"Large  (>=96x96)  : {len(large):5d} ({len(large)/total*100:.2f}%)")

print()
print("Average pixel area:")

if small:
    print(f"Small  : {np.mean(small):.1f}")

if medium:
    print(f"Medium : {np.mean(medium):.1f}")

if large:
    print(f"Large  : {np.mean(large):.1f}")