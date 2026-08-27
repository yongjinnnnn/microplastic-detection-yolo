from pathlib import Path

LABEL_DIR = Path(r"data\yolo\labels\val")

rows = []

for f in LABEL_DIR.glob("*.txt"):
    count = len(f.read_text().splitlines())
    rows.append((f.stem, count))

rows.sort(key=lambda x: x[1], reverse=True)

print("=" * 70)
print("VALIDATION OBJECT DENSITY")
print("=" * 70)

print(f"{'Image':55} {'Objects':>8}")

for name, count in rows[:30]:
    print(f"{name:55} {count:8d}")

print()
print(f"Images: {len(rows)}")
print(f"Total objects: {sum(x[1] for x in rows)}")
print(f"Average objects/image: {sum(x[1] for x in rows)/len(rows):.2f}")