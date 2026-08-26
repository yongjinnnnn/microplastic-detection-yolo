from pathlib import Path
import pandas as pd
from PIL import Image


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "microplastic-dataset-for-computer-vision"
)

TRAIN_DIR = DATASET_ROOT / "train"
VALID_DIR = DATASET_ROOT / "valid"


# ============================================================
# FUNCTION
# ============================================================

def inspect_dataset(folder):
    print("\n" + "=" * 60)
    print(f"DATASET: {folder.name}")
    print("=" * 60)

    images = list(folder.glob("*.jpg"))
    csv_files = list(folder.glob("*.csv"))

    print(f"Images : {len(images)}")
    print(f"CSV    : {len(csv_files)}")

    if not csv_files:
        print("No CSV file found.")
        return

    csv_path = csv_files[0]

    df = pd.read_csv(csv_path)

    print(f"Annotations: {len(df)}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nClasses:")
    print(df["class"].value_counts())

    print("\nImage dimensions recorded in CSV:")

    print("Widths:")
    print(df["width"].value_counts())

    print("\nHeights:")
    print(df["height"].value_counts())

    print("\nUnique images in CSV:")
    print(df["filename"].nunique())

    print("\nFirst 5 annotations:")
    print(df.head())


# ============================================================
# RUN
# ============================================================

inspect_dataset(TRAIN_DIR)
inspect_dataset(VALID_DIR)