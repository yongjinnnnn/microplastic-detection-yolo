from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_FILE = (
    PROJECT_ROOT
    / "results"
    / "experiment_results.csv"
)


if not RESULTS_FILE.exists():

    raise FileNotFoundError(
        "Run 08_evaluate.py first."
    )


df = pd.read_csv(
    RESULTS_FILE
)


print("\n" + "=" * 70)
print("EXPERIMENT COMPARISON")
print("=" * 70)

print(
    df.to_string(
        index=False
    )
)


# ============================================================
# PLOT mAP50
# ============================================================

plt.figure(
    figsize=(9, 6)
)

plt.plot(
    df["imgsz"],
    df["mAP50"],
    marker="o"
)

plt.xlabel(
    "Image Size"
)

plt.ylabel(
    "mAP50"
)

plt.title(
    "Effect of Image Resolution on mAP50"
)

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    PROJECT_ROOT
    / "results"
    / "resolution_vs_map50.png",
    dpi=300
)

plt.show()


# ============================================================
# PLOT mAP50-95
# ============================================================

plt.figure(
    figsize=(9, 6)
)

plt.plot(
    df["imgsz"],
    df["mAP50-95"],
    marker="o"
)

plt.xlabel(
    "Image Size"
)

plt.ylabel(
    "mAP50-95"
)

plt.title(
    "Effect of Image Resolution on mAP50-95"
)

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    PROJECT_ROOT
    / "results"
    / "resolution_vs_map5095.png",
    dpi=300
)

plt.show()