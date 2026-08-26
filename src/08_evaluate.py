from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    PROJECT_ROOT
    / "dataset.yaml"
)


EXPERIMENTS = {

    "baseline_640": {
        "imgsz": 640
    },

    "resolution_960": {
        "imgsz": 960
    },

    "resolution_1280": {
        "imgsz": 1280
    },

}


def evaluate_experiment(
    experiment_name,
    image_size
):

    model_path = (
        PROJECT_ROOT
        / "runs"
        / experiment_name
        / "weights"
        / "best.pt"
    )

    if not model_path.exists():

        print(
            f"\nSkipping {experiment_name}"
        )

        print(
            f"Model not found: {model_path}"
        )

        return None

    print("\n" + "=" * 70)

    print(
        f"EVALUATING: {experiment_name}"
    )

    print("=" * 70)

    model = YOLO(
        str(model_path)
    )

    metrics = model.val(

        data=str(DATASET),

        imgsz=image_size,

        split="val",

        plots=True,

        project=str(
            PROJECT_ROOT / "runs"
        ),

        name=f"{experiment_name}_eval",

        exist_ok=True,
    )

    precision = metrics.box.mp
    recall = metrics.box.mr
    map50 = metrics.box.map50
    map5095 = metrics.box.map

    print(
        f"Precision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"mAP50     : {map50:.4f}"
    )

    print(
        f"mAP50-95  : {map5095:.4f}"
    )

    return {
        "experiment": experiment_name,
        "imgsz": image_size,
        "precision": precision,
        "recall": recall,
        "mAP50": map50,
        "mAP50-95": map5095,
    }


if __name__ == "__main__":

    results = []

    for name, config in EXPERIMENTS.items():

        result = evaluate_experiment(
            name,
            config["imgsz"]
        )

        if result is not None:

            results.append(result)

    if results:

        import pandas as pd

        df = pd.DataFrame(results)

        output_path = (
            PROJECT_ROOT
            / "results"
            / "experiment_results.csv"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df.to_csv(
            output_path,
            index=False
        )

        print(
            "\nResults saved to:"
        )

        print(output_path)

        print("\n")

        print(df)