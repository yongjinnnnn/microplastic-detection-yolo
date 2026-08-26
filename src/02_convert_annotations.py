from pathlib import Path
import shutil
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "microplastic-dataset-for-computer-vision"
)

OUTPUT_ROOT = PROJECT_ROOT / "data" / "yolo"


def convert_bbox_to_yolo(
    xmin,
    ymin,
    xmax,
    ymax,
    image_width,
    image_height
):

    box_width = xmax - xmin
    box_height = ymax - ymin

    center_x = (xmin + xmax) / 2
    center_y = (ymin + ymax) / 2

    center_x /= image_width
    center_y /= image_height

    box_width /= image_width
    box_height /= image_height

    return (
        center_x,
        center_y,
        box_width,
        box_height
    )


def process_dataset(
    dataset_name,
    output_name
):

    input_dir = DATASET_ROOT / dataset_name

    image_output_dir = (
        OUTPUT_ROOT
        / "images"
        / output_name
    )

    label_output_dir = (
        OUTPUT_ROOT
        / "labels"
        / output_name
    )

    image_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    label_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_files = list(
        input_dir.glob("*.csv")
    )

    if not csv_files:

        raise FileNotFoundError(
            f"No CSV found in {input_dir}"
        )

    csv_path = csv_files[0]

    df = pd.read_csv(csv_path)

    required_columns = [
        "filename",
        "width",
        "height",
        "class",
        "xmin",
        "ymin",
        "xmax",
        "ymax"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    grouped = df.groupby("filename")

    processed_images = 0
    processed_boxes = 0

    for filename, group in grouped:

        source_image = input_dir / filename

        if not source_image.exists():

            print(
                f"WARNING: Image not found: {filename}"
            )

            continue

        image_width = float(
            group.iloc[0]["width"]
        )

        image_height = float(
            group.iloc[0]["height"]
        )

        annotations = []

        for _, row in group.iterrows():

            class_id = 0

            xmin = float(row["xmin"])
            ymin = float(row["ymin"])
            xmax = float(row["xmax"])
            ymax = float(row["ymax"])

            if xmax <= xmin:

                raise ValueError(
                    f"Invalid X coordinates: {filename}"
                )

            if ymax <= ymin:

                raise ValueError(
                    f"Invalid Y coordinates: {filename}"
                )

            (
                center_x,
                center_y,
                box_width,
                box_height
            ) = convert_bbox_to_yolo(
                xmin,
                ymin,
                xmax,
                ymax,
                image_width,
                image_height
            )

            values = [
                center_x,
                center_y,
                box_width,
                box_height
            ]

            if not all(
                0 <= value <= 1
                for value in values
            ):

                raise ValueError(
                    f"Invalid normalized box: "
                    f"{filename}: {values}"
                )

            annotations.append(
                f"{class_id} "
                f"{center_x:.6f} "
                f"{center_y:.6f} "
                f"{box_width:.6f} "
                f"{box_height:.6f}"
            )

            processed_boxes += 1

        label_path = (
            label_output_dir
            / f"{Path(filename).stem}.txt"
        )

        label_path.write_text(
            "\n".join(annotations),
            encoding="utf-8"
        )

        destination_image = (
            image_output_dir
            / filename
        )

        shutil.copy2(
            source_image,
            destination_image
        )

        processed_images += 1

    print("\n" + "=" * 60)
    print(f"Finished: {dataset_name}")
    print("=" * 60)
    print(f"Images: {processed_images}")
    print(f"Boxes : {processed_boxes}")


if __name__ == "__main__":

    process_dataset(
        "train",
        "train"
    )

    process_dataset(
        "valid",
        "val"
    )

    print("\nConversion completed successfully.")