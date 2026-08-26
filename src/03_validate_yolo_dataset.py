from pathlib import Path
import sys
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / "data" / "yolo"


def validate_split(
    image_dir,
    label_dir,
    split_name
):

    print("\n" + "=" * 70)
    print(f"VALIDATING {split_name.upper()}")
    print("=" * 70)

    images = list(
        image_dir.glob("*.jpg")
    )

    labels = list(
        label_dir.glob("*.txt")
    )

    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")

    image_stems = {
        image.stem
        for image in images
    }

    label_stems = {
        label.stem
        for label in labels
    }

    missing_labels = (
        image_stems - label_stems
    )

    extra_labels = (
        label_stems - image_stems
    )

    if missing_labels:

        print("\nMissing labels:")

        for item in sorted(
            missing_labels
        ):

            print(item)

    else:

        print(
            "[OK] Every image has a label."
        )

    if extra_labels:

        print("\nLabels without images:")

        for item in sorted(
            extra_labels
        ):

            print(item)

    else:

        print(
            "[OK] Every label has an image."
        )

    invalid_images = []
    invalid_labels = []

    total_boxes = 0

    for image_path in images:

        try:

            with Image.open(image_path) as image:
                image.verify()

        except Exception as error:

            invalid_images.append(
                (
                    image_path.name,
                    str(error)
                )
            )

        label_path = (
            label_dir
            / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            continue

        try:

            lines = label_path.read_text(
                encoding="utf-8"
            ).splitlines()

            for line_number, line in enumerate(
                lines,
                start=1
            ):

                values = line.split()

                if len(values) != 5:

                    invalid_labels.append(
                        (
                            image_path.name,
                            line_number,
                            "Expected 5 values"
                        )
                    )

                    continue

                class_id = int(values[0])

                center_x = float(values[1])
                center_y = float(values[2])
                width = float(values[3])
                height = float(values[4])

                if class_id != 0:

                    invalid_labels.append(
                        (
                            image_path.name,
                            line_number,
                            f"Invalid class {class_id}"
                        )
                    )

                if not (
                    0 <= center_x <= 1
                    and
                    0 <= center_y <= 1
                    and
                    0 < width <= 1
                    and
                    0 < height <= 1
                ):

                    invalid_labels.append(
                        (
                            image_path.name,
                            line_number,
                            "Coordinates outside range"
                        )
                    )

                total_boxes += 1

        except Exception as error:

            invalid_labels.append(
                (
                    image_path.name,
                    0,
                    str(error)
                )
            )

    print(
        f"\nTotal bounding boxes: {total_boxes}"
    )

    print(
        f"Invalid images: {len(invalid_images)}"
    )

    print(
        f"Invalid labels: {len(invalid_labels)}"
    )

    if (
        not missing_labels
        and
        not extra_labels
        and
        not invalid_images
        and
        not invalid_labels
    ):

        print(
            "\n[OK] DATASET VALIDATION PASSED"
        )

        return True

    else:

        print(
            "\nERROR: DATASET VALIDATION FAILED"
        )

        return False


if __name__ == "__main__":

    train_valid = validate_split(
        DATASET_ROOT / "images" / "train",
        DATASET_ROOT / "labels" / "train",
        "train"
    )

    validation_valid = validate_split(
        DATASET_ROOT / "images" / "val",
        DATASET_ROOT / "labels" / "val",
        "validation"
    )

    if not (train_valid and validation_valid):
        sys.exit(1)
