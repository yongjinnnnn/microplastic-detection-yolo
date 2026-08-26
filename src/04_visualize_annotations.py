from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "yolo"
    / "images"
    / "val"
)

LABEL_DIR = (
    PROJECT_ROOT
    / "data"
    / "yolo"
    / "labels"
    / "val"
)


def visualize_image(image_name):

    image_path = IMAGE_DIR / image_name

    label_path = (
        LABEL_DIR
        / f"{Path(image_name).stem}.txt"
    )

    image = cv2.imread(
        str(image_path)
    )

    if image is None:

        raise RuntimeError(
            f"Could not read {image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    height, width = image.shape[:2]

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.imshow(image)

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    for line in lines:

        values = line.split()

        if len(values) != 5:
            continue

        class_id = int(values[0])

        center_x = float(values[1]) * width
        center_y = float(values[2]) * height

        box_width = float(values[3]) * width
        box_height = float(values[4]) * height

        xmin = (
            center_x
            - box_width / 2
        )

        ymin = (
            center_y
            - box_height / 2
        )

        rectangle = patches.Rectangle(
            (xmin, ymin),
            box_width,
            box_height,
            linewidth=2,
            edgecolor="red",
            facecolor="none"
        )

        ax.add_patch(rectangle)

        ax.text(
            xmin,
            max(ymin - 5, 0),
            "Microplastic",
            fontsize=9,
            color="red",
            backgroundcolor="white"
        )

    ax.set_title(
        f"Ground Truth: {image_name}"
    )

    ax.axis("off")

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":

    images = sorted(
        IMAGE_DIR.glob("*.jpg")
    )

    if not images:

        raise RuntimeError(
            "No validation images found."
        )

    # Change this index to inspect
    # different images.
    index = 0

    visualize_image(
        images[index].name
    )