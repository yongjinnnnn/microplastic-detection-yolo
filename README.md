# Microplastic Detection Using YOLO

## Overview

This project develops a computer vision object detection system
for detecting microplastic particles in images.

The project uses YOLO-based object detection and evaluates the
effect of input image resolution on small-object detection
performance.

## Problem

Microplastic detection from microscopic images can be challenging
because particles may vary in size, shape and location.

The objective is to automatically detect microplastic particles
using bounding-box object detection.

## Dataset

The dataset contains:

- 577 training images
- 204 validation images
- 5,425 training bounding boxes
- 1,701 validation bounding boxes
- 1 object class: Microplastic

## Methodology

1. Dataset exploration
2. Annotation validation
3. CSV to YOLO annotation conversion
4. Bounding-box visualization
5. YOLO baseline training
6. Image-resolution experiments
7. Model evaluation
8. Prediction visualization

## Experiments

| Experiment | Image Size | Batch | Epochs |
|---|---:|---:|---:|
| Baseline | 640 | 16 | 50 |
| Resolution | 960 | 8 | 50 |
| High Resolution | 1280 | 4 | 50 |

## Evaluation Metrics

The model is evaluated using:

- Precision
- Recall
- mAP50
- mAP50-95
- IoU

## Results

Results will be added after model training.

## Technologies

- Python
- Ultralytics YOLO
- PyTorch
- OpenCV
- Pandas
- NumPy
- Matplotlib

## Running the pipeline

Create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the scripts from the project root in this order. Run one training
experiment at a time:

```powershell
python src\01_check_dataset.py
python src\02_convert_annotations.py
python src\03_validate_yolo_dataset.py
python src\05_train_baseline.py
python src\06_train_960.py
python src\07_train_1280.py
python src\08_evaluate.py
python src\09_predict.py
python src\10_compare_experiments.py
```

Keep the pretrained `yolo11n.pt` file in the project root. Training outputs
are written to `runs/`; evaluation and comparison outputs are written to
`results/`.

## Future Improvements

- Hyperparameter optimization
- Advanced data augmentation
- Small-object detection optimization
- Confidence threshold tuning
- Model deployment
- Web-based inference interface
