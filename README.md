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

## Future Improvements

- Hyperparameter optimization
- Advanced data augmentation
- Small-object detection optimization
- Confidence threshold tuning
- Model deployment
- Web-based inference interface