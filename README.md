
# Microplastic Detection Using YOLO11

An end-to-end computer vision project for detecting and counting microplastic particles in microscopy images using YOLO11. The project covers dataset inspection, annotation conversion, YOLO-format validation, visualization, model training, inference, quantitative evaluation, and object-level error analysis.

---

## Project Overview

Microplastic detection is challenging because particles can be small, densely distributed, visually similar to the background, and highly variable in shape and appearance.

This project develops an object detection pipeline to automatically identify microplastic particles from images and evaluates model performance beyond standard mAP metrics by analyzing:

- Detection precision and recall
- mAP@50 and mAP@50:95
- False positives and false negatives
- Ground-truth object sizes
- Object density per image
- Detection count differences
- Image-level missed detections
- Input-resolution effects
- Confidence-threshold behavior

The main model used in the project is **YOLO11n**.

---

## Objectives

1. Build a reproducible YOLO-based microplastic detection pipeline.
2. Convert and validate the dataset into YOLO annotation format.
3. Train YOLO11 models at different input resolutions.
4. Evaluate detection performance using standard object-detection metrics.
5. Investigate why small and densely packed particles are missed.
6. Perform object-level error analysis to identify false positives and false negatives.
7. Prepare a clean and reproducible computer-vision project for further development.

---

## Technology Stack

### Programming

- Python
- PowerShell

### Computer Vision / Deep Learning

- YOLO11
- Ultralytics
- PyTorch
- CUDA

### Data Processing

- Pandas
- NumPy
- OpenCV

### Evaluation

- Precision
- Recall
- F1-score
- mAP@50
- mAP@50:95
- IoU-based matching
- False Positive / False Negative analysis

### Hardware

- NVIDIA GeForce RTX 5070 Ti
- 16 GB VRAM
- CUDA 12.8

---

## Project Pipeline

```text
Raw Microplastic Dataset
        │
        ▼
Dataset Inspection
        │
        ▼
Annotation Conversion
        │
        ▼
YOLO Dataset Validation
        │
        ▼
Annotation Visualization
        │
        ▼
YOLO11 Training
        │
        ├── Baseline 640
        ├── 960 Resolution
        └── 1280 Resolution
        │
        ▼
Model Evaluation
        │
        ▼
Prediction
        │
        ▼
Error Analysis
        │
        ├── Precision / Recall
        ├── False Positives
        ├── False Negatives
        ├── Object Size
        ├── Object Density
        └── Count Difference
        │
        ▼
Model Improvement
````

---

# Dataset

The project uses a microplastic computer-vision dataset containing images with annotated microplastic particles.

The dataset is converted into the standard YOLO object-detection structure:

```text
data/
└── yolo/
    ├── images/
    │   ├── train/
    │   └── val/
    │
    └── labels/
        ├── train/
        └── val/
```

Each YOLO annotation follows:

```text
class_id x_center y_center width height
```

For this project, only one object class is used:

```yaml
names:
  0: microplastic
```

### Validation Dataset

The validation set contains:

* **204 images**
* **1,701 ground-truth microplastic objects**

Average object density:

```text
8.34 objects/image
```

---

# Ground-Truth Object Analysis

The validation dataset was analyzed according to object size.

| Object Size        |     Count | Percentage |
| ------------------ | --------: | ---------: |
| Small (<32×32 px)  |       824 |     48.44% |
| Medium (<96×96 px) |       834 |     49.03% |
| Large (≥96×96 px)  |        43 |      2.53% |
| **Total**          | **1,701** |   **100%** |

Almost half of all annotated particles are small objects.

This is important because small-object detection is one of the major challenges identified during model evaluation.

Average pixel area:

| Category | Average Area |
| -------- | -----------: |
| Small    |    500.5 px² |
| Medium   |  2,870.6 px² |
| Large    | 14,657.9 px² |

---

# Training Experiments

Several YOLO11 experiments were performed using different input resolutions.

The main experiments investigated whether increasing image resolution could improve detection of small microplastic particles.

### Resolution Experiments

```text
640 × 640
960 × 960
1280 × 1280
1536 × 1536
```

The 960-resolution model was subsequently evaluated at higher validation resolutions to investigate inference-resolution effects.

---

# Model

The main model used is:

```text
YOLO11n
```

Model characteristics:

```text
Parameters: ~2.58 million
GFLOPs: ~6.4
```

The model was selected because it provides a lightweight architecture suitable for experimentation and potential deployment.

---

# Evaluation Results

## 1280 × 1280 Validation

Using the trained model:

```text
runs/resolution_960-3/weights/best.pt
```

the model achieved:

| Metric    |  Score |
| --------- | -----: |
| Precision | 0.7728 |
| Recall    | 0.6273 |
| mAP@50    | 0.7075 |
| mAP@50:95 | 0.3396 |

---

## 1536 × 1536 Validation

| Metric    |  Score |
| --------- | -----: |
| Precision | 0.7542 |
| Recall    | 0.6396 |
| mAP@50    | 0.7107 |
| mAP@50:95 | 0.3351 |

Increasing the validation resolution from 1280 to 1536 produced a small improvement in recall and mAP@50, but did not improve mAP@50:95.

This suggests that simply increasing resolution does not completely solve the detection problem.

---

# Confidence Threshold Analysis

The model was evaluated using different confidence thresholds.

| Confidence | Precision | Recall | mAP@50 | mAP@50:95 |
| ---------: | --------: | -----: | -----: | --------: |
|       0.10 |    0.7728 | 0.6273 | 0.6452 |    0.3082 |
|       0.15 |    0.7728 | 0.6273 | 0.6206 |    0.2982 |
|       0.20 |    0.7352 | 0.6479 | 0.5999 |    0.2894 |
|       0.25 |    0.7922 | 0.6096 | 0.5616 |    0.2776 |
|       0.30 |    0.8330 | 0.5632 | 0.5288 |    0.2649 |
|       0.40 |    0.8802 | 0.4621 | 0.4429 |    0.2336 |

### Interpretation

Increasing the confidence threshold increases precision but reduces recall.

At:

```text
conf = 0.40
```

precision reaches approximately:

```text
88.0%
```

but recall drops to approximately:

```text
46.2%
```

For microplastic detection, a lower confidence threshold can therefore be preferable when the objective is to minimize missed particles.

---

# Object-Level Error Analysis

A custom object-level evaluation was developed to compare predictions against ground-truth bounding boxes using IoU matching.

Results from the evaluated prediction set:

```text
Ground-truth objects : 1,701
Predicted objects    : 1,425
```

Object-level results:

| Metric          | Result |
| --------------- | -----: |
| True Positives  |  1,092 |
| False Positives |    333 |
| False Negatives |    609 |
| Precision       | 0.7663 |
| Recall          | 0.6420 |
| F1-score        | 0.6987 |

The model detected:

```text
1,092 / 1,701
```

ground-truth objects as true positives.

The large number of false negatives indicates that missed detections remain the primary weakness of the current model.

---

# Detection Count Analysis

Across the 204 validation images:

```text
Ground-truth objects : 1,701
Predicted objects    : 1,425
```

Prediction-to-ground-truth count ratio:

```text
83.77%
```

This does **not** represent detection recall because predicted objects can include false positives.

Instead, it provides a useful high-level indication that the model generally under-counts particles.

---

# High-Miss Images

Object-level analysis identified several images with particularly high numbers of missed particles.

Examples:

| Image | GT | Pred | TP | FP | FN |
| ----- | -: | ---: | -: | -: | -: |
| b--12 | 28 |   18 | 14 |  4 | 14 |
| f--63 | 21 |    8 |  8 |  0 | 13 |
| c--63 | 21 |   13 | 10 |  3 | 11 |
| c--68 | 18 |    9 |  7 |  2 | 11 |
| b--20 | 24 |   16 | 14 |  2 | 10 |
| c--15 | 18 |   10 |  8 |  2 | 10 |
| c--56 | 16 |    8 |  6 |  2 | 10 |

These high-FN images are useful candidates for further investigation and targeted model improvement.

---

# Object Density Analysis

The validation dataset contains images with significantly different numbers of particles.

Examples of high-density images include:

```text
b--12 : 28 objects
b--20 : 24 objects
c--63 : 21 objects
f--63 : 21 objects
c--15 : 18 objects
c--68 : 18 objects
f--81 : 17 objects
```

Dense images are particularly challenging because particles can be close together or visually overlap.

This can lead to:

* missed detections
* merged detections
* duplicate detections
* localization errors
* suppression of nearby predictions during NMS

---

# Key Findings

The analysis produced several important findings.

### 1. Small objects are a major challenge

Approximately:

```text
48.44%
```

of all ground-truth objects are smaller than 32×32 pixels.

This makes the dataset strongly dependent on small-object detection performance.

### 2. The model tends to under-detect particles

The model predicted:

```text
1,425
```

objects compared with:

```text
1,701
```

ground-truth objects.

The object-level recall was:

```text
64.20%
```

indicating that many particles remain undetected.

### 3. Increasing resolution helps only marginally

Increasing validation resolution from 1280 to 1536 slightly improved:

```text
Recall: 62.73% → 63.96%
mAP@50: 70.75% → 71.07%
```

but did not produce a major improvement.

Therefore, resolution alone is unlikely to be sufficient.

### 4. Confidence threshold creates a precision-recall trade-off

Higher confidence thresholds improve precision but remove more low-confidence detections.

For this application, recall is important because missing microplastic particles directly affects particle counting.

### 5. Dense images require additional attention

Several high-density images contain large numbers of false negatives.

This suggests that crowded-object detection and NMS behavior should be investigated further.

---

# Error Analysis Strategy

The project goes beyond simply reporting mAP.

The analysis pipeline examines:

```text
Ground Truth
     │
     ├── Object Size
     ├── Object Density
     └── Image Distribution
     │
     ▼
Model Predictions
     │
     ├── True Positive
     ├── False Positive
     └── False Negative
     │
     ▼
Error Analysis
     │
     ├── Missed Objects
     ├── Count Difference
     ├── High-Density Images
     └── Small Objects
```

This allows future improvements to be based on observed failure modes rather than random hyperparameter changes.

---

# Project Structure

```text
microplastic-detection-yolo/
│
├── README.md
├── requirements.txt
├── dataset.yaml
├── .gitignore
│
├── src/
│   ├── 01_check_dataset.py
│   ├── 02_convert_annotations.py
│   ├── 03_validate_yolo_dataset.py
│   ├── 04_visualize_annotations.py
│   ├── 05_train_baseline.py
│   ├── 06_train_960.py
│   ├── 07_train_1280.py
│   ├── 08_evaluate.py
│   ├── 09_predict.py
│   └── 10_compare_experiments.py
│
├── results/
│   └── experiment_results.csv
│
├── analyze_detection.py
├── analyze_density.py
├── analyze_gt_sizes.py
└── analyze_missed.py
```

Training outputs, datasets, virtual environments, and model weights are excluded from version control.

---

# Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/microplastic-detection-yolo.git
cd microplastic-detection-yolo
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Dataset Setup

Place the dataset under:

```text
data/
```

The expected YOLO structure is:

```text
data/
└── yolo/
    ├── images/
    │   ├── train/
    │   └── val/
    │
    └── labels/
        ├── train/
        └── val/
```

Update `dataset.yaml` if your dataset paths differ.

---

# Usage

## 1. Check Dataset

```bash
python src/01_check_dataset.py
```

Checks the original dataset structure and annotation availability.

---

## 2. Convert Annotations

```bash
python src/02_convert_annotations.py
```

Converts the annotations into YOLO format.

---

## 3. Validate YOLO Dataset

```bash
python src/03_validate_yolo_dataset.py
```

Checks:

* image-label correspondence
* class IDs
* bounding-box coordinates
* missing annotations
* invalid YOLO labels

---

## 4. Visualize Annotations

```bash
python src/04_visualize_annotations.py
```

Generates visual checks of the bounding-box annotations.

---

## 5. Train Baseline

```bash
python src/05_train_baseline.py
```

---

## 6. Train Higher-Resolution Model

```bash
python src/06_train_960.py
```

Additional training configurations can be executed using:

```bash
python src/07_train_1280.py
```

---

## 7. Evaluate Model

```bash
python src/08_evaluate.py
```

---

## 8. Run Prediction

```bash
python src/09_predict.py
```

---

## 9. Compare Experiments

```bash
python src/10_compare_experiments.py
```

---

# Custom Error Analysis

The project includes additional analysis scripts.

### Detection Error Analysis

```bash
python analyze_detection.py
```

Calculates:

* TP
* FP
* FN
* precision
* recall
* F1-score
* high-miss images

### Ground-Truth Size Analysis

```bash
python analyze_gt_sizes.py
```

Analyzes the distribution of small, medium, and large objects.

### Object Density Analysis

```bash
python analyze_density.py
```

Identifies images containing high numbers of particles.

### Missed Detection Analysis

```bash
python analyze_missed.py
```

Provides additional analysis of missed objects.

---

# Reproducibility

The repository intentionally excludes:

```text
data/
runs/
*.pt
.venv/
```

because these files can be large and are either generated artifacts, datasets, model weights, or environment-specific files.

The repository instead contains:

* source code
* configuration
* requirements
* evaluation scripts
* experiment summaries
* documentation

This keeps the Git repository lightweight while preserving the methodology required to reproduce the project.

---

# Future Improvements

The current results indicate several directions for future development.

### Model Architecture

* Compare YOLO11n with larger YOLO variants
* Investigate higher-capacity models
* Compare alternative object-detection architectures

### Small Object Detection

* Increase effective feature-map resolution
* Investigate tiling / image slicing
* Optimize augmentation for small particles
* Evaluate multi-scale training

### Dense Object Detection

* Investigate NMS settings
* Test alternative NMS strategies
* Analyze overlapping particles
* Consider image tiling for crowded regions

### Dataset Improvements

* Increase training data
* Improve annotation consistency
* Add difficult examples
* Analyze class/background imbalance
* Perform targeted augmentation

### Evaluation

* Analyze performance by object size
* Analyze performance by image density
* Generate precision-recall curves
* Generate confusion/error visualizations
* Perform systematic IoU threshold analysis

---

# Limitations

The current system has several limitations:

1. The dataset is relatively small.
2. Nearly half of the objects are small particles.
3. The model has substantially lower recall than precision.
4. Dense images produce a significant number of missed detections.
5. Increasing inference resolution alone provides limited improvement.
6. The current analysis uses a single object class.
7. Detection count should not be interpreted as particle-counting accuracy without object-level matching.

---

# Conclusion

This project demonstrates an end-to-end YOLO11 computer-vision pipeline for microplastic detection, including dataset preparation, model training, inference, quantitative evaluation, and detailed error analysis.

The current model achieves approximately:

```text
Precision : 77%
Recall    : 63–64%
mAP@50    : 71%
```

depending on the evaluation configuration.

The analysis shows that the primary challenge is **missed microplastic particles**, particularly small and densely packed objects.

Therefore, future improvement should focus on **small-object detection, dense-object handling, image tiling, augmentation, and model architecture**, rather than relying solely on increasing input resolution.

---

## Author

**Hang Yong Jin**

MSc Data Science | Chemical Engineering

Areas of interest:

* Computer Vision
* Machine Learning
* AI
* Data Science
* Industrial AI
* Automated Inspection

