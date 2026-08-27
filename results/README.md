# Experimental Results

This directory contains summarized evaluation results from the microplastic detection experiments.

## Metrics

- **Precision**: proportion of predicted objects that are correct.
- **Recall**: proportion of ground-truth objects successfully detected.
- **mAP50**: mean Average Precision at IoU threshold 0.50.
- **mAP50-95**: mean Average Precision averaged across IoU thresholds from 0.50 to 0.95.

## Key Observation

Increasing the validation image resolution from 1280 to 1536 produced only a small improvement in mAP50 while mAP50-95 remained approximately similar.

The error analysis also showed that small objects are a major challenge:

- 48.44% of ground-truth objects are smaller than 32×32 pixels.
- 49.03% are in the medium size range.
- Only 2.53% are large objects.

Object-level analysis at the selected operating point produced:

- True Positives: 1,092
- False Positives: 333
- False Negatives: 609
- Precision: 0.7663
- Recall: 0.6420
- F1-score: 0.6987

These results indicate that improving small-object recall is a key direction for future model development.
