# Task: Simple Binary Classification

## Overview

Classify 2D points into two categories. This is a synthetic binary classification task
with a non-linear decision boundary (XOR-like pattern with noise).

The goal is to build a model that learns this boundary and generalizes well to unseen data.

## Dataset

### Source

Synthetic data generated at runtime by `datamodule.py`. No external files needed.

### Structure

- **Input**: 2D tensor of floats (features: x1, x2)
- **Output**: Binary label (0 or 1)
- **Pattern**: Points where (x1 > 0 AND x2 > 0) OR (x1 < 0 AND x2 < 0) → label 1, else 0
- **Noise**: 10% label noise, plus Gaussian noise on features (σ=0.15)

### Split

| Split  | Samples |
|--------|---------|
| Train  | 2,000   |
| Val    | 500     |
| Test   | 500     |

### Preprocessing

None needed — features are already roughly in [-1.5, 1.5] range.

## Evaluation

### Primary Metric

**Test accuracy** — percentage of correct predictions on the held-out test set.

### Secondary Metrics

- Test loss (cross-entropy)
- Validation accuracy (for monitoring during training)

### Constraints

- No hard constraints — this is a small 2D problem
- A trivial linear model will get ~50% (random guessing)
- A simple shallow network should reach 80-85%
- The task is to push accuracy higher through architecture and training choices

## Hints & Guidelines

- The decision boundary is non-linear — a single linear layer won't suffice
- The problem is symmetric across quadrants
- Start simple: a small MLP with 1-2 hidden layers
- If you see overfitting, try dropout, weight decay, or more data
- If you see underfitting, increase model capacity
- The dataset is balanced (50/50 classes) — no class weighting needed
- Features are in a similar range — no normalization required

## Data Sample

First 5 training samples:

```
x1        x2        label
-0.8234   0.4512    0
 0.6123   0.7891    1
-0.3421  -0.9876    1
 0.1234  -0.5678    0
 0.9012   0.2345    1
```

## Notes

- This is a toy task to validate the AutoML pipeline
- The true accuracy ceiling is ~90% (due to noise)
- If you consistently get >88%, the model is effectively optimal
