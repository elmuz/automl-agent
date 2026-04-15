# Task: Problem Description

## Overview

Brief description of the machine learning task. What are we trying to solve?
What is the expected output?

Example: "Classify images of cats vs dogs" or "Predict house prices from features."

## Dataset

### Source

Where does the data come from? How is it collected?
- File paths, database connections, API endpoints
- Data format (CSV, images, text, etc.)

### Structure

Describe the data schema or structure:
- Number of samples, features
- Input dimensions (e.g., images: 3x224x224, tabular: 50 columns)
- Output/target format (e.g., binary label, regression value, multi-class)

### Split

How should the data be split?
- Train / Validation / Test ratios or fixed splits
- Any cross-validation needed?

### Preprocessing

Any specific preprocessing steps:
- Normalization, standardization
- Tokenization (for text)
- Augmentations (for images)
- Handling missing values

## Evaluation

### Primary Metric

Which metric should be optimized? (accuracy, F1, MSE, etc.)
Direction: maximize or minimize?

### Secondary Metrics

Any additional metrics to track? (loss, precision, recall, etc.)

### Constraints

Any hard constraints:
- Max training time
- Memory limits
- Inference latency requirements
- Model size limits

## Data Sample

Provide a small sample of the data (first few rows or a description):

```
# Paste a few rows of CSV, or describe tensor shapes here
```

## Hints & Guidelines

Any initial ideas for the agent to consider:
- "Treat this as a classification problem"
- "Start with a very shallow network"
- "The dataset is imbalanced — consider class weights"
- "Features are on different scales — standardize them"
- "Previous attempts with ResNet18 gave ~75% accuracy"

## Notes

Any other relevant information:
- Domain-specific knowledge
- Known data quality issues
- What has been tried before
