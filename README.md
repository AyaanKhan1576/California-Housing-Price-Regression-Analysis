# California Housing Price Regression Analysis

**Course:** Deep Learning for Perception  
**Section:** CS-A  
**Student:** Ayaan Khan  
**Roll Number:** 22i-0832

## Overview

This assignment is an end-to-end regression analysis of the California Housing dataset from scikit-learn. The notebook explores the data, compares multiple regression approaches, tests feature engineering, evaluates scaling strategies, and validates the final conclusions with 5-fold cross-validation.

The goal is to understand how different modeling choices affect house-value prediction and to compare model behavior across descriptive analysis, single-feature regression, multi-feature regression, and final model evaluation.

## What The Project Does

The notebook follows this sequence:

1. Loads the California Housing dataset directly from scikit-learn.
2. Prints the raw feature matrix and target values without using pandas.
3. Presents the data in a table-style format for easier inspection.
4. Computes descriptive statistics for all features and the target.
5. Analyzes skewness, distributions, outliers, and feature correlations.
6. Runs single-feature regression using the most correlated feature.
7. Compares Linear Regression and SGD Regressor on the single-feature setup.
8. Tests polynomial feature expansions and checks for overfitting.
9. Builds a multi-feature regression setup with engineered square and cubic terms.
10. Compares Linear Regression and SGD Regressor across all feature sets.
11. Trains final models on all features with an 80/20 split.
12. Compares StandardScaler and MinMaxScaler for SGD.
13. Evaluates the final models with metrics, residual plots, and error distributions.
14. Repeats the evaluation with 5-fold cross-validation to verify stability.

## Main Findings

The notebook shows that:

- Median income is the strongest single predictor of house value.
- Using multiple features improves performance over a single feature.
- Polynomial expansion adds limited benefit and can increase instability.
- SGD Regressor depends heavily on feature scaling.
- Cross-validation is used to confirm that the train-test split results are not accidental.

## Repository Contents

- [i220832_AyaanKhan_A1.ipynb](i220832_AyaanKhan_A1.ipynb) - main notebook for the assignment
- [report/](report/) - folder reserved for exported figures and tables used in the report
- [README.md](README.md) - this file

## Setup

The notebook uses the following Python packages:

- numpy
- matplotlib
- seaborn
- scikit-learn
- scipy

Recommended setup on Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install numpy matplotlib seaborn scikit-learn scipy jupyter
```

If you already have these packages installed, you can skip the virtual environment step.

## How To Run

1. Open the assignment folder in VS Code or Jupyter.
2. Open [i220832_AyaanKhan_A1.ipynb](i220832_AyaanKhan_A1.ipynb).
3. Select the Python kernel for your environment.
4. Run the cells from top to bottom.

The notebook is self-contained and downloads the California Housing dataset through scikit-learn on first run if it is not already cached locally.

## Expected Output

Running the notebook will produce:

- raw array dumps and table-style previews of the dataset,
- descriptive statistics and skewness summaries,
- histograms, box plots, and a correlation heatmap,
- regression metric tables for Linear Regression and SGD Regressor,
- polynomial comparison charts and residual plots,
- multi-feature and engineered-feature comparisons,
- final model evaluation plots,
- 5-fold cross-validation tables and fold-wise visualizations.

## Notes

- The notebook does not depend on pandas for the core analysis.
- Scaling is required for SGD Regressor to behave properly.
- The `report/figures` and `report/tables` folders can be used for exported visuals and tabular results if you generate a written report from the notebook.