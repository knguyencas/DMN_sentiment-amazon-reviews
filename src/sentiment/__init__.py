"""Sentiment classification pipeline for the Amazon Fine Food Reviews dataset.

This package is a refactor of the original Kaggle notebook into reusable
modules: data loading, text cleaning, splitting, feature extraction, the two
base models (Logistic Regression and TextCNN), the weighted ensemble, the
hierarchical neutral-detection stage, evaluation, interpretability (LIME and
SHAP), and the figures used in the accompanying report.
"""

__version__ = "1.0.0"
