# Sentiment Analysis on Amazon Fine Food Reviews

A binary sentiment classification pipeline for the Amazon Fine Food Reviews
dataset, combining a TF-IDF + Logistic Regression model with a TextCNN model
through a weighted ensemble, plus a two-stage hierarchical pipeline that
isolates 3-star ("neutral") reviews instead of forcing them into a binary
label. Class imbalance (about 84% positive vs 16% negative) is handled by
undersampling the majority class in the training split only.


## Project structure

```
.
├── data/                     raw Reviews.csv goes here (not committed)
├── outputs/                  generated at runtime (not committed)
│   ├── checkpoints/          cached intermediate results (cleaned text)
│   ├── models/                saved model artifacts (lr.pkl, tfidf.pkl, ...)
│   └── plots/                 the 11 figures used in the report
├── notebooks/
│   └── sentiment_analysis.ipynb   original exploratory notebook
├── report/
│   ├── final_report_ieee.tex      IEEE-format write-up
│   └── plots/                      figures embedded in the report
├── src/sentiment/             the pipeline, as reusable modules
│   ├── config.py              all paths and hyperparameters
│   ├── data.py                 load raw CSV, dedup, label construction
│   ├── preprocessing.py        text cleaning + caching (with the index-
│   │                            alignment bug fix described below)
│   ├── splitting.py            train/val/test split + undersampling
│   ├── features.py             TF-IDF vectorizer + Keras tokenizer
│   ├── models.py               Logistic Regression + TextCNN
│   ├── ensemble.py             weighted soft voting
│   ├── hierarchical.py         Stage 2 neutral detector
│   ├── evaluation.py           threshold search + shared metrics
│   ├── interpretability.py     LIME + SHAP
│   └── visualization.py        all 11 report figures
├── scripts/
│   ├── run_pipeline.py          end-to-end training + evaluation
│   └── predict.py                inference on new text using saved artifacts
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dataset

Download `Reviews.csv` from the
[Amazon Fine Food Reviews dataset on Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
and place it at `data/Reviews.csv`. (Not included in this repo due to size
and licensing; `src/sentiment/config.py` also checks the default Kaggle
notebook input path automatically if you run this inside Kaggle instead.)

## Running the pipeline

```bash
python scripts/run_pipeline.py
```

This runs the full pipeline end to end: load and deduplicate data, clean
text, split and undersample, fit TF-IDF and the tokenizer, train Logistic
Regression and TextCNN, build the weighted ensemble, train the Stage 2
neutral detector, run the error analysis, and produce all 11 figures into
`outputs/plots/`. Trained artifacts are saved to `outputs/models/` so the
pipeline does not need to be re-run from scratch every time.

The first run cleans close to 400,000 reviews, which is the slowest step;
the cleaned text is cached to `outputs/checkpoints/cleaned_texts.pkl` and
reused on later runs.

## Predicting on new text

```bash
python scripts/predict.py "This coffee is absolutely amazing, best I have ever tried!"
```

Loads the saved Logistic Regression, TF-IDF vectorizer, tokenizer, and
TextCNN model from `outputs/models/` and prints the predicted label and
confidence, without retraining anything.

## A note on the caching bug

An earlier version of this pipeline had a subtle bug: on a cache hit, the
cleaned text Series (indexed 0..N-1 after a previous run's filtering) was
assigned directly into a fresh `df_binary` / `df_stage2` that still carried
the original, non-contiguous index (since some rows had already been
removed because they belonged to the 3-star pool). Pandas aligns Series
assignment by index label, not by position, so the mismatch silently
scrambled `clean_text` relative to `label` and collapsed both models to
chance-level performance (ROC-AUC ~0.50). `src/sentiment/preprocessing.py`
fixes this by saving the cache before filtering/reindexing, and by applying
that filtering identically on both the cache-hit and cache-miss path. See
the docstring at the top of that file for details.

## Results

On a held-out test set of 72,770 reviews:

| Model | Accuracy | F1 Negative | F1 Positive | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.9367 | 0.7975 | 0.9625 | 0.9675 |
| TextCNN | 0.9342 | 0.7953 | 0.9608 | 0.9679 |
| Ensemble | 0.9414 | 0.8149 | 0.9652 | 0.9724 |

The hierarchical pipeline flags 3.0% of test reviews as neutral and raises
Macro-F1 on the remaining reviews from 0.890 to 0.900. Full discussion,
ablations, and interpretability analysis (LIME, SHAP, Logistic Regression
coefficients) are in the report.

## License

No license file is included yet; add one (for example MIT) before treating
this as open source.
