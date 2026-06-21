import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import nltk
import tensorflow as tf

from sentiment import config
from sentiment import data
from sentiment import preprocessing
from sentiment import splitting
from sentiment import features
from sentiment import models
from sentiment import evaluation
from sentiment import ensemble
from sentiment import hierarchical
from sentiment import interpretability
from sentiment import visualization as viz


def main():
    for pkg in ["stopwords", "wordnet", "punkt"]:
        nltk.download(pkg, quiet=True)

    np.random.seed(config.RANDOM_STATE)
    tf.random.set_seed(config.RANDOM_STATE)

    print("== Loading and deduplicating raw data ==")
    df_raw = data.load_raw()
    df = data.deduplicate(df_raw)
    df_binary, df_stage2 = data.build_label_pools(df)
    viz.plot_rating_distribution(df)
    print(f"  deduplicated rows: {len(df):,}  "
          f"binary pool: {len(df_binary):,}  neutral pool: {len(df_stage2):,}")

    print("Cleaning text")
    df_binary, df_stage2 = preprocessing.clean_dataframes(df_binary, df_stage2)
    viz.plot_class_wordclouds(df_binary)

    print("Splitting into train / val / test")
    splits = splitting.make_splits(df_binary)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    df_test = splits["df_test"]

    print("Undersampling the majority class (training split only)")
    X_train_bal, y_train_bal = splitting.undersample_train(X_train, y_train)
    print(f"  balanced training set: {len(X_train_bal):,} reviews")

    print("Fitting TF-IDF")
    tfidf = features.fit_tfidf(X_train)
    X_train_tfidf_bal = tfidf.transform(X_train_bal)
    X_val_tfidf = tfidf.transform(X_val)
    X_test_tfidf = tfidf.transform(X_test)
    vocab = tfidf.get_feature_names_out()
    viz.plot_tfidf_discriminative_terms(X_train_tfidf_bal, y_train_bal, vocab)

    print("== Fitting tokenizer for TextCNN ==")
    tokenizer = features.fit_tokenizer(X_train)

    def to_seq(texts):
        return features.to_seq(tokenizer, texts)

    X_train_seq_bal = to_seq(X_train_bal)
    X_val_seq = to_seq(X_val)
    X_test_seq = to_seq(X_test)
    features.save_tokenizer(tokenizer)

    results = {}

    print("== Training Logistic Regression ==")
    lr_model = models.train_logistic_regression(X_train_tfidf_bal, y_train_bal)
    lr_proba_val = lr_model.predict_proba(X_val_tfidf)[:, 1]
    lr_threshold, lr_val_f1 = evaluation.find_threshold(lr_proba_val, y_val)
    lr_proba = lr_model.predict_proba(X_test_tfidf)[:, 1]
    lr_pred = (lr_proba >= lr_threshold).astype(int)
    evaluation.evaluate("Logistic Regression", y_test, lr_pred, lr_proba, lr_threshold, results)
    models.save_lr_and_tfidf(lr_model, tfidf)

    print("== Training TextCNN ==")
    cnn_model, history = models.train_textcnn(X_train_seq_bal, y_train_bal, X_val_seq, y_val)
    viz.plot_textcnn_history(history)
    cnn_proba_val = cnn_model.predict(X_val_seq, verbose=0).flatten()
    cnn_threshold, cnn_val_f1 = evaluation.find_threshold(cnn_proba_val, y_val)
    cnn_proba = cnn_model.predict(X_test_seq, verbose=0).flatten()
    cnn_pred = (cnn_proba >= cnn_threshold).astype(int)
    evaluation.evaluate("TextCNN", y_test, cnn_pred, cnn_proba, cnn_threshold, results)
    cnn_model.save(str(config.MODEL_DIR / "textcnn_final.keras"))

    print("Combining into the weighted ensemble")
    w_lr, w_cnn = lr_val_f1, cnn_val_f1
    ensemble_proba_val = ensemble.combine(lr_proba_val, cnn_proba_val, w_lr, w_cnn)
    ens_threshold, ens_val_f1 = evaluation.find_threshold(ensemble_proba_val, y_val)
    print(f"  LR weight: {w_lr:.4f}  CNN weight: {w_cnn:.4f}  threshold: {ens_threshold}")
    ensemble_proba = ensemble.combine(lr_proba, cnn_proba, w_lr, w_cnn)
    ensemble_pred = (ensemble_proba >= ens_threshold).astype(int)
    evaluation.evaluate("Ensemble (LR + TextCNN)", y_test, ensemble_pred, ensemble_proba,
                         ens_threshold, results)

    viz.plot_confusion_matrices(y_test, lr_pred, cnn_pred, ensemble_pred)
    viz.plot_roc_curves(y_test, [
        ("Logistic Regression", lr_proba, "-", "#3498db"),
        ("TextCNN", cnn_proba, "--", "#e74c3c"),
        ("Ensemble (LR + TextCNN)", ensemble_proba, "-.", "#2ecc71"),
    ])
    viz.plot_stage1_confidence(ensemble_proba, ens_threshold)

    print("Training the Stage 2 neutral detector")
    stage2_model = hierarchical.train_stage2(
        lr_model, cnn_model, tfidf, to_seq, X_train, df_stage2, w_lr, w_cnn,
    )
    hier_pred, _ = hierarchical.hierarchical_predict(
        lr_model, cnn_model, stage2_model, tfidf, X_test_tfidf, X_test_seq,
        w_lr, w_cnn, ens_threshold,
    )
    neutral_count = int((hier_pred == 2).sum())
    print(f"  neutral flagged on test set: {neutral_count:,} "
          f"({(hier_pred == 2).mean() * 100:.1f}%)")

    print("Error analysis")
    df_test_err = df_test.copy()
    df_test_err["pred"] = ensemble_pred
    df_test_err["proba"] = ensemble_proba
    fp = df_test_err[(df_test_err["label"] == 0) & (df_test_err["pred"] == 1)]
    fn = df_test_err[(df_test_err["label"] == 1) & (df_test_err["pred"] == 0)]
    print(f"  false positives: {len(fp):,}  false negatives: {len(fn):,}")
    viz.plot_error_wordclouds(
        fp["clean_text"].fillna("").tolist(),
        fn["clean_text"].fillna("").tolist(),
    )

    print("Interpretability: Logistic Regression weights, LIME, SHAP")
    viz.plot_lr_weights(lr_model, vocab)

    def predict_proba_lime(texts):
        tfidf_x = tfidf.transform(texts)
        seq_x = to_seq(np.array(texts))
        p = ensemble.combine(
            lr_model.predict_proba(tfidf_x)[:, 1],
            cnn_model.predict(seq_x, verbose=0).flatten(),
            w_lr, w_cnn,
        )
        return np.column_stack([1 - p, p])

    lime_explainer = interpretability.make_lime_explainer()
    examples = {
        "Correct Positive": X_test[(y_test == 1) & (ensemble_pred == 1)][0],
        "Correct Negative": X_test[(y_test == 0) & (ensemble_pred == 0)][0],
        "False Positive": fp["clean_text"].iloc[0] if len(fp) else X_test[0],
    }
    viz.plot_lime_panels(lime_explainer, predict_proba_lime, examples)

    shap_values, sample_idx = interpretability.shap_values_for_lr(
        lr_model, X_train_tfidf_bal, X_test_tfidf, random_state=config.RANDOM_STATE,
    )
    viz.plot_shap_summary(shap_values, X_test_tfidf[sample_idx], vocab)

    print(f"\nDone. Models in {config.MODEL_DIR}, figures in {config.PLOT_DIR}.")
    return results


if __name__ == "__main__":
    main()
