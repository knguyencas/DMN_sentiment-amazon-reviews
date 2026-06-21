import numpy as np
from sklearn.metrics import (
    classification_report, accuracy_score, balanced_accuracy_score,
    f1_score, roc_auc_score,
)


def find_threshold(proba_val, y_val):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.10, 0.90, 0.01):
        pred = (proba_val >= t).astype(int)
        f1 = f1_score(y_val, pred, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return round(float(best_t), 2), round(float(best_f1), 4)


def evaluate(name, y_true, y_pred, y_proba=None, threshold=0.5, results=None, verbose=True):
    report = classification_report(
        y_true, y_pred, target_names=["Negative", "Positive"], output_dict=True,
    )
    r = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": report["weighted avg"]["f1-score"],
        "f1_neg": report["Negative"]["f1-score"],
        "f1_pos": report["Positive"]["f1-score"],
        "recall_neg": report["Negative"]["recall"],
        "pred": y_pred,
        "threshold": threshold,
    }
    if y_proba is not None:
        r["auc"] = roc_auc_score(y_true, y_proba)
        r["proba"] = y_proba

    if results is not None:
        results[name] = r

    if verbose:
        print(f"Threshold : {threshold}")
        print(f"Macro F1  : {r['f1_macro']:.4f}  |  Balanced Acc: {r['balanced_acc']:.4f}  |  "
              f"AUC: {r.get('auc', 'N/A')}")
        print(classification_report(y_true, y_pred, target_names=["Negative", "Positive"]))

    return r
