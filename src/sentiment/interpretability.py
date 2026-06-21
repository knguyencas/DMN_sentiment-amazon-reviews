import numpy as np
from lime.lime_text import LimeTextExplainer
import shap


def lr_top_coefficients(lr_model, vocab, top_n=25):
    coef = lr_model.coef_[0]
    top_pos = coef.argsort()[-top_n:][::-1]
    top_neg = coef.argsort()[:top_n]
    return top_neg, top_pos, coef


def make_lime_explainer():
    return LimeTextExplainer(class_names=["Negative", "Positive"])


def explain_with_lime(explainer, predict_proba_fn, text, num_features=10, num_samples=500):
    return explainer.explain_instance(
        text, predict_proba_fn, num_features=num_features, num_samples=num_samples,
    )


def shap_values_for_lr(lr_model, X_train_tfidf_bal, X_test_tfidf, n_samples=1000, random_state=None):
    explainer = shap.LinearExplainer(
        lr_model, X_train_tfidf_bal, feature_perturbation="interventional",
    )
    rng = np.random.RandomState(random_state)
    sample_idx = rng.choice(X_test_tfidf.shape[0], n_samples, replace=False)
    shap_values = explainer.shap_values(X_test_tfidf[sample_idx])
    return shap_values, sample_idx
