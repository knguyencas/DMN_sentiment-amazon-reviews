import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
import shap

from . import config

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 110, "figure.figsize": (12, 5)})


def _save(fig, filename):
    fig.savefig(config.PLOT_DIR / filename, bbox_inches="tight")


def plot_rating_distribution(df):
    """01_rating_dist.png: review count by star rating + rating proportion."""
    rating_vc = df["Score"].value_counts().sort_index()
    colors = ["#e74c3c", "#e9967a", "#f39c12", "#90ee90", "#2ecc71"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(rating_vc.index, rating_vc.values, color=colors, edgecolor="white")
    axes[0].set_title("Review Count by Star Rating")
    axes[0].set_xlabel("Stars")
    for x, v in zip(rating_vc.index, rating_vc.values):
        axes[0].text(x, v + 1500, f"{v:,}", ha="center", fontsize=9)

    axes[1].pie(rating_vc.values, labels=[f"{i}*" for i in rating_vc.index],
                autopct="%1.1f%%", colors=colors, startangle=140,
                wedgeprops={"edgecolor": "white"})
    axes[1].set_title("Rating Proportion")
    fig.tight_layout()
    _save(fig, "01_rating_dist.png")
    plt.close(fig)


def plot_class_wordclouds(df_binary, random_state=None):
    """02_wordclouds.png: cleaned vocabulary for Negative vs Positive."""
    random_state = random_state if random_state is not None else config.RANDOM_STATE
    neg_texts = df_binary[df_binary["label"] == 0]["clean_text"].fillna("").tolist()
    pos_texts = df_binary[df_binary["label"] == 1]["clean_text"].fillna("").tolist()

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, texts, cmap, title in [
        (axes[0], neg_texts, "Reds", "Negative Reviews"),
        (axes[1], pos_texts, "Greens", "Positive Reviews"),
    ]:
        wc = WordCloud(width=750, height=320, background_color="white",
                        colormap=cmap, max_words=120, collocations=False,
                        random_state=random_state).generate(" ".join(texts[:60_000]))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, "02_wordclouds.png")
    plt.close(fig)


def plot_tfidf_discriminative_terms(X_train_tfidf_bal, y_train_bal, vocab):
    """03_tfidf_terms.png: top-20 terms per class by mean TF-IDF difference."""
    mean_neg = np.array(X_train_tfidf_bal[y_train_bal == 0].mean(axis=0)).flatten()
    mean_pos = np.array(X_train_tfidf_bal[y_train_bal == 1].mean(axis=0)).flatten()
    diff = mean_pos - mean_neg

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, idx_list, color, title in [
        (axes[0], diff.argsort()[:20][::-1], "#e74c3c", "Top 20 Negative"),
        (axes[1], diff.argsort()[-20:][::-1], "#2ecc71", "Top 20 Positive"),
    ]:
        ax.barh([vocab[i] for i in idx_list], [abs(diff[i]) for i in idx_list],
                color=color, alpha=0.8, edgecolor="white")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Mean TF-IDF difference")
    fig.suptitle("Most Discriminative Terms per Class", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "03_tfidf_terms.png")
    plt.close(fig)


def plot_textcnn_history(history):
    """04_textcnn_history.png: train/val loss and AUC across epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, metric in zip(axes, ["loss", "auc"]):
        ax.plot(history.history[metric], label="Train")
        ax.plot(history.history[f"val_{metric}"], label="Val", linestyle="--")
        ax.set_title(f"TextCNN - {metric.upper()}")
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    _save(fig, "04_textcnn_history.png")
    plt.close(fig)


def plot_confusion_matrices(y_test, lr_pred, cnn_pred, ensemble_pred):
    """05_confusion_matrices.png: side-by-side confusion matrices."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    model_preds = [
        ("Logistic Regression", lr_pred),
        ("TextCNN", cnn_pred),
        ("Ensemble", ensemble_pred),
    ]
    for ax, (name, pred) in zip(axes, model_preds):
        sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt=",d", cmap="Blues", ax=ax,
                    xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "05_confusion_matrices.png")
    plt.close(fig)


def plot_stage1_confidence(ensemble_proba_test, ens_threshold):
    """06_stage1_confidence.png: histogram of ensemble probabilities with
    the ambiguous band and decision threshold marked."""
    fig = plt.figure(figsize=(10, 4))
    plt.hist(ensemble_proba_test, bins=80, edgecolor="white", alpha=0.8)
    plt.axvspan(config.CONF_LOW, config.CONF_HIGH, alpha=0.15, color="orange",
                label=f"Ambiguous zone ({config.CONF_LOW}-{config.CONF_HIGH})")
    plt.axvline(ens_threshold, color="red", linestyle="--", label=f"Threshold ({ens_threshold})")
    plt.xlabel("P(Positive)")
    plt.title("Stage 1 (Ensemble) - Confidence Score Distribution")
    plt.legend()
    plt.tight_layout()
    _save(fig, "06_stage1_confidence.png")
    plt.close(fig)


def plot_roc_curves(y_test, curves):
    """07_roc_curves.png. `curves` is a list of (name, proba, linestyle, color)."""
    fig = plt.figure(figsize=(9, 7))
    for name, proba, ls, color in curves:
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, linestyle=ls, linewidth=2.5, color=color, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves", fontweight="bold")
    plt.legend(fontsize=10)
    plt.tight_layout()
    _save(fig, "07_roc_curves.png")
    plt.close(fig)


def plot_error_wordclouds(fp_texts, fn_texts, random_state=None):
    """08_error_wordclouds.png: vocabulary of false positives vs false negatives."""
    random_state = random_state if random_state is not None else config.RANDOM_STATE
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, texts_list, cmap, title in [
        (axes[0], fp_texts, "Oranges", "False Positives"),
        (axes[1], fn_texts, "Blues", "False Negatives"),
    ]:
        if texts_list:
            wc = WordCloud(width=700, height=300, background_color="white",
                            colormap=cmap, max_words=80, collocations=False,
                            random_state=random_state).generate(" ".join(texts_list))
            ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=11, fontweight="bold")
    fig.suptitle("Word Patterns in Misclassified Reviews", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, "08_error_wordclouds.png")
    plt.close(fig)


def plot_lr_weights(lr_model, vocab, top_n=25):
    """09_lr_weights.png: top Logistic Regression coefficients per class."""
    coef = lr_model.coef_[0]
    top_pos = coef.argsort()[-top_n:][::-1]
    top_neg = coef.argsort()[:top_n]

    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    for ax, idx_list, color, title in [
        (axes[0], top_neg[::-1], "#e74c3c", f"Top {top_n} Negative"),
        (axes[1], top_pos[::-1], "#2ecc71", f"Top {top_n} Positive"),
    ]:
        ax.barh([vocab[i] for i in idx_list], [coef[i] for i in idx_list],
                color=color, alpha=0.8, edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("LR Coefficient")
    fig.suptitle("Logistic Regression - Feature Weights", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "09_lr_weights.png")
    plt.close(fig)


def plot_lime_panels(explainer, predict_proba_fn, examples):
    """10_lime.png. `examples` is a dict: panel label -> review text."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (label, text) in zip(axes, examples.items()):
        exp = explainer.explain_instance(text, predict_proba_fn, num_features=10, num_samples=500)
        words = [e[0] for e in exp.as_list()][::-1]
        scores = [e[1] for e in exp.as_list()][::-1]
        ax.barh(words, scores, color=["#2ecc71" if s > 0 else "#e74c3c" for s in scores],
                edgecolor="white", alpha=0.85)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(label, fontweight="bold", fontsize=10)
        ax.set_xlabel("LIME weight")
    fig.suptitle("LIME Local Explanations (Ensemble)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, "10_lime.png")
    plt.close(fig)


def plot_shap_summary(shap_values, X_sample, vocab, max_display=20):
    """11_shap.png: SHAP global feature importance, top terms by mean |SHAP|."""
    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_sample, feature_names=vocab,
                       max_display=max_display, show=False, plot_type="bar")
    plt.title("SHAP Feature Importance - Top 20 Terms", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, "11_shap.png")
    plt.close(fig)
