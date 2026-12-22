"""Model evaluation figures and the markdown workflow report."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

from . import config
from .eda import ACCENT, ALERT, INK, MUTED, plt, save


def fig_model_comparison(table):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    t = table.iloc[::-1]
    y = np.arange(len(t))
    ax.barh(y + 0.18, t["cv_roc_auc"], height=0.34, color=ACCENT, label="Cross-validation (train)")
    ax.barh(y - 0.18, t["test_roc_auc"], height=0.34, color="#9FB1C8", label="Hold-out test")
    ax.set_yticks(y); ax.set_yticklabels(t["model"]); ax.set_xlim(0.4, 0.9)
    ax.axvline(0.85, color=ALERT, lw=1, ls="--"); ax.text(0.851, len(t) - 0.55, "Proposal target 0.85", color=ALERT, fontsize=8)
    ax.set_xlabel("ROC-AUC"); ax.set_title("Classifier comparison"); ax.legend(frameon=False, loc="lower right")
    save(fig, "model_comparison.png")


def fig_roc(test_proba, y_test, table):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    palette = [ACCENT, "#4C7A5A", "#C58B2B", "#7B5EA7", "#2E8C9B", MUTED]
    for color, name in zip(palette, table["model"]):
        fpr, tpr, _ = roc_curve(y_test, test_proba[name])
        auc = table.loc[table["model"] == name, "test_roc_auc"].iloc[0]
        ax.plot(fpr, tpr, color=color, lw=1.8 if name == table.loc[0, "model"] else 1.1, label=f"{name} ({auc:.2f})")
    ax.plot([0, 1], [0, 1], color="#C9CED6", lw=1, ls="--")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test set"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "roc_curves.png")


def fig_confusion(y_test, proba, threshold, name):
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=15,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Not at risk", "At risk"]); ax.set_yticklabels(["Not at risk", "At risk"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{name}, threshold {threshold:.2f}")
    save(fig, "confusion_matrix.png")


def fig_threshold(curve, threshold):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(curve["threshold"], curve["precision"], color=ACCENT, label="Precision")
    ax.plot(curve["threshold"], curve["recall"], color=ALERT, label="Recall")
    ax.plot(curve["threshold"], curve["f2"], color="#4C7A5A", label="F2 score")
    ax.axvline(threshold, color=MUTED, ls="--", lw=1)
    ax.text(threshold + 0.01, 0.05, f"chosen {threshold:.2f}", color=MUTED, fontsize=8)
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score (out-of-fold)")
    ax.set_title("Threshold tuning, favouring recall"); ax.legend(frameon=False)
    save(fig, "threshold_tuning.png")


def fig_importance(table):
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.38 * len(t) + 1.2))
    ax.barh(t["feature"], t["importance_mean"], xerr=t["importance_std"], color=ACCENT, ecolor=MUTED)
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title("Permutation importance (test set)")
    save(fig, "feature_importance.png")


def fig_regression(g_test, pred, name):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    ax = axes[0]
    ax.scatter(g_test, pred, s=14, alpha=0.6, color=ACCENT)
    lo, hi = float(min(g_test.min(), pred.min())), float(max(g_test.max(), pred.max()))
    ax.plot([lo, hi], [lo, hi], color=ALERT, lw=1, ls="--")
    ax.set_xlabel("Actual final grade"); ax.set_ylabel("Predicted final grade"); ax.set_title(f"{name}: predicted against actual")
    ax = axes[1]
    resid = g_test.values - pred
    ax.hist(resid, bins=25, color=ACCENT, alpha=0.85, edgecolor="white")
    ax.axvline(0, color=ALERT, lw=1)
    ax.set_xlabel("Residual (actual minus predicted)"); ax.set_title("Residuals")
    fig.tight_layout()
    save(fig, "regression_diagnostics.png")


def fig_feature_sets(table):
    pivot = table.pivot(index="feature_set", columns="model", values="cv_roc_auc_mean")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    width = 0.25
    colors = [ACCENT, "#9FB1C8", "#4C7A5A"]
    for k, (model, color) in enumerate(zip(pivot.columns, colors)):
        ax.bar(np.arange(len(pivot)) + k * width, pivot[model], width, label=model, color=color)
    ax.set_xticks(np.arange(len(pivot)) + width); ax.set_xticklabels(pivot.index)
    ax.set_ylim(0.6, 0.85); ax.set_ylabel("CV ROC-AUC"); ax.set_title("Feature set comparison")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    save(fig, "feature_set_comparison.png")


def df_to_md(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path, summary, quality, fs_table, fs_name, clf_table, reg_table, tuned, default,
                 threshold, importance, sensitivity, tests, rag_summary):
    best = clf_table.loc[0]
    lines = [
        "# Workflow report", "",
        "Generated by `python train.py`. All numbers below are produced by the code in this repository.", "",
        "## 1. Data", "",
        f"- Rows: {summary['rows']}, columns: {summary['columns']}, duplicate rows: {summary['duplicate_rows']}, duplicate student IDs: {summary['duplicate_student_ids']}",
        f"- Target: at risk = final grade below {config.RISK_CUTOFF:.0f}",
        "- Identifier columns (StudentID, Name) and the final grade are never used as inputs.", "",
        "### Data quality", "", df_to_md(quality, "{:.2f}"), "",
        "Impossible values (attendance above 100, negative study hours) are clipped inside the pipeline. Missing values are imputed inside each cross-validation fold (median for numbers, most frequent for categories).", "",
        "## 2. Statistical tests against the at-risk label", "", df_to_md(tests.round(4), "{:.4f}"), "",
        "## 3. Feature set comparison (5-fold CV ROC-AUC)", "", df_to_md(fs_table.round(4), "{:.4f}"), "",
        f"Chosen feature set: **{fs_name}** (smallest set within 0.005 AUC of the best).", "",
        "## 4. Classifier comparison", "",
        df_to_md(clf_table.drop(columns=["best_params", "fit_seconds"]).round(4), "{:.4f}"), "",
        f"Selected model: **{best['model']}** (highest cross-validated ROC-AUC).", "",
        f"Best parameters: `{best['best_params']}`", "",
        "### Test set results for the selected model", "",
        df_to_md(pd.DataFrame([{"setting": "threshold 0.50", **default}, {"setting": f"tuned threshold {threshold:.2f}", **tuned}])
                 [["setting", "accuracy", "precision", "recall", "f1", "f2", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"]].round(4), "{:.4f}"), "",
        "The threshold was tuned on out-of-fold predictions from the training data only, favouring recall because a missed at-risk student costs more than a false alarm. Because of that, about half of all students are flagged, so the app reserves the High tier for probabilities where cross-validated precision reaches 50%.", "",
        "### Permutation importance", "", df_to_md(importance.round(4), "{:.4f}"), "",
        "### Sensitivity to the risk cutoff", "", df_to_md(sensitivity.round(4), "{:.4f}"), "",
        "## 5. Predicted final grade (regression)", "", df_to_md(reg_table.drop(columns=["best_params"]).round(4), "{:.4f}"), "",
        "## 6. Retrieval evaluation (study assistant)", "", rag_summary, "",
        "## 7. Honest reading of the results", "",
        f"- The proposal targets an F1 and ROC-AUC above 0.85. On this dataset the best cross-validated ROC-AUC is {best['cv_roc_auc']:.3f} and the test ROC-AUC is {best['test_roc_auc']:.3f}, so that target is not reached.",
        "- Previous grade carries most of the signal. Most other features have weak relationships with the final grade, which limits every model.",
        "- Gradient boosting and random forest do not beat logistic regression here, which usually means the underlying relationship is close to linear and noisy.",
        "- The dataset has no time series, so grade trend and volatility features from the proposal cannot be built from it.",
    ]
    path.write_text("\n".join(lines))
