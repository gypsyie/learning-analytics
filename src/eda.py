"""Exploratory data analysis: statistics tables and figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .data import make_target
from .features import FeatureBuilder, RAW_CATEGORICAL

INK, MUTED, ACCENT, ALERT = "#1B1F24", "#8A929C", config.ACCENT, "#B4473A"


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#C9CED6",
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#ECEEF1", "grid.linewidth": 0.8, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    })


def save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name)
    plt.close(fig)


def prepared_frame(raw_df):
    """Cleaned and engineered frame plus the target, for analysis."""
    built = FeatureBuilder().fit(raw_df).transform(raw_df)
    built[config.TARGET_COL] = raw_df[config.TARGET_COL].values
    built["AtRisk"] = make_target(raw_df).values
    return built


ANALYSIS_NUMERIC = ["PreviousGrade", "AttendanceAvg", "StudyHoursAvg", "AssignmentsCompleted",
                    "EngagementScore", "SleepHours", "CommuteTimeMinutes",
                    "DisciplinaryActions", "ExtracurricularActivities", "Age"]


def statistical_tests(frame):
    """Mann-Whitney U for numeric features, chi-square for categorical ones."""
    rows = []
    for col in ANALYSIS_NUMERIC:
        a = frame.loc[frame["AtRisk"] == 1, col].dropna()
        b = frame.loc[frame["AtRisk"] == 0, col].dropna()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rank_biserial = 1 - 2 * u / (len(a) * len(b))
        rows.append({"feature": col, "type": "numeric", "test": "Mann-Whitney U",
                     "at_risk_median": a.median(), "not_at_risk_median": b.median(),
                     "effect_size": rank_biserial, "p_value": p})
    for col in RAW_CATEGORICAL:
        table = pd.crosstab(frame[col].astype(str), frame["AtRisk"])
        chi2, p, _, _ = stats.chi2_contingency(table)
        n = table.values.sum()
        cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        rows.append({"feature": col, "type": "categorical", "test": "Chi-square",
                     "at_risk_median": np.nan, "not_at_risk_median": np.nan,
                     "effect_size": cramers_v, "p_value": p})
    out = pd.DataFrame(rows)
    out["significant_at_0.05"] = out["p_value"] < 0.05
    return out.sort_values("p_value").reset_index(drop=True)


def correlation_table(frame):
    cols = ANALYSIS_NUMERIC + [config.TARGET_COL]
    return frame[cols].corr(method="spearman").round(3)


# ------------------------------- figures -----------------------------------
def fig_target(raw_df):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    g = raw_df[config.TARGET_COL]
    ax.hist(g, bins=30, color=ACCENT, alpha=0.85, edgecolor="white")
    ax.axvline(config.RISK_CUTOFF, color=ALERT, lw=1.6)
    share = (g < config.RISK_CUTOFF).mean() * 100
    ax.text(config.RISK_CUTOFF - 0.6, ax.get_ylim()[1] * 0.92,
            f"At risk: below {config.RISK_CUTOFF:.0f} ({share:.1f}% of students)",
            ha="right", va="top", color=ALERT)
    ax.set_xlabel("Final grade"); ax.set_ylabel("Students"); ax.set_title("Distribution of final grades")
    save(fig, "eda_target_distribution.png")


def fig_missing(report):
    data = report[report["missing"] > 0]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    if len(data):
        ax.barh(data["column"], data["missing_pct"], color=ACCENT)
        ax.set_xlabel("Missing values (%)")
    else:
        ax.text(0.5, 0.5, "No missing values", ha="center")
    ax.set_title("Missing values by column"); ax.invert_yaxis()
    save(fig, "eda_missing_values.png")


def fig_distributions(frame):
    cols = ["PreviousGrade", "AttendanceAvg", "StudyHoursAvg", "AssignmentsCompleted", "SleepHours", "CommuteTimeMinutes"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    for ax, col in zip(axes.ravel(), cols):
        ax.hist(frame[col].dropna(), bins=24, color=ACCENT, alpha=0.85, edgecolor="white")
        ax.set_title(col); ax.set_ylabel("")
    fig.suptitle("Distributions of key numeric features", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "eda_distributions.png")


def fig_outliers(raw_df):
    cols = ["PreviousGrade", "AttendanceRate", "Attendance (%)", "StudyHoursPerWeek",
            "Study Hours", "SleepHours", "CommuteTimeMinutes", "AssignmentsCompleted"]
    z = (raw_df[cols] - raw_df[cols].mean()) / raw_df[cols].std()
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ax.boxplot([z[c].dropna() for c in cols], vert=False, patch_artist=True,
               boxprops=dict(facecolor="#DCE3EC", color=ACCENT), medianprops=dict(color=ALERT),
               flierprops=dict(marker="o", markersize=3, markerfacecolor=MUTED, markeredgecolor=MUTED))
    ax.set_yticks(range(1, len(cols) + 1)); ax.set_yticklabels(cols)
    ax.set_xlabel("Standardised value (z-score)"); ax.set_title("Outlier check with boxplots (raw data)")
    ax.invert_yaxis()
    save(fig, "eda_outliers_boxplot.png")


def fig_correlation(frame):
    corr = correlation_table(frame)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right"); ax.set_yticklabels(corr.index)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.55 else INK)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax.set_title("Spearman correlation matrix")
    save(fig, "eda_correlation_heatmap.png")


def fig_prev_vs_final(frame):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    risk = frame["AtRisk"] == 1
    ax.scatter(frame.loc[~risk, "PreviousGrade"], frame.loc[~risk, config.TARGET_COL], s=10, alpha=0.45, color=ACCENT, label="Not at risk")
    ax.scatter(frame.loc[risk, "PreviousGrade"], frame.loc[risk, config.TARGET_COL], s=12, alpha=0.7, color=ALERT, label="At risk")
    ax.axhline(config.RISK_CUTOFF, color=MUTED, lw=1, ls="--")
    ax.set_xlabel("Previous grade"); ax.set_ylabel("Final grade")
    ax.set_title("Previous grade against final grade"); ax.legend(frameon=False)
    save(fig, "eda_previous_vs_final.png")


def fig_engagement_risk(frame):
    bins = pd.qcut(frame["EngagementScore"], 5, labels=["Lowest", "Low", "Middle", "High", "Highest"])
    rate = frame.groupby(bins, observed=True)["AtRisk"].mean() * 100
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(rate.index.astype(str), rate.values, color=ACCENT)
    for i, v in enumerate(rate.values):
        ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xlabel("Engagement score quintile"); ax.set_ylabel("At-risk rate (%)")
    ax.set_title("Risk rate by engagement")
    save(fig, "eda_engagement_vs_risk.png")


def fig_categorical_risk(frame):
    cols = ["SubjectStream", "ParentalSupport", "FamilyIncomeLevel", "InternetAccess", "Gender", "ClassSection"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharey=True)
    overall = frame["AtRisk"].mean() * 100
    for ax, col in zip(axes.ravel(), cols):
        rate = frame.groupby(frame[col].astype(str))["AtRisk"].mean() * 100
        ax.bar(rate.index, rate.values, color=ACCENT)
        ax.axhline(overall, color=ALERT, lw=1, ls="--")
        ax.set_title(col)
    axes[0, 0].set_ylabel("At-risk rate (%)"); axes[1, 0].set_ylabel("At-risk rate (%)")
    fig.suptitle("At-risk rate by group (dashed line is the overall rate)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "eda_categorical_risk.png")


def run_eda(raw_df, report):
    style()
    frame = prepared_frame(raw_df)
    fig_target(raw_df); fig_missing(report); fig_distributions(frame); fig_outliers(raw_df)
    fig_correlation(frame); fig_prev_vs_final(frame); fig_engagement_risk(frame)
    fig_categorical_risk(frame)
    return frame
