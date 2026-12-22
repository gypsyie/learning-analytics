"""Loading, validation, and the data quality report."""
import pandas as pd

from . import config
from .features import LIMITS, RAW_CATEGORICAL, RAW_NUMERIC


def load_raw(path=None):
    return pd.read_csv(path or config.DATA_PATH)


def make_target(df, cutoff=None):
    """1 = at risk (final grade below the cutoff), 0 = not at risk."""
    cutoff = config.RISK_CUTOFF if cutoff is None else cutoff
    return (df[config.TARGET_COL] < cutoff).astype(int)


def missing_requirements(df):
    """Return the requirement names a cohort file does not satisfy."""
    missing = []
    for name, options in config.REQUIRED_ONE_OF.items():
        if not any(col in df.columns for col in options):
            missing.append(f"{name} (one of: {', '.join(options)})")
    return missing


def iqr_outliers(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((s < lo) | (s > hi)).sum()), float(lo), float(hi)


def quality_report(df):
    """Missing values, IQR outliers, impossible values, duplicates."""
    rows = []
    for col in RAW_NUMERIC + RAW_CATEGORICAL + [config.TARGET_COL]:
        if col not in df.columns:
            continue
        missing = int(df[col].isna().sum())
        row = {"column": col, "missing": missing,
               "missing_pct": round(100 * missing / len(df), 2)}
        if col in RAW_NUMERIC or col == config.TARGET_COL:
            n_out, lo, hi = iqr_outliers(df[col])
            row.update({"iqr_outliers": n_out, "iqr_low": round(lo, 2), "iqr_high": round(hi, 2)})
            if col in LIMITS:
                lo_lim, hi_lim = LIMITS[col]
                bad = pd.to_numeric(df[col], errors="coerce")
                row["impossible_values"] = int(((bad < lo_lim) | (bad > hi_lim)).sum())
        rows.append(row)
    report = pd.DataFrame(rows)
    for col in ["iqr_outliers", "impossible_values"]:
        if col in report:
            report[col] = report[col].fillna(0).astype(int)
    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_student_ids": int(df["StudentID"].duplicated().sum()) if "StudentID" in df else 0,
    }
    return report, summary
