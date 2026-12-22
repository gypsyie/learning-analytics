"""Cleaning and feature engineering, written as a scikit-learn transformer.

Doing this inside a transformer means the cleaning rules and the statistics
they learn (for example the mean used by the engagement score) come only from
the training folds. That prevents data leakage during cross-validation and
gives the web app exactly the same behaviour as the training script.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_NUMERIC = [
    "PreviousGrade", "AttendanceRate", "Attendance (%)",
    "StudyHoursPerWeek", "Study Hours", "AssignmentsCompleted",
    "SleepHours", "CommuteTimeMinutes", "DisciplinaryActions",
    "ExtracurricularActivities", "Age",
]
RAW_CATEGORICAL = [
    "Gender", "ClassSection", "SubjectStream", "ParentalSupport",
    "InternetAccess", "FamilyIncomeLevel", "Online Classes Taken",
]
ENGINEERED = ["AttendanceAvg", "StudyHoursAvg", "EngagementScore"]

# Physically possible ranges. Values outside are treated as entry errors and
# clipped (the dataset contains attendance above 100 and negative study hours).
LIMITS = {
    "PreviousGrade": (0, 100),
    "AttendanceRate": (0, 100),
    "Attendance (%)": (0, 100),
    "StudyHoursPerWeek": (0, 100),
    "Study Hours": (0, 100),
    "SleepHours": (0, 24),
}

ENGAGEMENT_PARTS = ["AttendanceAvg", "StudyHoursAvg", "AssignmentsCompleted"]

# Feature sets compared during training.
FEATURE_SETS = {
    "core": {
        "numeric": ["PreviousGrade", "AttendanceAvg", "StudyHoursAvg",
                    "AssignmentsCompleted", "DisciplinaryActions", "EngagementScore"],
        "categorical": [],
    },
    "extended_numeric": {
        "numeric": ["PreviousGrade", "AttendanceAvg", "StudyHoursAvg",
                    "AssignmentsCompleted", "DisciplinaryActions", "EngagementScore",
                    "SleepHours", "CommuteTimeMinutes", "ExtracurricularActivities", "Age"],
        "categorical": [],
    },
    "all_features": {
        "numeric": ["PreviousGrade", "AttendanceAvg", "StudyHoursAvg",
                    "AssignmentsCompleted", "DisciplinaryActions", "EngagementScore",
                    "SleepHours", "CommuteTimeMinutes", "ExtracurricularActivities", "Age"],
        "categorical": ["Gender", "ClassSection", "SubjectStream", "ParentalSupport",
                        "InternetAccess", "FamilyIncomeLevel", "Online Classes Taken"],
    },
}

_YES_NO = {"true": "Yes", "false": "No", "1": "Yes", "0": "No", "yes": "Yes", "no": "No"}


def _clean_category(value):
    """Keep missing values as NaN and normalise yes/no style values."""
    if isinstance(value, float) and np.isnan(value):
        return np.nan
    text = str(value).strip()
    return _YES_NO.get(text.lower(), text)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Clip impossible values, merge duplicate measurements, add engagement score."""

    def fit(self, X, y=None):
        built = self._build(X)
        self.engagement_stats_ = {}
        for col in ENGAGEMENT_PARTS:
            mean = float(built[col].mean())
            std = float(built[col].std())
            self.engagement_stats_[col] = (
                0.0 if np.isnan(mean) else mean,
                1.0 if (np.isnan(std) or std == 0) else std,
            )
        return self

    def transform(self, X):
        built = self._build(X)
        z = []
        for col in ENGAGEMENT_PARTS:
            mean, std = self.engagement_stats_[col]
            z.append((built[col] - mean) / std)
        # Mean of the available z-scores, so one missing part does not
        # make the whole score missing.
        built["EngagementScore"] = pd.concat(z, axis=1).mean(axis=1)
        return built

    def _build(self, X):
        df = pd.DataFrame(X).copy()
        for col in RAW_NUMERIC:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col, (lo, hi) in LIMITS.items():
            df[col] = df[col].clip(lo, hi)
        for col in RAW_CATEGORICAL:
            if col not in df.columns:
                df[col] = np.nan
            values = df[col].astype(object)
            values = values.where(values.notna(), np.nan)
            df[col] = values.map(_clean_category)
        # Two recorded measurements of the same thing: average the ones present.
        df["AttendanceAvg"] = df[["AttendanceRate", "Attendance (%)"]].mean(axis=1)
        df["StudyHoursAvg"] = df[["StudyHoursPerWeek", "Study Hours"]].mean(axis=1)
        return df
