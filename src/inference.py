"""Loading the saved model and scoring students. No Streamlit code in here."""
import warnings

import joblib
import numpy as np
import pandas as pd

from . import config, data, modeling

ADVICE = {
    "PreviousGrade": ("Strengthen the basics", "Revisit the foundations of the weakest subjects first",
                      "How do I plan my study week?"),
    "AttendanceRate": ("Improve attendance", "Aim for at least 85 percent and catch up on missed lessons within 48 hours",
                       "What is the attendance requirement?"),
    "StudyHoursPerWeek": ("Add structured study time", "Build a weekly planner with fixed study blocks",
                          "How does the Pomodoro technique work?"),
    "AssignmentsCompleted": ("Finish more assignments", "Break each assignment into small steps and set early deadlines",
                             "What is the penalty for handing in work late?"),
    "DisciplinaryActions": ("Talk to the class advisor", "Agree on one small behaviour goal for the next fortnight",
                            "What academic support services are available?"),
    "SleepHours": ("Protect sleep", "Fixed bedtime and screens off 30 to 60 minutes before sleep",
                   "How much sleep do teenagers need?"),
    "CommuteTimeMinutes": ("Use travel time", "Use the commute for flashcards or recorded lessons",
                           "How can I use commute time for studying?"),
    "ExtracurricularActivities": ("Balance activities", "Keep a fixed study schedule around clubs and sports",
                                  "How should I balance activities and study?"),
}


def tier_for(probability, bundle):
    """High: at least half of such students were truly at risk in cross-validation.
    Moderate: above the recall-favouring flag threshold. Low: below it."""
    if probability >= bundle["high_threshold"]:
        return "High"
    if probability >= bundle["threshold"]:
        return "Moderate"
    return "Low"


def _probe_frame(bundle):
    row = {s["column"]: s["default"] for s in bundle["input_specs"]}
    return pd.DataFrame([row])


def _matches_reference(bundle):
    """True when the loaded model reproduces the predictions recorded at training time."""
    probe = bundle["probe"]
    proba = bundle["classifier"].predict_proba(probe["X"])[:, 1]
    grade = bundle["regressor"].predict(probe["X"])
    return bool(np.allclose(proba, probe["proba"], atol=1e-6) and np.allclose(grade, probe["grade"], atol=1e-4))


def load_bundle():
    """Return (bundle, message). Retrains quickly if the saved model cannot be used."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bundle = joblib.load(config.MODEL_PATH)
            if not _matches_reference(bundle):
                raise ValueError("saved model gives different predictions in this environment")
        return bundle, None
    except Exception as err:  # missing file, or a different scikit-learn version
        raw = data.load_raw()
        bundle, tables, _ = modeling.deployment_bundle(raw, quick=True, log=lambda m: None)
        try:
            modeling.save_bundle(bundle, tables, len(raw))
        except OSError:
            pass
        return bundle, ("The saved model could not be reused on this machine "
                        f"({type(err).__name__}), so it was retrained automatically. "
                        "Run python train.py to regenerate the full set of outputs.")


def score(bundle, df):
    """Risk probability, tier and predicted grade for every row of df."""
    X = df.drop(columns=[config.TARGET_COL], errors="ignore")
    proba = bundle["classifier"].predict_proba(X)[:, 1]
    grade = np.clip(bundle["regressor"].predict(X), 0, 100)
    return pd.DataFrame({
        "RiskProbability": proba,
        "RiskTier": [tier_for(p, bundle) for p in proba],
        "PredictedGrade": grade,
    }, index=df.index)


def drivers(bundle, row):
    """Which inputs push this student's risk up or down relative to a typical student.

    Each input is replaced in turn by the cohort typical value. The change in
    probability is the contribution of that input (positive means it raises risk)."""
    base = float(bundle["classifier"].predict_proba(row)[0, 1])
    rows = []
    for spec in bundle["input_specs"]:
        altered = row.copy()
        altered[spec["column"]] = spec["default"]
        p_ref = float(bundle["classifier"].predict_proba(altered)[0, 1])
        rows.append({"column": spec["column"], "label": spec["label"],
                     "value": row[spec["column"]].iloc[0], "typical": spec["default"],
                     "effect": base - p_ref})
    return base, pd.DataFrame(rows).sort_values("effect", ascending=False).reset_index(drop=True)


def advice_for(driver_table, limit=3):
    items = []
    for _, r in driver_table.iterrows():
        if r["effect"] > 0.01 and r["column"] in ADVICE and len(items) < limit:
            title, text, question = ADVICE[r["column"]]
            items.append({"title": title, "text": text, "question": question})
    return items
