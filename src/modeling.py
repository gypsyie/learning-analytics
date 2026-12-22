"""Model training, selection, evaluation, and saving.

Workflow implemented here (mirrors the stages in the proposal):
  hold-out split -> feature set comparison -> grid search with 5-fold stratified
  cross-validation for six classifiers -> model selection by CV ROC-AUC ->
  decision threshold tuned on out-of-fold predictions (favouring recall) ->
  one-time evaluation on the untouched test set -> permutation importance ->
  refit on all data for deployment.
"""
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, fbeta_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config
from .data import make_target
from .features import FEATURE_SETS, FeatureBuilder

RS = config.RANDOM_STATE


# --------------------------------------------------------------------------
# Pipelines
# --------------------------------------------------------------------------
def make_pipeline(estimator, numeric, categorical):
    transformers = [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                      ("scale", StandardScaler())]), list(numeric))]
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), list(categorical)))
    return Pipeline([("features", FeatureBuilder()),
                     ("prep", ColumnTransformer(transformers)),
                     ("model", estimator)])


def classifier_specs(quick=False):
    trees = 120 if quick else 300
    return {
        "Baseline (prior)": (DummyClassifier(strategy="prior"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {"model__C": [0.01, 0.1, 1, 10]}),
        "K-Nearest Neighbours": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [15, 35] if quick else [15, 25, 35, 51],
             "model__weights": ["uniform", "distance"]}),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RS),
            {"model__max_depth": [3, 4] if quick else [3, 4, 5],
             "model__min_samples_leaf": [20, 40] if quick else [10, 20, 40]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=trees, class_weight="balanced_subsample",
                                   random_state=RS),
            {"model__max_depth": [4, 6] if quick else [4, 6, 8],
             "model__min_samples_leaf": [10, 20] if quick else [5, 10, 20]}),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RS),
            {"model__n_estimators": [100] if quick else [100, 200],
             "model__learning_rate": [0.03, 0.1],
             "model__max_depth": [2, 3], "model__subsample": [0.8]}),
    }


def regressor_specs(quick=False):
    trees = 120 if quick else 300
    return {
        "Baseline (mean)": (DummyRegressor(strategy="mean"), {}),
        "Ridge Regression": (Ridge(), {"model__alpha": [0.1, 1, 10, 100]}),
        "K-Nearest Neighbours": (
            KNeighborsRegressor(),
            {"model__n_neighbors": [15, 35] if quick else [15, 25, 35, 51],
             "model__weights": ["uniform", "distance"]}),
        "Random Forest": (
            RandomForestRegressor(n_estimators=trees, random_state=RS),
            {"model__max_depth": [4, 6] if quick else [4, 6, 8],
             "model__min_samples_leaf": [10, 20] if quick else [5, 10, 20]}),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RS),
            {"model__n_estimators": [100] if quick else [100, 200],
             "model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3],
             "model__subsample": [0.8]}),
    }


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def classification_metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": fbeta_score(y_true, pred, beta=1, zero_division=0),
        "f2": fbeta_score(y_true, pred, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def regression_metrics(y_true, pred):
    return {"mae": mean_absolute_error(y_true, pred),
            "rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
            "r2": r2_score(y_true, pred)}


def stratified_cv():
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=RS)


# --------------------------------------------------------------------------
# Stage: feature set comparison
# --------------------------------------------------------------------------
def compare_feature_sets(X_train, y_train, quick=False):
    """Cross-validated ROC-AUC of three fixed models on each feature set."""
    trees = 120 if quick else 250
    probes = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1),
        "Random Forest": RandomForestClassifier(n_estimators=trees, max_depth=6, min_samples_leaf=10,
                                                class_weight="balanced_subsample", random_state=RS),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                                                        max_depth=2, subsample=0.8, random_state=RS),
    }
    rows = []
    for fs_name, fs in FEATURE_SETS.items():
        for model_name, est in probes.items():
            pipe = make_pipeline(clone(est), fs["numeric"], fs["categorical"])
            scores = cross_val_score(pipe, X_train, y_train, cv=stratified_cv(), scoring="roc_auc")
            rows.append({"feature_set": fs_name, "model": model_name,
                         "n_features": len(fs["numeric"]) + len(fs["categorical"]),
                         "cv_roc_auc_mean": scores.mean(), "cv_roc_auc_std": scores.std()})
    table = pd.DataFrame(rows)
    best_by_set = table.groupby("feature_set")["cv_roc_auc_mean"].max()
    sizes = table.groupby("feature_set")["n_features"].first()
    # Prefer the smallest feature set within 0.005 AUC of the best one.
    eligible = best_by_set[best_by_set >= best_by_set.max() - 0.005].index
    chosen = min(eligible, key=lambda name: sizes[name])
    return table, chosen


# --------------------------------------------------------------------------
# Stage: classifiers
# --------------------------------------------------------------------------
def fit_classifiers(X_train, y_train, X_test, y_test, fs, quick=False, log=print):
    rows, fitted, oof, test_proba = [], {}, {}, {}
    for name, (est, grid) in classifier_specs(quick).items():
        start = time.time()
        pipe = make_pipeline(est, fs["numeric"], fs["categorical"])
        search = GridSearchCV(pipe, grid or {}, scoring="roc_auc", cv=stratified_cv(),
                              n_jobs=1, refit=True)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        oof_p = cross_val_predict(clone(best), X_train, y_train, cv=stratified_cv(),
                                  method="predict_proba")[:, 1]
        test_p = best.predict_proba(X_test)[:, 1]
        cv_m = classification_metrics(y_train, oof_p, 0.5)
        te_m = classification_metrics(y_test, test_p, 0.5)
        rows.append({
            "model": name,
            "best_params": json.dumps({k.replace("model__", ""): v
                                       for k, v in search.best_params_.items()}),
            "cv_roc_auc": search.best_score_,
            "cv_precision": cv_m["precision"], "cv_recall": cv_m["recall"], "cv_f1": cv_m["f1"],
            "test_roc_auc": te_m["roc_auc"], "test_pr_auc": te_m["pr_auc"],
            "test_precision": te_m["precision"], "test_recall": te_m["recall"],
            "test_f1": te_m["f1"], "test_accuracy": te_m["accuracy"],
            "fit_seconds": round(time.time() - start, 1),
        })
        fitted[name], oof[name], test_proba[name] = best, oof_p, test_p
        log(f"  {name:22s} cv_auc={search.best_score_:.3f}  test_auc={te_m['roc_auc']:.3f}")
    table = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
    return table, fitted, oof, test_proba


def tune_threshold(y_true, proba):
    """Pick the decision threshold that maximises F2 (recall counts double)."""
    grid = np.round(np.linspace(0.05, 0.95, 91), 3)
    rows = []
    for t in grid:
        pred = (proba >= t).astype(int)
        rows.append({"threshold": t,
                     "precision": precision_score(y_true, pred, zero_division=0),
                     "recall": recall_score(y_true, pred, zero_division=0),
                     "f1": fbeta_score(y_true, pred, beta=1, zero_division=0),
                     "f2": fbeta_score(y_true, pred, beta=2, zero_division=0)})
    curve = pd.DataFrame(rows)
    return float(curve.loc[curve["f2"].idxmax(), "threshold"]), curve


def high_risk_threshold(curve, threshold, target_precision=0.5):
    """Lowest threshold above the flagging threshold where out-of-fold precision reaches the target."""
    eligible = curve[(curve["threshold"] > threshold) & (curve["precision"] >= target_precision)]
    if len(eligible):
        return float(eligible["threshold"].min())
    return float(min(0.95, threshold + 0.2))


def importance_table(fitted_pipe, X_test, y_test, fs, repeats=30):
    """Permutation importance on engineered features, measured on the test set."""
    used = list(fs["numeric"]) + list(fs["categorical"])
    built = fitted_pipe.named_steps["features"].transform(X_test)[used]
    inner = Pipeline(fitted_pipe.steps[1:])
    result = permutation_importance(inner, built, y_test, scoring="roc_auc",
                                    n_repeats=repeats, random_state=RS, n_jobs=1)
    table = pd.DataFrame({"feature": used, "importance_mean": result.importances_mean,
                          "importance_std": result.importances_std})
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# Stage: regression (predicted final grade)
# --------------------------------------------------------------------------
def fit_regressors(X_train, g_train, X_test, g_test, fs, quick=False, log=print):
    rows, fitted, preds = [], {}, {}
    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=RS)
    for name, (est, grid) in regressor_specs(quick).items():
        pipe = make_pipeline(est, fs["numeric"], fs["categorical"])
        search = GridSearchCV(pipe, grid or {}, scoring="neg_mean_absolute_error", cv=cv,
                              n_jobs=1, refit=True)
        search.fit(X_train, g_train)
        best = search.best_estimator_
        test_pred = best.predict(X_test)
        m = regression_metrics(g_test, test_pred)
        rows.append({"model": name,
                     "best_params": json.dumps({k.replace("model__", ""): v
                                                for k, v in search.best_params_.items()}),
                     "cv_mae": -search.best_score_, "test_mae": m["mae"],
                     "test_rmse": m["rmse"], "test_r2": m["r2"]})
        fitted[name], preds[name] = best, test_pred
        log(f"  {name:22s} cv_mae={-search.best_score_:.2f}  test_mae={m['mae']:.2f}  r2={m['r2']:.3f}")
    table = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    return table, fitted, preds


# --------------------------------------------------------------------------
# Input specification for the web form
# --------------------------------------------------------------------------
UI_FIELD_FOR = {"AttendanceAvg": ["AttendanceRate"], "StudyHoursAvg": ["StudyHoursPerWeek"],
                "EngagementScore": ["AttendanceRate", "StudyHoursPerWeek", "AssignmentsCompleted"]}
UI_LIMITS = {"PreviousGrade": (0.0, 100.0, 1.0), "AttendanceRate": (0.0, 100.0, 1.0),
             "StudyHoursPerWeek": (0.0, 60.0, 0.5), "AssignmentsCompleted": (0.0, 25.0, 1.0),
             "DisciplinaryActions": (0.0, 10.0, 1.0), "SleepHours": (0.0, 14.0, 0.5),
             "CommuteTimeMinutes": (0.0, 180.0, 5.0), "ExtracurricularActivities": (0.0, 8.0, 1.0),
             "Age": (13.0, 19.0, 1.0)}
UI_LABELS = {"PreviousGrade": "Previous grade", "AttendanceRate": "Attendance rate (%)",
             "StudyHoursPerWeek": "Study hours per week", "AssignmentsCompleted": "Assignments completed",
             "DisciplinaryActions": "Disciplinary actions", "SleepHours": "Sleep (hours per night)",
             "CommuteTimeMinutes": "Commute (minutes)", "ExtracurricularActivities": "Extracurricular activities",
             "Age": "Age"}


def input_specs(raw_df, fs):
    """Describe the form fields the app needs for this feature set."""
    numeric_fields = []
    for col in fs["numeric"]:
        for raw in UI_FIELD_FOR.get(col, [col]):
            if raw not in numeric_fields:
                numeric_fields.append(raw)
    specs = []
    for raw in numeric_fields:
        lo, hi, step = UI_LIMITS[raw]
        specs.append({"column": raw, "kind": "number", "label": UI_LABELS[raw],
                      "min": lo, "max": hi, "step": step,
                      "default": float(np.clip(raw_df[raw].median(), lo, hi))})
    for raw in fs["categorical"]:
        options = sorted(raw_df[raw].dropna().astype(str).unique().tolist())
        mode = raw_df[raw].astype(str).mode().iloc[0]
        specs.append({"column": raw, "kind": "choice", "label": raw, "options": options, "default": mode})
    return specs


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def deployment_bundle(raw_df, quick=False, log=print):
    """Train everything and return (bundle, tables, context) without writing figures.

    Used by train.py (full run) and by the app as a fallback when the saved
    model cannot be loaded (for example after a scikit-learn upgrade).
    """
    y = make_target(raw_df)
    grade = raw_df[config.TARGET_COL]
    X = raw_df.drop(columns=[config.TARGET_COL])
    X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
        X, y, grade, test_size=config.TEST_SIZE, stratify=y, random_state=RS)

    log("Stage: feature set comparison")
    fs_table, fs_name = compare_feature_sets(X_train, y_train, quick=quick)
    fs = FEATURE_SETS[fs_name]
    log(f"  chosen feature set: {fs_name}")

    log("Stage: classifiers (grid search, 5-fold stratified CV)")
    clf_table, fitted, oof, test_proba = fit_classifiers(X_train, y_train, X_test, y_test, fs, quick, log)
    best_name = clf_table.loc[0, "model"]
    threshold, curve = tune_threshold(y_train, oof[best_name])
    high_threshold = high_risk_threshold(curve, threshold)
    test_default = classification_metrics(y_test, test_proba[best_name], 0.5)
    test_tuned = classification_metrics(y_test, test_proba[best_name], threshold)
    log(f"  selected: {best_name}, flag threshold {threshold:.2f}, high risk threshold {high_threshold:.2f}")

    log("Stage: regression (predicted final grade)")
    reg_table, reg_fitted, reg_preds = fit_regressors(X_train, g_train, X_test, g_test, fs, quick, log)
    reg_best = reg_table.loc[0, "model"]

    log("Stage: refit selected models on all data for deployment")
    clf_final = clone(fitted[best_name]).fit(X, y)
    reg_final = clone(reg_fitted[reg_best]).fit(X, grade)

    probe = X.sample(8, random_state=RS)
    importance = importance_table(fitted[best_name], X_test, y_test, fs,
                                  repeats=10 if quick else 30)

    bundle = {
        "classifier": clf_final, "regressor": reg_final, "threshold": threshold,
        "high_threshold": high_threshold,
        "classifier_name": best_name, "regressor_name": reg_best,
        "feature_set": fs_name, "numeric": fs["numeric"], "categorical": fs["categorical"],
        "input_specs": input_specs(raw_df, fs),
        "risk_cutoff": config.RISK_CUTOFF,
        # Reference predictions. The app compares against them when loading the saved model, so a
        # model file that behaves differently after a library upgrade is detected and rebuilt.
        "probe": {"X": probe,
                  "proba": clf_final.predict_proba(probe)[:, 1],
                  "grade": reg_final.predict(probe)},
        "versions": {"scikit-learn": sklearn.__version__, "python": platform.python_version()},
    }
    tables = {
        "feature_sets": fs_table, "classifiers": clf_table, "regressors": reg_table,
        "threshold_curve": curve, "importance": importance,
        "test_default": test_default, "test_tuned": test_tuned,
    }
    context = {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
               "g_test": g_test, "fitted": fitted, "oof": oof, "test_proba": test_proba,
               "reg_preds": reg_preds, "reg_fitted": reg_fitted, "best_name": best_name,
               "reg_best": reg_best, "fs": fs}
    return bundle, tables, context


def save_bundle(bundle, tables, n_rows):
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, config.MODEL_PATH, compress=3)
    card = {
        "classifier": bundle["classifier_name"], "regressor": bundle["regressor_name"],
        "feature_set": bundle["feature_set"], "numeric_features": bundle["numeric"],
        "categorical_features": bundle["categorical"], "decision_threshold": bundle["threshold"],
        "high_risk_threshold": bundle["high_threshold"],
        "risk_cutoff_final_grade": bundle["risk_cutoff"], "training_rows": int(n_rows),
        "test_metrics_default_threshold": tables["test_default"],
        "test_metrics_tuned_threshold": tables["test_tuned"],
        "versions": bundle["versions"],
        "intended_use": "Advisory early warning for instructors. Not for automated decisions about students.",
    }
    with open(config.MODEL_CARD_PATH, "w") as fh:
        json.dump(card, fh, indent=2, default=float)
