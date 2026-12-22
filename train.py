"""Run the full data science workflow and write every output.

    python train.py            full run (about one to two minutes)
    python train.py --quick    smaller grids, for a fast check

Outputs: models/risk_model.joblib, models/model_card.json, outputs/*.csv,
outputs/*.json, outputs/figures/*.png and outputs/WORKFLOW_REPORT.md
"""
import argparse
import time

import pandas as pd

from src import config, data, eda, modeling, rag_eval, reporting


def log(message=""):
    print(message, flush=True)


def sensitivity_to_cutoff(raw_df, fs):
    """Does the conclusion depend on where the at-risk line is drawn?"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_validate
    rows = []
    X = raw_df.drop(columns=[config.TARGET_COL])
    for cutoff in [55, 60, 65]:
        y = data.make_target(raw_df, cutoff)
        pipe = modeling.make_pipeline(LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1),
                                      fs["numeric"], fs["categorical"])
        res = cross_validate(pipe, X, y, cv=modeling.stratified_cv(), scoring=["roc_auc", "f1", "recall"])
        rows.append({"risk_cutoff": cutoff, "at_risk_share": y.mean(),
                     "cv_roc_auc": res["test_roc_auc"].mean(), "cv_f1": res["test_f1"].mean(),
                     "cv_recall": res["test_recall"].mean()})
    return pd.DataFrame(rows)


def classification_text(ctx, bundle):
    from sklearn.metrics import classification_report
    proba = ctx["test_proba"][ctx["best_name"]]
    pred = (proba >= bundle["threshold"]).astype(int)
    head = (f"Model: {ctx['best_name']}\nDecision threshold: {bundle['threshold']:.2f}\n"
            f"Test rows: {len(ctx['y_test'])}\n\n")
    return head + classification_report(ctx["y_test"], pred, target_names=["not at risk", "at risk"], digits=3)


def rag_markdown(s):
    return "\n".join([
        f"- Documents: {s['documents']}, passages indexed: {s['chunks']}",
        f"- In-domain test questions: {s['in_domain_queries']}. Correct document ranked first: {s['hit_at_1']:.1%}, within top 3: {s['hit_at_3']:.1%}, mean reciprocal rank: {s['mrr']:.3f}",
        f"- Questions answered with high confidence: {s['in_domain_high_confidence']:.1%}",
        f"- Out-of-domain questions: {s['out_of_domain_queries']}. Refused outright: {s['out_of_domain_refused']:.1%}, answered with a low confidence warning: {s['out_of_domain_flagged_low_confidence']:.1%}, answered with high confidence: {s['out_of_domain_wrongly_confident']:.1%}",
        "- Extractive answers contain only sentences copied from the materials, so they cannot contain invented facts.",
        "- The confidence rules were tuned while looking at this same small question set, so treat these figures as optimistic.",
    ])


def main(quick=False):
    start = time.time()
    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    log("Stage 1: load and inspect data")
    raw = data.load_raw()
    quality, summary = data.quality_report(raw)
    quality.to_csv(config.OUTPUTS_DIR / "data_quality_report.csv", index=False)
    raw.describe().T.round(3).to_csv(config.OUTPUTS_DIR / "summary_statistics.csv")
    log(f"  {summary['rows']} rows, {summary['columns']} columns, "
        f"{int(quality['missing'].sum())} missing cells, "
        f"{int(quality['impossible_values'].sum())} impossible values")

    log("Stage 2: exploratory analysis")
    frame = eda.run_eda(raw, quality)
    tests = eda.statistical_tests(frame)
    tests.to_csv(config.OUTPUTS_DIR / "statistical_tests.csv", index=False)
    eda.correlation_table(frame).to_csv(config.OUTPUTS_DIR / "correlations_spearman.csv")

    log("Stage 3 to 6: features, training, selection, evaluation")
    bundle, tables, ctx = modeling.deployment_bundle(raw, quick=quick, log=log)

    reporting.fig_feature_sets(tables["feature_sets"])
    reporting.fig_model_comparison(tables["classifiers"])
    reporting.fig_roc(ctx["test_proba"], ctx["y_test"], tables["classifiers"])
    reporting.fig_confusion(ctx["y_test"], ctx["test_proba"][ctx["best_name"]], bundle["threshold"], ctx["best_name"])
    reporting.fig_threshold(tables["threshold_curve"], bundle["threshold"])
    reporting.fig_importance(tables["importance"])
    reporting.fig_regression(ctx["g_test"], ctx["reg_preds"][ctx["reg_best"]], ctx["reg_best"])

    tables["feature_sets"].to_csv(config.OUTPUTS_DIR / "feature_set_comparison.csv", index=False)
    tables["classifiers"].to_csv(config.OUTPUTS_DIR / "classifier_comparison.csv", index=False)
    tables["regressors"].to_csv(config.OUTPUTS_DIR / "regressor_comparison.csv", index=False)
    tables["threshold_curve"].to_csv(config.OUTPUTS_DIR / "threshold_curve.csv", index=False)
    tables["importance"].to_csv(config.OUTPUTS_DIR / "permutation_importance.csv", index=False)
    pd.DataFrame([{"setting": "threshold 0.50", **tables["test_default"]},
                  {"setting": "tuned threshold", **tables["test_tuned"]}]
                 ).to_csv(config.OUTPUTS_DIR / "test_metrics_selected_model.csv", index=False)
    (config.OUTPUTS_DIR / "classification_report.txt").write_text(classification_text(ctx, bundle))
    sens = sensitivity_to_cutoff(raw, ctx["fs"])
    sens.to_csv(config.OUTPUTS_DIR / "risk_cutoff_sensitivity.csv", index=False)

    log("Stage 7: retrieval evaluation and saving")
    rag_summary, detail, ood = rag_eval.evaluate()
    rag_eval.save(rag_summary, detail, ood)
    modeling.save_bundle(bundle, tables, len(raw))
    reporting.write_report(config.OUTPUTS_DIR / "WORKFLOW_REPORT.md", summary, quality,
                           tables["feature_sets"], bundle["feature_set"], tables["classifiers"],
                           tables["regressors"], tables["test_tuned"], tables["test_default"],
                           bundle["threshold"], tables["importance"], sens, tests,
                           rag_markdown(rag_summary))
    log(f"Done in {time.time() - start:.0f} seconds. See outputs/WORKFLOW_REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="smaller grids for a fast run")
    main(parser.parse_args().quick)
