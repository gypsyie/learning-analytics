"""Learning Analytics and Study Assistant. Run with:  streamlit run app.py"""
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

from src import config, data, inference, llm, plan, rag, ui

st.set_page_config(page_title="Learning Analytics", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

PAGES = ["Cohort overview", "Risk analysis", "Model report", "Study assistant"]


@st.cache_resource(show_spinner="Loading models")
def get_bundle():
    return inference.load_bundle()


@st.cache_data(show_spinner=False)
def get_raw():
    return data.load_raw()


@st.cache_resource(show_spinner="Indexing course materials")
def build_index(extra_files):
    chunks = rag.load_knowledge_base(config.KB_DIR)
    chunks += rag.build_chunks(list(extra_files))
    return rag.HybridIndex(chunks)


def get_index():
    extra = tuple(sorted((st.session_state.get("extra_docs") or {}).items()))
    return build_index(extra)


def get_api_key():
    if st.session_state.get("gemini_key"):
        return st.session_state["gemini_key"].strip()
    try:
        secret = st.secrets.get("GEMINI_API_KEY")
        if secret:
            return secret
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def get_model():
    return st.session_state.get("gemini_model") or llm.DEFAULT_MODEL


def first_col(df, names):
    return next((c for c in names if c in df.columns), None)


def table_config(frame):
    cfg = {"RiskProbability": st.column_config.ProgressColumn("Risk score", min_value=0.0, max_value=1.0, format="%.2f"),
           "PredictedGrade": st.column_config.NumberColumn("Predicted grade", format="%.1f"),
           "RiskTier": "Tier"}
    for col in ["PreviousGrade", "AttendanceRate", "Attendance (%)", "StudyHoursPerWeek", "Study Hours", "SleepHours"]:
        if col in frame.columns:
            cfg[col] = st.column_config.NumberColumn(col, format="%.1f")
    return cfg


def open_plan_in_assistant(result):
    st.session_state["nav"] = "Study assistant"
    st.session_state["assistant_view"] = "Ask"
    st.session_state["student_context"] = result["context"]
    st.session_state["chat"] = [{"role": "assistant", "content": result["plan"], "sources": result["sources"],
                                 "note": result["note"], "confidence": "high"}]


# ------------------------------- page: overview -----------------------------
def page_overview(bundle):
    ui.page_header("Cohort overview", "Risk scores across a cohort.")
    sources = {"Bundled cohort (1,000 students)": get_raw()}
    if "cohort_df" in st.session_state:
        sources[f"Uploaded: {st.session_state['cohort_name']}"] = st.session_state["cohort_df"]
    choice = st.radio("Data source", list(sources), horizontal=True, label_visibility="collapsed") \
        if len(sources) > 1 else next(iter(sources))
    df = sources[choice].reset_index(drop=True)
    joined = pd.concat([df, inference.score(bundle, df)], axis=1)
    if choice.startswith("Bundled"):
        st.caption("This is the training data, so its risk estimates are optimistic.")

    n = len(joined)
    high = int((joined["RiskTier"] == "High").sum())
    moderate = int((joined["RiskTier"] == "Moderate").sum())
    att_col = first_col(joined, ["AttendanceRate", "Attendance (%)"])
    study_col = first_col(joined, ["StudyHoursPerWeek", "Study Hours"])
    cols = st.columns(4)
    cols[0].metric("Students", f"{n:,}")
    cols[1].metric("High risk", f"{high:,} ({100 * high / n:.0f}%)")
    cols[2].metric("Moderate risk", f"{moderate:,} ({100 * moderate / n:.0f}%)")
    cols[3].metric("Average attendance", f"{joined[att_col].clip(0, 100).mean():.0f}%" if att_col else "n/a")

    ui.section("Risk distribution")
    left, right = st.columns(2)
    with left:
        counts = joined["RiskTier"].value_counts().reindex(config.TIER_ORDER).fillna(0).reset_index()
        counts.columns = ["Tier", "Students"]
        ui.show_chart(alt.Chart(counts).mark_bar(size=48).encode(
            x=alt.X("Tier:N", sort=config.TIER_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Students:Q", title="Students"),
            color=alt.Color("Tier:N", scale=ui.TIER_SCALE, legend=None), tooltip=["Tier", "Students"]))
    with right:
        hist = alt.Chart(joined[["RiskProbability"]]).mark_bar(color=config.ACCENT, opacity=0.85).encode(
            x=alt.X("RiskProbability:Q", bin=alt.Bin(maxbins=24), title="Risk score"),
            y=alt.Y("count()", title="Students"))
        rules = alt.Chart(pd.DataFrame({"t": [bundle["threshold"], bundle["high_threshold"]]})).mark_rule(
            color=config.TIER_COLORS["High"], strokeDash=[5, 4]).encode(x="t:Q")
        ui.show_chart(hist + rules)

    ui.section("Students to prioritise")
    id_col = first_col(joined, ["StudentID"])
    show = [c for c in [id_col, "PreviousGrade", att_col, study_col, "RiskProbability", "RiskTier", "PredictedGrade"] if c]
    top = joined.sort_values("RiskProbability", ascending=False).head(10)[show]
    st.dataframe(top, hide_index=True, column_config=table_config(top))

    groups = [c for c in ["SubjectStream", "ParentalSupport", "FamilyIncomeLevel", "InternetAccess",
                          "Gender", "ClassSection"] if c in joined.columns]
    if groups:
        with st.expander("Compare groups"):
            by = st.selectbox("High risk share by", groups, key="group_by")
            share = (joined.dropna(subset=[by]).groupby(by)["RiskTier"]
                     .apply(lambda s: (s == "High").mean() * 100).reset_index(name="High risk share (%)"))
            overall = (joined["RiskTier"] == "High").mean() * 100
            bars = alt.Chart(share).mark_bar(color=config.ACCENT, size=42).encode(
                x=alt.X(f"{by}:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("High risk share (%):Q"), tooltip=[by, alt.Tooltip("High risk share (%):Q", format=".1f")])
            line = alt.Chart(pd.DataFrame({"y": [overall]})).mark_rule(
                color=config.TIER_COLORS["High"], strokeDash=[5, 4]).encode(y=alt.Y("y:Q", title="High risk share (%)"))
            ui.show_chart(bars + line, height=220)
            st.caption("The dashed line is the overall share.")


# ------------------------------- page: risk analysis ------------------------
def load_cohort_ui():
    left, right = st.columns([3, 2])
    with left:
        uploaded = st.file_uploader("Cohort file (CSV)", type=["csv"],
                                    help="Needs previous grade, an attendance column and a study hours column.")
    with right:
        st.write("")
        st.write("")
        if st.button("Use the sample file"):
            st.session_state["cohort_df"] = pd.read_csv(config.SAMPLE_UPLOAD_PATH)
            st.session_state["cohort_name"] = config.SAMPLE_UPLOAD_PATH.name
        st.download_button("Download the sample file", config.SAMPLE_UPLOAD_PATH.read_bytes(),
                           file_name="sample_cohort.csv", mime="text/csv")
    if uploaded is not None and st.session_state.get("cohort_name") != uploaded.name:
        try:
            df = pd.read_csv(uploaded)
        except Exception as err:
            st.error(f"That file could not be read as a CSV ({err}).")
            return None
        missing = data.missing_requirements(df)
        if missing:
            st.error("The file is missing required information: " + "; ".join(missing) + ".")
            return None
        st.session_state["cohort_df"] = df
        st.session_state["cohort_name"] = uploaded.name
    return st.session_state.get("cohort_df")


def page_cohort_scoring(bundle):
    df = load_cohort_ui()
    if df is None:
        st.caption("Upload a CSV, or use the sample file.")
        return
    used = [s["column"] for s in bundle["input_specs"]]
    absent = [c for c in used if c not in df.columns]
    blanks = int(df[[c for c in used if c in df.columns]].isna().sum().sum())
    st.caption(f"{st.session_state['cohort_name']}: {len(df)} students"
               + (f", {blanks} blank values filled with typical values" if blanks else "") + ".")
    if absent:
        ui.note("Columns missing from the file were filled with typical values: " + ", ".join(absent), warn=True)

    joined = pd.concat([df.reset_index(drop=True), inference.score(bundle, df).reset_index(drop=True)], axis=1)
    cols = st.columns(4)
    cols[0].metric("Students", len(joined))
    for col, tier in zip(cols[1:], config.TIER_ORDER):
        count = int((joined["RiskTier"] == tier).sum())
        col.metric(f"{tier} risk", f"{count} ({100 * count / len(joined):.0f}%)")

    ui.section("Results")
    f1, f2 = st.columns([3, 1])
    tiers = f1.multiselect("Show tiers", config.TIER_ORDER, default=config.TIER_ORDER)
    show_names = f2.toggle("Show names", value=False)
    id_cols = [c for c in ["StudentID", "Name"] if c in joined.columns and (c != "Name" or show_names)]
    table_cols = id_cols + [c for c in used if c in joined.columns] + ["RiskProbability", "RiskTier", "PredictedGrade"]
    view = joined[joined["RiskTier"].isin(tiers)].sort_values("RiskProbability", ascending=False)[table_cols]
    st.dataframe(view, hide_index=True, column_config=table_config(view))
    st.download_button("Download results (CSV)", view.rename(columns={"RiskProbability": "RiskScore"}).to_csv(index=False).encode("utf-8"),
                       file_name="risk_results.csv", mime="text/csv")


def page_single_student(bundle):
    specs = bundle["input_specs"]
    with st.form("single_student"):
        cols = st.columns(3)
        values = {}
        for i, spec in enumerate(specs):
            with cols[i % 3]:
                if spec["kind"] == "number":
                    values[spec["column"]] = st.number_input(
                        spec["label"], min_value=float(spec["min"]), max_value=float(spec["max"]),
                        value=float(spec["default"]), step=float(spec["step"]))
                else:
                    opts = spec["options"]
                    values[spec["column"]] = st.selectbox(spec["label"], opts, index=opts.index(spec["default"]))
        submitted = st.form_submit_button("Assess student", type="primary")
    if submitted:
        st.session_state["single_row"] = values
        st.session_state.pop("plan", None)
    if "single_row" not in st.session_state:
        return
    row = pd.DataFrame([st.session_state["single_row"]])
    result = inference.score(bundle, row).iloc[0]
    _, drivers = inference.drivers(bundle, row)

    ui.section("Assessment")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("<div style='border-top:1px solid #DDE1E6;padding-top:0.7rem;font-size:0.8rem;color:#6B7380;"
                    "margin-bottom:0.45rem'>Risk level</div>" + ui.pill(result["RiskTier"]), unsafe_allow_html=True)
    c2.metric("Risk score", f"{result['RiskProbability']:.2f}")
    c3.metric("Predicted final grade", f"{result['PredictedGrade']:.0f}")

    ui.section("What drives this estimate")
    if drivers["effect"].abs().max() < 0.005:
        st.caption("This student matches the typical student on every input, so no factor stands out.")
    else:
        plot = drivers.assign(Direction=lambda d: d["effect"].apply(lambda e: "Raises risk" if e > 0 else "Lowers risk"))
        bars = alt.Chart(plot[["label", "effect", "Direction"]]).mark_bar().encode(
            y=alt.Y("label:N", sort=alt.EncodingSortField(field="effect", order="descending"), title=None,
                    axis=alt.Axis(labelOverlap=False)),
            x=alt.X("effect:Q", title="Change in risk score", axis=alt.Axis(format="+.2f")),
            color=alt.Color("Direction:N", legend=None, scale=alt.Scale(
                domain=["Raises risk", "Lowers risk"], range=[config.TIER_COLORS["High"], config.TIER_COLORS["Low"]])),
            tooltip=["label", alt.Tooltip("effect:Q", format="+.3f")])
        ui.show_chart(bars, height=max(120, 34 * len(plot)))

    ui.section("Study plan")
    if st.button("Build study plan", type="primary"):
        try:
            with st.spinner("Building the plan from the course materials"):
                st.session_state["plan"] = plan.build_plan(get_index(), result, drivers, get_api_key(), get_model())
        except Exception as err:
            st.error(f"The plan could not be built: {err}")
    built = st.session_state.get("plan")
    if built:
        st.markdown(built["plan"])
        if built["note"]:
            st.caption(built["note"])
        if built["sources"]:
            with st.expander(f"Sources ({len(built['sources'])})"):
                render_sources(built["sources"])
            st.button("Continue in the study assistant", on_click=open_plan_in_assistant, args=(built,))


def page_risk(bundle):
    ui.page_header("Risk analysis", "Score a cohort file, or assess one student.")
    view = st.radio("View", ["Cohort file", "Single student"], horizontal=True, label_visibility="collapsed")
    if view == "Cohort file":
        page_cohort_scoring(bundle)
    else:
        page_single_student(bundle)


# ------------------------------- page: model report -------------------------
def read_csv_out(name):
    path = config.OUTPUTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def image_out(name):
    path = config.FIG_DIR / name
    if path.exists():
        st.image(str(path))


def page_report():
    ui.page_header("Model report", "How the models were built and tested. Every number is written by train.py.")
    if not config.MODEL_CARD_PATH.exists():
        ui.note("No report files were found. Run python train.py in the project folder to create them.", warn=True)
        return
    card = json.loads(config.MODEL_CARD_PATH.read_text())
    tuned = card["test_metrics_tuned_threshold"]
    tabs = st.tabs(["Summary", "Models", "Evaluation", "Data", "Retrieval"])

    with tabs[0]:
        cols = st.columns(4)
        cols[0].metric("Test ROC-AUC", f"{tuned['roc_auc']:.3f}")
        cols[1].metric("Recall", f"{tuned['recall']:.2f}")
        cols[2].metric("Precision", f"{tuned['precision']:.2f}")
        cols[3].metric("F1", f"{tuned['f1']:.2f}")
        st.caption(f"{card['classifier']}, held-out test set, at risk class, threshold {card['decision_threshold']:.2f}.")
        st.markdown(
            f"- **Task.** Predict a final grade below {card['risk_cutoff_final_grade']:.0f}, using information "
            "available before the final exam.\n"
            f"- **Data.** {card['training_rows']:,} students, cleaned and imputed inside each cross-validation fold.\n"
            "- **Models.** Baseline, logistic regression, K-nearest neighbours, decision tree, random forest and "
            "gradient boosting, tuned with 5-fold cross-validation.\n"
            f"- **Tiers.** Moderate from {card['decision_threshold']:.2f}, High from {card['high_risk_threshold']:.2f}.\n"
            f"- **Grade model.** {card['regressor']}.")
        ui.note("The proposal targets 0.85. This dataset does not support it: previous grade carries most of the "
                "signal and no algorithm tried does better.", warn=True)

    with tabs[1]:
        ui.section("Classifiers")
        clf = read_csv_out("classifier_comparison.csv")
        if clf is not None:
            st.dataframe(clf[["model", "cv_roc_auc", "cv_recall", "cv_f1", "test_roc_auc", "test_recall", "test_f1"]],
                         hide_index=True)
        image_out("model_comparison.png")
        ui.section("Feature sets")
        fs = read_csv_out("feature_set_comparison.csv")
        if fs is not None:
            st.dataframe(fs, hide_index=True)
        ui.section("Final grade regression")
        reg = read_csv_out("regressor_comparison.csv")
        if reg is not None:
            st.dataframe(reg, hide_index=True)

    with tabs[2]:
        left, right = st.columns(2)
        with left:
            image_out("confusion_matrix.png")
        with right:
            image_out("roc_curves.png")
        image_out("threshold_tuning.png")
        ui.section("Feature importance")
        left, right = st.columns([3, 2])
        with left:
            image_out("feature_importance.png")
        with right:
            imp = read_csv_out("permutation_importance.csv")
            if imp is not None:
                st.dataframe(imp, hide_index=True)
        report = config.OUTPUTS_DIR / "classification_report.txt"
        if report.exists():
            with st.expander("Classification report"):
                st.code(report.read_text())

    with tabs[3]:
        quality = read_csv_out("data_quality_report.csv")
        if quality is not None:
            ui.section("Data quality")
            st.dataframe(quality, hide_index=True)
        for left_name, right_name in [("eda_target_distribution.png", "eda_previous_vs_final.png"),
                                      ("eda_engagement_vs_risk.png", "eda_missing_values.png")]:
            a, b = st.columns(2)
            with a:
                image_out(left_name)
            with b:
                image_out(right_name)
        image_out("eda_correlation_heatmap.png")
        tests = read_csv_out("statistical_tests.csv")
        if tests is not None:
            with st.expander("Statistical tests"):
                st.dataframe(tests, hide_index=True)

    with tabs[4]:
        summary_path = config.OUTPUTS_DIR / "rag_eval_summary.json"
        if summary_path.exists():
            s = json.loads(summary_path.read_text())
            cols = st.columns(4)
            cols[0].metric("Right document first", f"{s['hit_at_1']:.0%}")
            cols[1].metric("Right document in top 3", f"{s['hit_at_3']:.0%}")
            cols[2].metric("Unanswerable refused", f"{s['out_of_domain_refused']:.0%}")
            cols[3].metric("Wrongly confident", f"{s['out_of_domain_wrongly_confident']:.0%}")
            st.caption(f"{s['in_domain_queries']} answerable and {s['out_of_domain_queries']} unanswerable questions. "
                       "The rules were tuned on the same set, so the figures are optimistic.")
        detail = read_csv_out("rag_eval_queries.csv")
        if detail is not None:
            with st.expander("Question by question"):
                st.dataframe(detail, hide_index=True)


# ------------------------------- page: study assistant ----------------------
def render_sources(sources):
    for i, hit in enumerate(sources, start=1):
        chunk = hit["chunk"]
        page = f", page {chunk.page}" if chunk.page else ""
        st.markdown(
            f"<div class='source'><div class='meta'>[{i}] {chunk.source}{page}, {chunk.section}</div>"
            f"{rag.clean_md(chunk.text)}</div>", unsafe_allow_html=True)


def set_pending(question):
    st.session_state["pending_question"] = question


def assistant_ask(index, api_key, model):
    history = st.session_state.setdefault("chat", [])
    student = st.session_state.get("student_context")
    if student:
        st.caption("Answers take the assessed student into account.")
    if not history:
        examples = ["How do I solve a quadratic equation?", "How does spaced repetition work?",
                    "What is the break even formula?"]
        cols = st.columns(len(examples))
        for col, text in zip(cols, examples):
            col.button(text, key=f"ex_{text}", on_click=set_pending, args=(text,))
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("note"):
                st.caption(msg["note"])
            if msg.get("confidence") == "low":
                st.caption("Low confidence: only part of the question matches the course materials.")
            if msg.get("sources"):
                with st.expander(f"Sources ({len(msg['sources'])})"):
                    render_sources(msg["sources"])
    typed = st.chat_input("Ask a question about the course materials")
    question = typed or st.session_state.pop("pending_question", None)
    if question:
        with st.spinner("Searching the course materials"):
            result = rag.respond(index, question, history, api_key, model, student=student)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": result["answer"], "sources": result["sources"],
                        "note": result["note"], "confidence": result["confidence"]})
        st.rerun()
    if history and st.button("Clear conversation"):
        st.session_state["chat"] = []
        st.session_state.pop("student_context", None)
        st.rerun()


def assistant_quiz(index):
    c1, c2, c3 = st.columns([3, 1, 1])
    topic = c1.text_input("Topic (leave blank for a mixed quiz)", placeholder="for example photosynthesis")
    count = c2.number_input("Questions", min_value=3, max_value=10, value=5)
    c3.write("")
    c3.write("")
    if c3.button("Create quiz", type="primary"):
        for key in [k for k in st.session_state if k.startswith("quiz_q")]:
            del st.session_state[key]
        st.session_state["quiz"] = rag.make_cloze_quiz(index, topic, int(count))
        st.session_state["quiz_checked"] = False
    quiz = st.session_state.get("quiz")
    if quiz is None:
        st.caption("Each question blanks out a key word from the course materials.")
        return
    if not quiz:
        st.warning("No questions could be built for that topic. Try another topic or leave it blank.")
        return
    for i, q in enumerate(quiz):
        st.markdown(f"**{i + 1}.** {q['question']}")
        choice = st.radio(f"Question {i + 1}", q["choices"], index=None, key=f"quiz_q{i}", label_visibility="collapsed")
        if st.session_state.get("quiz_checked"):
            if choice == q["answer"]:
                st.success(f"Correct. Source: {q['source']}")
            else:
                st.error(f"The answer is {q['answer']}. Source: {q['source']}")
    if st.button("Check answers"):
        st.session_state["quiz_checked"] = True
        st.rerun()
    if st.session_state.get("quiz_checked"):
        score = sum(st.session_state.get(f"quiz_q{i}") == q["answer"] for i, q in enumerate(quiz))
        st.metric("Score", f"{score} of {len(quiz)}")


def assistant_library(index):
    ui.section("Answer engine")
    st.caption("Without a key, answers are copied from the retrieved passages. With a Gemini key they are written "
               "fluently but still limited to those passages.")
    st.text_input("Gemini API key", type="password", key="gemini_key")
    c1, c2 = st.columns([3, 1])
    c1.text_input("Model name", value=llm.DEFAULT_MODEL, key="gemini_model")
    c2.write("")
    c2.write("")
    if c2.button("Detect model"):
        try:
            names = llm.list_flash_models(get_api_key())
            if names:
                st.success("Available: " + ", ".join(names[:5]))
            else:
                st.warning("No Flash models were listed for this key.")
        except llm.LLMError as err:
            st.error(str(err))
    ui.section("Documents")
    uploaded = st.file_uploader("Add notes, slides or syllabi (PDF, Markdown or text)",
                                type=["pdf", "md", "txt"], accept_multiple_files=True)
    if uploaded:
        extra = {f.name: f.getvalue() for f in uploaded}
        if extra != st.session_state.get("extra_docs"):
            st.session_state["extra_docs"] = extra
            st.rerun()
    if st.session_state.get("extra_docs") and st.button("Remove added documents"):
        st.session_state.pop("extra_docs")
        st.rerun()
    counts = pd.Series([c.source for c in index.chunks]).value_counts().reset_index()
    counts.columns = ["Document", "Passages"]
    st.dataframe(counts, hide_index=True)


def page_assistant():
    ui.page_header("Study assistant", "Answers from the course materials, with citations.")
    try:
        index = get_index()
    except Exception as err:
        st.error(f"The documents could not be indexed: {err}")
        st.session_state.pop("extra_docs", None)
        return
    api_key = get_api_key()
    model = get_model()
    view = st.radio("Section", ["Ask", "Practice quiz", "Settings"], horizontal=True,
                    label_visibility="collapsed", key="assistant_view")
    mode = f"Gemini ({model})" if api_key else "extracted from the materials"
    st.caption(f"Answers: {mode}. {len(index.chunks)} passages, {len({c.source for c in index.chunks})} documents.")
    if view == "Ask":
        assistant_ask(index, api_key, model)
    elif view == "Practice quiz":
        assistant_quiz(index)
    else:
        assistant_library(index)


# ----------------------------------- shell ----------------------------------
def main():
    bundle, message = get_bundle()
    with st.sidebar:
        st.markdown("<div class='brand'>Learning Analytics</div>"
                    "<div class='brand-sub'>Early warning and study assistant</div>", unsafe_allow_html=True)
        st.write("")
        st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")
        st.markdown(f"<div class='side-note'>Risk model: {bundle['classifier_name']}<br>"
                    f"At risk: final grade below {bundle['risk_cutoff']:.0f}</div>", unsafe_allow_html=True)
    if message:
        ui.note(message, warn=True)
    page = st.session_state.get("nav", PAGES[0])
    if page == "Cohort overview":
        page_overview(bundle)
    elif page == "Risk analysis":
        page_risk(bundle)
    elif page == "Model report":
        page_report()
    else:
        page_assistant()


main()
