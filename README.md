# Intelligent Learning Analytics and Study Assistant

A Streamlit project with two parts built on the same data science workflow.

1. **Risk analytics.** Predicts which students are likely to finish below 60 out of 100, explains why, and predicts the final grade. For instructors and advisors.
2. **Study assistant.** Answers questions from course documents with citations, refuses questions the documents cannot answer, and builds practice quizzes. For students.

It needs only four Python packages and no database, no compiler and no API key. A Gemini key is optional and only makes the assistant's answers more fluent.

## Run it (macOS, VS Code)

1. Unzip the project and open the folder in VS Code (File, Open Folder).
2. Open the terminal in VS Code (Terminal, New Terminal). It opens inside the project folder.
3. Create and activate a virtual environment. Use Python 3.10 to 3.13 (3.12 is ideal).

   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   The prompt should now start with `(.venv)`.
4. Install the four packages.

   ```
   pip install -r requirements.txt
   ```
5. Start the app.

   ```
   python -m streamlit run app.py
   ```

   Your browser opens at http://localhost:8501. Stop it with Ctrl+C in the terminal.

Next time, only repeat step 3's `source .venv/bin/activate` line and step 5.

In VS Code, press Cmd+Shift+P, choose "Python: Select Interpreter" and pick the one inside `.venv` so the editor understands the imports.

### Windows

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` once in that window and activate again.

## Regenerate the models and every report

The project ships with a trained model and all outputs already created. To rebuild them from the data:

```
python train.py
```

This takes about a minute. Use `python train.py --quick` for a faster run with smaller search grids. Everything is written to `models/` and `outputs/`, and the full written account is in `outputs/WORKFLOW_REPORT.md`.

## What is in the app

| Page | What it does |
|---|---|
| Cohort overview | Risk tiers, attendance and study hours, risk by group, and the students to prioritise. Works on the bundled data or an uploaded file. |
| Risk analysis | Score a cohort CSV, or enter one student, see which inputs push the risk up or down, and build a study plan from the course materials for that student. The plan can be continued as a conversation in the study assistant. |
| Model report | Every metric, comparison table and figure produced by `train.py`. |
| Study assistant | Cited question answering, practice quizzes, document upload (PDF, Markdown, text) and the optional Gemini key in Settings. |

Two invented cohort files are included: `data/sample_cohort_upload.csv` (100 students, loads with one click on the Risk analysis page) and `data/demo_cohort_300.csv` (300 students with blanks and impossible values on purpose, for demonstrations). A cohort file only needs previous grade, one attendance column and one study hours column. Any other column that is missing is filled with a typical value.

## Data science workflow

All code is in `src/` and runs from `train.py`.

| Stage | File | What happens |
|---|---|---|
| Data audit | `data.py` | Missing values, IQR outliers, impossible values, duplicates. |
| EDA | `eda.py` | Distributions, boxplots, Spearman correlations, risk by group, Mann-Whitney and chi-square tests. |
| Features | `features.py` | Clipping of impossible values, merging of the two duplicated attendance and study-hours columns, an engagement score. Written as a scikit-learn transformer so that nothing leaks between cross-validation folds. |
| Modelling | `modeling.py` | Stratified 80/20 split. Baseline, logistic regression, K-nearest neighbours, decision tree, random forest and gradient boosting, each tuned by grid search with 5-fold stratified cross-validation. Three feature sets compared. A ridge, KNN, forest and boosting comparison for the final grade. |
| Selection | `modeling.py` | Best model by cross-validated ROC-AUC. Decision threshold tuned on out-of-fold predictions to favour recall. |
| Evaluation | `reporting.py` | Confusion matrix, ROC curves, precision and recall by threshold, permutation importance, sensitivity to the 60-mark cutoff, regression residuals. |
| Retrieval test | `rag_eval.py` | 35 questions with a known source and 8 unanswerable questions. |

The target is "final grade below 60". Student ID, name and the final grade itself are never used as inputs.

## Notebook

`Learning_Analytics_Workflow.ipynb` walks through the whole data science workflow with saved outputs: audit, preprocessing, EDA, model comparison, threshold tuning, evaluation, explainability, grade regression and a retrieval check. It reproduces the same numbers as `train.py`. To run it yourself, install Jupyter support and open it in VS Code (choose the `.venv` kernel), or start Jupyter in the browser:

```
pip install notebook
python -m notebook Learning_Analytics_Workflow.ipynb
```

Open it from the project folder so it finds the `data` folder.

## Study assistant design

Documents are split by heading into passages, indexed with TF-IDF keywords plus latent semantic analysis embeddings, and searched with a hybrid score. A question is refused when nothing in the documents matches it. With no API key the answer is assembled from sentences copied from the best passages, so it cannot contain invented facts. With a Gemini key, the model writes the answer but is instructed to use only the retrieved passages and to cite them.

The two parts are linked. The study plan on the Risk analysis page takes the factors that raise a student's risk (for example low attendance), retrieves the matching passages from the course materials, and assembles a short plan with citations. With a Gemini key the plan is written fluently from the same passages. Continuing in the study assistant keeps the student's profile in the conversation, so follow-up questions are tailored to them.

To add the key, either paste it on the Study assistant page (Settings) or put it in `.streamlit/secrets.toml` (copy `secrets.toml.example`). The model name defaults to `gemini-flash-latest`, and the Detect model button lists the Flash models your key can use.

## Honest notes on the results

- The proposal sets a target of F1 and ROC-AUC above 0.85. On this dataset the selected model reaches a test ROC-AUC of about 0.75. Previous grade carries most of the signal, and the other recorded factors add little, so every algorithm tried hits the same ceiling. The Model report page and `WORKFLOW_REPORT.md` show the comparison.
- The data has no weekly or time-based records, so the grade trend and volatility features described in the proposal cannot be built from it.
- The risk score is not a literal probability. The model uses balanced class weights, so scores run higher than the true share at risk (see the calibration plot in the notebook). Use it to rank students.
- The bundled cohort is the training data. Its risk estimates are optimistic, and the app says so.
- The retrieval test questions were used while tuning the confidence rules, so those figures are optimistic.
- The proposal mentions LangChain, FAISS and XGBoost. This version replaces them with scikit-learn based retrieval and the scikit-learn models above, so that nothing heavy needs installing. The same pipeline design applies.
- Risk estimates are meant to start a conversation with a student. They should not be used to make decisions about a student automatically.

## Deploying online (Streamlit Community Cloud)

Push the folder to a GitHub repository, create an app at share.streamlit.io pointing at `app.py`, and paste `GEMINI_API_KEY = "your-key"` into the app's Secrets box if you want Gemini answers. The saved model loads in the cloud. If the cloud uses a different scikit-learn version, the app retrains automatically in about 40 seconds and shows a notice.

## Project layout

```
app.py                 the Streamlit app
train.py               full workflow, writes models/ and outputs/
requirements.txt       four packages
data/                  student_performance.csv and the two cohort files
Learning_Analytics_Workflow.ipynb   executed notebook of the full workflow
knowledge_base/        10 sample course documents the assistant searches
src/                   data, features, modeling, eda, reporting, rag, rag_eval, llm, inference, plan, ui
models/                saved model and model card
outputs/               tables, figures and WORKFLOW_REPORT.md
.streamlit/            theme and the secrets example
```
