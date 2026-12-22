"""Central settings for the project. Change values here, not inside the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "student_performance.csv"
SAMPLE_UPLOAD_PATH = ROOT / "data" / "sample_cohort_upload.csv"
KB_DIR = ROOT / "knowledge_base"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
FIG_DIR = OUTPUTS_DIR / "figures"
MODEL_PATH = MODELS_DIR / "risk_model.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# A student is "at risk" when the final grade is below this mark (out of 100).
RISK_CUTOFF = 60.0
TARGET_COL = "FinalGrade"

# Columns that identify a person. They are never used as model inputs.
ID_COLS = ["StudentID", "Name"]

# Columns a cohort file must contain (at least one option per requirement).
# Everything else is optional and is imputed when it is missing.
REQUIRED_ONE_OF = {
    "previous grade": ["PreviousGrade"],
    "attendance": ["AttendanceRate", "Attendance (%)"],
    "study hours": ["StudyHoursPerWeek", "Study Hours"],
}

# Tiers: Moderate starts at the tuned flag threshold, High where cross-validated
# precision first reaches HIGH_RISK_PRECISION (see modeling.high_risk_threshold).
HIGH_RISK_PRECISION = 0.5
TIER_ORDER = ["High", "Moderate", "Low"]
TIER_COLORS = {"High": "#B4473A", "Moderate": "#C58B2B", "Low": "#4C7A5A"}
ACCENT = "#1F3A5F"
