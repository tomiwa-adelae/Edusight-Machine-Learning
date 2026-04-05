"""
Feature engineering for EduSight ML pipeline.

All Prisma enum values are mapped to ordinal integers so scikit-learn
and XGBoost can consume them.  The FEATURE_NAMES list defines the
FIXED order of the feature vector — never change this order after
training, or saved models will produce wrong predictions.
"""

from typing import Any, Dict, List
import numpy as np

# ── Enum → ordinal mappings ────────────────────────────────────────────────────

FAMILY_INCOME_MAP = {
    "BELOW_50K": 1,
    "BETWEEN_50K_100K": 2,
    "BETWEEN_100K_250K": 3,
    "BETWEEN_250K_500K": 4,
    "ABOVE_500K": 5,
}

EDUCATION_MAP = {
    "NO_FORMAL": 0,
    "PRIMARY": 1,
    "SECONDARY": 2,
    "OND_NCE": 3,
    "BACHELORS": 4,
    "POSTGRADUATE": 5,
}

OCCUPATION_MAP = {
    "UNEMPLOYED_RETIRED": 0,
    "FARMER_ARTISAN": 1,
    "CIVIL_SERVANT": 2,
    "PRIVATE_SECTOR": 3,
    "SELF_EMPLOYED": 3,
    "PROFESSIONAL": 4,
}

INTERNET_MAP = {
    "NONE": 0,
    "LIMITED": 1,
    "RELIABLE": 2,
}

PART_TIME_MAP = {
    "NO": 0,
    "WEEKENDS_ONLY": 1,
    "WEEKDAY_EVENINGS": 2,
    "SIGNIFICANT_HOURS": 3,
}

BOOK_COUNT_MAP = {
    "NONE": 0,
    "ONE_TO_FIVE": 1,
    "SIX_TO_TEN": 2,
    "ELEVEN_TO_TWENTY": 3,
    "ABOVE_TWENTY": 4,
}

STUDY_HOURS_MAP = {
    "ZERO_TO_TWO": 1,
    "THREE_TO_FIVE": 2,
    "SIX_TO_TEN": 3,
    "ELEVEN_TO_FIFTEEN": 4,
    "ABOVE_FIFTEEN": 5,
}

VISIT_FREQUENCY_MAP = {
    "NEVER": 0,
    "RARELY": 1,
    "SOMETIMES": 2,
    "OFTEN": 3,
    "REGULARLY": 4,
}

ADVISER_MAP = {
    "NEVER": 0,
    "ONCE_PER_SEMESTER": 1,
    "TWO_TO_THREE_PER_SEMESTER": 2,
    "REGULARLY": 3,
}

LEVEL_MAP = {
    "L100": 1,
    "L200": 2,
    "L300": 3,
    "L400": 4,
    "L500": 5,
}

# ── Label maps ─────────────────────────────────────────────────────────────────

LABEL_MAP = {"FAIL": 0, "AT_RISK": 1, "PASS": 2}
LABEL_INVERSE = {0: "FAIL", 1: "AT_RISK", 2: "PASS"}

# Derive risk level from predicted class + confidence
def derive_risk(pred_class: str, probability: float) -> str:
    if pred_class == "FAIL":
        return "HIGH"
    if pred_class == "AT_RISK":
        return "HIGH" if probability >= 0.80 else "MEDIUM"
    # PASS
    return "MEDIUM" if probability < 0.65 else "LOW"


# ── Feature vector definition (FIXED ORDER) ────────────────────────────────────
# 16 features total.  The synthetic data generator and this encoder must
# produce values on the same scale for each feature.

FEATURE_NAMES: List[str] = [
    "current_cgpa",              # 0  — 0.5–5.0 (Nigerian 5-point scale)
    "cgpa_trend",                # 1  — −1.5 to +1.5
    "avg_attendance_rate",       # 2  — 30–100 (%)
    "level",                     # 3  — 1–5
    "study_hours_per_week",      # 4  — 1–5 (ordinal)
    "family_income_range",       # 5  — 1–5 (ordinal)
    "father_education",          # 6  — 0–5 (ordinal)
    "mother_education",          # 7  — 0–5 (ordinal)
    "parent_occupation",         # 8  — 0–4 (ordinal)
    "internet_access",           # 9  — 0–2 (ordinal)
    "part_time_work",            # 10 — 0–3 (ordinal)
    "academic_self_confidence",  # 11 — 1–5
    "library_visit_frequency",   # 12 — 0–4 (ordinal)
    "study_group_participation", # 13 — 0–4 (ordinal)
    "adviser_consultation_freq", # 14 — 0–3 (ordinal)
    "number_of_books",           # 15 — 0–4 (ordinal)
]

N_FEATURES = len(FEATURE_NAMES)


# ── Encoder ────────────────────────────────────────────────────────────────────

def encode_student(s: Dict[str, Any]) -> np.ndarray:
    """
    Convert a student dict (string enum values from NestJS) to a
    fixed-length float64 feature vector.

    Missing / null questionnaire fields fall back to neutral medians
    so predictions still work even before the questionnaire is submitted.
    """
    vec = np.array([
        float(s.get("current_cgpa") or 0.0),
        float(s.get("cgpa_trend") or 0.0),
        float(s.get("avg_attendance_rate") or 0.0),
        float(LEVEL_MAP.get(s.get("level") or "", 2)),

        float(STUDY_HOURS_MAP.get(s.get("study_hours_per_week") or "", 2)),
        float(FAMILY_INCOME_MAP.get(s.get("family_income_range") or "", 2)),
        float(EDUCATION_MAP.get(s.get("father_education") or "", 2)),
        float(EDUCATION_MAP.get(s.get("mother_education") or "", 2)),
        float(OCCUPATION_MAP.get(s.get("parent_occupation") or "", 2)),
        float(INTERNET_MAP.get(s.get("internet_access") or "", 1)),
        float(PART_TIME_MAP.get(s.get("part_time_work") or "", 0)),
        float(s.get("academic_self_confidence") or 3),
        float(VISIT_FREQUENCY_MAP.get(s.get("library_visit_frequency") or "", 1)),
        float(VISIT_FREQUENCY_MAP.get(s.get("study_group_participation") or "", 1)),
        float(ADVISER_MAP.get(s.get("adviser_consultation_freq") or "", 1)),
        float(BOOK_COUNT_MAP.get(s.get("number_of_books") or "", 1)),
    ], dtype=np.float64)

    return vec


def encode_batch(students: List[Dict[str, Any]]) -> np.ndarray:
    """Encode a list of student dicts into a 2-D feature matrix (N × 16)."""
    return np.vstack([encode_student(s) for s in students])
