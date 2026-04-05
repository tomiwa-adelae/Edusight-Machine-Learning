from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class StudentFeatures(BaseModel):
    """One student's feature vector sent from NestJS."""
    student_id: str

    # Academic features (always present after onboarding)
    current_cgpa: float = 0.0
    cgpa_trend: float = 0.0          # change from previous semester GPA
    avg_attendance_rate: float = 0.0
    level: str = "L100"              # L100 … L500

    # Questionnaire — socioeconomic (optional: may not be submitted yet)
    family_income_range: Optional[str] = None
    father_education: Optional[str] = None
    mother_education: Optional[str] = None
    parent_occupation: Optional[str] = None
    internet_access: Optional[str] = None
    part_time_work: Optional[str] = None
    number_of_books: Optional[str] = None

    # Questionnaire — study behaviour (optional)
    study_hours_per_week: Optional[str] = None
    library_visit_frequency: Optional[str] = None
    study_group_participation: Optional[str] = None
    academic_self_confidence: Optional[int] = None
    adviser_consultation_freq: Optional[str] = None


class PredictRequest(BaseModel):
    run_id: str
    algorithm: str = "RANDOM_FOREST"   # must match saved model key
    students: List[StudentFeatures]


class PredictionResult(BaseModel):
    student_id: str
    predicted_class: str               # PASS | AT_RISK | FAIL
    risk_level: str                    # LOW  | MEDIUM  | HIGH
    probability: float                 # confidence score 0–1
    feature_contributions: Dict[str, float]


class PredictResponse(BaseModel):
    run_id: str
    algorithm: str
    total_students: int
    flagged_students: int              # risk_level != LOW
    predictions: List[Dict[str, Any]]
    model_metrics: Dict[str, Any]


class TrainResponse(BaseModel):
    message: str
    duration_seconds: float
    metrics: Dict[str, Any]
