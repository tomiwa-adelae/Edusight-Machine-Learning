"""
Synthetic dataset generator for EduSight ML training.

Generates N realistic Ajayi Crowther University student records with
correlated features and labelled outcomes (PASS / AT_RISK / FAIL).

Design decisions
----------------
- Uses Nigeria's 5-point CGPA scale (not the 4.0 US scale).
- Feature distributions are calibrated to reflect typical Nigerian
  private-university demographics (income, parental education, etc.).
- Labels are derived from a weighted scoring function that mirrors the
  research literature on academic risk factors, then the CGPA is
  *generated* from the same features so the correlation is realistic.
- A small amount of random noise is added throughout to avoid a
  perfectly separable dataset (which would give unrealistically high
  model accuracy and be questioned by examiners).

Usage
-----
    python data/generate.py            # 1 000 students (default)
    python data/generate.py --n 2000   # 2 000 students
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the project root importable
sys.path.insert(0, str(Path(__file__).parent.parent))
from app.ml.features import FEATURE_NAMES  # noqa: E402

SEED = 42
rng = np.random.default_rng(SEED)


# ── Distribution helpers ───────────────────────────────────────────────────────

def _choice(options, probs, n):
    return rng.choice(options, n, p=probs)


# ── Main generator ─────────────────────────────────────────────────────────────

def generate(n: int = 1000) -> pd.DataFrame:
    """Return a DataFrame of n synthetic student records ready for training."""

    # ── Socioeconomic features ─────────────────────────────────────────────────

    # Family income (1=lowest, 5=highest) — Nigerian private university skew
    family_income = _choice([1, 2, 3, 4, 5], [0.28, 0.30, 0.22, 0.12, 0.08], n)

    # Parental education levels
    father_edu = _choice([0, 1, 2, 3, 4, 5], [0.06, 0.10, 0.35, 0.14, 0.26, 0.09], n)
    mother_edu = _choice([0, 1, 2, 3, 4, 5], [0.09, 0.15, 0.40, 0.14, 0.17, 0.05], n)

    # Parent occupation (0=unemployed → 4=professional)
    parent_occ = _choice([0, 1, 2, 3, 4], [0.08, 0.15, 0.30, 0.28, 0.19], n)

    # Internet access: richer families are more likely to have reliable internet
    internet = np.where(
        family_income >= 4,
        _choice([0, 1, 2], [0.02, 0.18, 0.80], n),
        np.where(
            family_income == 3,
            _choice([0, 1, 2], [0.10, 0.40, 0.50], n),
            _choice([0, 1, 2], [0.30, 0.50, 0.20], n),
        ),
    )

    # Part-time work: more common for lower-income students
    part_time = np.where(
        family_income <= 2,
        _choice([0, 1, 2, 3], [0.38, 0.32, 0.20, 0.10], n),
        _choice([0, 1, 2, 3], [0.72, 0.18, 0.08, 0.02], n),
    )

    # Books owned
    books = _choice([0, 1, 2, 3, 4], [0.12, 0.30, 0.32, 0.16, 0.10], n)

    # ── Study behaviour features ───────────────────────────────────────────────

    study_hours      = _choice([1, 2, 3, 4, 5], [0.08, 0.22, 0.35, 0.25, 0.10], n)
    self_confidence  = _choice([1, 2, 3, 4, 5], [0.07, 0.18, 0.35, 0.28, 0.12], n)
    library          = _choice([0, 1, 2, 3, 4], [0.25, 0.30, 0.25, 0.12, 0.08], n)
    study_groups     = _choice([0, 1, 2, 3, 4], [0.18, 0.27, 0.30, 0.15, 0.10], n)
    adviser          = _choice([0, 1, 2, 3],    [0.28, 0.38, 0.24, 0.10], n)

    # Level (year of study) — more 100–300-level students
    level = _choice([1, 2, 3, 4, 5], [0.22, 0.25, 0.24, 0.20, 0.09], n)

    # ── Derive CGPA from features (with noise) ─────────────────────────────────
    # Weighted combination reflects research literature on predictors.
    cgpa_base = (
        study_hours     * 0.50
        + self_confidence * 0.30
        + library         * 0.08
        + study_groups    * 0.07
        + adviser         * 0.06
        + father_edu      * 0.06
        + mother_edu      * 0.06
        + internet        * 0.05
        + family_income   * 0.05
        + books           * 0.04
        - part_time       * 0.30   # negative: work takes time from study
    )
    # Normalise to [0.5, 5.0] then add Gaussian noise
    lo, hi = cgpa_base.min(), cgpa_base.max()
    cgpa_base = (cgpa_base - lo) / (hi - lo) * 4.30 + 0.50
    current_cgpa = np.clip(cgpa_base + rng.normal(0, 0.45, n), 0.50, 5.00).round(2)

    # CGPA trend (−1.5 to +1.5): struggling students tend to have falling trend
    trend = rng.normal(0, 0.25, n)
    trend = np.where(current_cgpa < 2.0, trend - 0.30, trend)
    trend = np.where(current_cgpa > 3.8, trend + 0.20, trend)
    cgpa_trend = np.clip(trend, -1.50, 1.50).round(2)

    # Average attendance: correlated with study habits and part-time work
    att_base = (
        45.0
        + study_hours    * 8.0
        + self_confidence * 2.5
        + library         * 1.5
        - part_time       * 5.0
    )
    avg_attendance_rate = np.clip(att_base + rng.normal(0, 8, n), 30.0, 100.0).round(1)

    # ── Label generation via weighted scoring ──────────────────────────────────
    #
    # Score breakdown (100 pts max):
    #   CGPA          — 40 pts (the single strongest academic predictor)
    #   Attendance    — 25 pts
    #   Study hours   — 15 pts
    #   CGPA trend    — 10 pts
    #   Part-time work — up to −9 pts (penalty)
    #
    # Thresholds  (validated against domain knowledge):
    #   PASS     ≥ 70
    #   AT_RISK  45 – 69
    #   FAIL     < 45

    scores = np.zeros(n)

    # CGPA — 40 pts
    scores += np.where(current_cgpa >= 4.0, 40,
              np.where(current_cgpa >= 3.0, 32,
              np.where(current_cgpa >= 2.5, 24,
              np.where(current_cgpa >= 2.0, 14,
              np.where(current_cgpa >= 1.5,  7, 0)))))

    # Attendance — 25 pts
    scores += np.where(avg_attendance_rate >= 85, 25,
              np.where(avg_attendance_rate >= 75, 20,
              np.where(avg_attendance_rate >= 65, 13,
              np.where(avg_attendance_rate >= 55,  7, 0))))

    # Study hours — 15 pts  (scale: 0–15 for ordinal 1–5)
    scores += (study_hours - 1) * 3.75

    # CGPA trend — 10 pts
    scores += np.where(cgpa_trend > 0.20, 10,
              np.where(cgpa_trend > -0.20, 6, 0))

    # Part-time work — penalty up to −9 pts
    scores -= part_time * 3.0

    # Small Gaussian noise to avoid perfectly clean boundaries
    scores += rng.normal(0, 2.5, n)

    labels = np.where(scores >= 70, "PASS", np.where(scores >= 45, "AT_RISK", "FAIL"))

    # ── Assemble DataFrame ─────────────────────────────────────────────────────
    df = pd.DataFrame({
        "current_cgpa":              current_cgpa,
        "cgpa_trend":                cgpa_trend,
        "avg_attendance_rate":       avg_attendance_rate,
        "level":                     level,
        "study_hours_per_week":      study_hours,
        "family_income_range":       family_income,
        "father_education":          father_edu,
        "mother_education":          mother_edu,
        "parent_occupation":         parent_occ,
        "internet_access":           internet,
        "part_time_work":            part_time,
        "academic_self_confidence":  self_confidence,
        "library_visit_frequency":   library,
        "study_group_participation": study_groups,
        "adviser_consultation_freq": adviser,
        "number_of_books":           books,
        "label":                     labels,
    })

    # Sanity-check: column order must match FEATURE_NAMES exactly
    assert list(df.columns[:-1]) == FEATURE_NAMES, (
        "Column order mismatch with features.py — update generate.py to match."
    )

    return df


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic EduSight training data")
    parser.add_argument("--n", type=int, default=1000, help="Number of students to generate")
    args = parser.parse_args()

    out = Path(__file__).parent / "synthetic_students.csv"
    df = generate(args.n)
    df.to_csv(out, index=False)

    counts = df["label"].value_counts()
    total = len(df)
    print(f"\n✓ Generated {total} synthetic student records → {out}")
    print(f"\n  Label distribution:")
    print(f"    PASS    : {counts.get('PASS', 0):5d}  ({counts.get('PASS', 0)/total*100:.1f}%)")
    print(f"    AT_RISK : {counts.get('AT_RISK', 0):5d}  ({counts.get('AT_RISK', 0)/total*100:.1f}%)")
    print(f"    FAIL    : {counts.get('FAIL', 0):5d}  ({counts.get('FAIL', 0)/total*100:.1f}%)")
    print(f"\n  CGPA stats:  mean={df['current_cgpa'].mean():.2f}  "
          f"std={df['current_cgpa'].std():.2f}  "
          f"min={df['current_cgpa'].min():.2f}  "
          f"max={df['current_cgpa'].max():.2f}")
    print(f"  Attendance:  mean={df['avg_attendance_rate'].mean():.1f}%\n")
