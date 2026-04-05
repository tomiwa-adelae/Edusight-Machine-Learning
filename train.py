"""
CLI training script for EduSight ML models.

Steps
-----
1. (Optionally) regenerate the synthetic dataset
2. Load dataset, split 80/20 train/test (stratified)
3. Train all 5 algorithms
4. Print a comparison table sorted by F1 score
5. Models saved to saved_models/

Usage
-----
    python train.py               # train on existing dataset
    python train.py --regen       # regenerate 1 000-student dataset first
    python train.py --regen --n 2000  # regenerate with 2 000 students
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))

from app.ml.features import FEATURE_NAMES, LABEL_MAP
from app.ml.trainer import train_all

DATA_PATH = Path(__file__).parent / "data" / "synthetic_students.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EduSight prediction models")
    parser.add_argument("--regen", action="store_true",
                        help="Regenerate synthetic dataset before training")
    parser.add_argument("--n", type=int, default=1000,
                        help="Number of students to generate (only with --regen)")
    args = parser.parse_args()

    # ── Step 1: generate data if requested or missing ──────────────────────────
    if args.regen or not DATA_PATH.exists():
        print(f"Generating synthetic dataset ({args.n} students)…")
        from data.generate import generate
        df = generate(args.n)
        DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        counts = df["label"].value_counts()
        print(
            f"  PASS={counts.get('PASS', 0)}  "
            f"AT_RISK={counts.get('AT_RISK', 0)}  "
            f"FAIL={counts.get('FAIL', 0)}\n"
        )
    else:
        print(f"Using existing dataset: {DATA_PATH}\n")

    # ── Step 2: load ───────────────────────────────────────────────────────────
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_NAMES].values.astype(float)
    y = df["label"].map(LABEL_MAP).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    unique, counts_arr = np.unique(y_train, return_counts=True)
    label_dist = {int(k): int(v) for k, v in zip(unique, counts_arr)}

    print(f"Dataset : {len(df)} students")
    print(f"Train   : {len(X_train)}  |  Test: {len(X_test)}")
    print(f"Train label distribution: {label_dist}  (0=FAIL  1=AT_RISK  2=PASS)\n")

    # ── Step 3: train ──────────────────────────────────────────────────────────
    print("Training all 5 algorithms…\n")
    t0 = time.time()
    metrics = train_all(X_train, y_train, X_test, y_test)
    duration = time.time() - t0

    # ── Step 4: comparison table ───────────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print(f"{'Algorithm':<24} {'Accuracy':>9} {'F1 Score':>9} {'AUC-ROC':>9} {'Kappa':>8}")
    print(f"{'─' * 70}")

    sorted_metrics = sorted(
        metrics.items(), key=lambda x: x[1]["f1_score"], reverse=True
    )
    for algo, m in sorted_metrics:
        print(
            f"{algo:<24} "
            f"{m['accuracy']:>9.4f} "
            f"{m['f1_score']:>9.4f} "
            f"{m['auc_roc']:>9.4f} "
            f"{m['cohen_kappa']:>8.4f}"
        )

    print(f"{'─' * 70}")
    print(f"\n✓ All models trained in {duration:.1f}s")
    print(f"  Saved to: {Path('saved_models/').resolve()}\n")


if __name__ == "__main__":
    main()
