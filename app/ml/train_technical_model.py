"""
Trains Sub-Model 2 (Technical Round Clearance Probability) - Section 5.5.

Predicts: "Given this candidate was shortlisted, will they clear the
technical round?"
Features:
  - cp_rating_normalized   (competitive programming rating / 2400)
  - skill_depth_score
  - project_recency_score
  - internship_tier        (0 = none ... 3 = FAANG/top-tier)

Trained only on shortlisted candidates: the technical label exists only
for people who reached that round. Training on everyone (with
non-shortlisted as 0) would make this model re-learn shortlisting instead
of technical performance.

Its predicted probability is also the `technical_score` feature of
Sub-Model 3 (offer). See out_of_fold_technical_scores().

Run from hiring-bazaar-api with the venv active:
    python app/ml/train_technical_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd

from app.ml.training_utils import (
    SYNTHETIC_DATA_PATH,
    out_of_fold_probabilities,
    save_model,
    train_and_report,
)

FEATURE_COLUMNS = [
    "cp_rating_normalized",
    "skill_depth_score",
    "project_recency_score",
    "internship_tier",
]
TARGET_COLUMN = "technical_cleared"
ORACLE_COLUMN = "p_technical"  # simulator's true probability - diagnostics only
MODEL_FILENAME = "technical_model.json"


def shortlisted_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["shortlisted"] == 1]


def out_of_fold_technical_scores(df: pd.DataFrame) -> pd.Series:
    """Sub-Model 2's out-of-fold probability for every shortlisted row."""
    rows = shortlisted_rows(df)
    return out_of_fold_probabilities(rows[FEATURE_COLUMNS], rows[TARGET_COLUMN])


def main() -> None:
    df = pd.read_csv(SYNTHETIC_DATA_PATH)
    rows = shortlisted_rows(df)
    print(f"Loaded {len(df)} candidates; {len(rows)} were shortlisted\n")

    result = train_and_report(
        "SUB-MODEL 2: TECHNICAL ROUND CLEARANCE PROBABILITY",
        rows, FEATURE_COLUMNS, TARGET_COLUMN, ORACLE_COLUMN,
    )

    path = save_model(result.model, MODEL_FILENAME)
    print(f"\nModel saved to: {path}")


if __name__ == "__main__":
    main()
