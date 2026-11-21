"""
Trains Sub-Model 1 (Resume Shortlisting Probability) - Section 5.5.

Predicts: "Will a recruiter's ATS/HR pass this resume to the next stage?"
Features (blueprint Section 5.5):
  - cgpa_percentile_in_branch  (branch-relative, Section 5.4)
  - resume_completeness
  - jd_skill_coverage_ratio    (keyword-level, averaged over target JDs)
  - branch_match               (share of target JDs open to the branch)

Skill depth, CP rating and internships are deliberately excluded: an
ATS/HR screen reads CGPA and keyword matches, not depth. They belong to
Sub-Model 2 (technical round), which is what lets a high-CGPA, low-depth
student score high here and low there.

Also runs an ablation: raw cgpa vs cgpa_percentile_in_branch with
everything else identical.

Trained on simulated data (Section 10). A good score here shows the
pipeline recovers the signal the simulator was designed with; it is not
evidence of real-world shortlisting accuracy.

Run from hiring-bazaar-api with the venv active:
    python app/ml/train_shortlisting_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd

from app.ml.model_registry import SHORTLISTING
from app.ml.training_utils import (
    SYNTHETIC_DATA_PATH,
    cross_validated_auc,
    save_model,
    train_and_report,
)

FEATURE_COLUMNS = list(SHORTLISTING.feature_columns)
BASELINE_FEATURE_COLUMNS = ["cgpa"] + [c for c in FEATURE_COLUMNS if c != "cgpa_percentile_in_branch"]
TARGET_COLUMN = SHORTLISTING.target_column
ORACLE_COLUMN = SHORTLISTING.oracle_column  # diagnostics only
MODEL_FILENAME = SHORTLISTING.model_filename


def main() -> None:
    df = pd.read_csv(SYNTHETIC_DATA_PATH)
    print(f"Loaded {len(df)} candidates from dataset\n")

    result = train_and_report(
        "SUB-MODEL 1: RESUME SHORTLISTING PROBABILITY",
        df, FEATURE_COLUMNS, TARGET_COLUMN, ORACLE_COLUMN,
    )

    base_mean, base_std = cross_validated_auc(df[BASELINE_FEATURE_COLUMNS], df[TARGET_COLUMN])
    print("\nAblation (5-fold CV ROC-AUC):")
    print(f"  cgpa_percentile_in_branch (used): {result.cv_auc_mean:.4f} +/- {result.cv_auc_std:.4f}")
    print(f"  raw cgpa (baseline):              {base_mean:.4f} +/- {base_std:.4f}")

    path = save_model(result.model, MODEL_FILENAME)
    print(f"\nModel saved to: {path}")


if __name__ == "__main__":
    main()
