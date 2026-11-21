"""
Trains Sub-Model 3 (Offer Conversion Probability) - Section 5.5.

Predicts: "Given this candidate cleared the technical round, will they
receive an offer?"
Features:
  - technical_score                 Sub-Model 2's predicted probability
  - internship_tier                 (0 = none ... 3 = FAANG/top-tier)
  - resume_completeness
  - active_applications_normalized  (active applications / 10)

Trained only on candidates who cleared the technical round, since the
offer label exists only for them.

technical_score is the OUT-OF-FOLD prediction of Sub-Model 2 (stacking):
each candidate's score comes from a Sub-Model 2 fit that never saw that
candidate. At inference this feature is the deployed Sub-Model 2's output,
so training on the simulator's true p_technical, or on in-sample
predictions, would give this model a cleaner input than it will ever see
in production.

Run from hiring-bazaar-api with the venv active:
    python app/ml/train_offer_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd

from app.ml.train_technical_model import out_of_fold_technical_scores
from app.ml.training_utils import SYNTHETIC_DATA_PATH, save_model, train_and_report

FEATURE_COLUMNS = [
    "technical_score",
    "internship_tier",
    "resume_completeness",
    "active_applications_normalized",
]
TARGET_COLUMN = "offer_made"
ORACLE_COLUMN = "p_offer"  # simulator's true probability - diagnostics only
MODEL_FILENAME = "offer_model.json"


def main() -> None:
    df = pd.read_csv(SYNTHETIC_DATA_PATH)
    df["technical_score"] = out_of_fold_technical_scores(df)

    rows = df[df["technical_cleared"] == 1]
    print(f"Loaded {len(df)} candidates; {len(rows)} cleared the technical round\n")

    result = train_and_report(
        "SUB-MODEL 3: OFFER CONVERSION PROBABILITY",
        rows, FEATURE_COLUMNS, TARGET_COLUMN, ORACLE_COLUMN,
    )

    path = save_model(result.model, MODEL_FILENAME)
    print(f"\nModel saved to: {path}")


if __name__ == "__main__":
    main()
