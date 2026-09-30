"""
Trains Sub-Model 1 (Resume Shortlisting Probability) — Section 5.5.

Predicts: "Will a recruiter's ATS/HR pass this resume to the next stage?"
Primary features (JD-independent, since shortlisting is a general
resume-quality signal, not tied to one specific JD):
  - cgpa (used as raw value here since branch-relative percentile
    requires a full candidate pool; synthetic data uses raw cgpa)
  - skill_depth_score (proxy for keyword-level skill signal)
  - internship_tier
  - resume_completeness

Trained on the synthetic dataset (Section 10), calibrated against
real placement-statistics-grounded correlations.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

FEATURE_COLUMNS = [
    "cgpa",
    "skill_depth_score",
    "internship_tier",
    "resume_completeness",
]
TARGET_COLUMN = "shortlisted"

MODEL_OUTPUT_PATH = Path(__file__).parent / "trained_models" / "shortlisting_model.json"


def load_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def train_shortlisting_model(df: pd.DataFrame) -> xgb.XGBClassifier:
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    print("=" * 60)
    print("SUB-MODEL 1: RESUME SHORTLISTING PROBABILITY")
    print("=" * 60)
    print(f"Train set size: {len(X_train)}  |  Test set size: {len(X_test)}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, y_pred_proba):.4f}")
    print()
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print("Feature Importances:")
    for feature, importance in zip(FEATURE_COLUMNS, model.feature_importances_):
        print(f"  {feature}: {importance:.4f}")

    return model


if __name__ == "__main__":
    df = load_data("data/synthetic_candidates.csv")
    print(f"Loaded {len(df)} candidates from dataset\n")

    model = train_shortlisting_model(df)

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.get_booster().save_model(str(MODEL_OUTPUT_PATH))
    print(f"\nModel saved to: {MODEL_OUTPUT_PATH}")