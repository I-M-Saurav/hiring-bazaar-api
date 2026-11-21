"""
Trains Sub-Model 1 (Resume Shortlisting Probability) - Section 5.5.

Predicts: "Will a recruiter's ATS/HR pass this resume to the next stage?"
Features (JD-independent - shortlisting is a general resume-quality
signal, not tied to one specific JD):
  - cgpa_percentile_in_branch  (branch-relative, Section 5.4)
  - skill_depth_score
  - internship_tier            (0 = none ... 3 = FAANG/top-tier)
  - resume_completeness

CP rating is deliberately excluded here; it belongs to Sub-Model 2
(technical round).

Evaluation:
  - 5-fold stratified cross-validated ROC-AUC (800 rows is small; a single
    160-row hold-out moves by several AUC points from split to split)
  - ablation: raw cgpa vs cgpa_percentile_in_branch, same everything else
  - oracle ROC-AUC: the simulator's true probabilities scored on the same
    hold-out rows - the ceiling any model could reach on this data
  - hold-out accuracy / classification report for the saved model

Trained on simulated data (Section 10). A good score here shows the
pipeline recovers the signal the simulator was designed with; it is not
evidence of real-world shortlisting accuracy.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

FEATURE_COLUMNS = [
    "cgpa_percentile_in_branch",
    "skill_depth_score",
    "internship_tier",
    "resume_completeness",
]
BASELINE_FEATURE_COLUMNS = ["cgpa", "skill_depth_score", "internship_tier", "resume_completeness"]
TARGET_COLUMN = "shortlisted"
ORACLE_COLUMN = "p_shortlist"  # simulator's true probability - diagnostics only

MODEL_OUTPUT_PATH = Path(__file__).parent / "trained_models" / "shortlisting_model.json"
RANDOM_STATE = 42


def load_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def build_model() -> xgb.XGBClassifier:
    """
    Shallow trees + shrinkage: with 800 rows and 4 features, depth 3 is
    enough to express pairwise interactions (e.g. skill depth x CGPA
    standing) without memorising noise.
    """
    return xgb.XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=1.0,
        min_child_weight=5,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )


def cross_validated_auc(df: pd.DataFrame, feature_columns: list[str]) -> tuple[float, float]:
    """
    Manual stratified k-fold loop rather than sklearn's cross_val_score:
    on xgboost 2.0.3 + scikit-learn 1.9 the wrapper is not recognised as a
    classifier (same root cause as the save_model TypeError), so the
    roc_auc scorer receives the 2-column predict_proba output and fails.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    X, y = df[feature_columns], df[TARGET_COLUMN]
    scores: list[float] = []
    for train_idx, test_idx in cv.split(X, y):
        model = build_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        scores.append(roc_auc_score(y.iloc[test_idx], model.predict_proba(X.iloc[test_idx])[:, 1]))
    return float(np.mean(scores)), float(np.std(scores))


def train_shortlisting_model(df: pd.DataFrame) -> xgb.XGBClassifier:
    print("=" * 60)
    print("SUB-MODEL 1: RESUME SHORTLISTING PROBABILITY")
    print("=" * 60)

    mean_auc, std_auc = cross_validated_auc(df, FEATURE_COLUMNS)
    base_mean, base_std = cross_validated_auc(df, BASELINE_FEATURE_COLUMNS)
    print("5-fold CV ROC-AUC:")
    print(f"  cgpa_percentile_in_branch (used): {mean_auc:.4f} +/- {std_auc:.4f}")
    print(f"  raw cgpa (ablation baseline):     {base_mean:.4f} +/- {base_std:.4f}")
    print()

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df[TARGET_COLUMN]
    )
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    print(f"Hold-out (train {len(X_train)} | test {len(X_test)}):")
    print(f"  Accuracy:            {accuracy_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC (model):     {roc_auc_score(y_test, y_pred_proba):.4f}")
    if ORACLE_COLUMN in test_df:
        print(f"  ROC-AUC (oracle):    {roc_auc_score(y_test, test_df[ORACLE_COLUMN]):.4f}"
              "  <- ceiling: simulator's true probabilities")
    print()
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print("Feature Importances (gain-based; SHAP comes later):")
    for feature, importance in zip(FEATURE_COLUMNS, model.feature_importances_):
        print(f"  {feature}: {importance:.4f}")

    return model


if __name__ == "__main__":
    df = load_data("data/synthetic_candidates.csv")
    print(f"Loaded {len(df)} candidates from dataset\n")

    model = train_shortlisting_model(df)

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Booster-level save: the sklearn wrapper's save_model raises an
    # _estimator_type TypeError on this xgboost/sklearn version pair.
    model.get_booster().save_model(str(MODEL_OUTPUT_PATH))
    print(f"\nModel saved to: {MODEL_OUTPUT_PATH}")
