"""
Shared training and evaluation helpers for the three readiness sub-models
(Section 5.5).

Every sub-model is trained and reported the same way:
  - 5-fold stratified cross-validated ROC-AUC (the datasets are small, so a
    single hold-out split moves by several AUC points)
  - oracle ROC-AUC: the simulator's true probabilities scored on the same
    hold-out rows, i.e. the ceiling any model could reach on this data
  - hold-out accuracy, classification report and gain-based importances
  - booster-level save (the sklearn wrapper's save_model raises an
    _estimator_type TypeError on xgboost 2.0.3 + scikit-learn 1.9)

Cross-validation is a manual loop rather than sklearn's cross_val_score:
on this version pair the XGBClassifier wrapper is not recognised as a
classifier, so the roc_auc scorer receives the 2-column predict_proba
output and fails.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from app.ml.model_registry import TRAINED_MODELS_DIR

RANDOM_STATE = 42
N_FOLDS = 5
SYNTHETIC_DATA_PATH = "data/synthetic_candidates.csv"


def build_model(n_features: int) -> xgb.XGBClassifier:
    """
    Shallow trees with shrinkage. With a few thousand rows and four
    features, depth 3 can express pairwise interactions without memorising
    noise.

    Monotone constraints (+1 on every feature): every readiness feature is
    defined so that more is better (higher CGPA standing, more skill
    coverage, a higher CP rating, a better internship ...). Without the
    constraint, trees can learn small non-monotonic wiggles from noise, and
    SHAP then faithfully reports them, e.g. telling a student that their
    82% technical readiness is hurting their offer chances. Constraining
    the shape removes that class of nonsensical explanation, and is a
    standard XGBoost option rather than a hand-written rule.
    """
    return xgb.XGBClassifier(
        monotone_constraints=tuple([1] * n_features),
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


def cross_validated_auc(X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    """Mean and std of ROC-AUC over stratified folds."""
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores: list[float] = []
    for train_idx, test_idx in cv.split(X, y):
        model = build_model(X.shape[1])
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        scores.append(roc_auc_score(y.iloc[test_idx], model.predict_proba(X.iloc[test_idx])[:, 1]))
    return float(np.mean(scores)), float(np.std(scores))


def out_of_fold_probabilities(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """
    Each row's prediction comes from a model that never saw that row.
    Used to feed one sub-model's output into the next (stacking) without
    leaking the label: in-sample predictions would be over-confident and
    the downstream model would learn to trust them too much.
    """
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof = pd.Series(np.nan, index=X.index, dtype=float)
    for train_idx, test_idx in cv.split(X, y):
        model = build_model(X.shape[1])
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof.iloc[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
    return oof


@dataclass
class TrainingResult:
    model: xgb.XGBClassifier
    cv_auc_mean: float
    cv_auc_std: float
    holdout_auc: float
    oracle_auc: float | None


def train_and_report(
    title: str,
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    oracle_column: str | None = None,
) -> TrainingResult:
    """Cross-validates, fits on a stratified 80% split, reports on the other 20%."""
    X, y = df[feature_columns], df[target_column]

    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"Rows: {len(df)} | positive rate: {y.mean():.2%}")

    cv_mean, cv_std = cross_validated_auc(X, y)
    print(f"{N_FOLDS}-fold CV ROC-AUC: {cv_mean:.4f} +/- {cv_std:.4f}\n")

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    model = build_model(len(feature_columns))
    model.fit(train_df[feature_columns], train_df[target_column])

    y_test = test_df[target_column]
    y_pred = model.predict(test_df[feature_columns])
    y_proba = model.predict_proba(test_df[feature_columns])[:, 1]
    holdout_auc = roc_auc_score(y_test, y_proba)
    oracle_auc = roc_auc_score(y_test, test_df[oracle_column]) if oracle_column else None

    print(f"Hold-out (train {len(train_df)} | test {len(test_df)}):")
    print(f"  Accuracy:            {accuracy_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC (model):     {holdout_auc:.4f}")
    if oracle_auc is not None:
        print(f"  ROC-AUC (oracle):    {oracle_auc:.4f}  <- ceiling: simulator's true probabilities")
    print()
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Feature Importances (gain-based; SHAP comes later):")
    for feature, importance in zip(feature_columns, model.feature_importances_):
        print(f"  {feature}: {importance:.4f}")

    return TrainingResult(model, cv_mean, cv_std, holdout_auc, oracle_auc)


def save_model(model: xgb.XGBClassifier, filename: str) -> Path:
    path = TRAINED_MODELS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    model.get_booster().save_model(str(path))
    return path
