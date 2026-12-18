"""Baseline model training and 5-fold Stratified Cross-Validation evaluation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pipeline import build_model_pipeline

CV_SCORING: dict[str, str] = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def evaluate_pipeline_cv(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run Stratified K-Fold CV and collect fold mean/std scores plus OOF predictions."""
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=CV_SCORING,
        n_jobs=n_jobs,
        return_train_score=False,
    )

    oof_proba = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]
    oof_pred = (oof_proba >= 0.5).astype(int)

    metrics: dict[str, dict[str, float]] = {}
    for metric_name in CV_SCORING:
        scores = np.asarray(cv_results[f"test_{metric_name}"], dtype=float)
        metrics[metric_name] = {
            "mean": round(float(scores.mean()), 4),
            "std": round(float(scores.std(ddof=1)), 4),
        }

    return {
        "metrics": metrics,
        "oof_proba": oof_proba,
        "oof_pred": oof_pred,
    }


def train_baseline_models(
    train_df: pd.DataFrame,
    target_column: str = "Churn",
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and cross-validate baseline Random Forest and XGBoost pipelines on train data only."""
    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column].astype(int)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    results: dict[str, Any] = {}
    for key, label, model_name in (
        ("baseline_rf", "Baseline Random Forest", "random_forest"),
        ("baseline_xgb", "Baseline XGBoost", "xgboost"),
    ):
        pipeline = build_model_pipeline(
            model_name=model_name,
            X_sample=X_train,
            y_train_sample=y_train,
            random_state=random_state,
            use_feature_selection=True,
            n_jobs_inner=1,
        )
        cv_out = evaluate_pipeline_cv(pipeline, X_train, y_train, cv=cv, n_jobs=-1)
        pipeline.fit(X_train, y_train)
        results[key] = {
            "label": label,
            "model_name": model_name,
            "pipeline": pipeline,
            "cv_metrics": cv_out["metrics"],
            "oof_proba": cv_out["oof_proba"],
            "oof_pred": cv_out["oof_pred"],
        }

    return results
