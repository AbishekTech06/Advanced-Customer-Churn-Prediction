"""Systematic GridSearchCV hyperparameter optimization with StratifiedKFold."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from joblib import Memory
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pipeline import build_model_pipeline
from src.models.train import CV_SCORING, evaluate_pipeline_cv

RF_PARAM_GRID: dict[str, list[Any]] = {
    "classifier__n_estimators": [200, 350],
    "classifier__max_depth": [6, 10, None],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 4],
    "classifier__max_features": ["sqrt", 0.5],
}

XGB_PARAM_GRID: dict[str, list[Any]] = {
    "classifier__n_estimators": [150, 300],
    "classifier__max_depth": [3, 5],
    "classifier__learning_rate": [0.03, 0.08],
    "classifier__subsample": [0.8, 1.0],
    "classifier__colsample_bytree": [0.7, 0.9],
}


def _extract_best_grid_metrics(search: GridSearchCV) -> dict[str, dict[str, float]]:
    """Extract mean and std across CV folds for the winning GridSearchCV index."""
    best_idx = int(search.best_index_)
    cv_res = search.cv_results_
    summary: dict[str, dict[str, float]] = {}
    for metric_name in CV_SCORING:
        summary[metric_name] = {
            "mean": round(float(cv_res[f"mean_test_{metric_name}"][best_idx]), 4),
            "std": round(float(cv_res[f"std_test_{metric_name}"][best_idx]), 4),
        }
    return summary


def run_hyperparameter_tuning(
    train_df: pd.DataFrame,
    target_column: str = "Churn",
    n_splits: int = 5,
    random_state: int = 42,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Run GridSearchCV for Random Forest and XGBoost strictly on training data.

    Uses StratifiedKFold(n_splits=5, shuffle=True, random_state=42) and keeps all
    preprocessing and feature selection inside the Pipeline per fold.
    """
    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column].astype(int)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    specs = (
        ("tuned_rf", "Tuned Random Forest", "random_forest", RF_PARAM_GRID, "tuning_results_rf.csv"),
        ("tuned_xgb", "Tuned XGBoost", "xgboost", XGB_PARAM_GRID, "tuning_results_xgb.csv"),
    )

    tuned_results: dict[str, Any] = {}
    json_payload: dict[str, Any] = {}

    cache_root = Path("D:/temp_pip/sk_cache") if Path("D:/").exists() else Path(tempfile.gettempdir()) / "sk_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    pipeline_memory = Memory(location=str(cache_root), verbose=0)

    for key, label, model_name, param_grid, csv_name in specs:
        base_pipeline = build_model_pipeline(
            model_name=model_name,
            X_sample=X_train,
            y_train_sample=y_train,
            random_state=random_state,
            use_feature_selection=True,
            n_jobs_inner=1,
            memory=pipeline_memory,
        )

        search = GridSearchCV(
            estimator=base_pipeline,
            param_grid=param_grid,
            scoring=CV_SCORING,
            refit="roc_auc",
            cv=cv,
            n_jobs=-1,
            verbose=0,
            return_train_score=False,
        )
        search.fit(X_train, y_train)

        best_pipeline = search.best_estimator_
        best_pipeline.memory = None
        # Compute OOF predictions on identical CV splits for ROC/PR/Confusion Matrix plots
        cv_eval = evaluate_pipeline_cv(best_pipeline, X_train, y_train, cv=cv, n_jobs=-1)

        clean_params = {
            k.replace("classifier__", ""): v for k, v in search.best_params_.items()
        }
        grid_metrics = _extract_best_grid_metrics(search)

        tuned_results[key] = {
            "label": label,
            "model_name": model_name,
            "pipeline": best_pipeline,
            "best_params": clean_params,
            "best_roc_auc_cv": round(float(search.best_score_), 4),
            "cv_metrics": cv_eval["metrics"],
            "grid_cv_metrics": grid_metrics,
            "oof_proba": cv_eval["oof_proba"],
            "oof_pred": cv_eval["oof_pred"],
            "n_candidates": len(search.cv_results_["params"]),
        }

        json_payload[key] = {
            "label": label,
            "model_name": model_name,
            "n_candidates": len(search.cv_results_["params"]),
            "best_params": clean_params,
            "best_roc_auc_cv": round(float(search.best_score_), 4),
            "cv_metrics": cv_eval["metrics"],
        }

        if reports_dir is not None:
            reports_dir.mkdir(parents=True, exist_ok=True)
            cv_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_roc_auc")
            cv_df.to_csv(reports_dir / csv_name, index=False)

    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "tuning_results.json").write_text(
            json.dumps(json_payload, indent=2),
            encoding="utf-8",
        )

    return tuned_results
