"""Scikit-learn Pipeline builders encapsulating feature engineering, preprocessing, selection, and models."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import FeatureEngineer
from src.features.feature_selection import build_base_preprocessor, build_pipeline_feature_selector


def compute_scale_pos_weight(y_train: pd.Series | np.ndarray) -> float:
    """Compute negative-to-positive ratio strictly from training labels."""
    y_arr = np.asarray(y_train, dtype=int)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0:
        raise ValueError("Cannot compute scale_pos_weight with 0 positive samples.")
    return float(n_neg / n_pos)


def build_model_pipeline(
    model_name: str,
    X_sample: pd.DataFrame,
    y_train_sample: pd.Series | np.ndarray | None = None,
    random_state: int = 42,
    use_feature_selection: bool = True,
    classifier_params: dict[str, Any] | None = None,
    n_jobs_inner: int = 1,
    memory: Any = None,
) -> Pipeline:
    """Build a leakage-free sklearn Pipeline for Random Forest or XGBoost.

    All learned steps (imputation, scaling, one-hot encoding, feature selection,
    and classification) live inside the returned Pipeline so CV folds stay isolated.
    """
    engineer = FeatureEngineer()
    X_eng_sample = engineer.fit_transform(X_sample)
    preprocessor = build_base_preprocessor(X_eng_sample)

    if use_feature_selection:
        selector: Any = build_pipeline_feature_selector(
            random_state=random_state,
            threshold="0.25*mean",
        )
        if hasattr(selector, "estimator") and hasattr(selector.estimator, "n_jobs"):
            selector.estimator.n_jobs = n_jobs_inner
    else:
        selector = "passthrough"

    extra_params = dict(classifier_params or {})
    normalized_name = model_name.strip().lower()

    if normalized_name == "random_forest":
        rf_defaults: dict[str, Any] = {
            "n_estimators": 200,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state": random_state,
            "n_jobs": n_jobs_inner,
        }
        rf_defaults.update(extra_params)
        classifier: Any = RandomForestClassifier(**rf_defaults)
    elif normalized_name == "xgboost":
        pos_weight = (
            compute_scale_pos_weight(y_train_sample)
            if y_train_sample is not None
            else 1.0
        )
        xgb_defaults: dict[str, Any] = {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "scale_pos_weight": pos_weight,
            "eval_metric": "logloss",
            "random_state": random_state,
            "n_jobs": n_jobs_inner,
        }
        xgb_defaults.update(extra_params)
        classifier = XGBClassifier(**xgb_defaults)
    else:
        raise ValueError(f"Unsupported model_name '{model_name}'. Expected 'random_forest' or 'xgboost'.")

    return Pipeline(
        steps=[
            ("feature_engineering", engineer),
            ("preprocessor", preprocessor),
            ("feature_selector", selector),
            ("classifier", classifier),
        ],
        memory=memory,
    )


def get_selected_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Return exact feature names reaching the final classifier in a fitted pipeline."""
    preproc = fitted_pipeline.named_steps["preprocessor"]
    names = np.asarray(preproc.get_feature_names_out(), dtype=object)

    selector = fitted_pipeline.named_steps.get("feature_selector")
    if selector is not None and selector != "passthrough" and hasattr(selector, "get_support"):
        names = names[selector.get_support()]

    return [str(name) for name in names]


def transform_to_classifier_input(
    fitted_pipeline: Pipeline,
    X_raw: pd.DataFrame,
) -> pd.DataFrame:
    """Transform raw DataFrame through engineering, preprocessing, and selection steps."""
    X_eng = fitted_pipeline.named_steps["feature_engineering"].transform(X_raw)
    X_proc = fitted_pipeline.named_steps["preprocessor"].transform(X_eng)

    selector = fitted_pipeline.named_steps.get("feature_selector")
    if selector is not None and selector != "passthrough" and hasattr(selector, "transform"):
        X_selected = selector.transform(X_proc)
    else:
        X_selected = X_proc

    feature_names = get_selected_feature_names(fitted_pipeline)
    return pd.DataFrame(X_selected, columns=feature_names, index=X_raw.index)
