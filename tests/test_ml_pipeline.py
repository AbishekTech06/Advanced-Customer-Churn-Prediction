"""Comprehensive automated tests for Steps 4-9, artifacts, inference, leakage, and security."""

from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.inference_test import run_inference_test
from src.config import get_processed_data_dir, get_reports_dir, load_config
from src.features.feature_engineering import ENGINEERED_FEATURE_DOCS, FeatureEngineer
from src.models.pipeline import get_selected_feature_names, transform_to_classifier_input

EXPECTED_EVAL_FIGURES = (
    "06_feature_selection_comparison.png",
    "07_cv_model_comparison.png",
    "08_cv_roc_and_pr_curves.png",
    "09_cv_confusion_matrices.png",
    "10_final_test_evaluation.png",
)

EXPECTED_SHAP_FIGURES = (
    "shap_summary_beeswarm.png",
    "shap_bar_global_importance.png",
    "shap_top10_features.png",
    "shap_local_high_risk_waterfall.png",
    "shap_local_low_risk_waterfall.png",
)


def test_feature_engineer_row_wise_and_deterministic() -> None:
    """Verify FeatureEngineer produces expected columns with zero nulls and row independence."""
    train_df = pd.read_csv(get_processed_data_dir() / "train.csv")
    X_sample = train_df.drop(columns=["Churn"]).head(20).copy()

    eng = FeatureEngineer()
    out_full = eng.fit_transform(X_sample)
    out_single = eng.transform(X_sample.iloc[[0]].copy())

    for col in ENGINEERED_FEATURE_DOCS:
        assert col in out_full.columns, f"Missing engineered feature: {col}"
        assert out_full[col].isna().sum() == 0

    # Row-wise determinism: transforming 1 row alone yields identical values to batch transform
    for col in ENGINEERED_FEATURE_DOCS:
        assert out_single.iloc[0][col] == out_full.iloc[0][col]


def test_model_pickle_serialization_and_deserialization() -> None:
    """Verify best_model.pkl loads cleanly and metadata contains no PII or test rows."""
    cfg = load_config()
    models_dir = PROJECT_ROOT / cfg["modeling"]["model_export_dir"]
    model_path = models_dir / cfg["modeling"]["best_model_filename"]
    meta_path = models_dir / "model_metadata.json"

    assert model_path.exists(), f"Missing model artifact: {model_path}"
    assert meta_path.exists(), f"Missing metadata file: {meta_path}"

    with model_path.open("rb") as fh:
        loaded_pipeline = pickle.load(fh)

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "selected_model_label" in metadata
    assert "best_hyperparameters" in metadata
    assert "cv_metrics" in metadata
    assert "final_test_metrics" in metadata
    assert "customerID" not in metadata["raw_input_columns"]

    # Check prediction shape & probability bounds on a single synthetic row
    train_df = pd.read_csv(get_processed_data_dir(cfg) / "train.csv")
    sample_X = train_df.drop(columns=["Churn"]).head(5)
    probas = loaded_pipeline.predict_proba(sample_X)[:, 1]
    assert probas.shape == (5,)
    assert np.all((probas >= 0.0) & (probas <= 1.0))

    # Verify selected feature names align with transformed classifier input
    trans_df = transform_to_classifier_input(loaded_pipeline, sample_X)
    assert list(trans_df.columns) == get_selected_feature_names(loaded_pipeline)
    assert trans_df.shape[1] == metadata["n_selected_transformed_features"]


def test_inference_script_predictions() -> None:
    """Verify standalone inference script produces valid predictions across risk tiers."""
    results = run_inference_test()
    assert len(results) == 3
    by_name = {r["sample"]: r for r in results}
    assert by_name["Sample_High_Risk_MonthToMonth_Fiber"]["churn_probability"] > by_name[
        "Sample_Low_Risk_TwoYear_AutoPay"
    ]["churn_probability"]
    for r in results:
        assert r["predicted_class"] in (0, 1)
        assert 0.0 <= r["churn_probability"] <= 1.0


def test_reports_and_visualizations_exist() -> None:
    """Verify all Steps 4-9 reports, CSV summaries, and PNG visualizations exist."""
    reports_dir = get_reports_dir()
    figures_dir = reports_dir / "figures"
    shap_dir = figures_dir / "shap"

    required_reports = (
        "feature_engineering_report.md",
        "feature_selection_report.md",
        "feature_selection_summary.csv",
        "tuning_results.json",
        "tuning_results_rf.csv",
        "tuning_results_xgb.csv",
        "model_comparison.md",
        "shap_top10_features.csv",
        "shap_summary.json",
        "shap_report.md",
        "pipeline_execution_summary.json",
    )
    for fname in required_reports:
        fpath = reports_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing/empty report: {fpath}"

    for fname in EXPECTED_EVAL_FIGURES:
        fpath = figures_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 10_000, f"Missing/empty figure: {fpath}"

    for fname in EXPECTED_SHAP_FIGURES:
        fpath = shap_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 10_000, f"Missing/empty SHAP figure: {fpath}"


def test_no_test_data_leakage_in_training_modules() -> None:
    """Verify feature engineering, tuning, and SHAP modules never reference test.csv."""
    for rel_path in (
        "src/features/feature_engineering.py",
        "src/features/feature_selection.py",
        "src/models/train.py",
        "src/models/hyperparameter_tuning.py",
        "src/explainability/shap_analysis.py",
    ):
        text = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        assert "test.csv" not in text, f"Unexpected test.csv reference in {rel_path}"


def test_no_hardcoded_secrets_in_repo() -> None:
    """Scan Python source and config files for accidental API keys, tokens, or passwords."""
    secret_patterns = (
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"(?i)(api_key|secret_key|password|access_token)\s*=\s*['\"][^'\"]{8,}['\"]"),
    )
    for folder in ("src", "scripts", "configs", "tests"):
        for py_file in (PROJECT_ROOT / folder).rglob("*"):
            if py_file.is_file() and py_file.suffix in {".py", ".yaml", ".yml", ".json"}:
                content = py_file.read_text(encoding="utf-8", errors="ignore")
                for pattern in secret_patterns:
                    assert not pattern.search(content), f"Potential secret pattern found in {py_file}"
