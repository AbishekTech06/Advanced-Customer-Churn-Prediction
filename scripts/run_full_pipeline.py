"""End-to-end training, tuning, evaluation, SHAP explainability, and inference runner (Steps 4-9)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_processed_data_dir, get_reports_dir, load_config
from src.explainability.shap_analysis import run_shap_explainability
from src.features.feature_engineering import analyze_engineered_features
from src.features.feature_selection import run_feature_selection_analysis
from src.models.evaluate import evaluate_and_export
from src.models.hyperparameter_tuning import run_hyperparameter_tuning
from src.models.train import train_baseline_models
from scripts.inference_test import run_inference_test


def main() -> int:
    """Execute Steps 4-9 sequentially on D:\\Advanced_ML_Project without data leakage."""
    cfg = load_config()
    processed_dir = get_processed_data_dir(cfg)
    reports_dir = get_reports_dir(cfg)
    figures_dir = PROJECT_ROOT / cfg["explainability"]["figures_dir"]
    shap_figures_dir = figures_dir / "shap"
    models_dir = PROJECT_ROOT / cfg["modeling"]["model_export_dir"]
    best_model_filename = cfg["modeling"]["best_model_filename"]
    target_col = cfg["data"]["target_column"]
    random_state = int(cfg["project"]["random_state"])
    n_splits = int(cfg["cross_validation"]["n_splits"])

    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    print("[STEP 4] Analyzing engineered features on training split...")
    fe_summary = analyze_engineered_features(
        train_df=train_df,
        target_column=target_col,
        report_path=reports_dir / "feature_engineering_report.md",
    )
    print(f"  Original features: {fe_summary['original_features']} -> Post-engineering: {fe_summary['engineered_features_total']}")
    print(f"  Redundant pairs (|r| >= 0.90): {fe_summary['redundant_pairs_ge_0_90']}")

    print("[STEP 5] Running 4-method feature selection analysis on training split...")
    fs_summary = run_feature_selection_analysis(
        train_df=train_df,
        target_column=target_col,
        random_state=random_state,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
    )
    print(
        f"  Total transformed features: {fs_summary['n_total_features']}, "
        f"Selected: {fs_summary['n_selected_features']}, Rejected: {fs_summary['n_rejected_features']}"
    )

    print("[STEP 6] Training & 5-fold CV evaluating baseline Random Forest & XGBoost...")
    baseline_results = train_baseline_models(
        train_df=train_df,
        target_column=target_col,
        n_splits=n_splits,
        random_state=random_state,
    )
    for k, v in baseline_results.items():
        print(f"  {v['label']}: CV ROC-AUC = {v['cv_metrics']['roc_auc']['mean']:.4f} ± {v['cv_metrics']['roc_auc']['std']:.4f}")

    print("[STEP 7] Running GridSearchCV hyperparameter tuning (5-fold StratifiedKFold)...")
    tuned_results = run_hyperparameter_tuning(
        train_df=train_df,
        target_column=target_col,
        n_splits=n_splits,
        random_state=random_state,
        reports_dir=reports_dir,
    )
    for k, v in tuned_results.items():
        print(
            f"  {v['label']}: CV ROC-AUC = {v['cv_metrics']['roc_auc']['mean']:.4f} "
            f"± {v['cv_metrics']['roc_auc']['std']:.4f} | Best Params: {v['best_params']}"
        )

    print("[STEP 8] Comparing CV models, selecting best model, evaluating once on held-out test set & exporting Pickle...")
    eval_summary = evaluate_and_export(
        baseline_results=baseline_results,
        tuned_results=tuned_results,
        train_df=train_df,
        test_df=test_df,
        target_column=target_col,
        models_dir=models_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        best_model_filename=best_model_filename,
    )
    print(f"  Selected Winner: {eval_summary['winner_label']}")
    print(f"  Final Test Metrics: {eval_summary['test_metrics']}")
    print(f"  Exported Model: {eval_summary['model_path']}")

    print("[STEP 9] Running SHAP global & local explainability on final selected model...")
    shap_summary = run_shap_explainability(
        model_path=Path(eval_summary["model_path"]),
        train_df=train_df,
        target_column=target_col,
        shap_figures_dir=shap_figures_dir,
        reports_dir=reports_dir,
        random_state=random_state,
        max_samples=1000,
    )
    print(f"  Explained Classifier: {shap_summary['classifier_class']} ({shap_summary['n_samples_explained']} training samples)")
    print("  Top 5 SHAP features:", [f["feature"] for f in shap_summary["top_10_features"][:5]])

    print("[DEPLOY] Running independent inference test...")
    inf_results = run_inference_test(
        model_path=Path(eval_summary["model_path"]),
        metadata_path=Path(eval_summary["metadata_path"]),
    )
    for row in inf_results:
        print(f"  {row['sample']}: {row['predicted_label']} (prob={row['churn_probability']:.4f}, {row['risk_tier']})")

    pipeline_summary = {
        "feature_engineering": fe_summary,
        "feature_selection": {
            "n_total_features": fs_summary["n_total_features"],
            "n_selected_features": fs_summary["n_selected_features"],
            "n_rejected_features": fs_summary["n_rejected_features"],
        },
        "cv_summary": eval_summary["cv_summary"],
        "winner_label": eval_summary["winner_label"],
        "best_params": eval_summary["best_params"],
        "test_metrics": eval_summary["test_metrics"],
        "test_confusion_matrix": eval_summary["test_confusion_matrix"],
        "top_10_shap_features": shap_summary["top_10_features"],
        "inference_test": inf_results,
    }
    (reports_dir / "pipeline_execution_summary.json").write_text(
        json.dumps(pipeline_summary, indent=2),
        encoding="utf-8",
    )
    print("[DONE] Full Steps 4-9 pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
