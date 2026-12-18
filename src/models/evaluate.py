"""Rigorous CV comparison, final held-out test evaluation, plots, and Pickle export."""

from __future__ import annotations

import hashlib
import json
import pickle
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pipeline import get_selected_feature_names


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """Compute standard binary classification metrics."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
    }


def select_best_model_from_cv(all_models: dict[str, Any]) -> str:
    """Select winning model key strictly from 5-fold CV ROC-AUC mean (tie-break F1)."""
    best_key = max(
        all_models.keys(),
        key=lambda k: (
            all_models[k]["cv_metrics"]["roc_auc"]["mean"],
            all_models[k]["cv_metrics"]["f1"]["mean"],
        ),
    )
    return best_key


def evaluate_and_export(
    baseline_results: dict[str, Any],
    tuned_results: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str = "Churn",
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    figures_dir: Path | None = None,
    best_model_filename: str = "best_model.pkl",
) -> dict[str, Any]:
    """Compare CV models, evaluate winner once on held-out test set, save artifacts & reports."""
    all_models: dict[str, Any] = {}
    all_models.update(baseline_results)
    all_models.update(tuned_results)

    y_train = train_df[target_column].astype(int).values
    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column].astype(int).values

    # 1. Select best model strictly from training CV (zero test leakage)
    winner_key = select_best_model_from_cv(all_models)
    winner = all_models[winner_key]
    best_pipeline = winner["pipeline"]

    # 2. Final one-time evaluation on untouched 20% test split
    test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= 0.5).astype(int)
    test_metrics = compute_classification_metrics(y_test, test_pred, test_proba)
    test_cm = confusion_matrix(y_test, test_pred)
    test_cls_report = classification_report(
        y_test,
        test_pred,
        target_names=["No Churn (0)", "Churn (1)"],
        digits=4,
    )

    selected_features = get_selected_feature_names(best_pipeline)

    # 3. Generate comparison & final evaluation visualizations
    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)
        _plot_cv_comparison(all_models, figures_dir / "07_cv_model_comparison.png")
        _plot_cv_roc_pr(all_models, y_train, figures_dir / "08_cv_roc_and_pr_curves.png")
        _plot_cv_confusion_matrices(all_models, y_train, figures_dir / "09_cv_confusion_matrices.png")
        _plot_final_test_evaluation(
            winner_label=winner["label"],
            y_test=y_test,
            test_pred=test_pred,
            test_proba=test_proba,
            test_cm=test_cm,
            test_metrics=test_metrics,
            output_path=figures_dir / "10_final_test_evaluation.png",
        )

    # 4. Export best model via Pickle and clean metadata (zero PII / test rows)
    model_path: Path | None = None
    metadata_path: Path | None = None
    model_sha256 = ""
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / best_model_filename
        best_pipeline.memory = None
        with model_path.open("wb") as fh:
            pickle.dump(best_pipeline, fh)

        digest = hashlib.sha256()
        with model_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        model_sha256 = digest.hexdigest()

        metadata = {
            "project": "Advanced Customer Churn Prediction Using Explainable AI",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "selected_model_key": winner_key,
            "selected_model_label": winner["label"],
            "model_type": winner["model_name"],
            "best_hyperparameters": winner.get("best_params", "default"),
            "cv_strategy": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "cv_metrics": winner["cv_metrics"],
            "final_test_metrics": test_metrics,
            "test_confusion_matrix": test_cm.tolist(),
            "raw_input_columns": list(X_test.columns),
            "n_selected_transformed_features": len(selected_features),
            "selected_transformed_features": selected_features,
            "artifact_filename": best_model_filename,
            "artifact_sha256": model_sha256,
            "environment": {
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "xgboost": xgboost.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
        }
        metadata_path = models_dir / "model_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 5. Write reports/model_comparison.md
    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        _write_model_comparison_report(
            all_models=all_models,
            winner_key=winner_key,
            test_metrics=test_metrics,
            test_cm=test_cm,
            test_cls_report=test_cls_report,
            selected_features=selected_features,
            output_path=reports_dir / "model_comparison.md",
        )

    return {
        "winner_key": winner_key,
        "winner_label": winner["label"],
        "winner_model_name": winner["model_name"],
        "best_params": winner.get("best_params", {}),
        "cv_summary": {k: v["cv_metrics"] for k, v in all_models.items()},
        "test_metrics": test_metrics,
        "test_confusion_matrix": test_cm.tolist(),
        "test_classification_report": test_cls_report,
        "n_selected_features": len(selected_features),
        "selected_features": selected_features,
        "model_path": str(model_path) if model_path else None,
        "metadata_path": str(metadata_path) if metadata_path else None,
        "model_sha256": model_sha256,
    }


def _plot_cv_comparison(all_models: dict[str, Any], output_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    model_keys = list(all_models.keys())
    colors = ["#7fb3d5", "#82e0aa", "#2471a3", "#1e8449"]

    x = np.arange(len(metrics))
    width = 0.19

    fig, ax = plt.subplots(figsize=(13, 6))
    for i, key in enumerate(model_keys):
        means = [all_models[key]["cv_metrics"][m]["mean"] for m in metrics]
        stds = [all_models[key]["cv_metrics"][m]["std"] for m in metrics]
        offset = (i - (len(model_keys) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=all_models[key]["label"],
            color=colors[i % len(colors)],
            edgecolor="#1b2631",
        )
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11, fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("5-Fold Stratified CV Score")
    ax.set_title(
        "5-Fold Stratified CV Comparison: Baseline vs Tuned Models (Training Set Only)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_cv_roc_pr(all_models: dict[str, Any], y_train: np.ndarray, output_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 5.8))
    colors = ["#7fb3d5", "#82e0aa", "#2471a3", "#1e8449"]
    styles = ["--", "--", "-", "-"]

    for (key, info), color, ls in zip(all_models.items(), colors, styles):
        proba = info["oof_proba"]
        fpr, tpr, _ = roc_curve(y_train, proba)
        roc_val = info["cv_metrics"]["roc_auc"]["mean"]
        ax_roc.plot(fpr, tpr, linestyle=ls, linewidth=2.0, color=color, label=f"{info['label']} (CV AUC={roc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_train, proba)
        pr_val = info["cv_metrics"]["pr_auc"]["mean"]
        ax_pr.plot(rec, prec, linestyle=ls, linewidth=2.0, color=color, label=f"{info['label']} (CV PR-AUC={pr_val:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Random Chance")
    ax_roc.set_title("5-Fold CV Out-of-Fold ROC Curves", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8.5)

    baseline_pr = float(y_train.mean())
    ax_pr.axhline(baseline_pr, color="gray", linestyle=":", linewidth=1.2, label=f"No-Skill ({baseline_pr:.3f})")
    ax_pr.set_title("5-Fold CV Out-of-Fold Precision-Recall Curves", fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Training-Set Cross-Validation ROC & Precision-Recall Comparison", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_cv_confusion_matrices(all_models: dict[str, Any], y_train: np.ndarray, output_path: Path) -> None:
    sns.set_theme(style="white")
    keys = ["baseline_rf", "baseline_xgb", "tuned_rf", "tuned_xgb"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    for ax, key in zip(axes.flatten(), keys):
        info = all_models[key]
        cm = confusion_matrix(y_train, info["oof_pred"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["No Churn (0)", "Churn (1)"],
            yticklabels=["No Churn (0)", "Churn (1)"],
            ax=ax,
        )
        ax.set_title(f"{info['label']}\n(5-Fold OOF)", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("5-Fold CV Out-of-Fold Confusion Matrices (Training Set)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_final_test_evaluation(
    winner_label: str,
    y_test: np.ndarray,
    test_pred: np.ndarray,
    test_proba: np.ndarray,
    test_cm: np.ndarray,
    test_metrics: dict[str, float],
    output_path: Path,
) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    sns.heatmap(
        test_cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        cbar=False,
        xticklabels=["No Churn (0)", "Churn (1)"],
        yticklabels=["No Churn (0)", "Churn (1)"],
        ax=axes[0],
    )
    axes[0].set_title("Held-Out Test Confusion Matrix", fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    fpr, tpr, _ = roc_curve(y_test, test_proba)
    axes[1].plot(fpr, tpr, color="#1e8449", linewidth=2.2, label=f"ROC-AUC = {test_metrics['roc_auc']:.4f}")
    axes[1].plot([0, 1], [0, 1], "k:", linewidth=1.1)
    axes[1].set_title("Test Set ROC Curve", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    prec, rec, _ = precision_recall_curve(y_test, test_proba)
    axes[2].plot(rec, prec, color="#2471a3", linewidth=2.2, label=f"PR-AUC = {test_metrics['pr_auc']:.4f}")
    axes[2].axhline(float(y_test.mean()), color="gray", linestyle=":", linewidth=1.1, label=f"Baseline = {y_test.mean():.3f}")
    axes[2].set_title("Test Set Precision-Recall Curve", fontweight="bold")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].legend(loc="upper right")

    fig.suptitle(
        f"Final Held-Out Test Evaluation — {winner_label} (n={len(y_test)})",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_model_comparison_report(
    all_models: dict[str, Any],
    winner_key: str,
    test_metrics: dict[str, float],
    test_cm: np.ndarray,
    test_cls_report: str,
    selected_features: list[str],
    output_path: Path,
) -> None:
    winner = all_models[winner_key]
    lines = [
        "# Model Comparison & Final Evaluation Report",
        "",
        "**Validation Protocol:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` executed strictly on `data/processed/train.csv` (`n = 5,634`).  ",
        "**Anti-Leakage Guarantee:** All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) and feature selection (`SelectFromModel`) were fit exclusively inside each CV training fold. The 20% held-out test set (`n = 1,409`) was evaluated **only once** after final model selection.",
        "",
        "## 1. 5-Fold Stratified Cross-Validation Results (Mean ± Std)",
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for key in ("baseline_rf", "baseline_xgb", "tuned_rf", "tuned_xgb"):
        info = all_models[key]
        m = info["cv_metrics"]
        prefix = "**" if key == winner_key else ""
        suffix = "** (Selected)" if key == winner_key else ""
        lines.append(
            f"| {prefix}{info['label']}{suffix} | "
            f"{m['accuracy']['mean']:.4f} ± {m['accuracy']['std']:.4f} | "
            f"{m['precision']['mean']:.4f} ± {m['precision']['std']:.4f} | "
            f"{m['recall']['mean']:.4f} ± {m['recall']['std']:.4f} | "
            f"{m['f1']['mean']:.4f} ± {m['f1']['std']:.4f} | "
            f"{m['roc_auc']['mean']:.4f} ± {m['roc_auc']['std']:.4f} | "
            f"{m['pr_auc']['mean']:.4f} ± {m['pr_auc']['std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Best Hyperparameters (`GridSearchCV`)",
        ]
    )
    for key in ("tuned_rf", "tuned_xgb"):
        info = all_models[key]
        lines.append(f"- **{info['label']}** (`{info['n_candidates']}` combinations evaluated): `{info.get('best_params', {})}`")

    lines.extend(
        [
            "",
            f"## 3. Selected Model & Held-Out Test Evaluation (`{winner['label']}`)",
            f"- **Selection Criterion:** Highest 5-fold CV ROC-AUC (`{winner['cv_metrics']['roc_auc']['mean']:.4f} ± {winner['cv_metrics']['roc_auc']['std']:.4f}`).",
            f"- **Selected Transformed Features Entering Classifier:** {len(selected_features)}",
            "",
            "| Metric | Held-Out Test Score (`n = 1,409`) |",
            "| --- | ---: |",
            f"| Accuracy | {test_metrics['accuracy']:.4f} |",
            f"| Precision | {test_metrics['precision']:.4f} |",
            f"| Recall | {test_metrics['recall']:.4f} |",
            f"| F1-Score | {test_metrics['f1']:.4f} |",
            f"| ROC-AUC | {test_metrics['roc_auc']:.4f} |",
            f"| PR-AUC | {test_metrics['pr_auc']:.4f} |",
            "",
            "### Test Set Confusion Matrix",
            "```text",
            f"[[TN={test_cm[0, 0]}, FP={test_cm[0, 1]}],",
            f" [FN={test_cm[1, 0]}, TP={test_cm[1, 1]}]]",
            "```",
            "",
            "### Test Set Classification Report",
            "```text",
            test_cls_report.strip(),
            "```",
            "",
            "## 4. Generated Visualizations",
            "- `reports/figures/07_cv_model_comparison.png`",
            "- `reports/figures/08_cv_roc_and_pr_curves.png`",
            "- `reports/figures/09_cv_confusion_matrices.png`",
            "- `reports/figures/10_final_test_evaluation.png`",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
