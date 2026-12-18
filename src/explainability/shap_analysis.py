"""Global and local SHAP explainability for the final selected churn model."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pipeline import get_selected_feature_names, transform_to_classifier_input


def _extract_positive_shap(
    shap_values: Any,
    expected_value: Any,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP values and expected value to positive class (Churn=1) 2D array & scalar."""
    if isinstance(shap_values, list):
        sv_pos = np.asarray(shap_values[1], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            sv_pos = arr[:, :, 1]
        elif arr.ndim == 2:
            sv_pos = arr
        else:
            raise ValueError(f"Unexpected SHAP values shape: {arr.shape}")

    ev_arr = np.atleast_1d(np.asarray(expected_value, dtype=float))
    base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    return sv_pos, base_val


def run_shap_explainability(
    model_path: Path,
    train_df: pd.DataFrame,
    target_column: str = "Churn",
    shap_figures_dir: Path | None = None,
    reports_dir: Path | None = None,
    random_state: int = 42,
    max_samples: int = 1000,
) -> dict[str, Any]:
    """Compute global and local SHAP explanations for the final selected pipeline.

    Uses a stratified subsample of the training set (up to ``max_samples`` rows)
    to keep TreeExplainer exact and fast without touching test data.
    """
    with model_path.open("rb") as fh:
        pipeline = pickle.load(fh)

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column].astype(int)

    if len(X_train) > max_samples:
        X_explain_raw, _, _, _ = train_test_split(
            X_train,
            y_train,
            train_size=max_samples,
            stratify=y_train,
            random_state=random_state,
        )
    else:
        X_explain_raw = X_train.copy()

    X_trans_df = transform_to_classifier_input(pipeline, X_explain_raw)
    feature_names = get_selected_feature_names(pipeline)
    classifier = pipeline.named_steps["classifier"]

    explainer = shap.TreeExplainer(classifier)
    raw_sv = explainer.shap_values(X_trans_df)
    sv_pos, base_value = _extract_positive_shap(raw_sv, explainer.expected_value)

    mean_abs_shap = np.abs(sv_pos).mean(axis=0)
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.round(mean_abs_shap, 6),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    top10_df = importance_df.head(10).copy()

    # Select representative high-risk and low-risk customers from X_explain_raw
    probs = pipeline.predict_proba(X_explain_raw)[:, 1]
    high_pos = int(np.argmax(probs))
    low_pos = int(np.argmin(probs))

    local_explanations = {
        "high_risk": _summarize_local_prediction(
            X_raw_row=X_explain_raw.iloc[high_pos],
            shap_row=sv_pos[high_pos],
            feature_names=feature_names,
            predicted_prob=float(probs[high_pos]),
            base_value=base_value,
        ),
        "low_risk": _summarize_local_prediction(
            X_raw_row=X_explain_raw.iloc[low_pos],
            shap_row=sv_pos[low_pos],
            feature_names=feature_names,
            predicted_prob=float(probs[low_pos]),
            base_value=base_value,
        ),
    }

    if shap_figures_dir is not None:
        shap_figures_dir.mkdir(parents=True, exist_ok=True)
        _save_global_shap_plots(
            sv_pos=sv_pos,
            X_trans_df=X_trans_df,
            top10_df=top10_df,
            shap_figures_dir=shap_figures_dir,
        )
        _save_local_waterfall_plot(
            sv_row=sv_pos[high_pos],
            base_value=base_value,
            X_row=X_trans_df.iloc[high_pos],
            feature_names=feature_names,
            title=f"Local SHAP Explanation — High-Risk Customer (Predicted Churn Prob = {probs[high_pos]:.2%})",
            output_path=shap_figures_dir / "shap_local_high_risk_waterfall.png",
        )
        _save_local_waterfall_plot(
            sv_row=sv_pos[low_pos],
            base_value=base_value,
            X_row=X_trans_df.iloc[low_pos],
            feature_names=feature_names,
            title=f"Local SHAP Explanation — Low-Risk Customer (Predicted Churn Prob = {probs[low_pos]:.2%})",
            output_path=shap_figures_dir / "shap_local_low_risk_waterfall.png",
        )

    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        top10_df.to_csv(reports_dir / "shap_top10_features.csv", index=False)
        payload = {
            "classifier_class": classifier.__class__.__name__,
            "n_samples_explained": int(len(X_trans_df)),
            "n_features_explained": len(feature_names),
            "base_value": round(base_value, 6),
            "top_10_features": top10_df.to_dict(orient="records"),
            "local_explanations": local_explanations,
        }
        (reports_dir / "shap_summary.json").write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        _write_shap_report(
            payload=payload,
            output_path=reports_dir / "shap_report.md",
        )

    return {
        "classifier_class": classifier.__class__.__name__,
        "n_samples_explained": int(len(X_trans_df)),
        "top_10_features": top10_df.to_dict(orient="records"),
        "local_explanations": local_explanations,
    }


def _summarize_local_prediction(
    X_raw_row: pd.Series,
    shap_row: np.ndarray,
    feature_names: list[str],
    predicted_prob: float,
    base_value: float,
) -> dict[str, Any]:
    contrib_df = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_value": shap_row,
        }
    )
    pos_drivers = (
        contrib_df[contrib_df["shap_value"] > 0]
        .sort_values("shap_value", ascending=False)
        .head(5)
    )
    neg_drivers = (
        contrib_df[contrib_df["shap_value"] < 0]
        .sort_values("shap_value", ascending=True)
        .head(5)
    )
    return {
        "predicted_churn_probability": round(predicted_prob, 4),
        "base_value": round(base_value, 4),
        "key_profile": {
            "tenure": int(X_raw_row["tenure"]),
            "Contract": str(X_raw_row["Contract"]),
            "InternetService": str(X_raw_row["InternetService"]),
            "PaymentMethod": str(X_raw_row["PaymentMethod"]),
            "MonthlyCharges": float(X_raw_row["MonthlyCharges"]),
            "TotalCharges": float(X_raw_row["TotalCharges"]),
        },
        "top_positive_contributors": [
            {"feature": str(r["feature"]), "shap_value": round(float(r["shap_value"]), 4)}
            for _, r in pos_drivers.iterrows()
        ],
        "top_negative_contributors": [
            {"feature": str(r["feature"]), "shap_value": round(float(r["shap_value"]), 4)}
            for _, r in neg_drivers.iterrows()
        ],
    }


def _save_global_shap_plots(
    sv_pos: np.ndarray,
    X_trans_df: pd.DataFrame,
    top10_df: pd.DataFrame,
    shap_figures_dir: Path,
) -> None:
    # 1. Beeswarm summary plot
    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv_pos, X_trans_df, max_display=15, show=False)
    plt.title("SHAP Summary Plot (Global Feature Impact on Churn)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(shap_figures_dir / "shap_summary_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Global SHAP bar plot
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(sv_pos, X_trans_df, plot_type="bar", max_display=15, show=False)
    plt.title("SHAP Global Feature Importance (Mean |SHAP Value|)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(shap_figures_dir / "shap_bar_global_importance.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 3. Clean Top 10 churn-driving features bar chart
    ordered = top10_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    bars = ax.barh(ordered["feature"], ordered["mean_abs_shap"], color="#2471a3", edgecolor="#1b2631")
    for bar, val in zip(bars, ordered["mean_abs_shap"]):
        ax.text(val + ordered["mean_abs_shap"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    ax.set_xlim(0, ordered["mean_abs_shap"].max() * 1.18)
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title("Top 10 Churn-Driving Features (SHAP Global Importance)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(shap_figures_dir / "shap_top10_features.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _save_local_waterfall_plot(
    sv_row: np.ndarray,
    base_value: float,
    X_row: pd.Series,
    feature_names: list[str],
    title: str,
    output_path: Path,
) -> None:
    exp = shap.Explanation(
        values=np.asarray(sv_row, dtype=float),
        base_values=float(base_value),
        data=np.round(np.asarray(X_row.values, dtype=float), 3),
        feature_names=feature_names,
    )
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.title(title, fontsize=11.5, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def _write_shap_report(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# SHAP Explainability Report",
        "",
        f"- **Explained Classifier:** `{payload['classifier_class']}`",
        f"- **Training Samples Explained:** `{payload['n_samples_explained']}`",
        f"- **Transformed & Selected Features:** `{payload['n_features_explained']}`",
        f"- **Model Base Value (Expected Output):** `{payload['base_value']:.4f}`",
        "",
        "## 1. Top 10 Global Churn-Driving Features",
        "| Rank | Feature | Mean |SHAP| Value |",
        "| ---: | --- | ---: |",
    ]
    for idx, row in enumerate(payload["top_10_features"], start=1):
        lines.append(f"| {idx} | `{row['feature']}` | {row['mean_abs_shap']:.4f} |")

    for key, heading in (
        ("high_risk", "High-Risk Customer Case"),
        ("low_risk", "Low-Risk Customer Case"),
    ):
        loc = payload["local_explanations"][key]
        lines.extend(
            [
                "",
                f"## 2. Local Explainability: {heading}",
                f"- **Predicted Churn Probability:** `{loc['predicted_churn_probability']:.2%}`",
                f"- **Customer Profile:** `{loc['key_profile']}`",
                "- **Top Positive Contributions (Pushing Toward Churn):**",
            ]
        )
        for item in loc["top_positive_contributors"]:
            lines.append(f"  - `{item['feature']}`: `+{item['shap_value']:.4f}`")
        lines.append("- **Top Negative Contributions (Pushing Toward Retention):**")
        for item in loc["top_negative_contributors"]:
            lines.append(f"  - `{item['feature']}`: `{item['shap_value']:.4f}`")

    lines.extend(
        [
            "",
            "## 3. Generated SHAP Visualizations (`reports/figures/shap/`)",
            "- `shap_summary_beeswarm.png`",
            "- `shap_bar_global_importance.png`",
            "- `shap_top10_features.png`",
            "- `shap_local_high_risk_waterfall.png`",
            "- `shap_local_low_risk_waterfall.png`",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
