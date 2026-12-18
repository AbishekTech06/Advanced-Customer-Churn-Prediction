"""Multi-method feature selection analysis and pipeline-safe selector."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import FeatureEngineer


def build_base_preprocessor(X_sample: pd.DataFrame) -> ColumnTransformer:
    """Create a ColumnTransformer for numerical and categorical features."""
    numeric_cols = X_sample.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_sample.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline_feature_selector(
    random_state: int = 42,
    threshold: str = "0.25*mean",
) -> SelectFromModel:
    """Create a fold-safe SelectFromModel estimator for inside-CV pipelines."""
    base_estimator = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    return SelectFromModel(estimator=base_estimator, threshold=threshold)


def run_feature_selection_analysis(
    train_df: pd.DataFrame,
    target_column: str = "Churn",
    random_state: int = 42,
    reports_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare Mutual Information, RF Importance, Permutation Importance, and Correlation on train data only.

    Test data is never accessed. Permutation importance uses an internal stratified
    validation split carved strictly out of ``train_df``.
    """
    X_raw = train_df.drop(columns=[target_column])
    y = train_df[target_column].astype(int)

    # Engineer features (deterministic row-wise)
    engineer = FeatureEngineer()
    X_eng = engineer.fit_transform(X_raw)

    # Internal train/val split strictly within training set for unbiased permutation importance
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_eng,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_base_preprocessor(X_tr)
    X_tr_proc = preprocessor.fit_transform(X_tr)
    X_val_proc = preprocessor.transform(X_val)
    feature_names = list(preprocessor.get_feature_names_out())

    # Full-train preprocessor for MI and correlation analysis on training split
    preprocessor_full = build_base_preprocessor(X_eng)
    X_full_proc = preprocessor_full.fit_transform(X_eng)

    # 1. Mutual Information
    mi_scores = mutual_info_classif(X_full_proc, y, random_state=random_state)

    # 2. Random Forest Feature Importance (fit on internal training subset)
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_tr_proc, y_tr)
    rf_importances = rf.feature_importances_

    # 3. Permutation Importance (evaluated on internal validation subset of train.csv)
    perm_result = permutation_importance(
        rf,
        X_val_proc,
        y_val,
        scoring="roc_auc",
        n_repeats=10,
        random_state=random_state,
        n_jobs=-1,
    )
    perm_importances = perm_result.importances_mean

    # 4. Correlation-based analysis (absolute Pearson r with Churn on training split)
    proc_df = pd.DataFrame(X_full_proc, columns=feature_names)
    corr_with_target = proc_df.corrwith(y.reset_index(drop=True)).abs().fillna(0.0).values

    # Check high inter-feature correlations among encoded training features
    feat_corr = proc_df.corr().abs()
    high_corr_pairs: list[tuple[str, str, float]] = []
    for i, f1 in enumerate(feature_names):
        for f2 in feature_names[i + 1 :]:
            val = float(feat_corr.loc[f1, f2])
            if val >= 0.90:
                high_corr_pairs.append((f1, f2, round(val, 4)))

    # Pipeline selector mask on training split (demonstrating fold-safe threshold)
    selector = build_pipeline_feature_selector(random_state=random_state, threshold="0.25*mean")
    selector.fit(X_full_proc, y)
    selected_mask = selector.get_support()

    summary_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mutual_info": np.round(mi_scores, 6),
            "rf_importance": np.round(rf_importances, 6),
            "permutation_importance": np.round(perm_importances, 6),
            "abs_target_corr": np.round(corr_with_target, 6),
            "selected_by_pipeline": selected_mask,
        }
    )

    # Compute normalized consensus score (0-1 average across the 4 methods)
    for col in ("mutual_info", "rf_importance", "permutation_importance", "abs_target_corr"):
        vals = summary_df[col].clip(lower=0.0)
        denom = vals.max() if vals.max() > 0 else 1.0
        summary_df[f"{col}_norm"] = vals / denom

    summary_df["consensus_score"] = (
        summary_df[
            [
                "mutual_info_norm",
                "rf_importance_norm",
                "permutation_importance_norm",
                "abs_target_corr_norm",
            ]
        ]
        .mean(axis=1)
        .round(4)
    )
    summary_df = summary_df.sort_values("consensus_score", ascending=False).reset_index(drop=True)

    selected_features = summary_df.loc[summary_df["selected_by_pipeline"], "feature"].tolist()
    rejected_features = summary_df.loc[~summary_df["selected_by_pipeline"], "feature"].tolist()

    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        summary_csv = reports_dir / "feature_selection_summary.csv"
        summary_df.to_csv(summary_csv, index=False)

        report_md = reports_dir / "feature_selection_report.md"
        lines = [
            "# Feature Selection Analysis Report (Training Data Only)",
            "",
            f"- **Total Transformed Features Evaluated:** {len(feature_names)}",
            f"- **Selected Features (`SelectFromModel` threshold=`0.25*mean`):** {len(selected_features)}",
            f"- **Rejected Features:** {len(rejected_features)}",
            f"- **Encoded Pairs with `|r| >= 0.90`:** {len(high_corr_pairs)}",
            "",
            "## 1. Top 15 Features by 4-Method Consensus",
            "| Rank | Feature | Mutual Info | RF Importance | Permutation Imp. | |r| vs Churn | Consensus | Selected |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for rank, row in summary_df.head(15).iterrows():
            sel_mark = "Yes" if row["selected_by_pipeline"] else "No"
            lines.append(
                f"| {rank + 1} | `{row['feature']}` | {row['mutual_info']:.4f} | "
                f"{row['rf_importance']:.4f} | {row['permutation_importance']:.4f} | "
                f"{row['abs_target_corr']:.4f} | {row['consensus_score']:.4f} | {sel_mark} |"
            )

        lines.extend(
            [
                "",
                "## 2. Selected Features",
                ", ".join(f"`{f}`" for f in selected_features) if selected_features else "None",
                "",
                "## 3. Rejected Features (Below `0.25*mean` RF Importance Threshold)",
                ", ".join(f"`{f}`" for f in rejected_features) if rejected_features else "None",
                "",
                "## 4. High Pairwise Correlations (`|r| >= 0.90`)",
            ]
        )
        if high_corr_pairs:
            for f1, f2, val in high_corr_pairs:
                lines.append(f"- `{f1}` ↔ `{f2}`: `|r| = {val:.4f}` (e.g., redundant `No internet service` / `No phone service` dummy levels)")
        else:
            lines.append("- None observed.")

        lines.extend(
            [
                "",
                "## 5. Pipeline Integration Note",
                "- In model training and `GridSearchCV`, `SelectFromModel` is placed inside the scikit-learn `Pipeline` so feature selection thresholds and masks are re-learned strictly within each `StratifiedKFold` training fold (zero leakage).",
                "",
            ]
        )
        report_md.write_text("\n".join(lines), encoding="utf-8")

    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)
        _save_feature_selection_plot(summary_df, figures_dir / "06_feature_selection_comparison.png")

    return {
        "n_total_features": len(feature_names),
        "n_selected_features": len(selected_features),
        "n_rejected_features": len(rejected_features),
        "selected_features": selected_features,
        "rejected_features": rejected_features,
        "high_corr_pairs": high_corr_pairs,
        "top_10_consensus": summary_df.head(10)[
            ["feature", "mutual_info", "rf_importance", "permutation_importance", "abs_target_corr", "consensus_score"]
        ].to_dict(orient="records"),
    }


def _save_feature_selection_plot(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot top 12 features across the 4 feature selection methods."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    methods = [
        ("mutual_info", "Mutual Information", "#2a9d8f"),
        ("rf_importance", "Random Forest Importance", "#264653"),
        ("permutation_importance", "Permutation Importance (ROC-AUC)", "#e76f51"),
        ("abs_target_corr", "Absolute Pearson |r| vs Churn", "#457b9d"),
    ]

    for ax, (col, title, color) in zip(axes.flatten(), methods):
        top12 = summary_df.sort_values(col, ascending=False).head(12).iloc[::-1]
        ax.barh(top12["feature"], top12[col], color=color, edgecolor="#1d3557")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Score")
        ax.tick_params(axis="y", labelsize=8.5)
        sns.despine(ax=ax)

    fig.suptitle(
        "Feature Selection Comparison Across 4 Methods (Training Set Only)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
