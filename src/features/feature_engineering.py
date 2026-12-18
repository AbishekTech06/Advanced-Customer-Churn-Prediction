"""Domain-driven, leakage-free customer churn feature engineering."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SERVICE_COLUMNS: tuple[str, ...] = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

CONTRACT_MONTHS_MAP: dict[str, int] = {
    "Month-to-month": 1,
    "One year": 12,
    "Two year": 24,
}

ENGINEERED_FEATURE_DOCS: dict[str, str] = {
    "AvgMonthlySpend": (
        "Effective historical monthly expenditure: TotalCharges / tenure when tenure > 0, "
        "otherwise MonthlyCharges."
    ),
    "TenureGroup": (
        "Customer lifecycle cohort ('0-12m', '13-24m', '25-48m', '49-72m') capturing "
        "non-linear early-tenure churn risk."
    ),
    "ServiceCount": (
        "Total count of active subscribed services ('Yes' across Phone, MultipleLines, "
        "OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies)."
    ),
    "ContractDurationMonths": (
        "Ordinal contract commitment length in months (Month-to-month=1, One year=12, Two year=24)."
    ),
    "BillingDelta": (
        "TotalCharges minus (tenure * MonthlyCharges), capturing price changes or promotional "
        "expiry without introducing near-1.0 collinearity with TotalCharges."
    ),
    "IsElectronicCheck": (
        "Binary payment behavior flag (1 if PaymentMethod == 'Electronic check', else 0)."
    ),
    "IsAutoPay": (
        "Binary automatic payment indicator (1 if PaymentMethod uses automatic bank transfer or credit card)."
    ),
    "HasProtectionAddon": (
        "Binary indicator equal to 1 if the customer subscribes to OnlineSecurity or TechSupport."
    ),
}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise deterministic feature engineering transformer (zero data leakage)."""

    def __init__(self) -> None:
        self.feature_names_out_: list[str] = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEngineer":
        """Validate schema and record output feature names (learns no data statistics)."""
        df = self._ensure_dataframe(X)
        transformed = self._create_features(df)
        self.feature_names_out_ = list(transformed.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic customer feature engineering row-by-row."""
        df = self._ensure_dataframe(X)
        return self._create_features(df)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return engineered output column names."""
        return np.asarray(self.feature_names_out_, dtype=object)

    @staticmethod
    def _ensure_dataframe(X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        raise TypeError("FeatureEngineer expects a pandas DataFrame with named columns.")

    @staticmethod
    def _create_features(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        # Ensure TotalCharges is numeric even during standalone inference records
        if "TotalCharges" in out.columns:
            tc = pd.to_numeric(
                out["TotalCharges"].astype(str).str.strip().replace("", np.nan),
                errors="coerce",
            )
            if "tenure" in out.columns:
                tc = tc.fillna(0.0).where(~(tc.isna() & (out["tenure"] == 0)), 0.0)
            out["TotalCharges"] = tc.astype(float)

        tenure = pd.to_numeric(out["tenure"], errors="coerce").fillna(0.0)
        monthly = pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0.0)
        total = pd.to_numeric(out["TotalCharges"], errors="coerce").fillna(0.0)

        # 1. Average monthly spending
        out["AvgMonthlySpend"] = np.where(tenure > 0, total / np.maximum(tenure, 1.0), monthly).astype(float)

        # 2. Tenure groups
        out["TenureGroup"] = pd.cut(
            tenure,
            bins=[-1, 12, 24, 48, 10_000],
            labels=["0-12m", "13-24m", "25-48m", "49-72m"],
        ).astype(str)

        # 3. Service count
        present_services = [col for col in SERVICE_COLUMNS if col in out.columns]
        out["ServiceCount"] = sum((out[col].astype(str) == "Yes").astype(int) for col in present_services)

        # 4. Contract duration category (numeric months)
        out["ContractDurationMonths"] = (
            out["Contract"].astype(str).map(CONTRACT_MONTHS_MAP).fillna(1).astype(int)
        )

        # 5. Total service expenditure delta (avoids >0.99 collinearity of tenure * MonthlyCharges)
        expected_expenditure = tenure * monthly
        out["BillingDelta"] = (total - expected_expenditure).astype(float)

        # 6. Payment behavior indicators
        payment_str = out["PaymentMethod"].astype(str)
        out["IsElectronicCheck"] = (payment_str == "Electronic check").astype(int)
        out["IsAutoPay"] = payment_str.str.contains("automatic", case=False, na=False).astype(int)

        # 7. Security / tech support bundle indicator
        has_sec = out["OnlineSecurity"].astype(str) == "Yes"
        has_tech = out["TechSupport"].astype(str) == "Yes"
        out["HasProtectionAddon"] = (has_sec | has_tech).astype(int)

        return out


def analyze_engineered_features(
    train_df: pd.DataFrame,
    target_column: str = "Churn",
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate engineered features on training data only and check redundancy."""
    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]

    engineer = FeatureEngineer()
    X_eng = engineer.fit_transform(X_train)

    numeric_cols = X_eng.select_dtypes(include=[np.number]).columns.tolist()
    corr_matrix = X_eng[numeric_cols].corr().abs()

    redundant_pairs: list[tuple[str, str, float]] = []
    for i, col_a in enumerate(numeric_cols):
        for col_b in numeric_cols[i + 1 :]:
            corr_val = float(corr_matrix.loc[col_a, col_b])
            if corr_val >= 0.90:
                redundant_pairs.append((col_a, col_b, round(corr_val, 4)))

    # Check hypothetical ExpectedTotalSpend redundancy explicitly for documentation
    expected_total = X_train["tenure"] * X_train["MonthlyCharges"]
    expected_vs_total_corr = float(expected_total.corr(X_train["TotalCharges"]))

    tenure_group_rates = (
        pd.DataFrame({"TenureGroup": X_eng["TenureGroup"], target_column: y_train})
        .groupby("TenureGroup")[target_column]
        .agg(Count="count", ChurnRate=lambda s: round(float(s.mean()) * 100, 2))
    )

    eng_numeric = [
        "AvgMonthlySpend",
        "ServiceCount",
        "ContractDurationMonths",
        "BillingDelta",
        "IsElectronicCheck",
        "IsAutoPay",
        "HasProtectionAddon",
    ]
    eng_summary = X_eng[eng_numeric].describe().round(3).T
    eng_target_corr = X_eng[eng_numeric].corrwith(y_train).round(4)

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Feature Engineering Report (Training Set Only)",
            "",
            f"- **Training Samples:** {len(train_df)}",
            f"- **Original Feature Count:** {X_train.shape[1]}",
            f"- **Post-Engineering Feature Count:** {X_eng.shape[1]} (+{X_eng.shape[1] - X_train.shape[1]} engineered features)",
            "",
            "## 1. Engineered Features & Rationale",
            "| Feature | Description |",
            "| --- | --- |",
        ]
        for feat, desc in ENGINEERED_FEATURE_DOCS.items():
            lines.append(f"| `{feat}` | {desc} |")

        lines.extend(
            [
                "",
                "## 2. Numerical Engineered Feature Statistics & Correlation with `Churn`",
                "| Feature | Mean | Std | Min | Median | Max | Pearson `r` vs Churn |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for feat in eng_numeric:
            row = eng_summary.loc[feat]
            lines.append(
                f"| `{feat}` | {row['mean']:.3f} | {row['std']:.3f} | {row['min']:.3f} | "
                f"{row['50%']:.3f} | {row['max']:.3f} | {eng_target_corr[feat]:+.4f} |"
            )

        lines.extend(
            [
                "",
                "## 3. `TenureGroup` Churn Breakdown",
                "| TenureGroup | Count | Churn Rate (%) |",
                "| --- | ---: | ---: |",
            ]
        )
        for grp in ("0-12m", "13-24m", "25-48m", "49-72m"):
            if grp in tenure_group_rates.index:
                r = tenure_group_rates.loc[grp]
                lines.append(f"| `{grp}` | {int(r['Count'])} | {r['ChurnRate']:.2f}% |")

        lines.extend(
            [
                "",
                "## 4. Redundancy & Collinearity Verification",
                f"- Correlation between raw `TotalCharges` and naive `tenure * MonthlyCharges`: **`r = {expected_vs_total_corr:.4f}`**.",
                "- Because naive `tenure * MonthlyCharges` is nearly identical to `TotalCharges`, we excluded it and engineered `BillingDelta = TotalCharges - (tenure * MonthlyCharges)` instead.",
                f"- Numerical feature pairs with `|r| >= 0.90` after engineering: **{redundant_pairs or 'None'}**.",
                "",
            ]
        )
        report_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "original_features": int(X_train.shape[1]),
        "engineered_features_total": int(X_eng.shape[1]),
        "added_features": list(ENGINEERED_FEATURE_DOCS.keys()),
        "redundant_pairs_ge_0_90": redundant_pairs,
        "naive_expected_spend_corr_with_total_charges": round(expected_vs_total_corr, 4),
        "target_correlations": eng_target_corr.to_dict(),
    }
