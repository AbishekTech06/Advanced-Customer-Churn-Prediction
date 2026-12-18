"""Lightweight standalone inference verification script using the exported Pickle pipeline."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROJECT_ROOT as REPO_ROOT


def build_sample_customers() -> list[dict[str, Any]]:
    """Construct representative synthetic customer records (no PII or test data)."""
    return [
        {
            "customer_label": "Sample_High_Risk_MonthToMonth_Fiber",
            "gender": "Female",
            "SeniorCitizen": 1,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 2,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 99.65,
            "TotalCharges": 199.30,
        },
        {
            "customer_label": "Sample_New_Customer_ZeroTenure_BlankTotal",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 0,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "One year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 54.25,
            "TotalCharges": " ",
        },
        {
            "customer_label": "Sample_Low_Risk_TwoYear_AutoPay",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 64,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 68.40,
            "TotalCharges": 4377.60,
        },
    ]


def assign_risk_tier(probability: float) -> str:
    """Categorize predicted churn probability into an actionable risk tier."""
    if probability >= 0.65:
        return "HIGH RISK"
    if probability >= 0.35:
        return "MEDIUM RISK"
    return "LOW RISK"


def run_inference_test(
    model_path: Path | None = None,
    metadata_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load Pickle model independently and score synthetic customer records."""
    resolved_model = model_path or (REPO_ROOT / "models" / "best_model.pkl")
    resolved_meta = metadata_path or (REPO_ROOT / "models" / "model_metadata.json")

    if not resolved_model.exists():
        raise FileNotFoundError(f"Model artifact not found: {resolved_model}")
    if not resolved_meta.exists():
        raise FileNotFoundError(f"Model metadata not found: {resolved_meta}")

    with resolved_model.open("rb") as fh:
        pipeline = pickle.load(fh)
    metadata = json.loads(resolved_meta.read_text(encoding="utf-8"))

    samples = build_sample_customers()
    labels = [s.pop("customer_label") for s in samples]
    input_df = pd.DataFrame(samples)

    expected_cols = metadata["raw_input_columns"]
    assert list(input_df.columns) == expected_cols, (
        f"Column mismatch: {list(input_df.columns)} != {expected_cols}"
    )

    probas = pipeline.predict_proba(input_df)[:, 1]
    preds = pipeline.predict(input_df)

    results: list[dict[str, Any]] = []
    for label, pred, proba in zip(labels, preds, probas):
        prob_val = float(proba)
        pred_val = int(pred)
        assert 0.0 <= prob_val <= 1.0
        assert pred_val in (0, 1)
        results.append(
            {
                "sample": label,
                "predicted_class": pred_val,
                "predicted_label": "Churn" if pred_val == 1 else "No Churn",
                "churn_probability": round(prob_val, 4),
                "risk_tier": assign_risk_tier(prob_val),
            }
        )

    return results


def main() -> int:
    """CLI entrypoint for lightweight inference verification."""
    metadata_path = REPO_ROOT / "models" / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    results = run_inference_test()

    print("=" * 72)
    print("LIGHTWEIGHT INFERENCE VERIFICATION")
    print("=" * 72)
    print(f"Loaded Model: {metadata['selected_model_label']} ({metadata['artifact_filename']})")
    print(f"Artifact SHA-256: {metadata['artifact_sha256']}")
    print("-" * 72)
    for row in results:
        print(
            f"{row['sample']:<42} | Pred: {row['predicted_label']:<8} "
            f"| Prob: {row['churn_probability']:.4f} | {row['risk_tier']}"
        )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
