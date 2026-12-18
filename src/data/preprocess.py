"""Data cleaning and stratified train/test splitting without data leakage."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_processed_data_dir, get_raw_data_path, load_config
from src.data.ingest import load_raw_dataset


def clean_raw_dataframe(
    df: pd.DataFrame,
    id_column: str = "customerID",
    target_column: str = "Churn",
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply deterministic, row-wise cleaning without learning cross-row statistics.

    Documented cleaning rules:
    1. Preserve ``customerID`` separately (for split-overlap verification) and
       remove it from model features so the model cannot memorize identifiers.
    2. Convert ``Churn`` from ``{'Yes': 1, 'No': 0}`` integers, failing fast on
       any unexpected label.
    3. Convert ``TotalCharges`` to numeric floats via ``pd.to_numeric``.
       For the 11 whitespace-only ``TotalCharges`` rows where ``tenure == 0``,
       assign ``0.0`` deterministically (a customer with zero completed months
       has zero accrued charges). Any hypothetical missing ``TotalCharges`` with
       ``tenure > 0`` is left as ``NaN`` to be imputed strictly inside the
       training-fold pipeline after splitting.

    Args:
        df: Raw Telco Customer Churn DataFrame.
        id_column: Identifier column name to drop from features.
        target_column: Target column name.

    Returns:
        Tuple of ``(cleaned_df_without_id, customer_ids_series)``.
    """
    cleaned = df.copy()

    if id_column in cleaned.columns:
        customer_ids = cleaned[id_column].astype(str).copy()
        cleaned = cleaned.drop(columns=[id_column])
    else:
        customer_ids = pd.Series(cleaned.index.astype(str), index=cleaned.index)

    if target_column not in cleaned.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    target_map = {"No": 0, "Yes": 1}
    mapped_target = cleaned[target_column].astype(str).str.strip().map(target_map)
    if mapped_target.isna().any():
        bad_vals = cleaned.loc[mapped_target.isna(), target_column].unique().tolist()
        raise ValueError(f"Unexpected target labels in '{target_column}': {bad_vals}")
    cleaned[target_column] = mapped_target.astype("int64")

    if "TotalCharges" in cleaned.columns:
        tc_stripped = cleaned["TotalCharges"].astype(str).str.strip().replace("", pd.NA)
        tc_numeric = pd.to_numeric(tc_stripped, errors="coerce")
        if "tenure" in cleaned.columns:
            zero_tenure_missing = tc_numeric.isna() & (cleaned["tenure"] == 0)
            tc_numeric.loc[zero_tenure_missing] = 0.0
        cleaned["TotalCharges"] = tc_numeric.astype("float64")

    return cleaned, customer_ids


def split_and_save_datasets(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load raw data, apply deterministic cleaning, stratify-split, and save CSVs.

    The stratified split (80/20, ``random_state=42``) is executed prior to any
    imputation, encoding, scaling, or feature selection.

    Returns:
        Summary dictionary with split sizes, target distributions, and paths.
    """
    cfg = config or load_config()
    raw_path = get_raw_data_path(cfg)
    processed_dir = get_processed_data_dir(cfg)
    processed_dir.mkdir(parents=True, exist_ok=True)

    id_col = cfg["data"]["id_column"]
    target_col = cfg["data"]["target_column"]
    test_size = float(cfg["split"]["test_size"])
    random_state = int(cfg["split"]["random_state"])
    use_stratify = bool(cfg["split"].get("stratify", True))

    raw_df = load_raw_dataset(raw_path)
    cleaned_df, customer_ids = clean_raw_dataframe(
        raw_df, id_column=id_col, target_column=target_col
    )

    stratify_series = cleaned_df[target_col] if use_stratify else None
    train_df, test_df, train_ids, test_ids = train_test_split(
        cleaned_df,
        customer_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_series,
    )

    overlap_ids = set(train_ids).intersection(set(test_ids))
    if overlap_ids:
        raise RuntimeError(
            f"Data leakage detected: {len(overlap_ids)} overlapping customer IDs!"
        )

    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    summary = {
        "raw_rows": int(len(raw_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "n_columns": int(train_df.shape[1]),
        "columns": list(train_df.columns),
        "overlapping_customer_ids": len(overlap_ids),
        "train_target_counts": {
            int(k): int(v) for k, v in train_df[target_col].value_counts().sort_index().items()
        },
        "test_target_counts": {
            int(k): int(v) for k, v in test_df[target_col].value_counts().sort_index().items()
        },
        "train_churn_rate": round(float(train_df[target_col].mean()), 6),
        "test_churn_rate": round(float(test_df[target_col].mean()), 6),
        "train_total_charges_nulls": int(train_df["TotalCharges"].isna().sum()),
        "test_total_charges_nulls": int(test_df["TotalCharges"].isna().sum()),
        "train_path": str(train_path),
        "test_path": str(test_path),
    }
    return summary


def main() -> int:
    """CLI entrypoint to run deterministic cleaning and stratified splitting."""
    summary = split_and_save_datasets()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
