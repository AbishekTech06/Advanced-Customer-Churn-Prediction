"""Automated verification tests for preprocessing, splitting, leakage, and EDA artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_processed_data_dir, get_raw_data_path, get_reports_dir, load_config
from src.data.ingest import compute_sha256, load_raw_dataset
from src.data.preprocess import clean_raw_dataframe

EXPECTED_RAW_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
EXPECTED_FIGURES = (
    "01_churn_distribution.png",
    "02_numerical_distributions.png",
    "03_contract_internet_payment_vs_churn.png",
    "04_categorical_churn_rates.png",
    "05_correlation_heatmap.png",
)


def test_raw_dataset_unmodified() -> None:
    """Verify the original raw CSV was preserved without modification."""
    raw_path = get_raw_data_path()
    assert raw_path.exists(), f"Missing raw dataset: {raw_path}"
    assert compute_sha256(raw_path) == EXPECTED_RAW_SHA256


def test_train_test_split_counts_and_stratification() -> None:
    """Verify row counts, column schema, and stratified target proportions."""
    cfg = load_config()
    raw_df = load_raw_dataset(get_raw_data_path(cfg))
    processed_dir = get_processed_data_dir(cfg)
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    assert len(train_df) == 5634
    assert len(test_df) == 1409
    assert len(train_df) + len(test_df) == len(raw_df) == 7043

    assert "customerID" not in train_df.columns
    assert "customerID" not in test_df.columns
    assert list(train_df.columns) == list(test_df.columns)
    assert train_df.shape[1] == 20

    assert set(train_df["Churn"].unique()) == {0, 1}
    assert set(test_df["Churn"].unique()) == {0, 1}
    assert abs(train_df["Churn"].mean() - test_df["Churn"].mean()) < 0.002


def test_no_overlapping_customer_records() -> None:
    """Verify split reproducibility and disjoint customer IDs between train and test."""
    from sklearn.model_selection import train_test_split

    cfg = load_config()
    raw_df = load_raw_dataset(get_raw_data_path(cfg))
    cleaned_df, customer_ids = clean_raw_dataframe(
        raw_df,
        id_column=cfg["data"]["id_column"],
        target_column=cfg["data"]["target_column"],
    )

    train_split, test_split, train_ids, test_ids = train_test_split(
        cleaned_df,
        customer_ids,
        test_size=float(cfg["split"]["test_size"]),
        random_state=int(cfg["split"]["random_state"]),
        stratify=cleaned_df[cfg["data"]["target_column"]],
    )

    assert set(train_ids).isdisjoint(set(test_ids))
    assert len(set(train_ids)) + len(set(test_ids)) == len(raw_df)

    processed_dir = get_processed_data_dir(cfg)
    saved_train = pd.read_csv(processed_dir / "train.csv")
    saved_test = pd.read_csv(processed_dir / "test.csv")
    assert len(saved_train) == len(train_split)
    assert len(saved_test) == len(test_split)


def test_total_charges_cleaning_and_no_preprocessing_leakage() -> None:
    """Verify TotalCharges numeric cleaning and unscaled/unencoded saved splits."""
    processed_dir = get_processed_data_dir()
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    assert pd.api.types.is_float_dtype(train_df["TotalCharges"])
    assert pd.api.types.is_float_dtype(test_df["TotalCharges"])
    assert int(train_df.isna().sum().sum()) == 0
    assert int(test_df.isna().sum().sum()) == 0

    # Zero-tenure customers should deterministically have 0.0 TotalCharges
    zero_tenure_train = train_df.loc[train_df["tenure"] == 0, "TotalCharges"]
    zero_tenure_test = test_df.loc[test_df["tenure"] == 0, "TotalCharges"]
    if not zero_tenure_train.empty:
        assert (zero_tenure_train == 0.0).all()
    if not zero_tenure_test.empty:
        assert (zero_tenure_test == 0.0).all()

    # Confirm no scaling or one-hot encoding leaked onto processed splits
    assert train_df["tenure"].max() == 72
    assert pd.api.types.is_object_dtype(train_df["Contract"])
    assert "Month-to-month" in set(train_df["Contract"].unique())


def test_eda_notebook_figures_and_report() -> None:
    """Verify EDA notebook execution outputs, PNG plots, and report without test leakage."""
    reports_dir = get_reports_dir()
    figures_dir = reports_dir / "figures"

    for fname in EXPECTED_FIGURES:
        fpath = figures_dir / fname
        assert fpath.exists(), f"Missing generated plot: {fpath}"
        assert fpath.stat().st_size > 10_000, f"Plot looks empty/corrupt: {fpath}"

    eda_report = reports_dir / "eda_report.md"
    assert eda_report.exists()
    assert eda_report.stat().st_size > 500

    nb_path = PROJECT_ROOT / "notebooks" / "01_eda.ipynb"
    assert nb_path.exists()
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb_data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    assert all(c.get("execution_count") is not None for c in code_cells)

    joined_code = "\n".join("".join(c["source"]) for c in code_cells)
    assert "test.csv" not in joined_code, "EDA notebook must not read test.csv!"
