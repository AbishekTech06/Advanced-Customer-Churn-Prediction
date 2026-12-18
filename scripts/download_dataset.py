"""CLI script to download the raw Telco Churn dataset and validate its integrity."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_raw_data_path, get_reports_dir, load_config
from src.data.ingest import (
    DatasetDownloadError,
    compute_sha256,
    download_raw_dataset,
    load_raw_dataset,
)
from src.data.validate import validate_raw_dataset, write_validation_report


def main() -> int:
    """Download the raw dataset (if absent), run validation, and write report."""
    config = load_config()
    raw_path = get_raw_data_path(config)
    reports_dir = get_reports_dir(config)
    report_path = reports_dir / "dataset_validation_report.md"

    try:
        saved_path, source_info, was_downloaded = download_raw_dataset(raw_path)
    except DatasetDownloadError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        print(
            "\nSafe manual alternative:\n"
            "  1. Download WA_Fn-UseC_-Telco-Customer-Churn.csv from Kaggle:\n"
            "     https://www.kaggle.com/datasets/blastchar/telco-customer-churn\n"
            f"  2. Place the file at: {raw_path}\n"
            "  3. Re-run this script to validate the file.",
            file=sys.stderr,
        )
        return 1

    action = "Downloaded raw dataset to" if was_downloaded else "Using existing raw dataset at"
    print(f"[INFO] {action}: {saved_path}")
    print(f"[INFO] Source: {source_info}")

    sha256 = compute_sha256(saved_path)
    df = load_raw_dataset(saved_path)

    id_col = config["data"]["id_column"]
    target_col = config["data"]["target_column"]
    results = validate_raw_dataset(df, id_column=id_col, target_column=target_col)
    written_report = write_validation_report(
        validation_results=results,
        report_path=report_path,
        raw_path=saved_path,
        sha256=sha256,
        source_info=source_info,
    )

    print(f"[INFO] Dataset shape: {results['shape']['rows']} rows x {results['shape']['columns']} columns")
    print(f"[INFO] Exact duplicates: {results['exact_duplicate_rows']}, Duplicate {id_col}: {results['duplicate_id_count']}")
    print(f"[INFO] Target distribution ({target_col}): {results['target_distribution']}")
    print(f"[INFO] TotalCharges quality: {results['total_charges']}")
    print(f"[INFO] Validation report written to: {written_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
