"""Raw dataset validation and Markdown reporting utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED_TELCO_COLUMNS: tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)


def _count_blank_strings(series: pd.Series) -> int:
    """Count non-null object/string cells that contain only whitespace."""
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return 0
    non_null = series.dropna().astype(str)
    return int((non_null.str.strip() == "").sum())


def validate_raw_dataset(
    df: pd.DataFrame,
    id_column: str = "customerID",
    target_column: str = "Churn",
) -> dict[str, Any]:
    """Run structural, quality, target, and TotalCharges checks on the raw DataFrame.

    Args:
        df: Raw dataset loaded from CSV.
        id_column: Identifier column name.
        target_column: Target variable column name.

    Returns:
        Dictionary containing observed validation metrics and check results.
    """
    n_rows, n_cols = df.shape
    columns = list(df.columns)
    missing_expected = [col for col in EXPECTED_TELCO_COLUMNS if col not in columns]
    unexpected_columns = [col for col in columns if col not in EXPECTED_TELCO_COLUMNS]

    column_summary: list[dict[str, Any]] = []
    for col in columns:
        series = df[col]
        null_count = int(series.isna().sum())
        blank_count = _count_blank_strings(series)
        column_summary.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "null_count": null_count,
                "null_pct": round((null_count / n_rows) * 100, 4) if n_rows else 0.0,
                "blank_string_count": blank_count,
                "n_unique": int(series.nunique(dropna=True)),
            }
        )

    exact_duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = (
        int(df[id_column].duplicated().sum()) if id_column in df.columns else None
    )

    target_distribution: dict[str, dict[str, Any]] = {}
    if target_column in df.columns:
        counts = df[target_column].value_counts(dropna=False)
        for label, count in counts.items():
            label_str = "<NA>" if pd.isna(label) else str(label)
            target_distribution[label_str] = {
                "count": int(count),
                "pct": round((int(count) / n_rows) * 100, 4) if n_rows else 0.0,
            }

    total_charges_info: dict[str, Any] = {"present": "TotalCharges" in df.columns}
    if "TotalCharges" in df.columns:
        tc_raw = df["TotalCharges"]
        tc_numeric = pd.to_numeric(tc_raw, errors="coerce")
        raw_nulls = int(tc_raw.isna().sum())
        blank_strings = _count_blank_strings(tc_raw)
        coerced_nulls = int(tc_numeric.isna().sum())
        non_numeric_non_null = coerced_nulls - raw_nulls

        invalid_mask = tc_numeric.isna()
        invalid_tenure_values = (
            df.loc[invalid_mask, "tenure"].tolist()
            if "tenure" in df.columns
            else []
        )
        valid_tc = tc_numeric.dropna()

        total_charges_info.update(
            {
                "raw_dtype": str(tc_raw.dtype),
                "raw_null_count": raw_nulls,
                "blank_string_count": blank_strings,
                "non_numeric_after_coercion": int(non_numeric_non_null),
                "total_unusable_after_coercion": coerced_nulls,
                "invalid_rows_tenure_values": invalid_tenure_values,
                "numeric_min": float(valid_tc.min()) if not valid_tc.empty else None,
                "numeric_median": float(valid_tc.median()) if not valid_tc.empty else None,
                "numeric_max": float(valid_tc.max()) if not valid_tc.empty else None,
                "negative_count": int((valid_tc < 0).sum()),
            }
        )

    return {
        "shape": {"rows": n_rows, "columns": n_cols},
        "columns": columns,
        "missing_expected_columns": missing_expected,
        "unexpected_columns": unexpected_columns,
        "column_summary": column_summary,
        "exact_duplicate_rows": exact_duplicate_rows,
        "duplicate_id_count": duplicate_ids,
        "id_column": id_column,
        "target_column": target_column,
        "target_distribution": target_distribution,
        "total_charges": total_charges_info,
    }


def write_validation_report(
    validation_results: dict[str, Any],
    report_path: Path,
    raw_path: Path,
    sha256: str,
    source_info: str,
) -> Path:
    """Render validation findings to a Markdown report inside ``reports/``."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    shape = validation_results["shape"]
    tc = validation_results["total_charges"]
    target_col = validation_results["target_column"]
    id_col = validation_results["id_column"]

    lines: list[str] = [
        "# Raw Dataset Validation Report",
        "",
        f"- **Generated:** {generated_at}",
        f"- **Dataset File:** `{raw_path.as_posix()}`",
        f"- **Source:** {source_info}",
        f"- **SHA-256:** `{sha256}`",
        "",
        "## 1. Dataset Shape & Schema",
        f"- **Rows:** {shape['rows']}",
        f"- **Columns:** {shape['columns']}",
        f"- **Missing Expected Columns:** {validation_results['missing_expected_columns'] or 'None'}",
        f"- **Unexpected Columns:** {validation_results['unexpected_columns'] or 'None'}",
        "",
        "## 2. Duplicate Records",
        f"- **Exact Duplicate Rows:** {validation_results['exact_duplicate_rows']}",
        f"- **Duplicate `{id_col}` Values:** {validation_results['duplicate_id_count']}",
        "",
        f"## 3. Target Distribution (`{target_col}`)",
        "| Class | Count | Percentage (%) |",
        "| --- | ---: | ---: |",
    ]

    for label, stats in validation_results["target_distribution"].items():
        lines.append(f"| `{label}` | {stats['count']} | {stats['pct']:.2f}% |")

    lines.extend(
        [
            "",
            "## 4. `TotalCharges` Data Quality",
        ]
    )
    if tc["present"]:
        lines.extend(
            [
                f"- **Raw Dtype:** `{tc['raw_dtype']}`",
                f"- **Explicit NaN/Null Values:** {tc['raw_null_count']}",
                f"- **Whitespace-Only String Values:** {tc['blank_string_count']}",
                f"- **Non-Numeric Entries After `pd.to_numeric(..., errors='coerce')`:** {tc['non_numeric_after_coercion']}",
                f"- **Total Missing/Unusable Values After Numeric Coercion:** {tc['total_unusable_after_coercion']}",
                f"- **`tenure` Values on Invalid `TotalCharges` Rows:** {tc['invalid_rows_tenure_values']}",
                f"- **Valid Numeric Range:** min = `{tc['numeric_min']}`, median = `{tc['numeric_median']}`, max = `{tc['numeric_max']}`",
                f"- **Negative Values:** {tc['negative_count']}",
            ]
        )
    else:
        lines.append("- `TotalCharges` column is not present in the dataset.")

    lines.extend(
        [
            "",
            "## 5. Column-Level Schema, Data Types & Missing Values",
            "| Column | Dtype | Nulls | Null (%) | Blank Strings | Unique Values |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for col_info in validation_results["column_summary"]:
        lines.append(
            "| `{column}` | `{dtype}` | {null_count} | {null_pct:.2f}% | {blank_string_count} | {n_unique} |".format(
                **col_info
            )
        )

    lines.extend(
        [
            "",
            "## 6. Notes for Next Preprocessing Step",
            "- Keep `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` unmodified.",
            "- Perform a stratified train/test split (`80/20`, `random_state=42`) before any imputation or encoding.",
            "- Convert `TotalCharges` to numeric and handle blank/missing values inside the leakage-free preprocessing pipeline (or deterministic type parsing prior to split with imputation fit strictly on training data).",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
