"""Dataset ingestion utilities for downloading and loading the raw dataset."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_DATASET_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/mattborghi/EngineML/master/1_Classification/Telecom%20Customer%20Churn%20Prediction/Data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
)


class DatasetDownloadError(RuntimeError):
    """Raised when the raw dataset cannot be downloaded from public mirrors."""


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file for reproducibility verification."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_raw_dataset(
    destination: Path,
    urls: Iterable[str] = DEFAULT_DATASET_URLS,
    timeout_seconds: int = 30,
) -> tuple[Path, str, bool]:
    """Download the raw Telco Customer Churn CSV without overwriting existing data.

    Args:
        destination: Target file path inside ``data/raw/``.
        urls: Ordered sequence of public HTTPS URLs to attempt.
        timeout_seconds: Network timeout per HTTP request.

    Returns:
        Tuple of ``(destination_path, source_description, was_downloaded)``.
        If ``destination`` already exists and is non-empty, it is preserved
        untouched and ``was_downloaded`` is ``False``.

    Raises:
        DatasetDownloadError: If all candidate URLs fail.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        if destination.stat().st_size == 0:
            raise DatasetDownloadError(
                f"Existing raw file at {destination} is empty (0 bytes). "
                "Remove it manually before re-downloading."
            )
        return destination, "existing local file (preserved without overwrite)", False

    errors: list[str] = []
    for url in urls:
        if not url.startswith("https://"):
            errors.append(f"Skipped non-HTTPS URL: {url}")
            continue

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Advanced-ML-Churn-Project/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
                status = getattr(response, "status", 200)
                if status != 200:
                    errors.append(f"{url} -> HTTP {status}")
                    continue

                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=destination.parent,
                    prefix=".tmp_download_",
                    suffix=".csv",
                    delete=False,
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    shutil.copyfileobj(response, tmp_file)

            if tmp_path.stat().st_size == 0:
                tmp_path.unlink(missing_ok=True)
                errors.append(f"{url} -> downloaded empty file")
                continue

            # Final non-overwrite guard before atomic rename
            if destination.exists():
                tmp_path.unlink(missing_ok=True)
                return destination, "existing local file (preserved without overwrite)", False

            tmp_path.replace(destination)
            return destination, url, True
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            errors.append(f"{url} -> {exc}")

    error_details = "\n  - ".join(errors) if errors else "No candidate URLs provided."
    raise DatasetDownloadError(
        "Failed to download WA_Fn-UseC_-Telco-Customer-Churn.csv.\n"
        f"Attempts:\n  - {error_details}"
    )


def load_raw_dataset(raw_path: Path) -> pd.DataFrame:
    """Load the raw CSV dataset into a pandas DataFrame (read-only)."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {raw_path}")
    return pd.read_csv(raw_path)
