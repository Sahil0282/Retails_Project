"""
Download the raw Corporación Favorita "Store Sales – Time Series Forecasting"
competition data into this ``data/`` directory.

The raw CSVs are intentionally **not** committed to git (see ``.gitignore``);
every user fetches them straight from Kaggle so the repository stays small and
the data provenance stays clear.

Usage
-----
    # 1. Authenticate with Kaggle once (creates ~/.kaggle/kaggle.json):
    #    https://www.kaggle.com/settings  ->  "Create New API Token"
    # 2. Accept the competition rules (required by Kaggle) at:
    #    https://www.kaggle.com/competitions/store-sales-time-series-forecasting/rules
    # 3. Run:
    python data/download_data.py

Expected files after a successful run (all inside data/):
    train.csv  test.csv  transactions.csv  stores.csv
    holidays_events.csv  oil.csv  sample_submission.csv
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

COMPETITION = "store-sales-time-series-forecasting"
DATA_DIR = Path(__file__).resolve().parent
EXPECTED = [
    "train.csv", "test.csv", "transactions.csv", "stores.csv",
    "holidays_events.csv", "oil.csv", "sample_submission.csv",
]


def _already_present() -> bool:
    return all((DATA_DIR / f).exists() for f in EXPECTED)


def download() -> None:
    if _already_present():
        print(f"All {len(EXPECTED)} files already present in {DATA_DIR} — nothing to do.")
        return

    try:
        import kagglehub
    except ImportError:
        sys.exit(
            "kagglehub is not installed. Install project dependencies first:\n"
            "    pip install -r requirements.txt\n"
            "or just:  pip install kagglehub"
        )

    print(f"Downloading '{COMPETITION}' via kagglehub ...")
    # kagglehub caches the download and returns the local cache path.
    cache_path = Path(kagglehub.competition_download(COMPETITION))

    copied = 0
    for f in EXPECTED:
        src = cache_path / f
        if src.exists():
            shutil.copy2(src, DATA_DIR / f)
            copied += 1
            print(f"  -> data/{f}")
    if copied == 0:
        sys.exit(
            f"No expected files found in the kagglehub cache ({cache_path}).\n"
            "Did you accept the competition rules on the Kaggle website?"
        )
    print(f"Done. Copied {copied}/{len(EXPECTED)} files into {DATA_DIR}.")


if __name__ == "__main__":
    download()
