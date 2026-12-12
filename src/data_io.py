"""
Utilities for loading and inspecting financial market datasets.

Data sources:
    Cboe: SPX Historical Prices
    Cboe: VIX Historical Data
    FRED: 3-Month Treasury Constant Maturity Rate
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "Data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


DATA_FILES = {
    "spx": "SPX_History.csv",
    "vix": "VIX_History.csv",
    "risk_free_rate": "DGS3MO.csv",
}


def list_raw_files():
    return sorted(
        path for path in RAW_DATA_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".csv"
    )


def read_raw_csv(filename):
    path = RAW_DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset was not found: {path}"
        )

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        na_values=[".", "NA", "N/A", "null"]
    )

    df.columns = df.columns.str.strip().str.lower()

    return df


def validate_columns(df, required_columns):
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            f"Available columns: {list(df.columns)}"
        )


def prepare_time_series(df, date_format, value_columns):
    df = df.copy()

    validate_columns(df, ["date"] + value_columns)

    df["date"] = pd.to_datetime(
        df["date"],
        format=date_format,
        errors="raise"
    )

    if df["date"].isna().any():
        raise ValueError("Missing dates were found.")

    for column in value_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if np.isinf(df[column].to_numpy(dtype=float)).any():
            raise ValueError(
                f"Infinite values were found in {column}."
            )

    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates were found.")

    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


def load_spx():
    df = read_raw_csv(DATA_FILES["spx"])

    validate_columns(df, ["date", "spx"])

    df = df[["date", "spx"]].rename(
        columns={"spx": "spx_close"}
    )

    df = prepare_time_series(
        df,
        date_format="%m/%d/%Y",
        value_columns=["spx_close"]
    )

    if (df["spx_close"] <= 0).any():
        raise ValueError("Non-positive SPX prices were found.")

    return df


def load_vix():
    df = read_raw_csv(DATA_FILES["vix"])

    validate_columns(
        df,
        ["date", "open", "high", "low", "close"]
    )

    df = df[
        ["date", "open", "high", "low", "close"]
    ].rename(
        columns={
            "open": "vix_open",
            "high": "vix_high",
            "low": "vix_low",
            "close": "vix_close",
        }
    )

    df = prepare_time_series(
        df,
        date_format="%m/%d/%Y",
        value_columns=[
            "vix_open",
            "vix_high",
            "vix_low",
            "vix_close",
        ]
    )

    if (df["vix_close"] <= 0).any():
        raise ValueError("Non-positive VIX values were found.")

    return df


def load_risk_free_rate():
    df = read_raw_csv(DATA_FILES["risk_free_rate"])

    df = df.rename(
        columns={
            "observation_date": "date",
            "dgs3mo": "risk_free_rate_pct",
        }
    )

    validate_columns(
        df,
        ["date", "risk_free_rate_pct"]
    )

    df = df[["date", "risk_free_rate_pct"]]

    df = prepare_time_series(
        df,
        date_format="%Y-%m-%d",
        value_columns=["risk_free_rate_pct"]
    )

    df["risk_free_rate"] = df["risk_free_rate_pct"] / 100

    return df


def load_all_datasets():
    return {
        "spx": load_spx(),
        "vix": load_vix(),
        "risk_free_rate": load_risk_free_rate(),
    }


def dataset_summary(df):
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "start_date": df["date"].min().date(),
        "end_date": df["date"].max().date(),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_dates": int(df["date"].duplicated().sum()),
    }


def summarize_all_datasets(datasets):
    summaries = {
        name: dataset_summary(df)
        for name, df in datasets.items()
    }

    return pd.DataFrame.from_dict(
        summaries,
        orient="index"
    )
