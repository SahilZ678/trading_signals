
from pathlib import Path

import numpy as np
import pandas as pd


HORIZON = 10

# Explicit feature allowlist: no forward returns or targets.
FEATURE_COLUMNS = [
    "RSI_14",
    "MACD",
    "MACD_signal",
    "MACD_histogram",
    "ATR_percent",
    "ADX",
    "plus_DI",
    "minus_DI",
    "BB_percent",
    "stoch_k",
    "stoch_d",
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "momentum_5d",
    "momentum_10d",
    "momentum_20d",
    "distance_SMA_20",
    "distance_SMA_50",
    "distance_SMA_200",
    "volatility_5d",
    "volatility_10d",
    "volatility_20d",
    "relative_volume",
    "volume_change",
    "daily_range",
    "gap_percent",
    "close_position",
]


def load_ml_dataset(tickers: list[str]) -> pd.DataFrame:
    frames = []

    for ticker in tickers:
        path = Path(f"data/processed/{ticker}.parquet")

        if not path.exists():
            print(f"Skipping {ticker}: file not found")
            continue

        df = pd.read_parquet(path).sort_index()

        missing = [
            col for col in FEATURE_COLUMNS + ["target_up_10d"]
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{ticker} is missing columns: {missing}. "
                "Run Stage 2/3.5 feature engineering first."
            )

        df = df.copy()
        df["ticker"] = ticker
        df["Date"] = pd.to_datetime(df.index).tz_localize(None)
        frames.append(df.reset_index(drop=True))

    if not frames:
        raise ValueError("No processed datasets found")

    data = pd.concat(frames, ignore_index=True)

    data = data.sort_values(
        ["ticker", "Date"]
    ).reset_index(drop=True)

    # Remove non-finite numerical feature values.
    data[FEATURE_COLUMNS] = (
        data[FEATURE_COLUMNS]
        .replace([np.inf, -np.inf], np.nan)
    )

    return data


def split_dataset(data: pd.DataFrame):
    periods = {
        "train": ("2018-01-01", "2022-12-31"),
        "validation": ("2023-01-01", "2024-12-31"),
        "test": ("2025-01-01", "2026-12-31"),
    }

    splits = {}

    for name, (start, end) in periods.items():
        parts = []

        for _, stock in data.groupby("ticker"):
            period = stock.loc[
                stock["Date"].between(start, end)
            ].sort_values("Date").copy()

            # A label requires a full 10-session outcome
            # INSIDE this split. Do not let labels cross
            # the train/validation/test boundary.
            if len(period) <= HORIZON:
                continue

            period = period.iloc[:-HORIZON].copy()

            period = period.dropna(
                subset=["target_up_10d"]
            )

            # Early indicator warm-up rows are removed.
            period = period.dropna(
                subset=FEATURE_COLUMNS
            )

            parts.append(period)

        if not parts:
            raise ValueError(f"No usable rows in {name} split")

        splits[name] = pd.concat(
            parts, ignore_index=True
        )

    return splits
