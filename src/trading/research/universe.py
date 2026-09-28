
from pathlib import Path

import pandas as pd

from trading.market_data import download_stock_data

from trading.indicators import (
    sma,
    ema,
    rsi,
    macd,
    bollinger_bands,
    atr,
    stochastic,
    obv,
    vwap,
    adx
)

from trading.quantitative import add_quant_features


STOCK_UNIVERSE = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMD",
    "TSLA",
    "META",
    "GOOGL",
    "AMZN",
    "SPY",
    "QQQ",
    "JPM",
    "XOM",
    "SOFI"
]


def prepare_stock(
    ticker: str,
    start_date: str,
    end_date: str
) -> pd.DataFrame:

    ticker = ticker.upper()

    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # 1. DOWNLOAD HISTORICAL DATA
    # ========================================================

    df = download_stock_data(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date
    )

    df = df.sort_index()

    if df.empty or df.index.has_duplicates:
        raise ValueError(f"Invalid data for {ticker}")

    # Preserve raw data separately.
    df.to_parquet(raw_dir / f"{ticker}.parquet")

    # ========================================================
    # 2. TECHNICAL INDICATORS
    # ========================================================

    for window in [20, 50, 200]:
        df = sma(df, window)

    for window in [12, 26, 50]:
        df = ema(df, window)

    df = rsi(df)
    df = macd(df)
    df = bollinger_bands(df)
    df = atr(df)
    df = stochastic(df)
    df = obv(df)
    df = vwap(df)
    df = adx(df)

    # ========================================================
    # 3. QUANTITATIVE FEATURES
    # ========================================================

    df = add_quant_features(df)

    # Preserve ticker identity.
    df["ticker"] = ticker

    # ========================================================
    # 4. SAVE PROCESSED DATA
    # ========================================================

    df.to_parquet(
        processed_dir / f"{ticker}.parquet"
    )

    return df


def prepare_universe(
    tickers: list[str],
    start_date: str,
    end_date: str
) -> dict[str, pd.DataFrame]:

    datasets = {}

    for ticker in tickers:

        print(f"Processing {ticker}...")

        try:
            df = prepare_stock(
                ticker,
                start_date,
                end_date
            )

            datasets[ticker] = df

            print(
                f"  Loaded {len(df)} trading sessions"
            )

        except Exception as exc:

            print(f"  Failed: {ticker}: {exc}")

    if not datasets:
        raise RuntimeError("No stock datasets were prepared")

    return datasets
