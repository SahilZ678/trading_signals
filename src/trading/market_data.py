
from pathlib import Path

import pandas as pd
import yfinance as yf

print("Market data module loaded!")

def download_stock_data(
    ticker: str,
    start_date: str,
    end_date: str
) -> pd.DataFrame:
    """
    Download historical OHLCV data for a stock.

    Args:
        ticker: Stock symbol, e.g. AAPL
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format (exclusive)

    Returns:
        DataFrame containing historical stock prices.
    """

    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False
    )

    if df.empty:
        raise ValueError(
            f"No historical data found for {ticker}"
        )

    # yfinance may return MultiIndex columns.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    df = df[columns].copy()

    df.index.name = "Date"

    return df


def save_to_parquet(
    df: pd.DataFrame,
    ticker: str
) -> None:

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{ticker.upper()}.parquet"

    df.to_parquet(output_path)

    print(f"Saved data to {output_path}")

if __name__ == "__main__":
    print("Starting market data pipeline...")

    df = download_stock_data(
        ticker="AAPL",
        start_date="2024-01-01",
        end_date="2026-09-01"
    )

    print(df.head())

    save_to_parquet(df, "AAPL")

    print("Pipeline completed!")