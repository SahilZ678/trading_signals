from pathlib import Path

import pandas as pd
import numpy as np


def get_parquet_data(ticker: str) -> pd.DataFrame:
    output_dir = Path("data/raw")
    output_path = output_dir / f"{ticker.upper()}.parquet"
    current_data = pd.read_parquet(output_path)
    return current_data.copy()


def calculate_daily_returns(df: pd.DataFrame) -> pd.DataFrame:
    df["Daily return"] = df["Close"].pct_change()
    return df

def calculate_SMA(df: pd.DataFrame, window: int) -> pd.DataFrame:
    column_name = f"SMA_{window}"
    df[column_name] = df["Close"].rolling(window).mean()
    return df

def calculate_volatility(df: pd.DataFrame, window: int) -> pd.DataFrame:
    column_name = f"volatility_{window}"
    df[column_name] = df["Daily return"].rolling(window).std() * np.sqrt(252) #There are approximately 252 trading days in a typical US stock-market year.
    return df

def save_to_parquet(df: pd.DataFrame, ticker: str) -> None:
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{ticker.upper()}.parquet"
    df.to_parquet(output_path)

if __name__ == "__main__":
    print("Starting processing data....")

    ticker = "AAPL"
    
    # Challenge 1 — Daily returns
    # Challenge 2 — Simple moving average
    # Challenge 3 — Price volatility
    df = get_parquet_data(ticker)
    df = calculate_daily_returns(df)
    df = calculate_SMA(df, 20)
    df = calculate_volatility(df, 20)
    save_to_parquet(df, ticker)
