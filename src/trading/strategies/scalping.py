from dataclasses import dataclass
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# Strategy: 5-minute opening-range breakout with VWAP confirmation
# For the first version, I'd use a transparent rules-based strategy rather than immediately adding a neural network. It gives us exact, auditable entry and exit levels.
# The rules are:
# Component	Long setup	Short setup
# Opening range	Break above first 15-minute high	Break below first 15-minute low
# Trend	Price above VWAP and EMA 20	Price below VWAP and EMA 20
# Confirmation	Previous completed candle supports the trend	Previous completed candle supports the trend
# Stop	Below opening range / recent structure	Above opening range / recent structure
# Targets	1R and 2R	1R and 2R


TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMD",
    "TSLA", "META", "GOOGL", "AMZN",
    "SPY", "QQQ", "JPM", "XOM", "SOFI"
]

NY = "America/New_York"


@dataclass
class Config:
    account_equity: float = 20_000
    risk_per_trade: float = 0.0025  # 0.25% of equity
    max_allocation: float = 0.30
    breakout_buffer_atr: float = 0.05
    min_stop_atr: float = 0.50
    max_stop_atr: float = 2.00
    min_relative_volume: float = 1.0
    max_data_age_minutes: int = 12


def fetch_bars(ticker: str) -> pd.DataFrame:
    # Recent intraday data; not guaranteed to be real-time.
    df = yf.download(
        ticker,
        period="5d",
        interval="5m",
        auto_adjust=False,
        prepost=False,
        progress=False,
    )

    if df.empty:
        raise ValueError("No intraday data returned")

    # yfinance can return a MultiIndex even for one ticker.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Work in New York exchange time.
    if df.index.tz is None:
        df.index = df.index.tz_localize(NY)
    else:
        df.index = df.index.tz_convert(NY)

    df = df.sort_index()

    # Exclude any currently forming 5-minute candle.
    now = pd.Timestamp.now(tz=NY)
    df = df.loc[df.index + pd.Timedelta(minutes=5) <= now]

    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["ema20"] = df["Close"].ewm(
        span=20, adjust=False
    ).mean()

    previous_close = df["Close"].shift(1)

    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    df["atr14"] = true_range.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()

    # Reset VWAP at the beginning of every trading session.
    session = pd.Series(df.index.date, index=df.index)

    typical_price = (
        df["High"] + df["Low"] + df["Close"]
    ) / 3

    cumulative_value = (
        typical_price * df["Volume"]
    ).groupby(session).cumsum()

    cumulative_volume = (
        df["Volume"].groupby(session).cumsum()
    )

    df["vwap"] = cumulative_value / cumulative_volume.replace(
        0, np.nan
    )

    # Approximate relative volume against the preceding 20 bars.
    # shift(1) avoids including the current bar in its baseline.
    df["relative_volume"] = (
        df["Volume"]
        / df["Volume"].shift(1).rolling(20).mean()
    )

    return df


def calculate_shares(
    entry: float,
    stop: float,
    cfg: Config,
) -> int:
    risk_per_share = abs(entry - stop)

    if risk_per_share <= 0:
        return 0

    risk_budget = cfg.account_equity * cfg.risk_per_trade

    by_risk = int(risk_budget / risk_per_share)

    by_allocation = int(
        cfg.account_equity * cfg.max_allocation / entry
    )

    return max(0, min(by_risk, by_allocation))


def scan_ticker(ticker: str, cfg: Config) -> dict:
    df = add_indicators(fetch_bars(ticker))

    if len(df) < 30:
        raise ValueError("Insufficient completed bars")

    latest_session = df.index[-1].date()

    today = df.loc[df.index.date == latest_session].copy()

    # Use regular trading hours only.
    today = today.between_time("09:30", "15:55")

    if len(today) < 4:
        raise ValueError("Opening range is not complete")

    # The first three completed 5-minute bars form 15 minutes.
    opening_range = today.iloc[:3]

    opening_high = float(opening_range["High"].max())
    opening_low = float(opening_range["Low"].min())

    bar = today.iloc[-1]
    previous = today.iloc[-2]

    atr = float(bar["atr14"])
    price = float(bar["Close"])
    vwap = float(bar["vwap"])
    ema = float(bar["ema20"])
    rel_volume = float(bar["relative_volume"])

    if not np.isfinite(atr) or atr <= 0:
        raise ValueError("Invalid ATR")

    # Entry levels are calculated from the completed opening range.
    buffer = cfg.breakout_buffer_atr * atr

    long_entry = opening_high + buffer
    short_entry = opening_low - buffer

    # Structural stops, subject to minimum/maximum ATR limits.
    long_stop = min(opening_low, long_entry - atr)
    short_stop = max(opening_high, short_entry + atr)

    long_risk = long_entry - long_stop
    short_risk = short_stop - short_entry

    long_valid_risk = (
        cfg.min_stop_atr * atr
        <= long_risk
        <= cfg.max_stop_atr * atr
    )

    short_valid_risk = (
        cfg.min_stop_atr * atr
        <= short_risk
        <= cfg.max_stop_atr * atr
    )

    # The latest completed candle is the confirmation candle.
    long_confirmed = (
        price > long_entry
        and price > vwap
        and price > ema
        and float(previous["Close"]) > float(previous["ema20"])
        and rel_volume >= cfg.min_relative_volume
        and long_valid_risk
    )

    short_confirmed = (
        price < short_entry
        and price < vwap
        and price < ema
        and float(previous["Close"]) < float(previous["ema20"])
        and rel_volume >= cfg.min_relative_volume
        and short_valid_risk
    )

    now = pd.Timestamp.now(tz=NY)
    last_bar_end = today.index[-1] + pd.Timedelta(minutes=5)
    age_minutes = (now - last_bar_end).total_seconds() / 60

    # Do not label historical/weekend data as an actionable setup.
    market_hours = (
        now.weekday() < 5
        and time(9, 45) <= now.time() < time(15, 45)
    )

    fresh = (
        0 <= age_minutes <= cfg.max_data_age_minutes
        and market_hours
    )

    if not fresh:
        status = "STALE_OR_MARKET_CLOSED"
    elif long_confirmed:
        status = "LONG_SETUP"
    elif short_confirmed:
        status = "SHORT_SETUP"
    else:
        status = "WAIT"

    # Targets are calculated from each direction's own risk.
    return {
        "ticker": ticker,
        "bar_time_et": str(today.index[-1]),
        "last_close": round(price, 2),
        "vwap": round(vwap, 2),
        "ema20": round(ema, 2),
        "relative_volume": round(rel_volume, 2),
        "opening_high": round(opening_high, 2),
        "opening_low": round(opening_low, 2),

        "long_above": round(long_entry, 2),
        "long_stop": round(long_stop, 2),
        "long_target_1": round(long_entry + long_risk, 2),
        "long_target_2": round(long_entry + 2 * long_risk, 2),
        "long_shares": calculate_shares(
            long_entry, long_stop, cfg
        ) if long_valid_risk else 0,

        "short_below": round(short_entry, 2),
        "short_stop": round(short_stop, 2),
        "short_target_1": round(short_entry - short_risk, 2),
        "short_target_2": round(short_entry - 2 * short_risk, 2),
        "short_shares": calculate_shares(
            short_entry, short_stop, cfg
        ) if short_valid_risk else 0,

        "status": status,
        "data_age_minutes": round(age_minutes, 1),
    }


def main():
    cfg = Config()
    results = []

    for ticker in TICKERS:
        try:
            result = scan_ticker(ticker, cfg)
            results.append(result)
            print(f"{ticker}: {result['status']}")
        except Exception as exc:
            print(f"{ticker}: ERROR - {exc}")

    if not results:
        raise RuntimeError("No valid scan results")

    report = pd.DataFrame(results)

    output = Path("data/reports/scalping")
    output.mkdir(parents=True, exist_ok=True)

    filename = output / "latest_levels.csv"
    report.to_csv(filename, index=False)

    columns = [
        "ticker", "last_close", "long_above",
        "long_stop", "long_target_1", "long_target_2",
        "short_below", "short_stop",
        "short_target_1", "short_target_2",
        "status",
    ]

    print("\nSCALPING LEVELS")
    print(report[columns].to_string(index=False))
    print(f"\nSaved: {filename}")


if __name__ == "__main__":
    main()