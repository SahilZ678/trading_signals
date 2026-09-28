
import numpy as np
import pandas as pd


def add_quant_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    close = df["Close"]
    volume = df["Volume"]

    # ========================================================
    # 1. RETURNS
    # ========================================================

    # Percentage return over different lookback periods.
    for window in [1, 5, 10, 20, 60]:
        df[f"return_{window}d"] = close.pct_change(window)

    # Log returns are additive across consecutive periods.
    # Prices must be positive for the logarithm.
    df["log_return"] = np.log(close / close.shift(1))

    # ========================================================
    # 2. MOMENTUM
    # ========================================================

    # Rate of change in price.
    for window in [5, 10, 20]:
        df[f"momentum_{window}d"] = (
            close / close.shift(window) - 1
        )

    # Distance from moving averages.
    # Positive values indicate price above the average.
    for window in [20, 50, 200]:
        sma = close.rolling(window).mean()

        df[f"distance_SMA_{window}"] = (
            close / sma - 1
        )

    # ========================================================
    # 3. VOLATILITY
    # ========================================================

    daily_returns = close.pct_change()

    for window in [5, 10, 20, 60]:

        # Annualized historical return volatility.
        df[f"volatility_{window}d"] = (
            daily_returns.rolling(window).std()
            * np.sqrt(252)
        )

    # ========================================================
    # 4. VOLUME
    # ========================================================

    # Relative volume: today's volume versus its 20-day
    # trailing average, excluding today from the baseline.
    avg_volume = volume.shift(1).rolling(20).mean()

    df["relative_volume"] = (
        volume / avg_volume.replace(0, np.nan)
    )

    df["volume_change"] = volume.pct_change()

    # ========================================================
    # 5. PRICE RANGE
    # ========================================================

    # Daily range relative to closing price.
    df["daily_range"] = (
        (df["High"] - df["Low"]) / close
    )

    # Overnight gap relative to previous close.
    df["gap_percent"] = (
        df["Open"] / close.shift(1) - 1
    )

    # Position of close within the day's range.
    daily_spread = (
        df["High"] - df["Low"]
    ).replace(0, np.nan)

    df["close_position"] = (
        (close - df["Low"]) / daily_spread
    )

    # ========================================================
    # 6. FORWARD RETURNS — ML TARGETS
    # ========================================================

    # These are FUTURE outcomes, not prediction features.
    # Never include them in model input columns.

    for horizon in [5, 10, 20]:

        df[f"forward_return_{horizon}d"] = (
            close.shift(-horizon) / close - 1
        )

        # Classification target:
        # 1 = positive forward return
        # 0 = non-positive forward return
        # Missing future prices must remain missing.
        future_return = df[f"forward_return_{horizon}d"]

        df[f"target_up_{horizon}d"] = (
            future_return.gt(0)
            .astype("Int64")
            .mask(future_return.isna(), pd.NA)
        )

    return df


# ============================================================
# HISTORICAL STATISTICS
# ============================================================

def calculate_statistics(df: pd.DataFrame) -> dict:

    returns = df["Close"].pct_change().dropna()

    if returns.empty:
        raise ValueError("Not enough data to calculate statistics")

    total_return = (
        df["Close"].iloc[-1] / df["Close"].iloc[0] - 1
    )

    # Compound annual growth rate using trading-day count.
    years = (len(df) - 1) / 252

    cagr = (1 + total_return) ** (1 / years) - 1

    # Annualized return volatility.
    volatility = returns.std() * np.sqrt(252)

    # Risk-adjusted return; assumes zero risk-free rate.
    sharpe = (
        returns.mean() / returns.std() * np.sqrt(252)
        if returns.std() > 0
        else np.nan
    )

    # Drawdown from historical peak.
    equity_curve = df["Close"] / df["Close"].iloc[0]

    running_peak = equity_curve.cummax()

    drawdown = equity_curve / running_peak - 1

    return {
        "total_return": total_return,
        "CAGR": cagr,
        "annualized_volatility": volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": drawdown.min(),
        "positive_day_ratio": (returns > 0).mean()
    }


# ============================================================
# HISTORICAL INDICATOR ANALYSIS
# ============================================================

def analyze_rsi(
    df: pd.DataFrame,
    horizon: int = 10
) -> pd.DataFrame:

    df = df.copy()

    # Divide historical RSI observations into ranges.
    df["RSI_zone"] = pd.cut(
        df["RSI_14"],
        bins=[-np.inf, 30, 40, 50, 60, 70, np.inf],
        labels=[
            "Below 30",
            "30-40",
            "40-50",
            "50-60",
            "60-70",
            "Above 70"
        ]
    )

    target = f"forward_return_{horizon}d"

    # Exclude observations without a known future outcome.
    valid = df.dropna(subset=["RSI_zone", target])

    summary = valid.groupby(
        "RSI_zone",
        observed=True
    )[target].agg(
        observations="count",
        average_return="mean",
        median_return="median",
        win_rate=lambda x: (x > 0).mean(),
        volatility="std"
    )

    return summary
