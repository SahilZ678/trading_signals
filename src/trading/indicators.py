
import numpy as np
import pandas as pd


# ============================================================
# 1. SIMPLE MOVING AVERAGE (SMA)
# ============================================================

def sma(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    df = df.copy()

    # Average closing price over the last N trading days.
    df[f"SMA_{window}"] = df["Close"].rolling(window).mean()

    return df


# ============================================================
# 2. EXPONENTIAL MOVING AVERAGE (EMA)
# ============================================================

def ema(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    df = df.copy()

    # EMA gives more weight to recent prices than SMA.
    df[f"EMA_{window}"] = (
        df["Close"]
        .ewm(span=window, adjust=False)
        .mean()
    )

    return df


# ============================================================
# 3. RELATIVE STRENGTH INDEX (RSI)
# ============================================================

def rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    df = df.copy()

    delta = df["Close"].diff()

    # Separate positive and negative price changes.
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    # Wilder's RSI uses smoothed average gains/losses.
    avg_gain = gains.rolling(window).mean()
    avg_loss = losses.rolling(window).mean()

    # Initialize the recursive smoothing with the first
    # complete window rather than starting from day one.
    def wilder_smooth(values, initial):
        result = pd.Series(np.nan, index=values.index)

        if len(values) <= window:
            return result

        result.iloc[window] = initial.iloc[window]

        alpha = 1 / window

        for i in range(window + 1, len(values)):
            result.iloc[i] = (
                result.iloc[i - 1] * (1 - alpha)
                + values.iloc[i] * alpha
            )

        return result

    avg_gain = wilder_smooth(gains, avg_gain)
    avg_loss = wilder_smooth(losses, avg_loss)

    rs = avg_gain / avg_loss.replace(0, np.nan)

    result = 100 - (100 / (1 + rs))

    # Handle periods containing only gains or only losses.
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100)
    result = result.mask((avg_gain == 0) & (avg_loss > 0), 0)
    result = result.mask((avg_gain == 0) & (avg_loss == 0), 50)

    df[f"RSI_{window}"] = result

    return df


# ============================================================
# 4. MOVING AVERAGE CONVERGENCE DIVERGENCE (MACD)
# ============================================================

def macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9
) -> pd.DataFrame:

    df = df.copy()

    fast_ema = df["Close"].ewm(
        span=fast, adjust=False
    ).mean()

    slow_ema = df["Close"].ewm(
        span=slow, adjust=False
    ).mean()

    # Difference between short and long-term momentum.
    df["MACD"] = fast_ema - slow_ema

    # Smoothed MACD signal.
    df["MACD_signal"] = (
        df["MACD"]
        .ewm(span=signal, adjust=False)
        .mean()
    )

    # Positive histogram means MACD is above its signal.
    df["MACD_histogram"] = (
        df["MACD"] - df["MACD_signal"]
    )

    return df


# ============================================================
# 5. BOLLINGER BANDS
# ============================================================

def bollinger_bands(
    df: pd.DataFrame,
    window: int = 20,
    num_std: float = 2.0
) -> pd.DataFrame:

    df = df.copy()

    middle = df["Close"].rolling(window).mean()

    # Rolling standard deviation of closing prices.
    std = df["Close"].rolling(window).std()

    df["BB_middle"] = middle
    df["BB_upper"] = middle + num_std * std
    df["BB_lower"] = middle - num_std * std

    # Position within the bands.
    # 0 = lower band; 1 = upper band.
    width = (df["BB_upper"] - df["BB_lower"]).replace(0, np.nan)

    df["BB_percent"] = (
        (df["Close"] - df["BB_lower"]) / width
    )

    return df


# ============================================================
# 6. AVERAGE TRUE RANGE (ATR)
# ============================================================

def atr(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    df = df.copy()

    previous_close = df["Close"].shift(1)

    # True Range accounts for overnight gaps.
    high_low = df["High"] - df["Low"]

    high_close = (
        df["High"] - previous_close
    ).abs()

    low_close = (
        df["Low"] - previous_close
    ).abs()

    true_range = pd.concat(
        [high_low, high_close, low_close],
        axis=1
    ).max(axis=1)

    # Wilder's recursive smoothing.
    atr_values = pd.Series(np.nan, index=df.index)

    if len(df) >= window:
        atr_values.iloc[window - 1] = (
            true_range.iloc[:window].mean()
        )

        for i in range(window, len(df)):
            atr_values.iloc[i] = (
                atr_values.iloc[i - 1] * (window - 1)
                + true_range.iloc[i]
            ) / window

    df[f"ATR_{window}"] = atr_values

    # Express ATR relative to price for cross-stock comparison.
    df["ATR_percent"] = (
        atr_values / df["Close"] * 100
    )

    return df


# ============================================================
# 7. STOCHASTIC OSCILLATOR
# ============================================================

def stochastic(
    df: pd.DataFrame,
    window: int = 14,
    smooth: int = 3
) -> pd.DataFrame:

    df = df.copy()

    lowest_low = df["Low"].rolling(window).min()
    highest_high = df["High"].rolling(window).max()

    price_range = (
        highest_high - lowest_low
    ).replace(0, np.nan)

    # Measures where close sits within the recent range.
    df["stoch_k"] = (
        (df["Close"] - lowest_low) / price_range
    ) * 100

    df["stoch_d"] = (
        df["stoch_k"].rolling(smooth).mean()
    )

    return df


# ============================================================
# 8. ON-BALANCE VOLUME (OBV)
# ============================================================

def obv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    direction = np.sign(df["Close"].diff()).fillna(0)

    # Add volume on up days and subtract on down days.
    df["OBV"] = (
        direction * df["Volume"]
    ).cumsum()

    return df


# ============================================================
# 9. VWAP
# ============================================================

def vwap(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    typical_price = (
        df["High"] + df["Low"] + df["Close"]
    ) / 3

    cumulative_volume = df["Volume"].cumsum()

    # This is an anchored cumulative approximation using
    # daily bars, not true intraday session VWAP.
    df["VWAP"] = (
        (typical_price * df["Volume"]).cumsum()
        / cumulative_volume.replace(0, np.nan)
    )

    return df


# ============================================================
# 10. AVERAGE DIRECTIONAL INDEX (ADX)
# ============================================================

def adx(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    df = df.copy()

    up_move = df["High"].diff()
    down_move = -df["Low"].diff()

    plus_dm = pd.Series(
        np.where(
            (up_move > down_move) & (up_move > 0),
            up_move,
            0.0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move) & (down_move > 0),
            down_move,
            0.0
        ),
        index=df.index
    )

    previous_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    # Wilder smoothing, initialized from a complete window.
    def smooth(series):
        result = pd.Series(np.nan, index=series.index)

        if len(series) < window:
            return result

        result.iloc[window - 1] = series.iloc[:window].sum()

        for i in range(window, len(series)):
            result.iloc[i] = (
                result.iloc[i - 1]
                - result.iloc[i - 1] / window
                + series.iloc[i]
            )

        return result

    tr_smooth = smooth(tr)
    plus_smooth = smooth(plus_dm)
    minus_smooth = smooth(minus_dm)

    plus_di = (
        100 * plus_smooth / tr_smooth.replace(0, np.nan)
    )

    minus_di = (
        100 * minus_smooth / tr_smooth.replace(0, np.nan)
    )

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )

    # ADX itself is Wilder-smoothed DX.
    adx_values = pd.Series(np.nan, index=df.index)

    first_adx = 2 * window - 2

    if len(df) > first_adx:
        adx_values.iloc[first_adx] = (
            dx.iloc[window - 1:first_adx + 1].mean()
        )

        for i in range(first_adx + 1, len(df)):
            adx_values.iloc[i] = (
                adx_values.iloc[i - 1] * (window - 1)
                + dx.iloc[i]
            ) / window

    df["plus_DI"] = plus_di
    df["minus_DI"] = minus_di
    df["ADX"] = adx_values

    return df
