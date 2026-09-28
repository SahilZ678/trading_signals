"""Shared trailing indicators; weekly values are joined ONLY after week-end Friday.

The most recent incomplete week's resampled value is labeled Friday; a Monday-
Thursday daily row cannot see it via forward/asof join. All signal computations
use only the current and preceding completed daily bars.
"""
import numpy as np
import pandas as pd
from trading.research.legacy_scanner import SP500SwingScanner as LegacyScanner


def rsi_wilder(close: pd.Series, length: int) -> pd.Series:
    delta = close.diff()
    gains = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False,
                                    min_periods=length).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False,
                                        min_periods=length).mean()
    result = 100 - 100 / (1 + gains / losses.replace(0, np.nan))
    return result.mask((losses == 0) & (gains > 0), 100.0).mask(
        (losses == 0) & (gains == 0), 50.0
    )


class IndicatorEngine:
    def __init__(self, logger=None):
        self.log = logger

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        x = LegacyScanner.indicators(df)
        c, h, l = x["Close"], x["High"], x["Low"]
        x["ema200"] = c.ewm(span=200, adjust=False).mean()
        x["rsi2"] = rsi_wilder(c, 2)
        x["rsi7"] = rsi_wilder(c, 7)
        x["rsi14"] = rsi_wilder(c, 14)
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        x["macd"] = ema12 - ema26
        x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()
        x["macd_hist"] = x["macd"] - x["macd_signal"]

        basis = c.rolling(20, min_periods=20).mean()
        sd = c.rolling(20, min_periods=20).std(ddof=0)
        x["bb_mid"] = basis
        x["bb_upper"] = basis + 2 * sd
        x["bb_lower"] = basis - 2 * sd
        x["bb_width"] = (x["bb_upper"] - x["bb_lower"]) / basis.replace(0, np.nan)
        # This rank only uses completed widths available through this close.
        x["bb_width_percentile_126"] = x["bb_width"].rolling(
            126, min_periods=126
        ).rank(pct=True)
        lo14 = l.rolling(14, min_periods=14).min()
        hi14 = h.rolling(14, min_periods=14).max()
        x["stoch_k"] = 100 * (c - lo14) / (hi14 - lo14).replace(0, np.nan)
        x["stoch_d"] = x["stoch_k"].rolling(3, min_periods=3).mean()

        # Exclude today's bar so a signal can only confirm a breakout through
        # resistance that was known before the close.
        for window in (20, 63, 126, 252):
            x[f"prior_high_{window}"] = h.shift(1).rolling(
                window, min_periods=window
            ).max()
            x[f"prior_low_{window}"] = l.shift(1).rolling(
                window, min_periods=window
            ).min()
        # Compatibility names retained for existing strategy/report contracts.
        x["prior_20d_high"] = x["prior_high_20"]
        x["prior_20d_low"] = x["prior_low_20"]
        x["prior_range_5_atr"] = (
            (h.shift(1).rolling(5, min_periods=5).max()
             - l.shift(1).rolling(5, min_periods=5).min())
            / x["atr14"].replace(0, np.nan)
        )
        x["prior_range_20_atr"] = (
            (x["prior_high_20"] - x["prior_low_20"])
            / x["atr14"].replace(0, np.nan)
        )
        x["prior_range_20_pct"] = (
            (x["prior_high_20"] - x["prior_low_20"])
            / x["prior_low_20"].replace(0, np.nan)
        )
        x["range_contraction_ratio"] = (
            x["prior_range_5_atr"] / x["prior_range_20_atr"].replace(0, np.nan)
        )
        x["close_extension_atr"] = (
            (c - x["ema20"]) / x["atr14"].replace(0, np.nan)
        )
        x["close_extension_ema20_pct"] = c / x["ema20"].replace(0, np.nan) - 1
        x["close_extension_sma20_pct"] = c / x["sma20"].replace(0, np.nan) - 1

        # Friday-labeled aggregation. An incomplete week is inaccessible to
        # earlier weekdays because its Friday label is in the future.
        weekly_close = c.resample("W-FRI").last().dropna()
        weekly = pd.DataFrame({"weekly_close": weekly_close})
        weekly["weekly_rsi14"] = rsi_wilder(weekly_close, 14)
        weekly["weekly_sma20"] = weekly_close.rolling(20, min_periods=20).mean()
        labels = pd.DatetimeIndex(x.index).normalize()
        for field in ["weekly_close", "weekly_rsi14", "weekly_sma20"]:
            x[field] = weekly[field].reindex(labels, method="ffill").to_numpy()
        return x.replace([np.inf, -np.inf], np.nan)

    def calculate_all(self, history: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        out = {}
        for i, (ticker, frame) in enumerate(history.items(), start=1):
            try:
                out[ticker] = self.calculate(frame)
            except Exception as exc:
                if self.log:
                    self.log.warning("%s: indicator error: %s", ticker, exc)
            if self.log and i % 100 == 0:
                self.log.info("Indicator progress | %d/%d", i, len(history))
        return out
