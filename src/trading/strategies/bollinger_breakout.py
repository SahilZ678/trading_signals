"""Expansion above upper Bollinger band, not a generic band touch."""
import pandas as pd
from trading.research.experiments import BOLLINGER_SQUEEZE_V1
from trading.strategies.base import BaseSwingStrategy


class BollingerBreakoutStrategy(BaseSwingStrategy):
    name = "BOLLINGER_BREAKOUT"
    experiment = BOLLINGER_SQUEEZE_V1

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        x, atr = df, df["atr14"]
        window = int(self._param("squeeze_percentile_lookback", 126))
        width_pct = (x["bb_width_percentile_126"] if window == 126
                     else x["bb_width"].rolling(window, min_periods=window).rank(pct=True))
        squeeze = width_pct.shift(1) <= self._param("squeeze_max_width_percentile", .20)
        valid = squeeze & (x["Close"].shift(1) <= x["bb_upper"].shift(1))
        valid &= (x["Close"] > x["bb_upper"]) & (x["bb_width"] > x["bb_width"].shift(1))
        valid &= (x["Close"] > x["sma200"]) & (x["sma50"] > x["sma200"])
        entry = x["High"] + self._param("entry_buffer_atr", .10) * atr
        stop = pd.concat([entry - 2.0 * atr, x["recent_low5"] - .10 * atr], axis=1).max(axis=1)
        score = 60 + ((x["bb_width"] / x["bb_width"].shift(1) - 1) * 100).clip(0, 20)
        score += (x["rel_volume"] * 10).clip(0, 20)
        return self._build(x, valid, entry, stop, "BUY_STOP", score,
                           "Completed Bollinger-width squeeze followed by upper-band expansion",
                           setup_state="SQUEEZE_EXPANSION")
