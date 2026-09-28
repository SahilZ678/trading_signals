"""Testable mean-reversion definition; weekly features must be completed."""
import pandas as pd
from trading.strategies.base import BaseSwingStrategy


class TripleRSIStrategy(BaseSwingStrategy):
    name = "TRIPLE_RSI"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        x, atr = df, df["atr14"]
        # A recovery from an oversold RSI(2) reading. RSI(7/14) prevent
        # treating every upward price tick as a mean-reversion signal.
        valid = (x["rsi2"].shift(1) < 10) & (x["rsi2"] > x["rsi2"].shift(1))
        valid &= (x["rsi7"] < 40) & (x["rsi14"] < 50)
        valid &= (x["weekly_close"] > x["weekly_sma20"])
        valid &= (x["weekly_rsi14"] >= 45) & (x["Close"] > x["sma200"])
        entry = x["High"] + self._param("entry_buffer_atr", .10) * atr
        stop = x["Low"].rolling(3, min_periods=3).min() - .10 * atr
        score = (55 + (10 - x["rsi2"].shift(1)).clip(0, 20)
                 + (40 - x["rsi7"]).clip(0, 15)
                 + (x["weekly_rsi14"] - 45).clip(0, 10))
        return self._build(x, valid, entry, stop, "BUY_STOP", score,
                           "RSI2 recovery after oversold signal in completed weekly uptrend")
