"""MACD/Stochastic crossover confluence; research thresholds, not win-rate claims."""
import pandas as pd
from trading.strategies.base import BaseSwingStrategy


class MACDStochasticStrategy(BaseSwingStrategy):
    name = "MACD_STOCHASTIC"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        x, atr = df, df["atr14"]
        macd_cross = ((x["macd"].shift(1) <= x["macd_signal"].shift(1))
                      & (x["macd"] > x["macd_signal"]))
        stoch_cross = ((x["stoch_k"].shift(1) <= x["stoch_d"].shift(1))
                       & (x["stoch_k"] > x["stoch_d"]))
        valid = macd_cross & stoch_cross & (x["stoch_k"].shift(1) < 40)
        valid &= (x["Close"] > x["sma200"]) & (x["sma50"] > x["sma200"])
        entry = x["High"] + self._param("entry_buffer_atr", .10) * atr
        stop = x["Low"].rolling(3, min_periods=3).min() - .10 * atr
        score = (60 + (40 - x["stoch_k"].shift(1)).clip(0, 20)
                 + (x["rel_volume"] * 10).clip(0, 20))
        return self._build(x, valid, entry, stop, "BUY_STOP", score,
                           "MACD and stochastic bullish cross on same completed daily bar")
