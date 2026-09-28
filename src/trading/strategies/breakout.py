"""Trend/relative-strength breakout, extracted from the existing scanner."""
import pandas as pd
from trading.research.experiments import CONFIRMED_BREAKOUT_V1
from trading.strategies.base import BaseSwingStrategy


class BreakoutStrategy(BaseSwingStrategy):
    name = "BREAKOUT"
    experiment = CONFIRMED_BREAKOUT_V1

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df
        close = x["Close"]
        spy_return = x.get("spy_return20", pd.Series(0.0, index=x.index))
        rs = x["return20"] - spy_return
        score = (
            20 * (close > x["sma50"]) + 15 * (x["sma20"] > x["sma50"])
            + 15 * (close > x["sma200"]) + 10 * (x["macd_hist"] > 0)
            + 10 * x["rsi14"].between(50, 70) + 15 * (rs > 0)
            + 5 * (x["rel_volume"] >= 1.0) + 10 * (x["return20"] > 0)
        )
        # A completed resistance break and established primary trend define
        # eligibility. Momentum, RSI, volume and extension are quality inputs,
        # not a conjunction that selects only a fully extended move.
        valid = (close > x["sma200"]) & (x["sma50"] > x["sma200"])
        lookback = int(self._param("breakout_lookback_sessions", 20))
        if lookback < 2:
            raise ValueError("breakout_lookback_sessions must be >= 2")
        if lookback == 20 and "prior_20d_high" in x:
            prior_high = x["prior_20d_high"]
        else:
            prior_high = x["High"].shift(1).rolling(
                lookback, min_periods=lookback
            ).max()
        valid &= close > prior_high
        atr = x["atr14"]
        entry = x["High"] + self._param("entry_buffer_atr", .10) * atr
        stop = pd.concat([
            entry - self._param("stop_atr", 2.0) * atr,
            x["recent_low5"] - self._param("entry_buffer_atr", .10) * atr,
        ], axis=1).max(axis=1)
        return self._build(
            x, valid, entry, stop, "BUY_STOP", score,
            f"Completed close above prior {lookback}-session high with trend "
            "and relative strength; next-session buy-stop",
            setup_state="CONFIRMED_BREAKOUT",
        )
