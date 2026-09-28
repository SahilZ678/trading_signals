"""Pre-breakout consolidation watchlist with a conditional next-session entry."""
import pandas as pd

from trading.research.experiments import BREAKOUT_READY_V1
from trading.strategies.base import BaseSwingStrategy


class BreakoutReadyStrategy(BaseSwingStrategy):
    name = "BREAKOUT_READY"
    experiment = BREAKOUT_READY_V1

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        x, atr = df, df["atr14"]
        lookback = int(self._param("breakout_lookback_sessions", 20))
        prior_high = (
            x["prior_20d_high"] if lookback == 20 and "prior_20d_high" in x
            else x["High"].shift(1).rolling(lookback, min_periods=lookback).max()
        )
        distance_atr = (prior_high - x["Close"]) / atr.replace(0, float("nan"))
        trend = (x["Close"] > x["sma200"]) & (x["sma50"] > x["sma200"])
        # The stock remains below known resistance, but close enough that a
        # one-session stop order represents a defined conditional entry.
        observed = (trend & distance_atr.between(0, self._param(
            "breakout_ready_max_distance_atr", 1.0
        )))
        entry = prior_high + self._param("entry_buffer_atr", .10) * atr
        stop = pd.concat([
            entry - self._param("stop_atr", 2.0) * atr,
            x["recent_low5"] - self._param("entry_buffer_atr", .10) * atr,
        ], axis=1).max(axis=1)
        score = 50 + 25 * (x["return20"] > x.get("spy_return20", 0))
        score += 15 * (x["rel_volume"] >= 1) + 10 * (distance_atr <= .5)
        out = self._build(
            x, observed, entry, stop, "BUY_STOP", score,
            f"Uptrend consolidating within {self._param('breakout_ready_max_distance_atr', 1.0):g} "
            f"ATR below completed {lookback}-session resistance; next-session buy-stop",
            setup_state="BREAKOUT_READY",
        )
        out["resistance_level"] = prior_high
        out["distance_to_resistance_atr"] = distance_atr
        out["watch_entry_trigger"] = entry.where(observed)
        out["watch_initial_stop"] = stop.where(observed)
        return out
