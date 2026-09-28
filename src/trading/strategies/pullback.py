"""Uptrend pullback towards EMA20, using a true below-market limit order."""
import pandas as pd
from trading.research.experiments import TREND_PULLBACK_V1
from trading.strategies.base import BaseSwingStrategy


class PullbackStrategy(BaseSwingStrategy):
    name = "PULLBACK"
    experiment = TREND_PULLBACK_V1

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        x, atr = df, df["atr14"]
        score = (20 * (x["Close"] > x["sma50"])
                 + 20 * (x["sma20"] > x["sma50"])
                 + 20 * (x["sma50"] > x["sma200"])
                 + 20 * x["rsi14"].between(40, 62)
                 + 20 * (x["Close"] > x["Open"]))
        entry = x["ema20"] + self._param("pullback_limit_buffer_atr", .10) * atr
        observed = ((x["sma50"] > x["sma200"]) & (x["Close"] > x["sma200"])
                    & (x["Low"] <= x["ema20"] + 0.25 * atr))
        recovery = (x["Close"] > x["ema20"]) & (x["Close"] > x["Open"])
        valid = observed & recovery
        valid &= entry <= x["Close"] - self._param("pullback_min_discount_atr", .10) * atr
        stop = pd.concat([entry - atr,
            x["recent_low5"] - self._param("entry_buffer_atr", .10) * atr],
            axis=1).min(axis=1)
        out = self._build(x, valid, entry, stop, "BUY_LIMIT", score,
                          "Established uptrend pullback with bullish EMA20 recovery; buy at limit or better",
                          setup_state="RECOVERY_TRIGGER_READY")
        out["setup_observed"] = observed.fillna(False)
        out["recovery_ready"] = (observed & recovery).fillna(False)
        out["watch_entry_trigger"] = entry.where(observed)
        out["watch_initial_stop"] = stop.where(observed)
        return out
