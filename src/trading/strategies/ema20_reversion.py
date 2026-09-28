"""Weekly-uptrend pullbacks that reclaim the daily 20-period EMA."""
from __future__ import annotations

import numpy as np
import pandas as pd

from trading.strategies.base import BaseSwingStrategy


class Ema20ReversionStrategy(BaseSwingStrategy):
    """A fully specified version of the 20-EMA mean-reversion setup.

    A weekly uptrend means price is above a rising completed 20-week average
    with weekly RSI at least 50. A reversal candle touches the daily EMA20,
    closes above it, and has a green real body. Entries are next-session
    buy-stops above that candle's high, avoiding an assumed close-time fill.
    """

    name = "EMA20_REVERSION"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df
        close, ema20, atr = x["Close"], x["ema20"], x["atr14"]
        pullback_pct = self._param("ema20_reversion_pullback_pct", 0.02)
        stop_below_ema_pct = self._param(
            "ema20_reversion_stop_below_ema_pct", 0.015
        )
        weekly_uptrend = (
            (x["weekly_close"] > x["weekly_sma20"])
            & (x["weekly_sma20"] > x["weekly_sma20"].shift(5))
            & (x["weekly_rsi14"] >= 50)
        )
        reversal = (
            (x["Low"] <= ema20)
            & (close >= ema20)
            & (close > x["Open"])
        )
        valid = (
            (close > x["ema200"])
            & weekly_uptrend
            & ((close / ema20 - 1).abs() <= pullback_pct)
            & x["rsi14"].between(40, 55)
            & (x["rel_volume"] < 1.0)
            & reversal
        )
        entry = x["High"] + self._param("entry_buffer_atr", 0.10) * atr
        # "Whichever is smaller" means the lower of the reversal low and the
        # 1.5%-below-EMA protective level.
        stop = pd.concat(
            [x["Low"], ema20 * (1 - stop_below_ema_pct)], axis=1
        ).min(axis=1)
        risk = entry - stop
        valid &= np.isfinite(entry) & np.isfinite(stop) & (risk > 0)

        score = (
            35 * (x["weekly_rsi14"] >= 55)
            + 25 * (close > x["ema200"])
            + 20 * (x["rel_volume"] <= 0.8)
            + 20 * (1 - (close / ema20 - 1).abs() / pullback_pct).clip(0, 1)
        )
        out = pd.DataFrame(index=x.index)
        out["signal"] = valid.fillna(False)
        out["entry_trigger"] = entry.where(valid)
        out["initial_stop"] = stop.where(valid)
        out["max_entry_price"] = (
            entry + self._param("max_breakout_chase_atr", 0.25) * atr
        ).where(valid)
        out["order_type"] = "BUY_STOP"
        out["signal_score"] = score.where(valid)
        out["reason"] = (
            "Weekly uptrend; daily 20-EMA touch and bullish reversal on "
            "below-average pullback volume; next-session buy-stop"
        )
        return out
