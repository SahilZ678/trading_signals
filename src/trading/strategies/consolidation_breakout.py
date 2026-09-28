"""Breakouts from tight, contracting-volume multi-week consolidations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from trading.strategies.base import BaseSwingStrategy


class ConsolidationBreakoutStrategy(BaseSwingStrategy):
    """Use a 15-session completed range and enter on its first pullback."""

    name = "CONSOLIDATION_BREAKOUT"

    def diagnostics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return each selection rule, including non-qualifying near misses."""
        x = df
        lookback = int(self._param("consolidation_min_sessions", 15))
        if lookback < 15:
            raise ValueError("consolidation_min_sessions must be >= 15")
        prior_high = x["High"].shift(1).rolling(lookback, min_periods=lookback).max()
        prior_low = x["Low"].shift(1).rolling(lookback, min_periods=lookback).min()
        range_height = prior_high - prior_low
        range_pct = range_height / prior_low.replace(0, np.nan)

        # Compare the recent completed consolidation volume with its earlier phase.
        recent_volume = x["Volume"].shift(1).rolling(5, min_periods=5).mean()
        earlier_volume = x["Volume"].shift(6).rolling(5, min_periods=5).mean()
        volume_contracting = recent_volume < earlier_volume
        sector_neutral_or_up = (
            x["sector_etf_close"]
            >= x["sector_etf_sma50"]
            * (1 - self._param("consolidation_sector_neutral_sma50_pct", 0.02))
        )

        tight_range = range_pct <= self._param("consolidation_max_range_pct", 0.10)
        breakout_close = x["Close"] > prior_high
        expanded_volume = x["rel_volume"] >= self._param(
            "consolidation_breakout_volume_multiple", 1.50
        )
        # Enter on a pullback to former resistance. A 1.6R objective needs a
        # 1.6-times-range target because the stop is the range low.
        entry = prior_high
        stop = prior_low
        risk = entry - stop
        target = entry + self._param("consolidation_target_r_multiple", 1.60) * risk
        score = (
            35 * (x["rel_volume"] >= 2.0)
            + 25 * (1 - range_pct / self._param("consolidation_max_range_pct", 0.10)).clip(0, 1)
            + 20 * (1 - recent_volume / earlier_volume).clip(0, 1)
            + 20 * (x["sector_etf_close"] >= x["sector_etf_sma50"])
        )
        valid = (
            tight_range & volume_contracting & breakout_close & expanded_volume
            & sector_neutral_or_up & np.isfinite(entry) & np.isfinite(stop) & (risk > 0)
        )
        out = pd.DataFrame(index=x.index)
        out["range_high"] = prior_high
        out["range_low"] = prior_low
        out["range_pct"] = range_pct
        out["recent_consolidation_volume"] = recent_volume
        out["earlier_consolidation_volume"] = earlier_volume
        out["pass_tight_range"] = tight_range.fillna(False)
        out["pass_declining_volume"] = volume_contracting.fillna(False)
        out["pass_breakout_close"] = breakout_close.fillna(False)
        out["pass_expanded_volume"] = expanded_volume.fillna(False)
        out["pass_sector_trend"] = sector_neutral_or_up.fillna(False)
        out["criteria_pass_count"] = (
            out[[
                "pass_tight_range", "pass_declining_volume", "pass_breakout_close",
                "pass_expanded_volume", "pass_sector_trend",
            ]].sum(axis=1)
        )
        out["near_miss_score"] = score
        out["signal"] = valid.fillna(False)
        out["entry_trigger"] = entry.where(valid)
        out["initial_stop"] = stop.where(valid)
        out["max_entry_price"] = entry.where(valid)
        out["order_type"] = "BUY_LIMIT"
        out["signal_score"] = score.where(valid)
        out["reason"] = (
            f"{lookback}-session tight consolidation breakout on expanding volume; "
            "buy first pullback to former range high"
        )
        out["measured_move_target"] = target.where(valid)
        return out

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.diagnostics(df)
