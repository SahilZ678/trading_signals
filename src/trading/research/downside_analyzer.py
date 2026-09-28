"""Independent downside/pullback context for the daily bullish-breakout scanner.

These are completed-bar research flags, not short-sale orders or proof that
price will fall. A bullish RSI recovery is explicitly distinct from a bearish
RSI rollover. No future data is used.
"""
from __future__ import annotations

import math
import pandas as pd


class DownsideAnalyzer:
    """Attach downside cautions and independent pullback/weakness watchlist rows."""

    def __init__(self, cfg=None):
        self.cfg = cfg

    @staticmethod
    def _valid(row, columns: tuple[str, ...]) -> bool:
        try:
            return all(math.isfinite(float(row[name])) for name in columns)
        except (KeyError, TypeError, ValueError):
            return False

    def evaluate(self, ticker: str, df: pd.DataFrame) -> dict:
        """Evaluate the last two completed daily bars only (no forward labels)."""
        empty = {
            "ticker": ticker,
            "downside_flags": "",
            "caution": False,
            "caution_count": 0,
            "pullback_in_progress": False,
            "triple_rsi_downside": False,
            "rsi_rollover": False,
            "watchlist_type": "",
            "downside_reason": "",
            "rsi2": None,
            "rsi7": None,
            "rsi14": None,
            "ema20": None,
            "sma20": None,
            "sma50": None,
        }
        required = ("Close", "ema20", "sma20", "sma50", "rsi2", "rsi7", "rsi14")
        if len(df) < 2:
            return empty
        latest, previous = df.iloc[-1], df.iloc[-2]
        if not self._valid(latest, required) or not self._valid(
            previous, ("Close", "rsi2", "rsi7", "rsi14")
        ):
            return empty

        close, prior_close = float(latest["Close"]), float(previous["Close"])
        r2, r7, r14 = (float(latest[f"rsi{n}"]) for n in (2, 7, 14))
        p2, p7, p14 = (float(previous[f"rsi{n}"]) for n in (2, 7, 14))
        ema20 = float(latest["ema20"])
        sma20 = float(latest["sma20"])
        sma50 = float(latest["sma50"])

        # A current retracement beneath the 20-day EMA while daily price
        # weakens. This can happen in an otherwise longer-term uptrend.
        pullback = close < ema20 and close < prior_close

        # All three RSIs pointing lower with short/medium momentum subdued.
        # This is NOT the bullish Triple RSI reversal strategy signal.
        rollover = r2 < p2 and r7 < p7 and r14 < p14 and r7 < 50 and r14 < 55
        oversold = r2 <= 20 and r7 < 40 and r14 < 50

        flags = []
        reasons = []
        if pullback:
            flags.append("PULLBACK_BELOW_EMA20")
            reasons.append("Close below EMA20 and below previous close")
        if rollover:
            flags.append("RSI_2_7_14_ROLLOVER")
            reasons.append("RSI2, RSI7 and RSI14 are all declining")
        if oversold:
            flags.append("TRIPLE_RSI_DOWNSIDE")
            reasons.append("RSI2 <= 20, RSI7 < 40, RSI14 < 50")

        return {
            **empty,
            "downside_flags": "|".join(flags),
            "caution": bool(flags),
            "caution_count": len(flags),
            "pullback_in_progress": pullback,
            "triple_rsi_downside": oversold,
            "rsi_rollover": rollover,
            "watchlist_type": (
                "DEEP_PULLBACK" if pullback and close < sma50
                else "PULLBACK_IN_UPTREND" if pullback else "RSI_DOWNSIDE"
                if flags else ""
            ),
            "downside_reason": "; ".join(reasons),
            "rsi2": round(r2, 2),
            "rsi7": round(r7, 2),
            "rsi14": round(r14, 2),
            "ema20": round(ema20, 2),
            "sma20": round(sma20, 2),
            "sma50": round(sma50, 2),
        }
