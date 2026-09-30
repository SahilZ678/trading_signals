"""Causal daily-bar outcome simulation shared by labels and paper tracking."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from trading.backtesting.execution import long_entry_fill, long_exit_trigger, validate_bars


@dataclass(frozen=True)
class TradeOutcome:
    status: str
    entry_date: str | None = None
    entry_price: float | None = None
    exit_date: str | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    holding_sessions: int = 0
    target_1_touched: bool = False
    target_2_touched: bool = False
    mae_r: float | None = None
    mfe_r: float | None = None
    net_r: float | None = None

    def record(self) -> dict:
        return asdict(self)


def simulate_long_outcome(order: dict, future_bars: pd.DataFrame, cfg) -> TradeOutcome:
    """Apply the deployed daily-bar entry/stop/trailing/time policy.

    ``future_bars`` must begin on the session after the signal close. A buy
    order expires after that first session. The stop in force before a bar wins
    any intrabar ambiguity; a trailing stop only becomes active the next bar.
    """
    if future_bars.empty:
        return TradeOutcome("AWAITING_NEXT_SESSION")
    validate_bars(future_bars)
    first_date, first = future_bars.index[0], future_bars.iloc[0]
    entry = long_entry_fill(order, first, cfg.slippage_fraction)
    if entry is None:
        if order["order_type"] == "BUY_STOP" and float(first["Open"]) > float(order["max_entry_price"]):
            return TradeOutcome("CAPPED_OUT_GAP")
        return TradeOutcome("UNFILLED_EXPIRED")
    stop = float(order["initial_stop"])
    risk = entry - stop
    if not math.isfinite(risk) or risk <= 0:
        return TradeOutcome("INVALID_RISK")
    target_1 = entry + float(order.get("target_1_r", 1.5)) * risk
    target_2 = entry + float(order.get("target_2_r", 2.5)) * risk
    entry_date = str(pd.Timestamp(first_date).date())
    position = {"stop": stop, "target2": target_2, "pending_exit": None}
    highest = entry
    target_1_touched = bool(float(first["High"]) >= target_1)
    target_2_touched = False
    mae = min(0.0, (float(first["Low"]) - entry) / risk)
    mfe = max(0.0, (float(first["High"]) - entry) / risk)
    sessions = 1
    if float(first["Low"]) <= stop:
        return TradeOutcome(
            "CLOSED", entry_date, entry, entry_date, stop * (1 - cfg.slippage_fraction),
            "ENTRY_BAR_STOP_AMBIGUOUS", sessions, target_1_touched, False, mae, mfe,
            (stop * (1 - cfg.slippage_fraction) - entry) / risk,
        )
    for date, bar in future_bars.iloc[1:].iterrows():
        sessions += 1
        target_1_touched |= bool(float(bar["High"]) >= target_1)
        target_2_touched |= bool(float(bar["High"]) >= target_2)
        mae = min(mae, (float(bar["Low"]) - entry) / risk)
        mfe = max(mfe, (float(bar["High"]) - entry) / risk)
        trigger = long_exit_trigger(position, bar)
        if trigger is not None:
            raw_price, reason = trigger
            price = raw_price * (1 - cfg.slippage_fraction)
            return TradeOutcome(
                "CLOSED", entry_date, entry, str(pd.Timestamp(date).date()), price, reason,
                sessions, target_1_touched, target_2_touched, mae, mfe, (price - entry) / risk,
            )
        highest = max(highest, float(bar["Close"]))
        atr = float(bar.get("atr14", np.nan))
        if math.isfinite(atr) and atr > 0:
            position["stop"] = max(position["stop"], highest - cfg.trailing_stop_atr * atr)
        if sessions >= cfg.max_holding_sessions:
            position["pending_exit"] = "TIME_EXIT_NEXT_OPEN"
        elif float(bar["Close"]) <= position["stop"]:
            position["pending_exit"] = "CLOSE_BELOW_TRAILING_STOP"
    return TradeOutcome(
        "OPEN", entry_date, entry, None, None, None, sessions,
        target_1_touched, target_2_touched, mae, mfe, None,
    )
