"""Create causal, execution-aware labels from strategy signals."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from trading.research.outcomes import simulate_long_outcome


DEFAULT_FEATURE_COLUMNS = [
    "return20", "spy_return20", "rel_volume", "atr_pct", "rsi14", "macd_hist",
    "close_extension_atr", "close_extension_ema20_pct", "close_extension_sma20_pct",
    "bb_width_percentile_126", "prior_range_20_atr", "range_contraction_ratio",
]


def label_strategy_outcomes(ticker: str, features: pd.DataFrame, strategy, cfg,
                            feature_columns: list[str] | None = None) -> pd.DataFrame:
    """Label every eligible signal using only subsequent executable sessions.

    The signal itself uses features through session ``t``. The simulator starts
    at ``t+1`` and applies the same cap, stop, trailing, and time-exit policy
    used by the paper tracker. Rows remain available for failed/unfilled
    entries so execution probability can be modelled separately.
    """
    feature_columns = feature_columns or DEFAULT_FEATURE_COLUMNS
    signals = strategy.generate_signals(features)
    rows = []
    for date, signal in signals.loc[signals["signal"].fillna(False).astype(bool)].iterrows():
        order = {
            "order_type": str(signal["order_type"]),
            "entry_trigger": float(signal["entry_trigger"]),
            "initial_stop": float(signal["initial_stop"]),
            "max_entry_price": float(signal["max_entry_price"]),
            "target_1_r": float(signal.get("target_1_r", 1.5)),
            "target_2_r": float(signal.get("target_2_r", 2.5)),
        }
        if not all(math.isfinite(value) for value in order.values() if isinstance(value, float)):
            continue
        outcome = simulate_long_outcome(order, features.loc[features.index > date], cfg).record()
        record = {
            "ticker": ticker,
            "strategy": strategy.name,
            "strategy_id": str(signal.get("strategy_id", strategy.name.lower())),
            "signal_date": pd.Timestamp(date),
            "entry_executed": outcome["status"] in {"OPEN", "CLOSED"},
            "target_1_before_stop": bool(outcome["target_1_touched"]),
            "target_2_before_stop": bool(outcome["target_2_touched"]),
            "outcome_status": outcome["status"],
            **outcome,
        }
        bar = features.loc[date]
        for column in feature_columns:
            value = bar.get(column, np.nan)
            record[column] = float(value) if pd.notna(value) else np.nan
        rows.append(record)
    return pd.DataFrame(rows)


def label_universe_outcomes(features: dict[str, pd.DataFrame], strategies: list, cfg,
                            feature_columns: list[str] | None = None) -> pd.DataFrame:
    """Materialize labels for all supplied ticker/strategy pairs."""
    records = [
        label_strategy_outcomes(ticker, frame, strategy, cfg, feature_columns)
        for ticker, frame in features.items()
        if ticker != "SPY" for strategy in strategies
    ]
    return pd.concat([record for record in records if not record.empty], ignore_index=True) if any(
        not record.empty for record in records
    ) else pd.DataFrame()
