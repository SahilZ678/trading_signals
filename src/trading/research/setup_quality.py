"""Causal setup measurements and transparent ordinal selection scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _series(frame: pd.DataFrame, name: str, default=np.nan) -> pd.Series:
    return pd.to_numeric(frame.get(name, pd.Series(default, index=frame.index)), errors="coerce")


def _clip(values, low=0., high=1.) -> pd.Series:
    return pd.Series(values, index=values.index, dtype=float).clip(low, high)


def setup_quality(frame: pd.DataFrame, entry, stop, *, strategy_id: str,
                  setup_state: str, weights: dict[str, float], cfg) -> pd.DataFrame:
    """Return per-bar quality data using only that bar and earlier observations.

    ``prior_high_*`` are rolling reference levels, not claims that a precise
    order-book resistance level exists. A missing overhead reference is labeled
    ``UNKNOWN`` rather than treated as unlimited upside.
    """
    index = frame.index
    close, high, low, open_ = (_series(frame, name) for name in ("Close", "High", "Low", "Open"))
    atr, ema20, sma20 = (_series(frame, name) for name in ("atr14", "ema20", "sma20"))
    e = pd.Series(entry, index=index, dtype=float)
    s = pd.Series(stop, index=index, dtype=float)
    span = (high - low).replace(0, np.nan)
    prior_close = close.shift(1)
    close_location = (close - low) / span
    gap_atr = (open_ - prior_close) / atr.replace(0, np.nan)
    range_atr = span / atr.replace(0, np.nan)
    entry_extension_atr = (e - ema20) / atr.replace(0, np.nan)
    entry_extension_ema20_pct = e / ema20.replace(0, np.nan) - 1
    entry_extension_sma20_pct = e / sma20.replace(0, np.nan) - 1

    references = pd.DataFrame({
        f"prior_high_{window}": _series(frame, f"prior_high_{window}")
        for window in (63, 126, 252)
    })
    overhead = references.where(references.ge(e, axis=0)).min(axis=1).replace(np.inf, np.nan)
    risk = e - s
    room_r = (overhead - e) / risk.replace(0, np.nan)
    relative_strength = _series(frame, "return20") - _series(frame, "spy_return20")
    consolidation = 1 - _clip(_series(frame, "prior_range_20_atr") / 8)
    components = {
        "relative_strength": _clip((relative_strength + .05) / .10),
        "consolidation": consolidation,
        "volume": _clip((_series(frame, "rel_volume") - 1) / 1.5),
        "close_location": _clip(close_location),
        "upside_room": pd.Series(np.where(room_r.notna(), _clip(room_r / 2.5), .40), index=index),
        "entry_extension_penalty": _clip(
            entry_extension_atr / getattr(cfg, "max_entry_extension_atr", 2.5)
        ),
        "gap_penalty": _clip(gap_atr.clip(lower=0) / 1.5),
    }
    score = pd.Series(0., index=index)
    total_weight = sum(abs(value) for value in weights.values())
    for name, weight in weights.items():
        value = components.get(name, pd.Series(0., index=index)).fillna(0.)
        score += weight * value
    score = 100 * score / total_weight if total_weight else score

    result = pd.DataFrame(index=index)
    result["strategy_id"] = strategy_id
    result["setup_state"] = setup_state
    result["close_location"] = close_location
    result["range_atr"] = range_atr
    result["gap_atr"] = gap_atr
    result["entry_extension_atr"] = entry_extension_atr
    result["entry_extension_ema20_pct"] = entry_extension_ema20_pct
    result["entry_extension_sma20_pct"] = entry_extension_sma20_pct
    result["known_overhead_reference"] = overhead
    result["upside_room_r"] = room_r
    result["upside_room_class"] = np.select(
        [room_r.isna(), room_r < 1.5], ["UNKNOWN", "INSUFFICIENT"], default="ADEQUATE"
    )
    result["volume_class"] = np.select(
        [_series(frame, "rel_volume") < 1, _series(frame, "rel_volume") >= 1.5],
        ["WEAK", "STRONG"], default="NORMAL",
    )
    result["close_location_class"] = np.select(
        [close_location < .4, close_location >= .7], ["WEAK", "STRONG"], default="NEUTRAL"
    )
    result["gap_class"] = np.select(
        [gap_atr > 1.5, gap_atr < -.75], ["ELEVATED", "DOWN"], default="NORMAL"
    )
    result["entry_extension_class"] = np.select(
        [entry_extension_atr > getattr(cfg, "max_entry_extension_atr", 2.5),
         entry_extension_atr > .7 * getattr(cfg, "max_entry_extension_atr", 2.5)],
        ["ELEVATED", "CAUTION"], default="NORMAL",
    )
    for name, values in components.items():
        result[f"selection_{name}"] = values
    result["selection_score"] = score
    return result
