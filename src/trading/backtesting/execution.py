"""Daily-bar execution assumptions, shared by account and portfolio tests."""
import math
import numpy as np


def validate_bars(frame):
    prices = frame[["Open", "High", "Low", "Close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("OHLC prices must be finite and positive")
    open_, high, low, close = prices.T
    if ((low > np.minimum(open_, close)) | (high < np.maximum(open_, close))
            | (low > high)).any():
        raise ValueError("Inconsistent OHLC prices")


def long_entry_fill(order, bar, slippage):
    """One-session order. BUY_STOP retains the historical capped-entry policy.

    A capped stop is a simulation assumption, not an unrestricted stop-market
    fill guarantee. Buy limits require penetration (or a marketable open),
    receive no fill on an intraday touch alone, and never pay above their limit.
    """
    entry, stop, cap = (float(order[key]) for key in
                        ("entry_trigger", "initial_stop", "max_entry_price"))
    if not all(math.isfinite(x) for x in (entry, stop, cap)):
        return None
    if not 0 < stop < entry <= cap:
        return None
    open_, high, low = (float(bar[key]) for key in ("Open", "High", "Low"))
    if order["order_type"] == "BUY_LIMIT":
        if open_ <= stop:
            return None
        if open_ <= entry:
            return min(entry, open_ * (1 + slippage))
        return entry if low < entry else None
    if order["order_type"] == "BUY_STOP":
        if open_ > cap or high < entry:
            return None
        fill = max(open_, entry) * (1 + slippage)
        return fill if fill <= cap else None
    raise ValueError(f"Unsupported order type: {order['order_type']}")


def long_exit_trigger(position, bar):
    """Use only the stop published before this bar; stop wins ambiguity."""
    open_, high, low = (float(bar[key]) for key in ("Open", "High", "Low"))
    if position["pending_exit"]:
        return open_, position["pending_exit"]
    if open_ <= position["stop"]:
        return open_, "STOP_GAP"
    if open_ >= position["target2"]:
        return position["target2"], "TARGET2_GAP"
    if low <= position["stop"]:
        return position["stop"], "STOP_OR_AMBIGUOUS_BAR"
    if high >= position["target2"]:
        return position["target2"], "TARGET2"
    return None
