
from dataclasses import dataclass
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from trading.strategies.scalping import (
    TICKERS,
    NY,
    Config,
    fetch_bars,
    add_indicators,
    calculate_shares,
)


@dataclass
class EnhancedConfig(Config):
    # 12 completed 5-minute bars = 60-minute lookback.
    sweep_lookback: int = 12

    # Require a meaningful move beyond the prior level.
    sweep_buffer_atr: float = 0.05

    # A sweep should close back inside the level,
    # with a relatively strong candle close.
    bullish_close_location: float = 0.60
    bearish_close_location: float = 0.40

    # Reject structurally unreasonable stop distances.
    min_plan_risk_atr: float = 0.5
    max_plan_risk_atr: float = 2.5

    # Intraday squeeze-risk PROXIES, not squeeze detection.
    rapid_rise_30m: float = 0.015
    high_relative_volume: float = 1.8
    high_short_float_pct: float = 15.0

    # Do not create new candidates late in the session.
    last_entry_time: time = time(15, 0)


def load_short_context(
    path: str = "data/external/short_context.csv",
) -> dict:
    """
    Optional externally sourced short-interest context.

    This file is NOT broker authorization to sell short.
    Stale short-interest records are ignored.
    """
    source = Path(path)

    if not source.exists():
        return {}

    df = pd.read_csv(source)

    required = {"ticker", "asof", "short_float_pct"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{path} requires columns: {sorted(required)}"
        )

    df["ticker"] = df["ticker"].str.upper()
    df["asof"] = pd.to_datetime(
        df["asof"], errors="coerce"
    )

    today = pd.Timestamp.now(tz=NY).date()
    result = {}

    for _, row in df.iterrows():
        asof = row["asof"]
        value = row["short_float_pct"]

        if pd.isna(asof) or pd.isna(value):
            continue

        age_days = (today - asof.date()).days

        if not 0 <= age_days <= 30:
            continue

        result[row["ticker"]] = float(value)

    return result


def add_sweep_columns(
    today: pd.DataFrame,
    cfg: EnhancedConfig,
) -> pd.DataFrame:
    """
    Detect the sweep CANDLE, not the trade entry.

    shift(1) ensures the current candle cannot define
    the high/low that it supposedly swept.
    """
    today = today.copy()

    today["prior_60m_high"] = (
        today["High"]
        .shift(1)
        .rolling(cfg.sweep_lookback)
        .max()
    )

    today["prior_60m_low"] = (
        today["Low"]
        .shift(1)
        .rolling(cfg.sweep_lookback)
        .min()
    )

    candle_range = (
        today["High"] - today["Low"]
    ).replace(0, np.nan)

    # 0 means candle closed at its low;
    # 1 means candle closed at its high.
    today["close_location"] = (
        today["Close"] - today["Low"]
    ) / candle_range

    sweep_buffer = (
        today["atr14"] * cfg.sweep_buffer_atr
    )

    # Bullish: price breaks below a known low,
    # then closes back ABOVE that low.
    today["bullish_sweep"] = (
        (
            today["Low"]
            < today["prior_60m_low"] - sweep_buffer
        )
        & (
            today["Close"]
            > today["prior_60m_low"]
        )
        & (
            today["close_location"]
            >= cfg.bullish_close_location
        )
    ).fillna(False)

    # Bearish: price breaks above a known high,
    # then closes back BELOW that high.
    today["bearish_sweep"] = (
        (
            today["High"]
            > today["prior_60m_high"] + sweep_buffer
        )
        & (
            today["Close"]
            < today["prior_60m_high"]
        )
        & (
            today["close_location"]
            <= cfg.bearish_close_location
        )
    ).fillna(False)

    return today


def get_sweep_confirmations(today: pd.DataFrame) -> dict:
    """
    Previous candle: sweep.
    Latest candle: confirmation.

    A signal can only be used AFTER the latest candle closes.
    """
    if len(today) < 2:
        return {"long": False, "short": False}

    previous = today.iloc[-2]
    latest = today.iloc[-1]

    long_confirmed = (
        bool(previous["bullish_sweep"])
        and latest["Close"] > previous["High"]
        and latest["Close"] > latest["ema20"]
        and latest["relative_volume"] >= 1.0
    )

    short_confirmed = (
        bool(previous["bearish_sweep"])
        and latest["Close"] < previous["Low"]
        and latest["Close"] < latest["ema20"]
        and latest["relative_volume"] >= 1.0
    )

    return {
        "long": bool(long_confirmed),
        "short": bool(short_confirmed),
    }


def get_fresh_orb_signals(
    today: pd.DataFrame,
    opening_high: float,
    opening_low: float,
    atr: float,
    cfg: EnhancedConfig,
) -> dict:
    """
    Require the FIRST completed close beyond the ORB level.

    This avoids reporting the same 10 AM breakout again
    at 1 PM just because price is still above the range.
    """
    latest = today.iloc[-1]

    earlier_closes = today["Close"].iloc[:-1]

    buffer = cfg.breakout_buffer_atr * atr

    long_level = opening_high + buffer
    short_level = opening_low - buffer

    first_long_break = (
        not (earlier_closes > long_level).any()
        and latest["Close"] > long_level
    )

    first_short_break = (
        not (earlier_closes < short_level).any()
        and latest["Close"] < short_level
    )

    long_signal = (
        first_long_break
        and latest["Close"] > latest["vwap"]
        and latest["Close"] > latest["ema20"]
        and latest["relative_volume"] >= cfg.min_relative_volume
    )

    short_signal = (
        first_short_break
        and latest["Close"] < latest["vwap"]
        and latest["Close"] < latest["ema20"]
        and latest["relative_volume"] >= cfg.min_relative_volume
    )

    return {
        "long": bool(long_signal),
        "short": bool(short_signal),
        "long_level": float(long_level),
        "short_level": float(short_level),
    }


def get_squeeze_risk(
    today: pd.DataFrame,
    cfg: EnhancedConfig,
    short_float_pct: float | None,
) -> tuple[bool, str]:
    """
    Price/volume risk filter for SHORT candidates.

    OHLCV cannot identify actual forced short covering.
    This function detects conditions where shorting into
    unusual upside momentum may be especially hazardous.
    """
    latest = today.iloc[-1]

    if len(today) < 7:
        return False, "INSUFFICIENT_30M_HISTORY"

    reference_close = float(
        today["Close"].iloc[-7]
    )

    rise_30m = (
        float(latest["Close"]) / reference_close - 1
    )

    peak_30m = (
        float(today["High"].iloc[-6:].max())
        / reference_close - 1
    )

    rel_volume = float(latest["relative_volume"])

    price_above_vwap = (
        latest["Close"] > latest["vwap"]
    )

    # Intraday price/volume proxy.
    momentum_risk = (
        rise_30m >= cfg.rapid_rise_30m
        and rel_volume >= cfg.high_relative_volume
        and price_above_vwap
    )

    # Optional extra flag using independently sourced
    # historical short-float context.
    positioning_risk = (
        short_float_pct is not None
        and short_float_pct >= cfg.high_short_float_pct
        and peak_30m >= 0.01
        and rel_volume >= 1.3
    )

    reasons = []

    if momentum_risk:
        reasons.append("RAPID_UPSIDE_MOMENTUM")

    if positioning_risk:
        reasons.append("HIGH_SHORT_FLOAT_AND_UPSIDE_ACTIVITY")

    return bool(reasons), "|".join(reasons) or "NONE"


def build_plan(
    direction: str,
    setup: str,
    today: pd.DataFrame,
    opening_high: float,
    opening_low: float,
    atr: float,
    cfg: EnhancedConfig,
) -> dict:
    """
    Creates a hypothetical next-bar STOP-ENTRY plan.

    The entry is above/below the confirmation candle,
    NOT a claim that we already filled at that price.
    """
    latest = today.iloc[-1]
    previous = today.iloc[-2]

    buffer = cfg.breakout_buffer_atr * atr

    if direction == "LONG":
        entry = float(latest["High"]) + buffer

        if setup == "SWEEP":
            stop = (
                min(
                    float(previous["Low"]),
                    float(latest["Low"]),
                )
                - buffer
            )
        else:
            stop = (
                min(
                    float(latest["Low"]),
                    opening_high - 0.25 * atr,
                )
                - buffer
            )

        risk = entry - stop

        target_1 = entry + risk
        target_2 = entry + 2 * risk

    else:
        entry = float(latest["Low"]) - buffer

        if setup == "SWEEP":
            stop = (
                max(
                    float(previous["High"]),
                    float(latest["High"]),
                )
                + buffer
            )
        else:
            stop = (
                max(
                    float(latest["High"]),
                    opening_low + 0.25 * atr,
                )
                + buffer
            )

        risk = stop - entry

        target_1 = entry - risk
        target_2 = entry - 2 * risk

    valid_risk = (
        entry > 0
        and stop > 0
        and np.isfinite(risk)
        and cfg.min_plan_risk_atr * atr
        <= risk
        <= cfg.max_plan_risk_atr * atr
    )

    shares = (
        calculate_shares(entry, stop, cfg)
        if valid_risk
        else 0
    )

    return {
        "setup": setup,
        "direction": direction,
        "entry_trigger": round(entry, 2),
        "stop_loss": round(stop, 2),
        "target_1": round(target_1, 2),
        "target_2": round(target_2, 2),
        "risk_per_share": round(risk, 4),
        "shares": shares,
        "valid_risk": bool(valid_risk and shares > 0),
    }


def scan_ticker(
    ticker: str,
    cfg: EnhancedConfig,
    short_context: dict,
) -> dict:
    df = add_indicators(fetch_bars(ticker))

    if len(df) < 30:
        raise ValueError("Insufficient completed bars")

    session_date = df.index[-1].date()

    today = df.loc[
        df.index.date == session_date
    ].between_time("09:30", "15:55").copy()

    # Require the actual 9:30–9:45 opening range.
    if (
        len(today) < 4
        or today.index[0].time() != time(9, 30)
        or today.index[2].time() != time(9, 40)
    ):
        raise ValueError("Incomplete opening-range data")

    opening_high = float(today["High"].iloc[:3].max())
    opening_low = float(today["Low"].iloc[:3].min())

    today = add_sweep_columns(today, cfg)

    latest = today.iloc[-1]
    atr = float(latest["atr14"])

    needed = [
        "Close", "High", "Low", "ema20",
        "vwap", "relative_volume",
    ]

    if (
        not np.isfinite(atr)
        or atr <= 0
        or not all(np.isfinite(latest[col]) for col in needed)
    ):
        raise ValueError("Invalid indicators on latest candle")

    orb = get_fresh_orb_signals(
        today, opening_high, opening_low, atr, cfg
    )

    sweeps = get_sweep_confirmations(today)

    short_float_pct = short_context.get(ticker)

    squeeze_risk, squeeze_reason = get_squeeze_risk(
        today, cfg, short_float_pct
    )

    # Collect independent setups. Do not silently choose
    # between conflicting signals.
    candidates = []

    if sweeps["long"]:
        candidates.append(("SWEEP", "LONG"))

    if sweeps["short"]:
        candidates.append(("SWEEP", "SHORT"))

    if orb["long"]:
        candidates.append(("ORB", "LONG"))

    if orb["short"]:
        candidates.append(("ORB", "SHORT"))

    now = pd.Timestamp.now(tz=NY)

    last_bar_end = (
        today.index[-1] + pd.Timedelta(minutes=5)
    )

    age_minutes = (
        now - last_bar_end
    ).total_seconds() / 60

    fresh = (
        now.weekday() < 5
        and time(9, 45) <= now.time() < cfg.last_entry_time
        and 0 <= age_minutes <= cfg.max_data_age_minutes
    )

    result = {
        "ticker": ticker,
        "bar_time_et": str(today.index[-1]),
        "last_close": round(float(latest["Close"]), 2),
        "vwap": round(float(latest["vwap"]), 2),
        "relative_volume": round(
            float(latest["relative_volume"]), 2
        ),
        "opening_high": round(opening_high, 2),
        "opening_low": round(opening_low, 2),

        # Always show reference breakout levels.
        "orb_long_above": round(orb["long_level"], 2),
        "orb_short_below": round(orb["short_level"], 2),

        "bullish_sweep_candidate": bool(
            latest["bullish_sweep"]
        ),
        "bearish_sweep_candidate": bool(
            latest["bearish_sweep"]
        ),

        "short_float_pct": short_float_pct,
        "squeeze_risk": squeeze_risk,
        "squeeze_risk_reason": squeeze_reason,

        "setup": None,
        "direction": None,
        "entry_trigger": None,
        "stop_loss": None,
        "target_1": None,
        "target_2": None,
        "risk_per_share": None,
        "shares": 0,
        "status": "WAIT",
        "data_age_minutes": round(age_minutes, 1),
    }

    if len(candidates) == 1:
        setup, direction = candidates[0]

        plan = build_plan(
            direction,
            setup,
            today,
            opening_high,
            opening_low,
            atr,
            cfg,
        )

        result.update(plan)

        if not plan["valid_risk"]:
            result["status"] = "NO_TRADE_RISK_FILTER"

        elif direction == "SHORT" and squeeze_risk:
            result["status"] = "BLOCK_SHORT_SQUEEZE_RISK"

        elif direction == "SHORT":
            # A scanner cannot verify a broker locate.
            result["status"] = "SHORT_CANDIDATE_BROKER_CHECK"

        else:
            result["status"] = "LONG_CANDIDATE"

    elif len(candidates) > 1:
        result["status"] = "MULTIPLE_SETUPS_REVIEW"
        result["setup"] = "|".join(
            f"{setup}_{direction}"
            for setup, direction in candidates
        )

    # The market/data gate takes precedence over all setups.
    if not fresh:
        result["status"] = "STALE_OR_MARKET_CLOSED"

    return result


def main():
    cfg = EnhancedConfig()
    short_context = load_short_context()

    results = []

    for ticker in TICKERS:
        try:
            results.append(
                scan_ticker(ticker, cfg, short_context)
            )
        except Exception as exc:
            print(f"{ticker}: ERROR - {exc}")

    if not results:
        raise RuntimeError("No valid scan results")

    report = pd.DataFrame(results)

    output_dir = Path("data/reports/scalping")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "enhanced_signals.csv"
    report.to_csv(output_path, index=False)

    display_columns = [
        "ticker",
        "last_close",
        "setup",
        "direction",
        "entry_trigger",
        "stop_loss",
        "target_1",
        "target_2",
        "shares",
        "squeeze_risk",
        "status",
    ]

    print("\nENHANCED INTRADAY SIGNALS")
    print("=" * 90)
    print(report[display_columns].to_string(index=False))

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
