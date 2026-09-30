"""Causal daily inverse head-and-shoulders with volume-confirmed breakouts."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from trading.research.config import ScannerConfig
from trading.research.experiments import INVERSE_HEAD_SHOULDERS_V1
from trading.strategies.base import BaseSwingStrategy


class InverseHeadShouldersStrategy(BaseSwingStrategy):
    """Three consecutive confirmed troughs; trade only the first neckline break.

    A pivot at p is known only at p + ihs_pivot_sessions. Neckline anchors are
    the intervening highs. No centered indicator is exposed before confirmation.
    Early entries, mandatory retests, and failed-pattern shorts are not part of
    this confirmed-breakout version.
    """

    name = "INVERSE_HEAD_SHOULDERS"
    experiment = INVERSE_HEAD_SHOULDERS_V1
    diagnostic_columns = (
        "left_shoulder_date", "head_date", "right_shoulder_date",
        "left_shoulder_low", "head_low", "right_shoulder_low",
        "neckline_at_breakout", "neckline_at_head", "neckline_slope",
        "pattern_sessions", "pattern_height", "shoulder_price_difference",
        "shoulder_time_ratio", "height_atr_per_session",
        "left_shoulder_volume", "head_volume", "right_shoulder_volume",
        "breakout_volume_multiple", "target_from_breakout", "target_from_head",
        "pass_geometry", "pass_prior_decline", "pass_bull_market",
        "pass_near_year_high", "pass_declining_volume", "pass_breakout_volume",
        "pass_first_breakout",
    )

    def __init__(self, cfg=None):
        super().__init__(cfg or ScannerConfig())
        c = self.cfg
        counts = (
            c.ihs_top_n, c.ihs_pivot_sessions, c.ihs_min_pattern_sessions,
            c.ihs_max_pattern_sessions, c.ihs_max_breakout_wait_sessions,
            c.ihs_prior_decline_sessions,
        )
        numeric = (
            c.ihs_shoulder_price_tolerance, c.ihs_shoulder_time_ratio,
            c.ihs_min_head_depth_atr, c.ihs_min_height_atr_per_session,
            c.ihs_min_prior_decline_atr, c.ihs_right_volume_ratio,
            c.ihs_breakout_volume_multiple, c.ihs_max_distance_from_year_high,
            c.ihs_stop_buffer_atr,
        )
        if (any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in counts)
                or not all(math.isfinite(v) and v > 0 for v in numeric)
                or c.ihs_min_pattern_sessions < 4 * c.ihs_pivot_sessions
                or c.ihs_max_pattern_sessions < c.ihs_min_pattern_sessions
                or c.ihs_max_breakout_wait_sessions < c.ihs_pivot_sessions
                or c.ihs_prior_decline_sessions <= c.ihs_pivot_sessions
                or c.ihs_shoulder_price_tolerance >= 1
                or c.ihs_shoulder_time_ratio < 1
                or c.ihs_right_volume_ratio >= 1
                or c.ihs_breakout_volume_multiple <= 1
                or c.ihs_max_distance_from_year_high >= 1
                or c.ihs_shoulder_preference not in {"either", "right_higher", "left_higher"}
                or c.ihs_stop_location not in {"right_shoulder", "head"}):
            raise ValueError("Invalid inverse head-and-shoulders configuration")

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        if not df.index.is_monotonic_increasing or df.index.has_duplicates:
            raise ValueError("Inverse head-and-shoulders requires ordered unique bars")
        c, p = self.cfg, self.cfg.ihs_pivot_sessions
        low, high, close, volume, atr = (
            df[key].to_numpy(dtype=float)
            for key in ("Low", "High", "Close", "Volume", "atr14")
        )
        # Exclude the breakout bar itself from its comparison volume.
        average_volume = df["Volume"].shift(1).rolling(20, min_periods=20).mean()
        year_high = df.get("prior_high_252", df["High"].shift(1).rolling(252).max())
        missing = pd.Series(np.nan, index=df.index)
        bull = ((df.get("spy_close", missing) > df.get("spy_sma200", missing))
                & (df["Close"] > df.get("sma200", missing))).to_numpy()
        near_high = (df["Close"] >= year_high * (1 - c.ihs_max_distance_from_year_high)).to_numpy()
        rows, troughs = [], []
        mask = pd.Series(False, index=df.index)
        entry, stop, score, target1, target2 = (
            pd.Series(np.nan, index=df.index) for _ in range(5)
        )

        for i in range(len(df)):
            pivot = i - p
            if pivot >= p:
                window = low[pivot - p:i + 1]
                if (np.isfinite(window).all()
                        and low[pivot] < low[pivot - p:pivot].min()
                        and low[pivot] <= low[pivot + 1:i + 1].min()):
                    troughs.append(pivot)
            # Bounded history makes long historical comparisons inexpensive.
            troughs = [t for t in troughs
                       if i - t <= c.ihs_max_pattern_sessions + c.ihs_max_breakout_wait_sessions]
            row = {}
            rows.append(row)
            if len(troughs) < 3:
                continue
            left, head, right = troughs[-3:]
            width = right - left
            if (head - left < 2 * p or right - head < 2 * p
                    or not c.ihs_min_pattern_sessions <= width <= c.ihs_max_pattern_sessions
                    or i - right > c.ihs_max_breakout_wait_sessions
                    or not np.isfinite(atr[i]) or atr[i] <= 0):
                continue
            observed = np.column_stack((low[left:i + 1], high[left:i + 1],
                                        close[left:i + 1], volume[left:i + 1]))
            if not np.isfinite(observed).all() or (observed <= 0).any():
                continue
            peak1 = left + 1 + int(np.argmax(high[left + 1:head]))
            peak2 = head + 1 + int(np.argmax(high[head + 1:right]))
            slope = (high[peak2] - high[peak1]) / (peak2 - peak1)

            def neckline(at):
                return high[peak1] + slope * (at - peak1)

            neck, neck_head = neckline(i), neckline(head)
            height = neck_head - low[head]
            if height <= 0:
                continue
            price_difference = abs(low[left] - low[right]) / height
            time_ratio = max(head - left, right - head) / min(head - left, right - head)
            # Compare both arms of the shoulders as well as head spacing.
            arm_ratio = max(peak1 - left, right - peak2) / min(peak1 - left, right - peak2)
            shoulder_preference = (
                c.ihs_shoulder_preference == "either"
                or (c.ihs_shoulder_preference == "right_higher" and low[right] >= low[left])
                or (c.ihs_shoulder_preference == "left_higher" and low[left] >= low[right])
            )
            geometry = (
                min(low[left], low[right]) - low[head] >= c.ihs_min_head_depth_atr * atr[i]
                and min(neckline(left) - low[left], neckline(right) - low[right]) > 0
                and price_difference <= c.ihs_shoulder_price_tolerance
                and max(time_ratio, arm_ratio) <= c.ihs_shoulder_time_ratio
                and height / atr[i] / width >= c.ihs_min_height_atr_per_session
                and shoulder_preference
            )
            start = left - c.ihs_prior_decline_sessions
            prior_decline = (
                start >= 0 and np.isfinite(close[start:left + 1]).all()
                and close[start] - low[left] >= c.ihs_min_prior_decline_atr * atr[left]
                and close[left - p] < close[start]
            )
            ls_vol, head_vol, rs_vol = (
                float(volume[t - p:t + p + 1].mean()) for t in (left, head, right)
            )
            if not all(np.isfinite(v) and v > 0 for v in (ls_vol, head_vol, rs_vol)):
                continue
            declining_volume = (ls_vol >= head_vol > rs_vol
                                and rs_vol <= ls_vol * c.ihs_right_volume_ratio)
            vol_multiple = volume[i] / average_volume.iloc[i] if average_volume.iloc[i] > 0 else np.nan
            # A weak first breakout consumes the pattern too. A later recross
            # cannot turn that failed breakout into a new qualified signal.
            prior_dates = np.arange(right + 1, i)
            first_breakout = (
                close[i] > neck
                and not np.any(close[right + 1:i] > neckline(prior_dates))
                and low[right + 1:i + 1].min() > low[head]
            )
            row.update(dict(zip(
                ("left_shoulder_date", "head_date", "right_shoulder_date"),
                (str(pd.Timestamp(df.index[t]).date()) for t in (left, head, right)),
            )))
            row.update({
                "left_shoulder_low": low[left], "head_low": low[head],
                "right_shoulder_low": low[right], "neckline_at_breakout": neck,
                "neckline_at_head": neck_head, "neckline_slope": slope,
                "pattern_sessions": width, "pattern_height": height,
                "shoulder_price_difference": price_difference, "shoulder_time_ratio": time_ratio,
                "height_atr_per_session": height / atr[i] / width,
                "left_shoulder_volume": ls_vol, "head_volume": head_vol,
                "right_shoulder_volume": rs_vol, "breakout_volume_multiple": vol_multiple,
                "target_from_breakout": neck + (neck - low[head]),
                "target_from_head": neck + height,
                "pass_geometry": geometry, "pass_prior_decline": prior_decline,
                "pass_bull_market": bool(bull[i]), "pass_near_year_high": bool(near_high[i]),
                "pass_declining_volume": declining_volume,
                "pass_breakout_volume": vol_multiple >= c.ihs_breakout_volume_multiple,
                "pass_first_breakout": first_breakout,
            })
            mask.iloc[i] = all(row[key] for key in row if key.startswith("pass_"))
            entry.iloc[i] = high[i] + self._param("entry_buffer_atr", .10) * atr[i]
            stop.iloc[i] = low[right if c.ihs_stop_location == "right_shoulder" else head] - c.ihs_stop_buffer_atr * atr[i]
            target1.iloc[i], target2.iloc[i] = sorted((row["target_from_breakout"], row["target_from_head"]))
            # Do not chase a breakout whose first measured objective is spent.
            mask.iloc[i] &= target1.iloc[i] > entry.iloc[i] + self._param("max_breakout_chase_atr", .25) * atr[i]
            score.iloc[i] = (
                30 * (1 - price_difference / c.ihs_shoulder_price_tolerance)
                + 25 / time_ratio + 25 * min(1., vol_multiple / 3)
                + 20 * (1 - rs_vol / ls_vol)
            )

        risk = (entry - stop).where(entry > stop)
        out = self._build(
            df, mask, entry, stop, "BUY_STOP", score,
            "Inverse head-and-shoulders in a bullish market; symmetric shoulders, "
            "contracting volume and first high-volume neckline close; next-session buy-stop",
            exit_policy=self.experiment.exit_policy,
            target_1_r=(target1 - entry) / risk,
            target_2_r=(target2 - entry) / risk,
        )
        diagnostics = pd.DataFrame(rows, index=df.index).reindex(columns=self.diagnostic_columns)
        for key in self.diagnostic_columns:
            out[key] = diagnostics[key]
        return out
