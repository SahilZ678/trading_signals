"""A common signal contract for scan AND historical simulation."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import pandas as pd
from trading.research.setup_quality import setup_quality


@dataclass(frozen=True)
class StrategySignal:
    ticker: str
    strategy: str
    signal_date: str
    order_type: str
    entry_trigger: float
    initial_stop: float
    max_entry_price: float
    signal_score: float
    reason: str
    strategy_id: str = "unversioned"
    setup_state: str = "UNCLASSIFIED"
    exit_policy: str = "ATR_TRAIL_2P5R_TIME_20"
    target_1_r: float = 1.5
    target_2_r: float = 2.5


class BaseSwingStrategy(ABC):
    name = "BASE"
    experiment = None
    def __init__(self, cfg=None):
        self.cfg = cfg

    def _param(self, name: str, default):
        return getattr(self.cfg, name, default)

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """One output row per historical bar, never using future bars."""

    def _build(self, df: pd.DataFrame, mask, entry, stop, order_type: str,
               score, reason: str, *, setup_state: str | None = None,
               target_1_r: float = 1.5, target_2_r: float = 2.5,
               exit_policy: str = "ATR_TRAIL_2P5R_TIME_20") -> pd.DataFrame:
        """Validate a planned order and return a DataFrame with standard fields."""
        e = pd.Series(entry, index=df.index, dtype=float)
        s = pd.Series(stop, index=df.index, dtype=float)
        sc = pd.Series(score, index=df.index, dtype=float)
        atr = df["atr14"].astype(float)
        risk = e - s
        valid = (pd.Series(mask, index=df.index).fillna(False).astype(bool)
                 & e.gt(0) & s.gt(0) & risk.ge(0.75 * atr)
                 & risk.le(2.5 * atr) & np.isfinite(e)
                 & np.isfinite(s) & np.isfinite(atr))
        experiment = self.experiment
        strategy_id = getattr(experiment, "strategy_id", self.name.lower())
        state = setup_state or getattr(experiment, "setup_state", "UNCLASSIFIED")
        weights = dict(getattr(experiment, "ranking_weights", ()))
        out = setup_quality(
            df, e, s, strategy_id=strategy_id, setup_state=state,
            weights=weights, cfg=self.cfg,
        )
        out["signal"] = valid
        out["setup_observed"] = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        out["entry_trigger"] = e.where(valid)
        out["initial_stop"] = s.where(valid)
        max_chase = self._param("max_breakout_chase_atr", 0.25)
        out["max_entry_price"] = (
            e if order_type == "BUY_LIMIT" else e + max_chase * atr
        ).where(valid)
        out["order_type"] = order_type
        out["signal_score"] = sc.where(valid)
        out["reason"] = reason
        out["exit_policy"] = exit_policy
        out["target_1_r"] = target_1_r
        out["target_2_r"] = target_2_r
        return out

    def latest_signal(self, ticker: str, df: pd.DataFrame) -> StrategySignal | None:
        signals = self.generate_signals(df)
        if signals.empty or not bool(signals["signal"].fillna(False).iloc[-1]):
            return None
        row = signals.iloc[-1]
        experiment = self.experiment
        return StrategySignal(
            ticker=ticker, strategy=self.name,
            signal_date=str(pd.Timestamp(signals.index[-1]).date()),
            order_type=str(row["order_type"]),
            entry_trigger=float(row["entry_trigger"]),
            initial_stop=float(row["initial_stop"]),
            max_entry_price=float(row["max_entry_price"]),
            signal_score=float(row["signal_score"]),
            reason=str(row["reason"]),
            strategy_id=str(row.get(
                "strategy_id", getattr(experiment, "strategy_id", self.name.lower())
            )),
            setup_state=str(row.get(
                "setup_state", getattr(experiment, "setup_state", "UNCLASSIFIED")
            )),
            exit_policy=str(row.get("exit_policy", "ATR_TRAIL_2P5R_TIME_20")),
            target_1_r=float(row.get("target_1_r", 1.5)),
            target_2_r=float(row.get("target_2_r", 2.5)),
        )
