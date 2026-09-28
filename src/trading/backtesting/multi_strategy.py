"""Conservative daily-bar backtester for five entry systems.

Signals are formed AFTER close t; planned entry is eligible ONLY on session t+1.
When stop and target are touched in the same bar, stop wins. An entry-day
profit target is not credited because OHLC does not reveal event ordering.
Each (strategy, ticker) is an INDEPENDENT account, not one shared portfolio.
"""
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from trading.backtesting.execution import long_entry_fill, long_exit_trigger, validate_bars


@dataclass
class StrategyBacktestConfig:
    initial_equity: float = 20_000.0
    risk_fraction: float = .005
    allocation_fraction: float = .20
    slippage_fraction: float = .0005
    commission_per_order: float = 0.0
    max_sessions: int = 20
    trailing_atr: float = 2.0
    min_price: float = 10.0
    min_avg_dollar_volume: float = 25_000_000.0
    min_atr_pct: float = .01
    max_atr_pct: float = .08


@dataclass
class StrategyBacktestResult:
    ticker: str
    strategy: str
    equity: pd.DataFrame
    trades: pd.DataFrame


class MultiStrategyBacktester:
    def __init__(self, cfg: StrategyBacktestConfig | None = None):
        self.cfg = cfg or StrategyBacktestConfig()
        if not (self.cfg.initial_equity > 0 and 0 < self.cfg.risk_fraction <= 1
                and 0 < self.cfg.allocation_fraction <= 1
                and 0 <= self.cfg.slippage_fraction < 1
                and self.cfg.commission_per_order >= 0 and self.cfg.max_sessions > 0
                and self.cfg.trailing_atr > 0):
            raise ValueError("Invalid backtest configuration")

    def run(self, ticker: str, features: pd.DataFrame, strategy,
            start_date: str, end_date: str) -> StrategyBacktestResult:
        df = features.sort_index().copy()
        if df.empty or df.index.has_duplicates:
            raise ValueError("Need nonempty unique-date daily data")
        signals = strategy.generate_signals(df)  # full trailing-feature history
        # Same common eligibility filters as daily scanning (when available).
        if {"avg_dollar_volume", "atr_pct"}.issubset(df.columns):
            tradable = (
                (df["Close"] >= self.cfg.min_price)
                & (df["avg_dollar_volume"] >= self.cfg.min_avg_dollar_volume)
                & df["atr_pct"].between(self.cfg.min_atr_pct, self.cfg.max_atr_pct)
            ).fillna(False)
            signals.loc[~tradable, "signal"] = False
        dates = (df.index >= pd.Timestamp(start_date)) & (df.index <= pd.Timestamp(end_date))
        df, signals = df.loc[dates], signals.loc[dates]
        if df.empty:
            return StrategyBacktestResult(ticker, strategy.name,
                                          pd.DataFrame(columns=["equity"]),
                                          pd.DataFrame())
        validate_bars(df)
        cfg, cash, position, trades, curves = self.cfg, self.cfg.initial_equity, None, [], []

        def close_trade(date, raw_exit, why):
            nonlocal cash, position
            price = max(0.001, float(raw_exit) * (1 - cfg.slippage_fraction))
            proceeds = position["shares"] * price - cfg.commission_per_order
            cash += proceeds
            trades.append({
                "ticker": ticker, "strategy": strategy.name,
                "entry_date": position["entry_date"], "exit_date": date,
                "entry_price": position["entry"], "exit_price": price,
                "shares": position["shares"], "pnl": proceeds - position["cost"],
                "return_pct": (proceeds - position["cost"]) / position["cost"],
                "holding_sessions": position["sessions"], "exit_reason": why,
                "target1_touched": position["target1_touched"],
            })
            position = None

        for i, (date, row) in enumerate(df.iterrows()):
            open_, high, low, close = map(float, [row["Open"], row["High"], row["Low"], row["Close"]])
            # No same-day reentry after closing an existing position.
            had_position_at_open = position is not None
            # 1) Existing positions can exit at the next open or intraday stop/target.
            if position is not None:
                position["sessions"] += 1
                trigger = long_exit_trigger(position, row)
                if trigger is not None:
                    close_trade(date, *trigger)
                elif high >= position["target1"]:
                    position["target1_touched"] = True

            # 2) Only yesterday's completed signal can create today's order.
            if position is None and not had_position_at_open and i > 0:
                previous = signals.iloc[i-1]
                if pd.notna(previous["signal"]) and bool(previous["signal"]):
                    fill = long_entry_fill(previous, row, cfg.slippage_fraction)
                    stop = float(previous["initial_stop"])
                    if fill is not None:
                        risk = fill - stop
                        qty = min(
                            math.floor(cash * cfg.risk_fraction / risk),
                            math.floor(cash * cfg.allocation_fraction / fill),
                            math.floor(max(0, cash - cfg.commission_per_order) / fill),
                        )
                        if qty > 0:
                            cost = qty * fill + cfg.commission_per_order
                            cash -= cost
                            position = {
                                "entry_date": date, "entry": fill, "shares": qty,
                                        "cost": cost, "stop": stop, "highest": close,
                                        "target1": fill + float(previous.get("target_1_r", 1.5)) * risk,
                                        "target2": fill + float(previous.get("target_2_r", 2.5)) * risk,
                                "sessions": 1, "pending_exit": None,
                                "target1_touched": False,
                            }
                            # The low may precede entry: assume the adverse path.
                            if low <= stop:
                                close_trade(date, stop, "ENTRY_BAR_STOP_AMBIGUOUS")

            # 3) Updated stop becomes active ONLY on the next session.
            if position is not None:
                position["highest"] = max(position["highest"], close)
                atr = float(row["atr14"])
                if np.isfinite(atr) and atr > 0:
                    position["stop"] = max(
                        position["stop"], position["highest"] - cfg.trailing_atr * atr
                    )
                if position["sessions"] >= cfg.max_sessions:
                    position["pending_exit"] = "TIME_EXIT_NEXT_OPEN"
                elif close <= position["stop"]:
                    position["pending_exit"] = "CLOSE_BELOW_TRAILING_STOP"
            equity = cash + (position["shares"] * close if position else 0.0)
            curves.append({"Date": date, "equity": equity, "cash": cash,
                           "in_position": position is not None})

        # An open final position is marked and closed at last close with costs.
        if position is not None:
            last = df.iloc[-1]
            close_trade(df.index[-1], float(last["Close"]), "END_OF_TEST")
            curves[-1].update({"equity": cash, "cash": cash, "in_position": False})
        equity_df = pd.DataFrame(curves).set_index("Date")
        return StrategyBacktestResult(ticker, strategy.name, equity_df, pd.DataFrame(trades))

if __name__ == "__main__":
    # Compatibility entry point promised in Stage 3.5 architecture.
    from trading.backtesting.strategy_comparison import main
    main()
