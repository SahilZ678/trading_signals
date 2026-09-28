
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trading.strategies.swing import SwingStrategyConfig


@dataclass
class BacktestConfig:
    initial_capital: float = 20_000
    risk_per_trade: float = 0.01
    max_allocation: float = 0.25
    slippage: float = 0.0005
    commission: float = 0.0


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    final_equity: float


@dataclass
class Position:
    shares: int
    entry_price: float
    entry_date: object
    entry_cost: float
    stop_price: float
    highest_close: float
    holding_days: int = 0
    pending_exit: str | None = None


class BacktestEngine:

    def __init__(
        self,
        config: BacktestConfig | None = None,
        strategy_config: SwingStrategyConfig | None = None
    ):
        self.config = config or BacktestConfig()
        self.strategy_config = (
            strategy_config or SwingStrategyConfig()
        )

        if self.config.initial_capital <= 0:
            raise ValueError("Initial capital must be positive")

        if not 0 < self.config.risk_per_trade <= 1:
            raise ValueError("Invalid risk per trade")

        if not 0 < self.config.max_allocation <= 1:
            raise ValueError("Invalid maximum allocation")

        if not 0 <= self.config.slippage < 1:
            raise ValueError("Invalid slippage")

        if self.config.commission < 0:
            raise ValueError("Commission cannot be negative")

        if self.strategy_config.atr_multiplier <= 0:
            raise ValueError("ATR multiplier must be positive")

        if self.strategy_config.max_holding_days < 1:
            raise ValueError("Holding period must be positive")

    def run(self, df: pd.DataFrame) -> BacktestResult:

        df = df.sort_index().copy()

        if df.empty or df.index.has_duplicates:
            raise ValueError("Data must be nonempty with unique dates")

        required = [
            "Open", "High", "Low", "Close",
            "ATR_14", "entry_signal", "exit_signal"
        ]

        if df[required].isna().any().any():
            # Warm-up NaNs in ATR are allowed, but not OHLC.
            if df[["Open", "High", "Low", "Close"]].isna().any().any():
                raise ValueError("Missing OHLC prices")

        cash = self.config.initial_capital
        position = None

        trades = []
        equity_history = []

        c = self.config
        s = self.strategy_config

        def sell(position, price, date, reason):
            nonlocal cash

            # Sell executions receive an adverse slippage adjustment.
            execution_price = price * (1 - c.slippage)

            proceeds = (
                position.shares * execution_price
                - c.commission
            )

            cash += proceeds

            pnl = proceeds - position.entry_cost

            trades.append({
                "entry_date": position.entry_date,
                "exit_date": date,
                "entry_price": position.entry_price,
                "exit_price": execution_price,
                "shares": position.shares,
                "pnl": pnl,
                "return_pct": pnl / position.entry_cost,
                "holding_days": position.holding_days,
                "exit_reason": reason
            })

            return None

        # ====================================================
        # PROCESS EACH TRADING SESSION
        # ====================================================

        for i in range(len(df)):

            row = df.iloc[i]
            date = df.index[i]

            # Yesterday's completed signal determines
            # today's opening order.
            previous = df.iloc[i - 1] if i > 0 else None

            # =================================================
            # 1. EXECUTE PENDING EXIT AT TODAY'S OPEN
            # =================================================

            if position is not None and position.pending_exit:

                position = sell(
                    position,
                    row["Open"],
                    date,
                    position.pending_exit
                )

            # =================================================
            # 2. CHECK TODAY'S OPENING ENTRY
            # =================================================

            if position is None and previous is not None:

                if bool(previous["entry_signal"]):

                    atr = previous["ATR_14"]

                    if pd.notna(atr) and atr > 0:

                        entry_price = (
                            row["Open"] * (1 + c.slippage)
                        )

                        stop_distance = (
                            atr * s.atr_multiplier
                        )

                        stop_price = entry_price - stop_distance

                        # Risk budget uses account equity.
                        equity = cash

                        risk_budget = (
                            equity * c.risk_per_trade
                        )

                        risk_shares = int(
                            risk_budget / stop_distance
                        )

                        # Never allocate more than 25% of equity.
                        allocation_shares = int(
                            (equity * c.max_allocation)
                            / entry_price
                        )

                        # Also enforce available cash.
                        cash_shares = int(
                            max(cash - c.commission, 0)
                            / entry_price
                        )

                        shares = min(
                            risk_shares,
                            allocation_shares,
                            cash_shares
                        )

                        if shares > 0 and stop_price > 0:

                            cost = (
                                shares * entry_price
                                + c.commission
                            )

                            cash -= cost

                            position = Position(
                                shares=shares,
                                entry_price=entry_price,
                                entry_date=date,
                                entry_cost=cost,
                                stop_price=stop_price,
                                highest_close=entry_price
                            )

            # =================================================
            # 3. INTRADAY STOP LOSS
            # =================================================

            if position is not None:

                position.holding_days += 1

                if row["Low"] <= position.stop_price:

                    # If price gaps below the stop, assume
                    # execution at the worse opening price.
                    stop_execution = min(
                        row["Open"],
                        position.stop_price
                    )

                    position = sell(
                        position,
                        stop_execution,
                        date,
                        "stop_loss"
                    )

            # =================================================
            # 4. UPDATE TRAILING STOP AFTER THE CLOSE
            # =================================================

            if position is not None:

                position.highest_close = max(
                    position.highest_close,
                    row["Close"]
                )

                current_atr = row["ATR_14"]

                if pd.notna(current_atr) and current_atr > 0:

                    trailing_stop = (
                        position.highest_close
                        - s.atr_multiplier * current_atr
                    )

                    # A long-position stop can move upward,
                    # but never downward.
                    position.stop_price = max(
                        position.stop_price,
                        trailing_stop
                    )

                # These signals become actionable
                # at the NEXT session's open.
                if bool(row["exit_signal"]):
                    position.pending_exit = "momentum_exit"

                elif (
                    position.holding_days
                    >= s.max_holding_days
                ):
                    position.pending_exit = "time_exit"

            # =================================================
            # 5. MARK PORTFOLIO TO MARKET
            # =================================================

            market_value = (
                position.shares * row["Close"]
                if position is not None
                else 0.0
            )

            equity_history.append({
                "Date": date,
                "cash": cash,
                "market_value": market_value,
                "equity": cash + market_value,
                "in_position": position is not None
            })

        # ====================================================
        # 6. CLOSE REMAINING POSITION AT FINAL CLOSE
        # ====================================================

        if position is not None:

            last_date = df.index[-1]
            last_close = df["Close"].iloc[-1]

            position = sell(
                position,
                last_close,
                last_date,
                "end_of_backtest"
            )

            equity_history[-1]["cash"] = cash
            equity_history[-1]["market_value"] = 0.0
            equity_history[-1]["equity"] = cash
            equity_history[-1]["in_position"] = False

        equity_df = (
            pd.DataFrame(equity_history)
            .set_index("Date")
        )

        trades_df = pd.DataFrame(trades)

        return BacktestResult(
            equity_curve=equity_df,
            trades=trades_df,
            final_equity=cash
        )
