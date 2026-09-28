
import numpy as np
import pandas as pd

from trading.backtesting.engine import BacktestResult


def calculate_performance(
    result: BacktestResult,
    initial_capital: float = 20_000
) -> dict:

    equity = result.equity_curve["equity"]

    returns = equity.pct_change().dropna()

    trades = result.trades

    # ========================================================
    # PORTFOLIO PERFORMANCE
    # ========================================================

    total_return = (
        equity.iloc[-1] / initial_capital - 1
    )

    years = len(equity) / 252

    cagr = (
        (equity.iloc[-1] / initial_capital) ** (1 / years)
        - 1
    )

    volatility = returns.std() * np.sqrt(252)

    # Simplified Sharpe ratio using zero risk-free rate.
    sharpe = (
        returns.mean() / returns.std() * np.sqrt(252)
        if returns.std() > 0
        else np.nan
    )

    # Maximum peak-to-trough equity decline.
    running_max = equity.cummax()

    drawdown = equity / running_max - 1

    max_drawdown = drawdown.min()

    # Fraction of sessions with an open position.
    exposure = (
        result.equity_curve["in_position"].mean()
    )

    # ========================================================
    # TRADE STATISTICS
    # ========================================================

    if trades.empty:

        return {
            "total_return": total_return,
            "CAGR": cagr,
            "volatility": volatility,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
            "exposure": exposure,
            "total_trades": 0,
            "win_rate": 0,
            "profit_factor": np.nan,
            "average_trade_return": np.nan
        }

    winners = trades[trades["pnl"] > 0]
    losers = trades[trades["pnl"] < 0]

    win_rate = len(winners) / len(trades)

    gross_profit = winners["pnl"].sum()
    gross_loss = abs(losers["pnl"].sum())

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf if gross_profit > 0 else np.nan
    )

    return {
        "total_return": total_return,
        "CAGR": cagr,
        "volatility": volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "exposure": exposure,
        "total_trades": len(trades),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "average_trade_return": trades["return_pct"].mean()
    }
