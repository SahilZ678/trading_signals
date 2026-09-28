
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from trading.strategies.swing import (
    SwingStrategy,
    SwingStrategyConfig
)

from trading.backtesting.engine import (
    BacktestEngine,
    BacktestConfig
)

from trading.backtesting.metrics import (
    calculate_performance
)


def run_stage3(ticker: str = "AAPL"):

    ticker = ticker.upper()

    # ========================================================
    # 1. LOAD STAGE 2 DATASET
    # ========================================================

    path = Path(f"data/processed/{ticker}.parquet")

    df = pd.read_parquet(path)

    # ========================================================
    # 2. STRATEGY CONFIGURATION
    # ========================================================

    strategy_config = SwingStrategyConfig(
        fast_sma=20,
        slow_sma=50,
        rsi_min=50,
        rsi_max=65,
        min_relative_volume=1.0,
        min_adx=20,
        rsi_exit=45,
        atr_multiplier=2.0,
        max_holding_days=20
    )

    strategy = SwingStrategy(strategy_config)

    # Generate entry and exit signals.
    df = strategy.generate_signals(df)

    print(
        f"Total entry signals: "
        f"{df['entry_signal'].sum()}"
    )

    # ========================================================
    # 3. BACKTEST CONFIGURATION
    # ========================================================

    backtest_config = BacktestConfig(
        initial_capital=20_000,
        risk_per_trade=0.01,
        max_allocation=0.25,
        slippage=0.0005,
        commission=0.0
    )

    engine = BacktestEngine(
        config=backtest_config,
        strategy_config=strategy_config
    )

    result = engine.run(df)

    # ========================================================
    # 4. PERFORMANCE
    # ========================================================

    metrics = calculate_performance(
        result,
        initial_capital=backtest_config.initial_capital
    )

    print("\nSWING STRATEGY PERFORMANCE")
    print("=" * 50)

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # ========================================================
    # 5. BUY AND HOLD BENCHMARK
    # ========================================================

    # Normalize AAPL's adjusted closing prices to $10,000.
    # This is a frictionless close-to-close benchmark.
    benchmark = (
        df["Close"] / df["Close"].iloc[0]
        * backtest_config.initial_capital
    )

    # ========================================================
    # 6. SAVE RESULTS
    # ========================================================

    output_dir = Path("data/reports/stage3")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result.trades.to_csv(
        output_dir / f"{ticker}_trades.csv",
        index=False
    )

    result.equity_curve.to_csv(
        output_dir / f"{ticker}_equity.csv"
    )

    # ========================================================
    # 7. EQUITY CURVE
    # ========================================================

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        result.equity_curve.index,
        result.equity_curve["equity"],
        label="Swing Strategy"
    )

    ax.plot(
        benchmark.index,
        benchmark,
        label="Buy and Hold"
    )

    ax.set_title(
        f"{ticker} - Swing Strategy vs Buy and Hold"
    )

    ax.set_ylabel("Portfolio Value ($)")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{ticker}_equity_curve.png",
        dpi=150
    )

    plt.close(fig)

    # ========================================================
    # 8. DRAWDOWN CHART
    # ========================================================

    equity = result.equity_curve["equity"]

    drawdown = (
        equity / equity.cummax() - 1
    ) * 100

    fig, ax = plt.subplots(figsize=(14, 4))

    ax.fill_between(
        drawdown.index,
        drawdown.values,
        0,
        alpha=0.4
    )

    ax.set_title(f"{ticker} - Strategy Drawdown")

    ax.set_ylabel("Drawdown (%)")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{ticker}_drawdown.png",
        dpi=150
    )

    plt.close(fig)

    print("\nBacktest completed!")
    print(f"Final equity: ${result.final_equity:,.2f}")

    return result


if __name__ == "__main__":
    run_stage3("AAPL")
