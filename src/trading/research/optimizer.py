
from dataclasses import asdict
from itertools import product

import numpy as np
import pandas as pd

from trading.strategies.swing import (
    SwingStrategy,
    SwingStrategyConfig
)

from trading.backtesting.engine import (
    BacktestEngine,
    BacktestConfig
)

from trading.backtesting.metrics import calculate_performance


# ============================================================
# PARAMETER GRID
# ============================================================

PARAMETER_GRID = {
    "rsi_min": [45, 50],
    "rsi_max": [65, 70],
    "min_adx": [15, 20],
    "atr_multiplier": [1.5, 2.0, 2.5],
    "max_holding_days": [10, 20]
}


def generate_configs():

    keys = list(PARAMETER_GRID.keys())

    for values in product(
        *PARAMETER_GRID.values()
    ):

        params = dict(zip(keys, values))

        yield SwingStrategyConfig(**params)


# ============================================================
# CHRONOLOGICAL EVALUATION
# ============================================================

def evaluate_strategy(
    datasets: dict[str, pd.DataFrame],
    strategy_config: SwingStrategyConfig,
    start_date: str,
    end_date: str,
    initial_capital: float = 20_000,
    warmup_sessions: int = 20
) -> pd.DataFrame:

    results = []

    for ticker, full_df in datasets.items():

        # Include historical observations before the evaluation
        # period so rolling indicators and yesterday's signal
        # have the required context.
        prior = full_df.loc[
            full_df.index < pd.Timestamp(start_date)
        ].tail(warmup_sessions)

        period = full_df.loc[
            (full_df.index >= pd.Timestamp(start_date))
            &
            (full_df.index <= pd.Timestamp(end_date))
        ]

        if len(period) < 30:
            continue

        df = pd.concat([prior, period])

        # Generate signals using only trailing features.
        strategy = SwingStrategy(strategy_config)

        df = strategy.generate_signals(df)

        # Backtest only the evaluation period.
        # Its first row cannot execute an earlier signal.
        df = df.loc[start_date:end_date].copy()

        engine = BacktestEngine(
            config=BacktestConfig(
                initial_capital=initial_capital,
                risk_per_trade=0.01,
                max_allocation=0.25,
                slippage=0.0005,
                commission=0.0
            ),
            strategy_config=strategy_config
        )

        result = engine.run(df)

        metrics = calculate_performance(
            result,
            initial_capital=initial_capital
        )

        results.append({
            "ticker": ticker,
            **metrics
        })

    return pd.DataFrame(results)


# ============================================================
# OPTIMIZATION OBJECTIVE
# ============================================================

def calculate_score(
    results: pd.DataFrame
) -> float:

    if results.empty:
        return -np.inf

    # Require a minimum amount of trading activity.
    total_trades = results["total_trades"].sum()

    if total_trades < 20:
        return -np.inf

    # Equal-weight the per-stock performance measurements.
    avg_cagr = results["CAGR"].mean()

    avg_drawdown = results["max_drawdown"].abs().mean()

    # Penalize deep drawdowns.
    score = avg_cagr - 0.5 * avg_drawdown

    return float(score)


# ============================================================
# GRID SEARCH
# ============================================================

def optimize_strategy(
    datasets: dict[str, pd.DataFrame],
    start_date: str,
    end_date: str
):

    optimization_results = []

    best_score = -np.inf
    best_config = None

    configs = list(generate_configs())

    print(
        f"Testing {len(configs)} parameter combinations..."
    )

    for index, config in enumerate(configs, start=1):

        results = evaluate_strategy(
            datasets=datasets,
            strategy_config=config,
            start_date=start_date,
            end_date=end_date
        )

        score = calculate_score(results)

        record = {
            **asdict(config),
            "score": score,
            "average_CAGR": (
                results["CAGR"].mean()
                if not results.empty else np.nan
            ),
            "average_drawdown": (
                results["max_drawdown"].mean()
                if not results.empty else np.nan
            ),
            "total_trades": (
                results["total_trades"].sum()
                if not results.empty else 0
            )
        }

        optimization_results.append(record)

        if score > best_score:

            best_score = score
            best_config = config

        print(
            f"[{index}/{len(configs)}] "
            f"Score: {score:.4f}"
        )

    optimization_df = pd.DataFrame(
        optimization_results
    ).sort_values(
        "score",
        ascending=False
    )

    return best_config, optimization_df
