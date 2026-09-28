
from dataclasses import asdict
import json
from pathlib import Path

from trading.research.universe import (
    STOCK_UNIVERSE,
    prepare_universe
)

from trading.research.optimizer import (
    optimize_strategy,
    evaluate_strategy
)

from trading.research.reporting import (
    generate_reports
)


def run_stage35():

    # ========================================================
    # 1. PREPARE MULTI-STOCK DATA
    # ========================================================

    datasets = prepare_universe(
        tickers=STOCK_UNIVERSE,
        start_date="2018-01-01",
        end_date="2026-09-26"
    )

    print(
        f"\nPrepared {len(datasets)} stock datasets"
    )

    # ========================================================
    # 2. TRAINING / OPTIMIZATION
    # ========================================================

    print("\nOptimizing strategy...")

    best_config, optimization_results = optimize_strategy(
        datasets=datasets,
        start_date="2018-01-01",
        end_date="2022-12-31"
    )

    if best_config is None:
        raise RuntimeError(
            "No valid strategy configuration found. "
            "Inspect the trade counts and optimization results."
        )

    print("\nSelected configuration:")

    for key, value in asdict(best_config).items():
        print(f"{key}: {value}")

    # ========================================================
    # 3. EVALUATE TRAINING PERIOD
    # ========================================================

    train_results = evaluate_strategy(
        datasets=datasets,
        strategy_config=best_config,
        start_date="2018-01-01",
        end_date="2022-12-31"
    )

    # ========================================================
    # 4. VALIDATION PERIOD
    # ========================================================

    print("\nEvaluating validation period...")

    validation_results = evaluate_strategy(
        datasets=datasets,
        strategy_config=best_config,
        start_date="2023-01-01",
        end_date="2024-12-31"
    )

    # ========================================================
    # 5. OUT-OF-SAMPLE TEST
    # ========================================================

    print("\nEvaluating out-of-sample period...")

    test_results = evaluate_strategy(
        datasets=datasets,
        strategy_config=best_config,
        start_date="2025-01-01",
        end_date="2026-09-25"
    )

    # ========================================================
    # 6. SAVE CONFIGURATION
    # ========================================================

    output_dir = Path("data/reports/stage35")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_dir / "selected_config.json",
        "w"
    ) as f:

        json.dump(
            asdict(best_config),
            f,
            indent=4
        )

    # ========================================================
    # 7. GENERATE REPORTS
    # ========================================================

    generate_reports(
        train_results=train_results,
        validation_results=validation_results,
        test_results=test_results,
        optimization_results=optimization_results
    )

    # ========================================================
    # 8. PRINT SUMMARY
    # ========================================================

    for name, results in [
        ("TRAIN", train_results),
        ("VALIDATION", validation_results),
        ("OUT-OF-SAMPLE", test_results)
    ]:

        print(f"\n{name} PERFORMANCE")
        print("=" * 60)

        if results.empty:
            print("No results available")
            continue

        print(
            results[
                [
                    "ticker",
                    "CAGR",
                    "max_drawdown",
                    "sharpe_ratio",
                    "total_trades",
                    "win_rate"
                ]
            ].to_string(index=False)
        )

        print(
            f"\nAverage CAGR: "
            f"{results['CAGR'].mean():.2%}"
        )

        print(
            f"Total trades: "
            f"{results['total_trades'].sum()}"
        )

    print("\nStage 3.5 completed!")


if __name__ == "__main__":
    run_stage35()
