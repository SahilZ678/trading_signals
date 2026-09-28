
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def generate_reports(
    train_results: pd.DataFrame,
    validation_results: pd.DataFrame,
    test_results: pd.DataFrame,
    optimization_results: pd.DataFrame
):

    output_dir = Path("data/reports/stage35")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # SAVE CSV REPORTS
    # ========================================================

    train_results.to_csv(
        output_dir / "train_results.csv",
        index=False
    )

    validation_results.to_csv(
        output_dir / "validation_results.csv",
        index=False
    )

    test_results.to_csv(
        output_dir / "test_results.csv",
        index=False
    )

    optimization_results.to_csv(
        output_dir / "optimization_results.csv",
        index=False
    )

    # ========================================================
    # COMPARE OUT-OF-SAMPLE PERFORMANCE BY STOCK
    # ========================================================

    fig, ax = plt.subplots(figsize=(14, 6))

    data = test_results.sort_values("CAGR")

    ax.bar(
        data["ticker"],
        data["CAGR"] * 100
    )

    ax.axhline(0, linestyle="--")

    ax.set_title(
        "Out-of-Sample CAGR by Stock"
    )

    ax.set_ylabel("Annualized Return (%)")

    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "stock_performance.png",
        dpi=150
    )

    plt.close(fig)

    # ========================================================
    # PARAMETER SENSITIVITY
    # ========================================================

    valid = optimization_results.replace(
        [float("inf"), float("-inf")],
        float("nan")
    ).dropna(subset=["score"])

    fig, ax = plt.subplots(figsize=(12, 6))

    sensitivity = (
        valid.groupby("atr_multiplier")["score"]
        .mean()
    )

    ax.plot(
        sensitivity.index,
        sensitivity.values,
        marker="o"
    )

    ax.set_title(
        "Training Score vs ATR Multiplier"
    )

    ax.set_xlabel("ATR Multiplier")
    ax.set_ylabel("Average Optimization Score")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "parameter_sensitivity.png",
        dpi=150
    )

    plt.close(fig)

    print(f"Reports saved to {output_dir}")
