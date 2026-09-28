
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from trading.indicators import (
    sma,
    ema,
    rsi,
    macd,
    bollinger_bands,
    atr,
    stochastic,
    obv,
    vwap,
    adx
)

from trading.quantitative import (
    add_quant_features,
    calculate_statistics,
    analyze_rsi
)


def run_stage2(ticker: str = "AAPL"):

    ticker = ticker.upper()

    raw_path = Path(f"data/raw/{ticker}.parquet")

    processed_dir = Path("data/processed")
    report_dir = Path("data/reports")

    processed_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # 1. LOAD DATA
    # ========================================================

    df = pd.read_parquet(raw_path)

    df = df.sort_index()

    # Check for duplicate trading dates.
    if df.index.has_duplicates:
        raise ValueError("Duplicate dates found")

    required = ["Open", "High", "Low", "Close", "Volume"]

    if df[required].isna().any().any():
        raise ValueError("Missing OHLCV values found")

    print(f"Loaded {len(df)} trading days for {ticker}")

    # ========================================================
    # 2. TECHNICAL INDICATORS
    # ========================================================

    for window in [20, 50, 200]:
        df = sma(df, window)

    for window in [12, 26, 50]:
        df = ema(df, window)

    df = rsi(df)
    df = macd(df)
    df = bollinger_bands(df)
    df = atr(df)
    df = stochastic(df)
    df = obv(df)
    df = vwap(df)
    df = adx(df)

    # ========================================================
    # 3. QUANTITATIVE FEATURES
    # ========================================================

    df = add_quant_features(df)

    # ========================================================
    # 4. HISTORICAL STATISTICS
    # ========================================================

    stats = calculate_statistics(df)

    print("\nHistorical statistics")
    print("-" * 45)

    for name, value in stats.items():
        print(f"{name}: {value:.4f}")

    # ========================================================
    # 5. RSI ANALYSIS
    # ========================================================

    rsi_analysis = analyze_rsi(df, horizon=10)

    print("\nRSI vs 10-day forward returns")
    print(rsi_analysis)

    rsi_analysis.to_csv(
        report_dir / f"{ticker}_rsi_analysis.csv"
    )

    # ========================================================
    # 6. SAVE PROCESSED DATA
    # ========================================================

    output_path = processed_dir / f"{ticker}.parquet"

    df.to_parquet(output_path)

    print(f"\nSaved processed data: {output_path}")

    # ========================================================
    # 7. PRICE + MOVING AVERAGES
    # ========================================================

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        df.index,
        df["Close"],
        label="Close",
        linewidth=1.5
    )

    ax.plot(
        df.index,
        df["SMA_20"],
        label="SMA 20"
    )

    ax.plot(
        df.index,
        df["SMA_50"],
        label="SMA 50"
    )

    ax.plot(
        df.index,
        df["SMA_200"],
        label="SMA 200"
    )

    ax.set_title(f"{ticker} - Price and Moving Averages")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        report_dir / f"{ticker}_price.png",
        dpi=150
    )

    plt.close(fig)

    # ========================================================
    # 8. RSI CHART
    # ========================================================

    fig, ax = plt.subplots(figsize=(14, 4))

    ax.plot(
        df.index,
        df["RSI_14"],
        label="RSI 14"
    )

    ax.axhline(70, linestyle="--", label="70")
    ax.axhline(30, linestyle="--", label="30")

    ax.set_ylim(0, 100)
    ax.set_title(f"{ticker} - RSI")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        report_dir / f"{ticker}_rsi.png",
        dpi=150
    )

    plt.close(fig)

    # ========================================================
    # 9. MACD CHART
    # ========================================================

    fig, ax = plt.subplots(figsize=(14, 4))

    ax.plot(
        df.index,
        df["MACD"],
        label="MACD"
    )

    ax.plot(
        df.index,
        df["MACD_signal"],
        label="Signal"
    )

    ax.bar(
        df.index,
        df["MACD_histogram"],
        label="Histogram"
    )

    ax.axhline(0, linestyle="--")

    ax.set_title(f"{ticker} - MACD")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        report_dir / f"{ticker}_macd.png",
        dpi=150
    )

    plt.close(fig)

    print("\nStage 2 completed successfully!")

    return df


if __name__ == "__main__":
    run_stage2("AAPL")
