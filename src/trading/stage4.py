
import json

from trading.ml.dataset import (
    load_ml_dataset,
    split_dataset
)

from trading.ml.train import train_models
from trading.ml.predict import predict_latest


TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMD",
    "TSLA", "META", "GOOGL", "AMZN",
    "SPY", "QQQ", "JPM", "XOM", "SOFI"
]


def main():
    print("Loading stock datasets...")

    data = load_ml_dataset(TICKERS)

    splits = split_dataset(data)

    for name, df in splits.items():
        print(
            f"{name}: {len(df):,} samples, "
            f"{df['ticker'].nunique()} tickers"
        )

    print("\nTraining models...")
    train_models(splits)

    print("\nLATEST MODEL OUTPUTS")
    print("=" * 60)

    for ticker in TICKERS:
        try:
            result = predict_latest(ticker)

            print(
                json.dumps(result, indent=2)
            )

        except Exception as exc:
            print(f"{ticker}: {exc}")


if __name__ == "__main__":
    main()
