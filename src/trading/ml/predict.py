
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from trading.ml.model import StockDirectionModel


MODEL_DIR = Path("models/stage4")


def predict_latest(ticker: str) -> dict:
    ticker = ticker.upper()

    # Load the exact preprocessing used during training.
    imputer = joblib.load(
        MODEL_DIR / "imputer.joblib"
    )

    scaler = joblib.load(
        MODEL_DIR / "scaler.joblib"
    )

    with open(MODEL_DIR / "metadata.json") as f:
        metadata = json.load(f)

    features = metadata["feature_columns"]

    df = pd.read_parquet(
        f"data/processed/{ticker}.parquet"
    ).sort_index()

    # The most recent row is the prediction input.
    # Its future-return label is NOT needed.
    latest = df.iloc[[-1]]

    x = imputer.transform(latest[features])
    x = scaler.transform(x)

    model = StockDirectionModel(
        input_size=metadata["input_size"]
    )

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "pytorch_model.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    with torch.no_grad():
        tensor = torch.from_numpy(
            x.astype(np.float32)
        )

        probability = torch.sigmoid(
            model(tensor)
        ).item()

    threshold = metadata["probability_threshold"]

    return {
        "ticker": ticker,
        "date": str(df.index[-1].date()),
        "close": float(latest["Close"].iloc[0]),
        "predicted_probability_10d": probability,
        "ml_entry_signal": probability >= threshold,
        "threshold": threshold
    }
