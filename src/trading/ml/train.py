
import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from trading.ml.dataset import FEATURE_COLUMNS
from trading.ml.model import StockDirectionModel


OUTPUT_DIR = Path("models/stage4")
SEED = 42


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def prepare_arrays(splits):
    # Fit both transformations ONLY on the training period.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    train_x = imputer.fit_transform(
        splits["train"][FEATURE_COLUMNS]
    )

    train_x = scaler.fit_transform(train_x)

    arrays = {}

    for name, df in splits.items():
        if name == "train":
            x = train_x
        else:
            x = scaler.transform(
                imputer.transform(df[FEATURE_COLUMNS])
            )

        y = df["target_up_10d"].astype(int).to_numpy()

        arrays[name] = (
            x.astype(np.float32),
            y.astype(np.float32)
        )

    return arrays, imputer, scaler


def evaluate_probabilities(y_true, probabilities):
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities)

    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),
        "log_loss": float(
            log_loss(y_true, probabilities, labels=[0, 1])
        ),
        "positive_rate": float(y_true.mean()),
    }

    # ROC AUC is undefined when only one class is present.
    metrics["roc_auc"] = (
        float(roc_auc_score(y_true, probabilities))
        if len(np.unique(y_true)) == 2
        else None
    )

    return metrics


def train_models(splits):
    set_seed()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    arrays, imputer, scaler = prepare_arrays(splits)

    x_train, y_train = arrays["train"]
    x_val, y_val = arrays["validation"]
    x_test, y_test = arrays["test"]

    # ========================================================
    # 1. SIMPLE BASELINE: LOGISTIC REGRESSION
    # ========================================================

    baseline = LogisticRegression(
        max_iter=2000,
        random_state=SEED
    )

    baseline.fit(x_train, y_train.astype(int))

    baseline_prob = baseline.predict_proba(x_test)[:, 1]

    baseline_metrics = evaluate_probabilities(
        y_test, baseline_prob
    )

    # ========================================================
    # 2. PYTORCH DATASET
    # ========================================================

    train_dataset = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=256,
        shuffle=True
    )

    # Use Apple Silicon GPU when available, otherwise CUDA
    # or CPU. Your Mac can use the MPS backend if supported.
    device = (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"PyTorch device: {device}")

    model = StockDirectionModel(
        input_size=len(FEATURE_COLUMNS)
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001
    )

    x_val_tensor = torch.from_numpy(x_val).to(device)
    y_val_tensor = torch.from_numpy(y_val).to(device)

    # ========================================================
    # 3. TRAINING + EARLY STOPPING
    # ========================================================

    best_loss = float("inf")
    best_weights = None
    patience = 10
    epochs_without_improvement = 0

    history = []

    for epoch in range(100):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = model(batch_x)

            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_x)
            total_samples += len(batch_x)

        train_loss = total_loss / total_samples

        # Validation runs without gradient calculations.
        model.eval()

        with torch.no_grad():
            val_logits = model(x_val_tensor)

            val_loss = criterion(
                val_logits, y_val_tensor
            ).item()

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss
        })

        print(
            f"Epoch {epoch + 1:03d} | "
            f"train={train_loss:.4f} | "
            f"validation={val_loss:.4f}"
        )

        if val_loss < best_loss - 0.0001:
            best_loss = val_loss
            best_weights = copy.deepcopy(
                model.state_dict()
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered")
            break

    # Restore the model with the lowest validation loss.
    model.load_state_dict(best_weights)
    model.eval()

    # ========================================================
    # 4. TEST ONCE USING THE FROZEN MODEL
    # ========================================================

    x_test_tensor = torch.from_numpy(x_test).to(device)

    with torch.no_grad():
        logits = model(x_test_tensor)

        torch_prob = (
            torch.sigmoid(logits)
            .cpu()
            .numpy()
        )

    torch_metrics = evaluate_probabilities(
        y_test, torch_prob
    )

    print("\nLOGISTIC REGRESSION")
    print(json.dumps(baseline_metrics, indent=2))

    print("\nPYTORCH")
    print(json.dumps(torch_metrics, indent=2))

    # ========================================================
    # 5. SAVE ARTIFACTS
    # ========================================================

    joblib.dump(imputer, OUTPUT_DIR / "imputer.joblib")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.joblib")
    joblib.dump(baseline, OUTPUT_DIR / "baseline.joblib")

    # Save CPU weights for portable loading.
    cpu_weights = {
        key: value.cpu()
        for key, value in model.state_dict().items()
    }

    torch.save(
        cpu_weights,
        OUTPUT_DIR / "pytorch_model.pt"
    )

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "input_size": len(FEATURE_COLUMNS),
        "horizon": 10,
        "probability_threshold": 0.55,
        "training_end": "2022-12-31",
        "validation_end": "2024-12-31",
        "baseline_metrics": baseline_metrics,
        "pytorch_metrics": torch_metrics
    }

    with open(OUTPUT_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False
    )

    # Save predictions alongside their dates and tickers.
    predictions = splits["test"][
        ["Date", "ticker", "target_up_10d"]
    ].copy()

    predictions["baseline_probability"] = baseline_prob
    predictions["pytorch_probability"] = torch_prob

    predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    print(f"\nArtifacts saved to {OUTPUT_DIR}")

    return model, metadata
