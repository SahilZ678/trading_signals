"""Walk-forward, calibrated probability research. Never an execution gate."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ProbabilityResearchResult:
    predictions: pd.DataFrame
    metrics: dict
    feature_columns: list[str]
    target_column: str
    model_kind: str
    approved_for_execution: bool = False


def _model(kind: str):
    if kind == "logistic":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=0.2, class_weight="balanced", max_iter=2_000)),
        ])
    if kind == "tree":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(max_depth=3, learning_rate=.04,
                                                       max_iter=150, l2_regularization=2.0)),
        ])
    raise ValueError("model_kind must be 'logistic' or 'tree'")


def _metrics(predictions: pd.DataFrame, target: str) -> dict:
    if predictions.empty:
        return {"n_predictions": 0, "brier": None, "log_loss": None, "auc": None}
    y, p = predictions[target].astype(int), predictions["predicted_probability"].clip(.0001, .9999)
    bucketed = predictions.copy()
    bucketed["bucket"] = pd.cut(p, bins=np.linspace(0, 1, 11), include_lowest=True)
    aggregations = {
        "count": (target, "size"),
        "predicted_probability": ("predicted_probability", "mean"),
        "observed_rate": (target, "mean"),
    }
    if "net_r" in bucketed:
        aggregations["mean_net_r"] = ("net_r", "mean")
    return {
        "n_predictions": int(len(predictions)),
        "positive_rate": float(y.mean()),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)) if y.nunique() == 2 else None,
        "calibration": bucketed.groupby("bucket", observed=True).agg(**aggregations).reset_index().assign(
            bucket=lambda x: x["bucket"].astype(str)
        ).to_dict("records"),
    }


def walk_forward_probability_research(labels: pd.DataFrame, *, target_column: str,
                                      feature_columns: list[str], model_kind: str = "logistic",
                                      min_train_sessions: int = 252,
                                      validation_sessions: int = 63,
                                      test_sessions: int = 21) -> ProbabilityResearchResult:
    """Score rolling, non-overlapping test blocks with frozen model/calibration.

    Training, calibration, and test dates are disjoint. Calibration is fitted
    only on the validation block immediately after training. The result holds
    out-of-sample probabilities and diagnostics, but intentionally carries no
    live-order approval flag.
    """
    required = {"signal_date", target_column, *feature_columns}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Labels missing required columns: {sorted(missing)}")
    data = labels.copy()
    data["signal_date"] = pd.to_datetime(data["signal_date"], errors="coerce").dt.normalize()
    data = data.dropna(subset=["signal_date", target_column])
    data[target_column] = data[target_column].astype(bool).astype(int)
    dates = np.array(sorted(data["signal_date"].unique()))
    minimum = min_train_sessions + validation_sessions + test_sessions
    if len(dates) < minimum:
        raise ValueError(f"Need at least {minimum} distinct sessions; received {len(dates)}")
    blocks = []
    start = 0
    while start + minimum <= len(dates):
        train_dates = dates[start:start + min_train_sessions]
        validation_dates = dates[start + min_train_sessions:start + min_train_sessions + validation_sessions]
        test_dates = dates[start + min_train_sessions + validation_sessions:start + minimum]
        train = data[data["signal_date"].isin(train_dates)]
        validation = data[data["signal_date"].isin(validation_dates)]
        test = data[data["signal_date"].isin(test_dates)]
        if train[target_column].nunique() == 2 and validation[target_column].nunique() == 2 and not test.empty:
            estimator = _model(model_kind)
            estimator.fit(train[feature_columns], train[target_column])
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(estimator.predict_proba(validation[feature_columns])[:, 1], validation[target_column])
            scored = test[[column for column in (
                "ticker", "strategy", "strategy_id", "signal_date", target_column, "net_r",
            ) if column in test]].copy()
            scored["predicted_probability"] = calibrator.predict(estimator.predict_proba(test[feature_columns])[:, 1])
            scored["train_start"] = pd.Timestamp(train_dates[0])
            scored["train_end"] = pd.Timestamp(train_dates[-1])
            scored["validation_start"] = pd.Timestamp(validation_dates[0])
            scored["validation_end"] = pd.Timestamp(validation_dates[-1])
            blocks.append(scored)
        start += test_sessions
    predictions = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
    return ProbabilityResearchResult(predictions, _metrics(predictions, target_column), list(feature_columns), target_column, model_kind)


def promotion_check(result: ProbabilityResearchResult, *, min_predictions: int = 200,
                    max_brier: float = .25, min_auc: float = .52) -> dict:
    """Return explicit research gates; this function never enables live orders."""
    metrics = result.metrics
    return {
        "approved": bool(metrics.get("n_predictions", 0) >= min_predictions
                         and metrics.get("brier") is not None and metrics["brier"] < max_brier
                         and metrics.get("auc") is not None and metrics["auc"] >= min_auc),
        "minimum_predictions": min_predictions,
        "maximum_brier": max_brier,
        "minimum_auc": min_auc,
        "observed": metrics,
        "additional_required_gate": "Compare net expected R and portfolio metrics against frozen baseline before execution approval",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal walk-forward probability research")
    parser.add_argument("labels", type=Path, help="CSV created by outcome_labels.label_universe_outcomes")
    parser.add_argument("--target", required=True, choices=["entry_executed", "target_1_before_stop", "target_2_before_stop"])
    parser.add_argument("--features", required=True, help="Comma-separated causal feature columns")
    parser.add_argument("--model", choices=["logistic", "tree"], default="logistic")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-train-sessions", type=int, default=252)
    parser.add_argument("--validation-sessions", type=int, default=63)
    parser.add_argument("--test-sessions", type=int, default=21)
    args = parser.parse_args()
    result = walk_forward_probability_research(
        pd.read_csv(args.labels), target_column=args.target,
        feature_columns=[feature.strip() for feature in args.features.split(",") if feature.strip()],
        model_kind=args.model, min_train_sessions=args.min_train_sessions,
        validation_sessions=args.validation_sessions, test_sessions=args.test_sessions,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(args.output_dir / "out_of_sample_predictions.csv", index=False)
    (args.output_dir / "promotion_gate.json").write_text(
        json.dumps(promotion_check(result), indent=2, default=str), encoding="utf-8"
    )
    (args.output_dir / "research_metadata.json").write_text(
        json.dumps({"target_column": result.target_column, "feature_columns": result.feature_columns,
                    "model_kind": result.model_kind, "approved_for_execution": False,
                    "metrics": result.metrics}, indent=2, default=str), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
