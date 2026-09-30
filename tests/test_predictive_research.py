from __future__ import annotations

import pandas as pd

from trading.research.config import ScannerConfig
from trading.research.ledger import PaperLedger, PositionLedger
from trading.research.outcomes import simulate_long_outcome
from trading.research.probability_model import walk_forward_probability_research


def _bars(index, values):
    return pd.DataFrame(values, index=pd.to_datetime(index))


def test_paper_outcome_respects_cap_and_target_before_stop():
    cfg = ScannerConfig(log_file="", max_holding_sessions=20)
    order = {"order_type": "BUY_STOP", "entry_trigger": 100., "max_entry_price": 101.,
             "initial_stop": 98., "target_1_r": 1.5, "target_2_r": 2.5}
    capped = _bars(["2026-01-02"], [{"Open": 102., "High": 103., "Low": 101., "Close": 102., "atr14": 1.}])
    assert simulate_long_outcome(order, capped, cfg).status == "CAPPED_OUT_GAP"
    filled = _bars(["2026-01-02", "2026-01-05"], [
        {"Open": 100., "High": 100.5, "Low": 99., "Close": 100., "atr14": 1.},
        {"Open": 101., "High": 106., "Low": 100., "Close": 105., "atr14": 1.},
    ])
    outcome = simulate_long_outcome(order, filled, cfg)
    assert outcome.status == "CLOSED"
    assert outcome.exit_reason == "TARGET2"
    assert outcome.target_1_touched and outcome.target_2_touched


def test_position_ledger_marks_missing_fill_facts_as_unverified(tmp_path):
    cfg = ScannerConfig(log_file="", holdings_path=str(tmp_path / "positions.csv"),
                        fills_path=str(tmp_path / "fills.csv"),
                        position_ledger_path=str(tmp_path / "position_ledger.csv"),
                        paper_ledger_path=str(tmp_path / "paper.csv"))
    positions = pd.DataFrame([{"ticker": "TEST", "entry_price": 100., "shares": 10}])
    ledger = PositionLedger(cfg).sync(positions, "2026-01-05")
    row = ledger.iloc[0]
    assert row["source"] == "UNVERIFIED_LEGACY_IMPORT"
    assert row["entry_date"] == "2026-01-05"
    assert PositionLedger.open_facts(ledger)["TEST"]["position_id"] == row["position_id"]


def test_position_ledger_preserves_fill_facts_on_partial_exit(tmp_path):
    cfg = ScannerConfig(log_file="", fills_path=str(tmp_path / "fills.csv"),
                        position_ledger_path=str(tmp_path / "position_ledger.csv"))
    fills = pd.DataFrame([{"ticker": "TEST", "entry_date": "2026-01-02", "entry_price": 100.,
                           "shares": 10, "initial_stop": 95., "target_1": 107.5, "target_2": 112.5,
                           "strategy_id": "confirmed_breakout_v1", "exit_policy": "ATR_TRAIL_2P5R_TIME_20",
                           "entry_commission": 0.}])
    fills.to_csv(cfg.fills_path, index=False)
    service = PositionLedger(cfg)
    original = service.sync(pd.DataFrame([{"ticker": "TEST", "entry_price": 100., "shares": 10}]), "2026-01-02")
    reduced = service.sync(pd.DataFrame([{"ticker": "TEST", "entry_price": 100., "shares": 6}]), "2026-01-10")
    assert reduced.loc[0, "position_id"] == original.loc[0, "position_id"]
    assert reduced.loc[0, "shares"] == 6
    assert reduced.loc[0, "initial_stop"] == 95.


def test_paper_ledger_records_unfilled_candidate_without_calling_it_a_loss(tmp_path):
    cfg = ScannerConfig(log_file="", paper_ledger_path=str(tmp_path / "paper.csv"))
    ledger = PaperLedger(cfg)
    ledger.register([{"signal_date": "2026-01-01", "ticker": "TEST", "strategy": "BREAKOUT",
                      "strategy_id": "confirmed_breakout_v1", "setup_state": "CONFIRMED_BREAKOUT",
                      "order_type": "BUY_STOP", "entry_trigger": 100., "max_entry_price": 101.,
                      "initial_stop": 98., "target_1_r": 1.5, "target_2_r": 2.5,
                      "shares": 10, "allocation_status": "RESERVED", "status": "ENTRY_CANDIDATE"}])
    history = {"TEST": _bars(["2026-01-01", "2026-01-02"], [
        {"Open": 99., "High": 99.5, "Low": 98.5, "Close": 99., "Volume": 1e6, "atr14": 1.},
        {"Open": 99., "High": 99.8, "Low": 98.5, "Close": 99., "Volume": 1e6, "atr14": 1.},
    ])}
    row = ledger.reconcile(history, "2026-01-02").iloc[0]
    assert row["outcome_status"] == "UNFILLED_EXPIRED"
    assert pd.isna(row["net_r"])


def test_walk_forward_model_returns_only_out_of_sample_probabilities():
    dates = pd.bdate_range("2024-01-02", periods=45)
    labels = pd.DataFrame({
        "signal_date": dates,
        "ticker": ["TEST"] * len(dates),
        "entry_executed": [index % 2 == 0 for index in range(len(dates))],
        "relative_strength": [float(index % 2) for index in range(len(dates))],
        "relative_volume": [float(index % 3) for index in range(len(dates))],
    })
    result = walk_forward_probability_research(
        labels, target_column="entry_executed", feature_columns=["relative_strength", "relative_volume"],
        min_train_sessions=20, validation_sessions=10, test_sessions=5,
    )
    assert not result.predictions.empty
    assert result.approved_for_execution is False
    assert result.predictions["predicted_probability"].between(0, 1).all()
