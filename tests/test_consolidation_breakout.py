from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from trading.research.config import ScannerConfig
from trading.research.daily_sp500_swing import SP500SwingScanner
from trading.strategies.consolidation_breakout import ConsolidationBreakoutStrategy


def _features() -> pd.DataFrame:
    index = pd.bdate_range("2026-01-02", periods=20)
    frame = pd.DataFrame(index=index)
    frame["Open"] = 105.0
    frame["High"] = 108.0
    frame["Low"] = 100.0
    frame["Close"] = 105.0
    frame["Volume"] = [100.0] * 14 + [50.0] * 5 + [200.0]
    frame["rel_volume"] = 1.0
    frame["sector_etf_close"] = 100.0
    frame["sector_etf_sma50"] = 100.0
    frame.loc[index[-1], ["High", "Low", "Close", "rel_volume"]] = [111.0, 106.0, 110.0, 1.6]
    return frame


def test_consolidation_requires_tight_contracting_range_breakout_and_sector_trend():
    strategy = ConsolidationBreakoutStrategy(ScannerConfig())
    signal = strategy.latest_signal("TEST", _features())

    assert signal is not None
    assert signal.order_type == "BUY_LIMIT"
    assert signal.entry_trigger == 108.0
    assert signal.initial_stop == 100.0

    weak_sector = _features()
    weak_sector.loc[weak_sector.index[-1], "sector_etf_close"] = 95.0
    assert strategy.latest_signal("TEST", weak_sector) is None

    weak_volume = _features()
    weak_volume.loc[weak_volume.index[-1], "rel_volume"] = 1.49
    assert strategy.latest_signal("TEST", weak_volume) is None


def test_scanner_writes_consolidation_top10(monkeypatch, tmp_path):
    cfg = ScannerConfig(
        report_root=str(tmp_path / "reports"),
        holdings_path=str(tmp_path / "positions.csv"),
        holdings_state_path=str(tmp_path / "state.json"),
        log_file="",
        min_avg_dollar_volume=0,
    )
    scanner = SP500SwingScanner(cfg)
    scanner.now = datetime(2026, 1, 29, 8, tzinfo=ZoneInfo("America/New_York"))
    stock = _features()
    stock["atr14"] = 1.0
    stock["atr_pct"] = 0.02
    stock["avg_dollar_volume"] = 500_000_000.0
    stock["sma20"] = 104.0
    stock["sma50"] = 102.0
    stock["sma200"] = 90.0
    stock["ema20"] = 105.0
    stock["rsi14"] = 60.0
    stock["rsi2"] = 60.0
    stock["rsi7"] = 60.0
    stock["macd_hist"] = 1.0
    stock["return20"] = 0.03
    stock["spy_return20"] = 0.02
    stock["prior_20d_high"] = 108.0
    stock["close_extension_atr"] = 1.0
    stock["close_extension_ema20_pct"] = 0.01
    stock["close_extension_sma20_pct"] = 0.02
    spy = stock.copy()
    sector = stock.copy()
    near = stock.copy()
    near.loc[near.index[-1], "rel_volume"] = 1.0
    monkeypatch.setattr(scanner.universe_service, "load", lambda: pd.DataFrame([
        {"ticker": "TEST", "company": "Test", "sector": "Information Technology", "cik": "1"},
        {"ticker": "NEAR", "company": "Near", "sector": "Information Technology", "cik": "2"},
    ]))
    monkeypatch.setattr(scanner.market_data, "download", lambda tickers: {
        "SPY": spy, "TEST": stock, "NEAR": near, "XLK": sector,
    })
    monkeypatch.setattr(scanner.indicator_engine, "calculate_all", lambda data: data)
    monkeypatch.setattr(scanner.research_enricher, "earnings", lambda: ({}, False))
    monkeypatch.setattr(scanner.position_manager, "review", lambda *args: pd.DataFrame())
    scanner.strategies = [ConsolidationBreakoutStrategy(cfg)]

    candidates, _ = scanner.run()
    report = pd.read_csv(
        tmp_path / "reports" / "2026-01-29" / "watchlists" / "consolidation_breakout_top10.csv"
    )
    assert candidates.empty
    assert list(report["ticker"]) == ["TEST"]
    assert report.loc[0, "risk_reward_to_target"] == 1.6
    assert report.loc[0, "measured_move_target"] == 120.8
    near_misses = pd.read_csv(
        tmp_path / "reports" / "2026-01-29" / "watchlists"
        / "consolidation_breakout_near_misses.csv"
    )
    assert list(near_misses["ticker"]) == ["NEAR"]
    assert near_misses.loc[0, "criteria_pass_count"] == 4
    assert near_misses.loc[0, "failed_rules"] == "breakout_volume_below_threshold"
    assert near_misses.loc[0, "plan_status"] == "HYPOTHETICAL_NEAR_MISS_NOT_QUALIFIED"
    assert near_misses.loc[0, "buy_below"] == 108.0
    assert near_misses.loc[0, "entry_trigger"] == 108.0
    assert near_misses.loc[0, "initial_stop"] == 100.0
    assert near_misses.loc[0, "target_1"] == 120.0
    assert near_misses.loc[0, "target_2"] == 128.0
