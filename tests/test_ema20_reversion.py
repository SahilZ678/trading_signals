from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from trading.research.config import ScannerConfig
from trading.research.daily_sp500_swing import SP500SwingScanner
from trading.research.report_writer import ReportWriter
from trading.strategies.ema20_reversion import Ema20ReversionStrategy


def _features() -> pd.DataFrame:
    index = pd.bdate_range("2026-01-02", periods=10)
    frame = pd.DataFrame(index=index)
    frame["Open"] = 99.8
    frame["High"] = 101.0
    frame["Low"] = 99.5
    frame["Close"] = 100.5
    frame["ema20"] = 100.0
    frame["ema200"] = 90.0
    frame["atr14"] = 1.0
    frame["rsi14"] = 50.0
    frame["rel_volume"] = 0.7
    frame["weekly_close"] = 105.0
    frame["weekly_sma20"] = [99.0] * 5 + [100.0] * 5
    frame["weekly_rsi14"] = 60.0
    return frame


def test_ema20_reversion_requires_weekly_trend_volume_and_reversal_touch():
    strategy = Ema20ReversionStrategy(ScannerConfig())
    frame = _features()
    signal = strategy.latest_signal("TEST", frame)

    assert signal is not None
    assert signal.order_type == "BUY_STOP"
    assert signal.entry_trigger > frame["High"].iloc[-1]
    assert signal.initial_stop == frame["ema20"].iloc[-1] * 0.985

    no_touch = frame.copy()
    no_touch.loc[no_touch.index[-1], "Low"] = 100.1
    assert strategy.latest_signal("TEST", no_touch) is None

    high_volume = frame.copy()
    high_volume.loc[high_volume.index[-1], "rel_volume"] = 1.1
    assert strategy.latest_signal("TEST", high_volume) is None


def test_ema20_reversion_report_is_created_with_empty_headers(tmp_path):
    writer = ReportWriter(ScannerConfig(report_root=str(tmp_path)))
    folder = writer.save(
        "2026-09-27", [], [], [], [], pd.DataFrame(), pd.DataFrame(), {},
        ema20_reversions=[],
    )
    report = pd.read_csv(folder / "watchlists" / "ema20_reversion_top10.csv")
    assert report.empty
    assert list(report.columns) == [
        "ticker", "strategy", "signal_date", "signal_score", "close",
        "entry_trigger", "initial_stop", "target_recent_swing_high",
        "shares", "exit_if_wrong",
    ]
    extended = pd.read_csv(folder / "watchlists" / "extended_breakouts_watchlist.csv")
    assert extended.empty
    assert list(extended.columns) == [
        "ticker", "strategy", "signal_date", "close", "buy_above",
        "buy_below", "entry_trigger", "target_1", "target_2",
        "initial_stop", "extension_flags",
    ]
    brief = folder / "swing_daily_brief.png"
    assert brief.exists() and brief.stat().st_size > 1_000


def test_scanner_writes_ranked_ema20_reversion_watchlist(monkeypatch, tmp_path):
    cfg = ScannerConfig(
        report_root=str(tmp_path / "reports"),
        holdings_path=str(tmp_path / "positions.csv"),
        holdings_state_path=str(tmp_path / "state.json"),
        log_file="",
        min_avg_dollar_volume=0,
    )
    scanner = SP500SwingScanner(cfg)
    scanner.now = datetime(2026, 1, 15, 8, tzinfo=ZoneInfo("America/New_York"))
    stock = _features()
    stock["atr_pct"] = 0.02
    stock["avg_dollar_volume"] = 500_000_000.0
    stock["sma20"] = 99.0
    stock["sma50"] = 95.0
    stock["sma200"] = 90.0
    stock["macd_hist"] = 1.0
    stock["return20"] = 0.03
    stock["spy_return20"] = 0.02
    stock["rsi2"] = 45.0
    stock["rsi7"] = 48.0
    stock["prior_20d_high"] = 110.0
    stock["close_extension_atr"] = 0.5
    stock["close_extension_ema20_pct"] = 0.005
    stock["close_extension_sma20_pct"] = 0.015
    spy = stock.copy()
    monkeypatch.setattr(scanner.universe_service, "load", lambda: pd.DataFrame([{
        "ticker": "TEST", "company": "Test", "sector": "Tech", "cik": "1",
    }]))
    monkeypatch.setattr(
        scanner.market_data, "download", lambda tickers: {"SPY": spy, "TEST": stock}
    )
    monkeypatch.setattr(scanner.indicator_engine, "calculate_all", lambda data: data)
    monkeypatch.setattr(scanner.research_enricher, "earnings", lambda: ({}, False))
    monkeypatch.setattr(scanner.position_manager, "review", lambda *args: pd.DataFrame())
    scanner.strategies = [Ema20ReversionStrategy(cfg)]

    candidates, _ = scanner.run()
    report = pd.read_csv(
        tmp_path / "reports" / "2026-01-15" / "watchlists" / "ema20_reversion_top10.csv"
    )
    assert candidates.empty
    assert list(report["ticker"]) == ["TEST"]
    assert report.loc[0, "target_recent_swing_high"] == 110.0
    assert "two consecutive sessions" in report.loc[0, "exit_if_wrong"]
