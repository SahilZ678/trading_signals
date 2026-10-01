from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo
from unittest.mock import Mock

import pandas as pd
import pytest

from trading.research.config import ScannerConfig
from trading.research.legacy_scanner import SP500SwingScanner
from trading.research.market_data import MarketDataService


def service(mode="latest", hour=9, minute=33):
    daily = pd.DataFrame({"Open": [99.], "High": [101.], "Low": [98.],
                          "Close": [100.], "Volume": [1000.]},
                         index=pd.to_datetime(["2026-09-29"]))
    scanner = SimpleNamespace(
        cfg=ScannerConfig(price_mode=mode),
        now=datetime(2026, 9, 30, hour, minute, tzinfo=ZoneInfo("America/New_York")),
        download_history=lambda tickers: {t: daily.copy() for t in tickers},
        _extract_ticker=SP500SwingScanner._extract_ticker,
        errors=[], log=Mock(),
    )
    return MarketDataService(scanner), daily


def minutes():
    return pd.DataFrame({"Open": [102., 103., 104.], "High": [104., 105., 106.],
                         "Low": [101., 102., 103.], "Close": [103., 104., 105.],
                         "Volume": [10., 20., 30.]},
                        index=pd.date_range("2026-09-30 13:30", periods=3, freq="min", tz="UTC"))


def test_latest_rebuilds_daily_candle_and_preserves_history(monkeypatch):
    data, old = service()
    monkeypatch.setattr("trading.research.market_data.yf.download", lambda **kw: minutes())
    frame = data.download(["SPY"])["SPY"]
    pd.testing.assert_frame_equal(frame.iloc[:1], old)
    assert frame.iloc[-1].to_dict() == dict(Open=102., High=106., Low=101., Close=105., Volume=60.)
    assert data.price_details["SPY"]["price_asof"] == "2026-09-30T09:32:00-04:00"
    assert data.provisional


@pytest.mark.parametrize("bad", ["stale", "no_open", "gap", "no_timezone", "negative", "empty"])
def test_unusable_intraday_falls_back_without_fabricating_prices(monkeypatch, bad):
    data, old = service()
    raw = minutes()
    if bad == "stale":
        data.scanner.now = data.scanner.now.replace(hour=11)
    elif bad == "no_open":
        raw = raw.iloc[1:]
    elif bad == "gap":
        raw = raw.iloc[[0, 2]]
    elif bad == "no_timezone":
        raw.index = raw.index.tz_localize(None)
    elif bad == "negative":
        raw.iloc[0, raw.columns.get_loc("Close")] = -1
    else:
        raw = pd.DataFrame()
    monkeypatch.setattr("trading.research.market_data.yf.download", lambda **kw: raw)
    pd.testing.assert_frame_equal(data.download(["SPY"])["SPY"], old)
    assert "UNAVAILABLE" in data.price_details["SPY"]["price_status"]


def test_completed_close_excludes_today_and_makes_no_intraday_request(monkeypatch):
    data, old = service("close")
    today = old.copy()
    today.index = pd.to_datetime(["2026-09-30"])
    data.scanner.download_history = lambda tickers: {"SPY": pd.concat([old, today])}
    download = Mock(side_effect=AssertionError("should not fetch intraday"))
    monkeypatch.setattr("trading.research.market_data.yf.download", download)
    pd.testing.assert_frame_equal(data.download(["SPY"])["SPY"], old)
    assert not data.provisional


def test_failed_request_is_recorded(monkeypatch):
    data, old = service()
    monkeypatch.setattr("trading.research.market_data.yf.download", Mock(side_effect=RuntimeError("offline")))
    pd.testing.assert_frame_equal(data.download(["SPY"])["SPY"], old)
    assert "offline" in data.scanner.errors[0]


def test_provisional_position_review_does_not_save_state(tmp_path):
    scanner = SP500SwingScanner(ScannerConfig(log_file="", holdings_state_path=str(tmp_path / "state.json")))
    scanner.provisional_report = True
    scanner._save_positions_state = Mock()
    scanner.review_holdings(pd.DataFrame(columns=["ticker", "entry_price", "shares"]), {})
    scanner._save_positions_state.assert_not_called()
