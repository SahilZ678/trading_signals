from __future__ import annotations

from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from trading.backtesting.multi_strategy import MultiStrategyBacktester, StrategyBacktestConfig
from trading.research.config import ScannerConfig
from trading.research.daily_sp500_swing import SP500SwingScanner
from trading.research.indicator_engine import IndicatorEngine
from trading.research.market_context import align_market_context
from trading.research.report_writer import ReportWriter
from trading.research.trade_planner import TradePlanner
from trading.strategies.inverse_head_shoulders import InverseHeadShouldersStrategy


def features(*, left=105., head=100., right=106., peak2=110., head_at=288):
    """Known troughs at 280/288/296, peaks at 284/292, breakout at 300."""
    index = pd.bdate_range("2025-01-02", periods=301)
    anchors = {0: 95., 270: 114., 280: left + .4, 284: 109.6,
               head_at: head + .4, 292: peak2 - .4, 296: right + .4,
               299: peak2 - .6, 300: 111.}
    positions = sorted(anchors)
    close = np.interp(np.arange(len(index)), positions, [anchors[p] for p in positions])
    volume = np.full(len(index), 1_200_000.)
    volume[283:293], volume[293:300], volume[300] = 900_000., 600_000., 4_000_000.
    raw = pd.DataFrame({"Open": close - .1, "High": close + .4,
                        "Low": close - .4, "Close": close, "Volume": volume}, index=index)
    x = IndicatorEngine().calculate(raw)
    x["atr14"], x["atr_pct"], x["sma200"] = 4., .035, 95.
    x["spy_close"], x["spy_sma200"], x["spy_return20"] = 200., 180., .01
    return x


def test_confirmed_pattern_reuses_signal_and_trade_plan_contract():
    x, strategy = features(), InverseHeadShouldersStrategy()
    out = strategy.generate_signals(x)
    row = out.iloc[-1]
    assert out.signal.sum() == 1
    assert row.head_date == str(x.index[288].date())
    assert row.left_shoulder_low == 105.
    assert row.right_shoulder_low == 106.
    assert row.neckline_at_breakout == 110.
    assert row.neckline_at_head == 110.
    assert row.target_from_breakout == row.target_from_head == 120.
    assert row.breakout_volume_multiple == pytest.approx(
        x.Volume.iloc[-1] / x.Volume.iloc[-21:-1].mean())
    signal = strategy.latest_signal("TEST", x)
    assert signal.strategy_id == "inverse_head_shoulders_v1"
    assert signal.entry_trigger == pytest.approx(111.8)
    assert signal.initial_stop == pytest.approx(105.6)
    plan = TradePlanner(ScannerConfig()).create_plan(signal)
    assert plan["target_1"] == plan["target_2"] == 120.
    assert plan["shares"] > 0


@pytest.mark.parametrize("peak2", [109., 111.])
def test_sloped_neckline_and_both_target_methods(peak2):
    x = features(peak2=peak2)
    # Set a close above the extrapolated neckline, still below the targets.
    neck = 110. + (peak2 - 110.) / 8 * 16
    for i in range(297, 300):
        below_neck = 110. + (peak2 - 110.) / 8 * (i - 284) - .4
        x.loc[x.index[i], ["Open", "High", "Low", "Close"]] = [below_neck - .1, below_neck + .2, below_neck - .2, below_neck]
    x.loc[x.index[-1], ["Open", "High", "Low", "Close"]] = [neck + .3, neck + .9, neck + .1, neck + .6]
    row = InverseHeadShouldersStrategy().generate_signals(x).iloc[-1]
    assert row.signal
    assert row.neckline_at_breakout == pytest.approx(neck)
    assert row.neckline_at_head == pytest.approx(110. + (peak2 - 110.) / 2)
    assert row.target_from_breakout == pytest.approx(2 * neck - 100.)
    assert row.target_from_head == pytest.approx(neck + row.neckline_at_head - 100.)


@pytest.mark.parametrize("change", [
    "bear_market", "bear_stock", "missing_benchmark", "missing_year_high",
    "far_from_high", "weak_breakout_volume", "rising_shoulder_volume",
    "no_breakout", "no_prior_decline", "wide_stop", "invalid_volume",
])
def test_rejects_unqualified_patterns(change):
    x = features()
    if change == "bear_market":
        x["spy_close"] = 170.
    elif change == "bear_stock":
        x["sma200"] = 120.
    elif change == "missing_benchmark":
        x = x.drop(columns=["spy_close", "spy_sma200"])
    elif change == "missing_year_high":
        x["prior_high_252"] = np.nan
    elif change == "far_from_high":
        x["prior_high_252"] = 150.
    elif change == "weak_breakout_volume":
        x.loc[x.index[-1], "Volume"] = 500_000.
    elif change == "rising_shoulder_volume":
        x.loc[x.index[294:299], "Volume"] = 1_500_000.
    elif change == "no_breakout":
        x.loc[x.index[-1], "Close"] = 110.
    elif change == "no_prior_decline":
        x.loc[x.index[270], "Close"] = 104.
    elif change == "wide_stop":
        x["atr14"] = 1.
    elif change == "invalid_volume":
        x.loc[x.index[297], "Volume"] = np.nan
    assert InverseHeadShouldersStrategy().latest_signal("TEST", x) is None


@pytest.mark.parametrize("kwargs", [
    {"right": 102.}, {"head": 105.}, {"head_at": 285},
])
def test_rejects_asymmetric_or_shallow_geometry(kwargs):
    assert InverseHeadShouldersStrategy().latest_signal("TEST", features(**kwargs)) is None


def test_preferences_stops_and_shape_thresholds_are_configurable():
    x = features()
    assert InverseHeadShouldersStrategy(ScannerConfig(
        ihs_shoulder_preference="left_higher")).latest_signal("T", x) is None
    assert InverseHeadShouldersStrategy(ScannerConfig(
        ihs_shoulder_preference="right_higher")).latest_signal("T", x) is not None
    signal = InverseHeadShouldersStrategy(ScannerConfig(
        ihs_stop_location="head")).latest_signal("T", features(head=102.5))
    assert signal.initial_stop == pytest.approx(102.1)
    assert InverseHeadShouldersStrategy(ScannerConfig(
        ihs_min_height_atr_per_session=.2)).latest_signal("T", x) is None
    assert InverseHeadShouldersStrategy(ScannerConfig(
        ihs_max_pattern_sessions=14)).latest_signal("T", x) is None


def test_no_future_leakage_or_unconfirmed_pivots():
    x, strategy = features(), InverseHeadShouldersStrategy()
    full = strategy.generate_signals(x)
    for end in (280, 289, 296, 297, 298, 299, 300):
        prefix = strategy.generate_signals(x.iloc[:end])
        # Diagnostics become available only after confirmation of the right trough.
        pd.testing.assert_frame_equal(full.iloc[:end], prefix, check_dtype=False)
    assert pd.isna(full.iloc[297].right_shoulder_date)
    assert full.iloc[298].right_shoulder_date == str(x.index[296].date())


def test_false_breakout_retest_and_late_confirmation_do_not_reissue_signal():
    x = features()
    # A breakout before right-trough confirmation cannot be traded retroactively.
    x.loc[x.index[297], "Close"] = 111.
    assert InverseHeadShouldersStrategy().latest_signal("T", x) is None
    x = features()
    extra = pd.concat([x.iloc[[-1]]] * 3)
    extra.index = pd.bdate_range(x.index[-1] + pd.Timedelta(days=1), periods=3)
    extra["Close"] = [109., 111., 112.]
    extra["Low"] = [108., 109., 110.]
    x = pd.concat([x, extra])
    assert InverseHeadShouldersStrategy().generate_signals(x).signal.sum() == 1
    x.loc[x.index[300], "Volume"] = 500_000.
    assert not InverseHeadShouldersStrategy().generate_signals(x).signal.any()


def test_short_empty_and_missing_data_fail_closed():
    strategy = InverseHeadShouldersStrategy()
    for x in (features().iloc[:0], features().iloc[:20]):
        out = strategy.generate_signals(x)
        assert len(out) == len(x)
        assert not out.signal.any()
    x = features()
    x.loc[x.index[288], "Low"] = np.nan
    assert strategy.latest_signal("T", x) is None
    with pytest.raises(ValueError, match="ordered unique"):
        strategy.generate_signals(features().iloc[::-1])


@pytest.mark.parametrize("params", [
    {"ihs_pivot_sessions": 0}, {"ihs_pivot_sessions": 1.5},
    {"ihs_shoulder_time_ratio": .5}, {"ihs_stop_location": "invalid"},
    {"ihs_right_volume_ratio": 1.}, {"ihs_breakout_volume_multiple": np.nan},
    {"ihs_max_pattern_sessions": 10},
])
def test_invalid_configuration(params):
    with pytest.raises(ValueError, match="inverse head-and-shoulders"):
        InverseHeadShouldersStrategy(ScannerConfig(**params))


def test_benchmark_context_uses_exact_dates():
    x = features()
    joined = align_market_context(x, x.drop(x.index[-1]))
    assert np.isnan(joined.spy_close.iloc[-1])
    assert InverseHeadShouldersStrategy().latest_signal("T", joined) is None


def test_backtest_enters_only_next_session_and_respects_gap_cap():
    x = features()
    next_bar = x.iloc[[-1]].copy()
    next_bar.index = pd.bdate_range(x.index[-1] + pd.Timedelta(days=1), periods=1)
    next_bar[["Open", "High", "Low", "Close"]] = [111.8, 113., 111., 112.]
    x = pd.concat([x, next_bar])
    engine = MultiStrategyBacktester(StrategyBacktestConfig(slippage_fraction=0.))
    result = engine.run("T", x, InverseHeadShouldersStrategy(), str(x.index[0]), str(x.index[-1]))
    assert len(result.trades) == 1
    assert result.trades.iloc[0].entry_date == x.index[-1]
    assert result.trades.iloc[0].entry_price == pytest.approx(111.8)
    x.loc[x.index[-1], ["Open", "High", "Low", "Close"]] = [114., 115., 113., 114.]
    assert engine.run("T", x, InverseHeadShouldersStrategy(), str(x.index[0]), str(x.index[-1])).trades.empty


@pytest.mark.parametrize("provisional", [False, True])
def test_scanner_exports_independent_watchlist(monkeypatch, tmp_path, provisional):
    cfg = ScannerConfig(report_root=str(tmp_path / "reports"),
                        holdings_path=str(tmp_path / "positions.csv"),
                        holdings_state_path=str(tmp_path / "state.json"), log_file="")
    scanner = SP500SwingScanner(cfg)
    assert len(scanner.strategies) == 9
    x = features()
    scanner.now = (x.index[-1] + timedelta(days=1)).to_pydatetime().replace(tzinfo=ZoneInfo("America/New_York"))
    monkeypatch.setattr(scanner.universe_service, "load", lambda: pd.DataFrame([
        {"ticker": "TEST", "company": "Test", "sector": "Information Technology", "cik": "1"},
    ]))
    monkeypatch.setattr(scanner.market_data, "download", lambda tickers: {"SPY": x, "TEST": x, "XLK": x})
    scanner.market_data.provisional = provisional
    if provisional:
        def unexpected_paper_update(*args):
            pytest.fail("Provisional reports must not update paper outcomes or proposals")
        monkeypatch.setattr(scanner.paper_ledger, "reconcile", unexpected_paper_update)
        monkeypatch.setattr(scanner.paper_ledger, "register", unexpected_paper_update)
    monkeypatch.setattr(scanner.indicator_engine, "calculate_all", lambda data: data)
    monkeypatch.setattr(scanner.research_enricher, "earnings", lambda: ({}, False))
    monkeypatch.setattr(scanner.position_manager, "review", lambda *args: pd.DataFrame())
    scanner.strategies = [InverseHeadShouldersStrategy(cfg)]
    candidates, _ = scanner.run()
    folder = tmp_path / "reports" / str(scanner.now.date())
    report = pd.read_csv(folder / "watchlists/inverse_head_shoulders_top10.csv")
    assert candidates.empty
    assert list(report.ticker) == ["TEST"]
    assert report.iloc[0].target_1 == report.iloc[0].target_2 == 120.
    assert report.iloc[0].status == "WATCHLIST_VERIFY_QUOTES_AND_IR"
    assert pd.read_csv(folder / "research/all_setups.csv").iloc[0].strategy == "INVERSE_HEAD_SHOULDERS"


def test_empty_watchlist_has_headers(tmp_path):
    folder = ReportWriter(ScannerConfig(report_root=str(tmp_path))).save(
        "2026-09-30", [], [], [], [], pd.DataFrame(), pd.DataFrame(), {})
    report = pd.read_csv(folder / "watchlists/inverse_head_shoulders_top10.csv")
    assert report.empty
    assert {"ticker", "target_1", "target_2", "neckline_at_breakout"} <= set(report.columns)
