from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from trading.backtesting.execution import long_entry_fill
from trading.backtesting.multi_strategy import MultiStrategyBacktester
from trading.backtesting.portfolio import PortfolioBacktester
from trading.backtesting.strategy_comparison import StrategyComparison
from trading.research.config import ScannerConfig
from trading.research.daily_sp500_swing import SP500SwingScanner
from trading.research.indicator_engine import IndicatorEngine
from trading.research.market_context import align_market_context
from trading.research.trade_planner import TradePlanner
from trading.risk import PortfolioBudget
from trading.strategies.base import StrategySignal
from trading.strategies.consolidation_breakout import ConsolidationBreakoutStrategy


def features(periods=6):
    dates = pd.bdate_range("2024-01-02", periods=periods)
    return pd.DataFrame({
        "Open": 100., "High": 101., "Low": 99., "Close": 100., "Volume": 1e6,
        "atr14": 1.5, "atr_pct": .015, "ema20": 99.5, "sma20": 99.,
        "sma50": 95., "sma200": 90., "rsi14": 60., "rsi2": 60., "rsi7": 60.,
        "macd_hist": 1., "return20": .03, "spy_return20": .01, "rel_volume": 1.2,
        "avg_dollar_volume": 1e8, "prior_20d_high": 99.,
        "close_extension_atr": 1/3, "close_extension_ema20_pct": .005,
        "close_extension_sma20_pct": .01, "emit": [True] + [False]*(periods-1),
    }, index=dates)


class FixedSignal:
    name = "BREAKOUT"

    def generate_signals(self, df):
        return pd.DataFrame({
            "signal": df["emit"], "entry_trigger": 100., "initial_stop": 98.,
            "max_entry_price": 100., "order_type": "BUY_LIMIT", "signal_score": 90.,
            "reason": "Execution test",
        }, index=df.index)

    def latest_signal(self, ticker, df):
        signal = self.generate_signals(df).iloc[-1]
        if not signal["signal"]:
            return None
        return StrategySignal(ticker, self.name, str(df.index[-1].date()),
                              "BUY_LIMIT", 100., 98., 100., 90., "Execution test")


def universe(tickers):
    return pd.DataFrame([{"ticker": t, "sector": f"Sector{i}", "cik": str(i+1),
                          "company": t} for i, t in enumerate(tickers)])


def datasets(tickers, periods=6):
    frames = {t: features(periods) for t in tickers}
    frames["SPY"] = features(periods)
    return frames


def simulate(tickers=("A", "B", "C", "D", "E"), cfg=None, frames=None, **kwargs):
    frames = frames or datasets(tickers)
    cfg = cfg or ScannerConfig(commission_per_order=1.)
    return PortfolioBacktester(cfg, technical_only=True).run(
        frames, universe(tickers), [FixedSignal()],
        frames["SPY"].index[0], frames["SPY"].index[-1], **kwargs)


@pytest.mark.parametrize("open_,low,expected", [
    (101., 99., 100.), (99.95, 99., 100.), (99., 98.5, 99.0495),
    (101., 100., None), (97., 96., None),
])
def test_limit_bound_and_touch_policy(open_, low, expected):
    order = {"order_type": "BUY_LIMIT", "entry_trigger": 100.,
             "initial_stop": 98., "max_entry_price": 100.}
    fill = long_entry_fill(order, {"Open": open_, "High": 102., "Low": low}, .0005)
    if expected is None:
        assert fill is None
    else:
        assert fill == pytest.approx(expected)
        assert fill <= 100.


def test_capped_stop_gap_and_invalid_orders():
    order = {"order_type": "BUY_STOP", "entry_trigger": 100.,
             "initial_stop": 98., "max_entry_price": 100.5}
    assert long_entry_fill(order, {"Open": 101., "High": 102., "Low": 99.}, .0005) is None
    assert long_entry_fill(order, {"Open": 99., "High": 101., "Low": 98.5}, .0005) == pytest.approx(100.05)
    order["entry_trigger"] = np.nan
    assert long_entry_fill(order, {"Open": 99., "High": 101., "Low": 98.5}, .0005) is None


def test_independent_engine_never_buys_above_limit():
    frame = features(2)
    frame.loc[frame.index[1], ["Open", "High", "Low", "Close"]] = [101., 102., 99., 101.]
    result = MultiStrategyBacktester().run("A", frame, FixedSignal(), "2024-01-02", "2024-01-03")
    assert result.trades.iloc[0].entry_price == 100.


def test_context_does_not_fill_missing_sector_dates():
    stock, benchmark = features(), features()
    sector = features().drop(features().index[2])
    joined = align_market_context(stock, benchmark, sector)
    assert np.isnan(joined.loc[stock.index[2], "sector_etf_close"])
    assert joined.loc[stock.index[1], "sector_etf_close"] == 100.


def test_all_registered_strategies_compare_with_sector_context(tmp_path):
    dates = pd.bdate_range("2023-01-02", periods=260)
    close = 100 + np.arange(260)*.05 + np.sin(np.arange(260)*.2)
    raw = pd.DataFrame({"Open": close-.1, "High": close+1, "Low": close-1,
                        "Close": close, "Volume": 1e6}, index=dates)
    frame = IndicatorEngine().calculate(raw)
    scanner = SP500SwingScanner(ScannerConfig(log_file=""))
    summary, stocks, _ = StrategyComparison(str(tmp_path)).run(
        {"A": frame, "SPY": frame, "XLK": frame}, scanner.strategies,
        MultiStrategyBacktester(), {"test": (str(dates[0].date()), str(dates[-1].date()))},
        sectors={"A": "Information Technology"}, tickers=["A"])
    assert len(stocks) == len(scanner.strategies) == 9
    assert set(stocks.ticker) == {"A"}  # Sector ETF is context, not another account.
    assert "CONSOLIDATION_BREAKOUT" in set(summary.strategy)
    assert "INVERSE_HEAD_SHOULDERS" in set(summary.strategy)
    coverage = pd.read_csv(tmp_path / "data_coverage.csv")
    assert coverage.iloc[0].sector_context_bars > 0


def test_missing_sector_context_is_explicit_and_fails_closed(tmp_path):
    frame = features(20)
    frame["rel_volume"] = 2.
    frame["Volume"] = np.arange(20, 0, -1)*1e6
    _, stocks, trades = StrategyComparison(str(tmp_path)).run(
        {"A": frame, "SPY": frame}, [ConsolidationBreakoutStrategy()],
        MultiStrategyBacktester(), {"test": ("2024-01-02", "2024-02-01")}, tickers=["A"])
    assert stocks.iloc[0].total_trades == 0
    assert trades.empty
    assert pd.read_csv(tmp_path / "data_coverage.csv").iloc[0].sector_context_bars == 0


def test_planner_uses_price_cap_and_reserves_cash_and_risk():
    cfg = ScannerConfig(commission_per_order=1., max_portfolio_risk=.02)
    planner = TradePlanner(cfg)
    budget = PortfolioBudget(50_000., 50_000., 1_000.)
    rows = []
    for i in range(5):
        signal = StrategySignal(str(i), "BREAKOUT", "2024-01-02", "BUY_STOP",
                                100., 98., 100.5, 90., "test")
        plan = planner.create_plan(signal)
        rows.append({**plan, "sector": str(i), "cik": str(i),
                     "status": "ENTRY_CANDIDATE_VERIFY_QUOTES_AND_IR"})
    funded = planner.allocate(rows, budget)
    assert sum(row["reserved_cash"] for row in funded) <= 50_000.
    assert sum(row["planned_risk_dollars"] for row in funded) <= 1_000. + 1e-8
    assert budget.cash >= 0 and budget.risk_available >= -1e-8
    assert all(row["sizing_price"] == 100.5 for row in funded)
    assert sum(row["shares"] > 0 for row in funded) < 5


def test_holdings_are_marked_and_missing_stop_blocks_allocation():
    cfg = ScannerConfig(available_cash=40_000.)
    planner = TradePlanner(cfg)
    held = pd.DataFrame([{"ticker": "A", "entry_price": 90., "shares": 200}])
    frames = datasets(["A"])
    asof = str(frames["A"].index[-1].date())
    reviews = pd.DataFrame([{"ticker": "A", "trailing_stop": 98., "asof": asof, "action": "HOLD"}])
    budget = planner.budget_from_holdings(held, reviews, frames, universe(["A"]), asof)
    assert budget.cash == 30_000.  # Explicit cash cannot introduce leverage.
    assert budget.positions == 1
    assert budget.risk_available == pytest.approx(2_500. - 200*(100-98*.9995))
    with pytest.raises(ValueError, match="stop unavailable"):
        planner.budget_from_holdings(held, pd.DataFrame(), frames, universe(["A"]), asof)


def test_portfolio_is_one_funded_account_and_pnl_reconciles():
    result = simulate()
    assert len(result.trades) >= 2
    assert (result.equity.cash >= -1e-8).all()
    assert (result.equity.positions <= 5).all()
    assert np.allclose(result.equity.equity, result.equity.cash + result.equity.market_value)
    assert result.equity.iloc[-1].equity == pytest.approx(50_000. + result.trades.pnl.sum())
    filled = result.orders[result.orders.order_status == "FILLED"]
    assert filled.reserved_cash.sum() <= 50_000.
    assert (filled.fill_price <= filled.entry_trigger).all()
    assert set(result.trades.entry_date) == {features().index[1]}


def test_deterministic_ranking_and_company_sector_limits():
    frames = datasets(["C", "B", "A"])
    info = universe(["C", "B", "A"])
    info["sector"] = "Tech"
    info.loc[info.ticker.isin(["A", "B"]), "cik"] = "1"
    backtest = PortfolioBacktester(ScannerConfig(max_per_sector=1), technical_only=True)
    result = backtest.run(frames, info, [FixedSignal()], "2024-01-02", "2024-01-09")
    assert result.trades.ticker.tolist() == ["A"]


def test_strict_mode_requires_per_ticker_dated_verification():
    frames = datasets(["A", "B"])
    backtest = PortfolioBacktester(ScannerConfig())
    empty = backtest.run(frames, universe(["A", "B"]), [FixedSignal()], "2024-01-02", "2024-01-09")
    assert empty.trades.empty
    snapshots = pd.DataFrame([{"signal_date": "2024-01-02", "ticker": "A",
                               "available_at": "2024-01-02T16:10:00-05:00",
                               "earnings_check": "CLEAR_VERIFIED"}])
    result = backtest.run(frames, universe(["A", "B"]), [FixedSignal()],
                          "2024-01-02", "2024-01-09", research_snapshots=snapshots)
    assert result.trades.ticker.tolist() == ["A"]
    snapshots["available_at"] = "2024-01-03T09:00:00-05:00"
    with pytest.raises(ValueError, match="unavailable at the signal cutoff"):
        backtest.run(frames, universe(["A", "B"]), [FixedSignal()],
                     "2024-01-02", "2024-01-09", research_snapshots=snapshots)


def test_risk_off_prevents_entries():
    frames = datasets(["A"])
    frames["SPY"]["sma200"] = 110.
    assert simulate(["A"], frames=frames).trades.empty


def test_intraday_exit_proceeds_cannot_fund_same_day_entry():
    frames = datasets(["A", "B"])
    frames["B"]["emit"] = [False, True, False, False, False, False]
    frames["A"].loc[frames["A"].index[2], "Low"] = 97.
    cfg = ScannerConfig(max_positions=1, max_allocation=1., risk_per_trade=1., max_portfolio_risk=1.)
    result = simulate(["A", "B"], cfg=cfg, frames=frames)
    assert result.trades.ticker.tolist() == ["A"]
    assert result.trades.iloc[0].exit_reason == "STOP_OR_AMBIGUOUS_BAR"


def test_stop_wins_when_target_and_stop_are_both_touched():
    frames = datasets(["A"])
    frames["A"].loc[frames["A"].index[2], ["High", "Low"]] = [106., 97.]
    result = simulate(["A"], frames=frames)
    assert result.trades.iloc[0].exit_reason == "STOP_OR_AMBIGUOUS_BAR"
    assert result.trades.iloc[0].exit_price == pytest.approx(98*.9995)


def test_missing_held_bar_raises_instead_of_silently_dropping_risk():
    frames = datasets(["A"])
    frames["A"] = frames["A"].drop(frames["A"].index[2])
    with pytest.raises(ValueError, match="missing held-position bar"):
        simulate(["A"], frames=frames)


def test_future_bars_do_not_change_prior_orders():
    baseline = simulate(["A", "B"])
    frames = datasets(["A", "B"])
    for ticker in ["A", "B"]:
        frames[ticker].loc[frames[ticker].index[3:], ["Open", "High", "Low", "Close"]] *= 2
    changed = simulate(["A", "B"], frames=frames)
    columns = ["ticker", "signal_date", "shares", "reserved_cash", "fill_price"]
    pd.testing.assert_frame_equal(baseline.orders[columns], changed.orders[columns])


def test_report_metrics_include_loss_on_first_session():
    class Result:
        equity = pd.DataFrame({"equity": [90., 90.], "in_position": [False, False]})
        trades = pd.DataFrame()
    assert StrategyComparison.metrics(Result(), 100.)["max_drawdown"] == pytest.approx(-.1)


def test_scanner_exports_jointly_funded_candidates(monkeypatch, tmp_path):
    cfg = ScannerConfig(report_root=str(tmp_path / "reports"), log_file="",
                        holdings_path=str(tmp_path / "positions.csv"),
                        holdings_state_path=str(tmp_path / "state.json"),
                        require_verified_earnings_for_actionable=False)
    scanner = SP500SwingScanner(cfg)
    scanner.now = datetime(2024, 1, 10, 8, tzinfo=ZoneInfo("America/New_York"))
    tickers = ["A", "B", "C", "D", "E"]
    frames = datasets(tickers)
    for ticker in tickers:
        frames[ticker]["emit"] = [False]*5 + [True]
    monkeypatch.setattr(scanner.universe_service, "load", lambda: universe(tickers))
    monkeypatch.setattr(scanner.market_data, "download", lambda _: frames)
    monkeypatch.setattr(scanner.indicator_engine, "calculate_all", lambda x: x)
    monkeypatch.setattr(scanner.research_enricher, "earnings", lambda: ({}, False))
    monkeypatch.setattr(scanner.research_enricher, "enrich", lambda row, *args: {
        **row, "research_score": row["technical_score"], "earnings_check": "NOT_LISTED_VERIFY_IR"})
    monkeypatch.setattr(scanner.position_manager, "review", lambda *args: pd.DataFrame())
    scanner.strategies = [FixedSignal()]
    candidates, _ = scanner.run()
    assert len(candidates) == 5
    assert candidates.reserved_cash.sum() <= 50_000.
    assert candidates.planned_risk_dollars.sum() <= 2_500.
    assert (candidates.shares > 0).sum() < 5
