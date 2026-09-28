"""Run fixed-parameter comparative tests, save per-stock and per-trade reports.

Default: 12 liquid tickers so this is usable without fetching 500x10y history.
--all-sp500 uses CURRENT constituents (historical survivorship-bias warning).
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from trading.backtesting.multi_strategy import (
    MultiStrategyBacktester, StrategyBacktestConfig,
)
from trading.research.config import ScannerConfig
from trading.research.daily_sp500_swing import SP500SwingScanner
from trading.research.market_context import SECTOR_ETFS, contextualize
from trading.backtesting.portfolio import PortfolioBacktester

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "AMD", "TSLA", "META",
                   "GOOGL", "AMZN", "SPY", "QQQ", "JPM", "XOM"]
PERIODS = {
    "training": ("2018-01-01", "2022-12-31"),
    "validation": ("2023-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2099-12-31"),
}


class StrategyComparison:
    def __init__(self, output_root: str = "data/reports/strategy_comparison"):
        self.output_root = Path(output_root)

    @staticmethod
    def metrics(result, initial_equity: float) -> dict:
        curve, trades = result.equity, result.trades
        if curve.empty:
            return {"total_trades": 0, "total_return": np.nan, "CAGR": np.nan,
                    "max_drawdown": np.nan, "sharpe": np.nan, "win_rate": np.nan,
                    "profit_factor": np.nan, "exposure": np.nan}
        equity = curve["equity"]
        rets = equity / equity.shift(1, fill_value=initial_equity) - 1
        annual_vol = rets.std()
        years = max(len(curve) / 252, 1 / 252)
        gains = trades.loc[trades["pnl"] > 0, "pnl"].sum() if not trades.empty else 0
        losses = -trades.loc[trades["pnl"] < 0, "pnl"].sum() if not trades.empty else 0
        return {
            "total_trades": len(trades),
            "total_return": float(equity.iloc[-1] / initial_equity - 1),
            "CAGR": float((equity.iloc[-1] / initial_equity) ** (1 / years) - 1),
            "max_drawdown": float((equity / equity.cummax().clip(lower=initial_equity) - 1).min()),
            "sharpe": float(rets.mean() / annual_vol * np.sqrt(252))
                if pd.notna(annual_vol) and annual_vol > 0 else np.nan,
            "win_rate": float((trades["pnl"] > 0).mean()) if len(trades) else np.nan,
            "profit_factor": (float(gains / losses) if losses > 0 else
                              float("inf") if gains > 0 else np.nan),
            "exposure": float(curve["in_position"].mean()),
        }

    def run(self, datasets: dict[str, pd.DataFrame], strategies: list,
            backtester: MultiStrategyBacktester, periods: dict = PERIODS, *,
            sectors: dict | None = None, tickers: list | None = None):
        results, trades = [], []
        self.output_root.mkdir(parents=True, exist_ok=True)
        frames = contextualize(datasets, sectors, tickers)
        pd.DataFrame([{
            "ticker": ticker, "sector": (sectors or {}).get(ticker, "UNKNOWN"),
            "sector_etf": SECTOR_ETFS.get((sectors or {}).get(ticker)),
            "sector_context_bars": int(frame["sector_etf_sma50"].notna().sum()),
            "history_bars": len(frame),
        } for ticker, frame in frames.items()]).to_csv(
            self.output_root / "data_coverage.csv", index=False)
        for period, (start, end) in periods.items():
            for ticker, features in frames.items():
                for strategy in strategies:
                    run = backtester.run(ticker, features, strategy, start, end)
                    report = self.metrics(run, backtester.cfg.initial_equity)
                    results.append({"period": period, "ticker": ticker,
                                    "strategy": strategy.name, **report})
                    if not run.trades.empty:
                        t = run.trades.copy()
                        t.insert(0, "period", period)
                        trades.append(t)
        per_stock = pd.DataFrame(results)
        per_trade = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
        # Independent-account averages are NOT one portfolio CAGR.
        summary = per_stock.groupby(["period", "strategy"], as_index=False).agg(
            stocks=("ticker", "nunique"), total_trades=("total_trades", "sum"),
            mean_CAGR=("CAGR", "mean"), median_CAGR=("CAGR", "median"),
            mean_max_drawdown=("max_drawdown", "mean"),
            mean_sharpe=("sharpe", "mean"), mean_exposure=("exposure", "mean"),
        )
        if not per_trade.empty:
            pooled = per_trade.groupby(["period", "strategy"]).agg(
                pooled_win_rate=("pnl", lambda s: (s > 0).mean()),
                gross_profit=("pnl", lambda s: s[s > 0].sum()),
                gross_loss=("pnl", lambda s: -s[s < 0].sum()),
            ).reset_index()
            pooled["pooled_profit_factor"] = np.where(
                pooled["gross_loss"] > 0,
                pooled["gross_profit"] / pooled["gross_loss"].replace(0, np.nan), np.nan
            )
            summary = summary.merge(pooled.drop(columns=["gross_profit", "gross_loss"]),
                                    on=["period", "strategy"], how="left")
        per_stock.to_csv(self.output_root / "per_stock.csv", index=False)
        per_trade.to_csv(self.output_root / "trades.csv", index=False)
        summary.to_csv(self.output_root / "comparison.csv", index=False)
        (self.output_root / "assumptions.json").write_text(json.dumps({
            "start_periods": periods,
            "universe_warning": "Current constituents: historical survivorship bias.",
            "execution": "signal at close; next-session stop/limit order; stop-first ambiguity",
            "accounts": "Independent single-ticker accounts; averages not portfolio results",
            "sector_context": "Exact-date ETF joins; missing context disables sector-dependent signals; see data_coverage.csv",
            "params": vars(backtester.cfg),
        }, indent=2), encoding="utf-8")
        return summary, per_stock, per_trade

    def run_portfolio(self, datasets, universe, strategies, backtester,
                      periods=PERIODS, research_snapshots=None):
        reports = []
        root = self.output_root / "portfolio"
        root.mkdir(parents=True, exist_ok=True)
        experiments = [strategy for strategy in strategies
                       if getattr(strategy, "experiment", None) is not None]
        if not experiments:
            raise ValueError("No versioned strategy experiments supplied")
        for period, (start, end) in periods.items():
            benchmark_dates = datasets["SPY"].index
            if not ((benchmark_dates >= pd.Timestamp(start))
                    & (benchmark_dates <= pd.Timestamp(end))).any():
                continue
            for strategy in experiments:
                result = backtester.run(datasets, universe, [strategy], start, end,
                                        research_snapshots=research_snapshots)
                experiment = strategy.experiment
                folder = root / period / experiment.strategy_id
                folder.mkdir(parents=True, exist_ok=True)
                result.equity.to_csv(folder / "equity.csv")
                result.trades.to_csv(folder / "trades.csv", index=False)
                result.orders.to_csv(folder / "orders.csv", index=False)
                (folder / "assumptions.json").write_text(
                    json.dumps(result.assumptions, indent=2), encoding="utf-8")
                reports.append({
                    "period": period, "strategy_id": experiment.strategy_id,
                    "strategy": strategy.name, "setup_state": experiment.setup_state,
                    **self.metrics(result, backtester.cfg.account_equity),
                })
        summary = pd.DataFrame(reports)
        summary.to_csv(root / "summary.csv", index=False)
        return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS)
    parser.add_argument("--all-sp500", action="store_true")
    parser.add_argument("--history", default="10y")
    parser.add_argument("--capital", type=float, default=50_000.)
    parser.add_argument("--mode", choices=["independent", "portfolio", "both"], default="independent")
    parser.add_argument("--technical-only", action="store_true",
                        help="Explicitly omit unavailable historical earnings/analyst filters")
    parser.add_argument("--research-snapshots", help="Dated research CSV for portfolio mode")
    parser.add_argument("--universe-csv", help="Optional ticker,sector,cik mapping; otherwise current S&P 500")
    args = parser.parse_args()
    if args.mode != "independent" and not (args.technical_only or args.research_snapshots):
        parser.error("Portfolio mode requires --research-snapshots or explicit --technical-only")
    if args.technical_only and args.research_snapshots:
        parser.error("Choose --technical-only OR --research-snapshots")
    scanner = SP500SwingScanner(ScannerConfig(history_period=args.history, account_equity=args.capital))
    universe = (pd.read_csv(args.universe_csv, dtype={"cik": str}) if args.universe_csv
                else scanner.load_universe())
    if not {"ticker", "sector", "cik"}.issubset(universe.columns):
        parser.error("Universe CSV requires ticker,sector,cik")
    universe["ticker"] = universe["ticker"].str.upper().str.replace(".", "-", regex=False)
    tickers = list(dict.fromkeys(universe["ticker"].tolist() if args.all_sp500
                                else [s.upper().replace(".", "-") for s in args.tickers]))
    info = universe.set_index("ticker").to_dict("index")
    universe = pd.DataFrame([{"ticker": ticker, "sector": info.get(ticker, {}).get("sector", "UNKNOWN"),
                              "cik": str(info.get(ticker, {}).get("cik", ticker))} for ticker in tickers])
    sectors = universe.set_index("ticker")["sector"].to_dict()
    etfs = sorted({SECTOR_ETFS[s] for s in sectors.values() if s in SECTOR_ETFS})
    symbols = list(dict.fromkeys(["SPY"] + tickers + etfs))
    raw = scanner.market_data.download_adjusted(symbols)
    features = scanner.indicator_engine.calculate_all(raw)
    missing = set(symbols) - set(features)
    if missing:
        raise ValueError(f"Downloaded history is incomplete: {sorted(missing)}")
    comparison = StrategyComparison()
    if args.mode in ("independent", "both"):
        summary, _, _ = comparison.run(
        features, scanner.strategies, MultiStrategyBacktester(
            StrategyBacktestConfig(
                initial_equity=scanner.cfg.account_equity,
                risk_fraction=scanner.cfg.risk_per_trade,
                allocation_fraction=scanner.cfg.max_allocation,
                max_sessions=scanner.cfg.max_holding_sessions,
                trailing_atr=scanner.cfg.trailing_stop_atr,
                min_price=scanner.cfg.min_price,
                min_avg_dollar_volume=scanner.cfg.min_avg_dollar_volume,
                min_atr_pct=scanner.cfg.min_atr_pct,
                max_atr_pct=scanner.cfg.max_atr_pct,
                slippage_fraction=scanner.cfg.slippage_fraction,
                commission_per_order=scanner.cfg.commission_per_order,
            )
        ), sectors=sectors, tickers=tickers,
        )
        print(summary.to_string(index=False))
    if args.mode in ("portfolio", "both"):
        snapshots = pd.read_csv(args.research_snapshots) if args.research_snapshots else None
        summary = comparison.run_portfolio(
            features, universe, scanner.strategies,
            PortfolioBacktester(scanner.cfg, technical_only=args.technical_only),
            research_snapshots=snapshots,
        )
        print("\nShared-account portfolio:")
        print(summary.to_string(index=False))
    print("\nReports: data/reports/strategy_comparison")


if __name__ == "__main__":
    main()
