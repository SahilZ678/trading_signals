"""Funded, chronological simulation of the scanner's main breakout shortlist.

No current news/earnings are fetched. Strict mode requires dated research
snapshots; technical_only explicitly omits those unavailable historical inputs.
Orders reserve cash at close, last one session, and cannot spend intraday sale
proceeds. The exit policy matches MultiStrategyBacktester, not broker execution.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import math

import numpy as np
import pandas as pd

from trading.backtesting.execution import long_entry_fill, long_exit_trigger, validate_bars
from trading.research.candidate_selector import CandidateSelector, MAIN_STRATEGIES
from trading.research.config import ScannerConfig
from trading.research.downside_analyzer import DownsideAnalyzer
from trading.research.experiments import manifest_for
from trading.research.market_context import contextualize, technical_score
from trading.research.trade_planner import TradePlanner
from trading.risk import PortfolioBudget
from trading.strategies.base import StrategySignal


@dataclass
class PortfolioBacktestResult:
    equity: pd.DataFrame
    trades: pd.DataFrame
    orders: pd.DataFrame
    assumptions: dict


class PortfolioBacktester:
    def __init__(self, cfg: ScannerConfig | None = None, *, technical_only=False):
        cfg = cfg or ScannerConfig()
        self.cfg = replace(cfg, require_verified_earnings_for_actionable=not technical_only)
        self.technical_only = technical_only
        self.selector = CandidateSelector(self.cfg)
        self.planner = TradePlanner(self.cfg)

    @staticmethod
    def _research_rows(snapshots):
        if snapshots is None or snapshots.empty:
            return {}
        required = {"signal_date", "ticker", "available_at", "earnings_check"}
        if not required.issubset(snapshots.columns):
            raise ValueError(f"Research snapshots require {sorted(required)}")
        rows = {}
        for record in snapshots.to_dict("records"):
            date = pd.Timestamp(record["signal_date"]).normalize()
            if date.tzinfo is not None:
                raise ValueError("signal_date must be a timezone-naive session date")
            available = pd.Timestamp(record["available_at"])
            if pd.isna(available) or available.tzinfo is None:
                raise ValueError("available_at must include a timezone")
            cutoff = date.tz_localize("America/New_York") + pd.Timedelta(hours=16, minutes=15)
            if available > cutoff:
                raise ValueError("Research snapshot was unavailable at the signal cutoff")
            key = (date, str(record["ticker"]))
            if key in rows:
                raise ValueError("Duplicate research snapshot for ticker/session")
            rows[key] = record
        return rows

    def _candidates(self, features, universe, strategies, dates):
        """Cache completed-bar signals once, not once per portfolio session."""
        output = defaultdict(list)
        downside = DownsideAnalyzer(self.cfg)
        cfg = self.cfg
        for stock in universe.itertuples(index=False):
            frame = features[stock.ticker]
            for strategy in strategies:
                signals = strategy.generate_signals(frame)
                eligible = (signals["signal"].fillna(False).astype(bool)
                            & (frame["Close"] >= cfg.min_price)
                            & (frame["avg_dollar_volume"] >= cfg.min_avg_dollar_volume)
                            & frame["atr_pct"].between(cfg.min_atr_pct, cfg.max_atr_pct)
                            & frame.index.isin(dates))
                for date in frame.index[eligible]:
                    bar, signal = frame.loc[date], signals.loc[date]
                    required = ["Close", "atr14", "ema20", "sma20", "sma50", "sma200",
                                "rsi14", "macd_hist", "return20", "spy_return20", "rel_volume"]
                    if not np.isfinite(bar[required].to_numpy(dtype=float)).all():
                        continue
                    i = frame.index.get_loc(date)
                    context = downside.evaluate(stock.ticker, frame.iloc[max(0, i-1):i+1])
                    row = {
                        "ticker": stock.ticker, "sector": stock.sector,
                        "cik": str(stock.cik).zfill(10), "strategy": strategy.name,
                        "signal_date": str(date.date()), "order_type": signal["order_type"],
                        **{key: float(signal[key]) for key in (
                            "entry_trigger", "initial_stop", "max_entry_price", "signal_score")},
                        "reason": str(signal["reason"]), "close": float(bar["Close"]),
                        "ema20": float(bar["ema20"]), "sma20": float(bar["sma20"]),
                        "atr14": float(bar["atr14"]),
                        "avg_dollar_volume": float(bar["avg_dollar_volume"]),
                        "technical_score": technical_score(bar), "caution": context["caution"],
                    }
                    # BaseSwingStrategy emits these fields. Defaults retain the
                    # contract for minimal test strategies and legacy systems.
                    defaults = {
                        "strategy_id": getattr(getattr(strategy, "experiment", None), "strategy_id", strategy.name.lower()),
                        "setup_state": getattr(getattr(strategy, "experiment", None), "setup_state", "UNCLASSIFIED"),
                        "exit_policy": "ATR_TRAIL_2P5R_TIME_20", "target_1_r": 1.5,
                        "target_2_r": 2.5,
                    }
                    for key, default in defaults.items():
                        value = signal[key] if key in signal.index else default
                        row[key] = value.item() if hasattr(value, "item") else value
                    for key in ["selection_score", "close_location", "range_atr", "gap_atr",
                                "entry_extension_atr", "entry_extension_ema20_pct",
                                "entry_extension_sma20_pct", "known_overhead_reference",
                                "upside_room_r", "upside_room_class", "volume_class",
                                "close_location_class", "gap_class", "entry_extension_class"]:
                        if key in signal.index:
                            value = signal[key]
                            row[key] = value.item() if hasattr(value, "item") else value
                    output[date].append(row)
        return output

    def run(self, datasets, universe, strategies, start_date, end_date, *, research_snapshots=None):
        cfg = self.cfg
        if len(strategies) != 1:
            raise ValueError("Run one strategy experiment per shared-account portfolio")
        strategy = strategies[0]
        required = {"ticker", "sector", "cik"}
        if universe.empty or not required.issubset(universe.columns):
            raise ValueError("Universe requires ticker, sector, cik and at least one security")
        if universe["ticker"].duplicated().any() or universe[list(required)].isna().any().any():
            raise ValueError("Universe identities must be present and ticker-unique")
        for ticker, frame in datasets.items():
            if (frame.empty or not isinstance(frame.index, pd.DatetimeIndex)
                    or frame.index.tz is not None or frame.index.has_duplicates
                    or not frame.index.is_monotonic_increasing
                    or not frame.index.equals(frame.index.normalize())):
                raise ValueError(f"{ticker}: require sorted unique timezone-naive session dates")
            validate_bars(frame)
        sectors = universe.set_index("ticker")["sector"].to_dict()
        features = contextualize(datasets, sectors, universe["ticker"].tolist())
        benchmark = datasets["SPY"]
        calendar = benchmark.index
        sessions = calendar[(calendar >= pd.Timestamp(start_date)) & (calendar <= pd.Timestamp(end_date))]
        if sessions.empty:
            raise ValueError("No benchmark sessions in requested period")
        prior = calendar[calendar < sessions[0]]
        seed_date = prior[-1] if len(prior) else None
        signal_dates = sessions.union(pd.DatetimeIndex([seed_date]) if seed_date is not None
                                     else pd.DatetimeIndex([]))
        candidates = self._candidates(features, universe, strategies, signal_dates)
        research = self._research_rows(research_snapshots)
        cash, positions, trades, orders, curves = cfg.account_equity, {}, [], [], []

        def budget_at(date, field):
            value, risk = 0., 0.
            sector_counts, companies = Counter(), set()
            for ticker, position in positions.items():
                if date not in features[ticker].index:
                    raise ValueError(f"{ticker}: missing held-position bar on {date.date()}")
                mark = float(features[ticker].at[date, field])
                value += position["shares"] * mark
                risk += (position["shares"] * max(0., mark - position["stop"] * (1-cfg.slippage_fraction))
                         + cfg.commission_per_order)
                sector_counts[position["sector"]] += 1
                companies.add(position["cik"])
            equity = cash + value
            return PortfolioBudget(equity, cash, max(0., equity * cfg.max_portfolio_risk - risk),
                                   len(positions), dict(sector_counts), companies, set(positions))

        def queue_orders(date):
            budget = budget_at(date, "Close")
            if budget.equity <= 0:
                return []
            bar = benchmark.loc[date]
            risk_on = bool(bar["Close"] > bar["sma50"] and bar["Close"] > bar["sma200"])
            reject_extensions = strategy.name in MAIN_STRATEGIES
            shortlist = self.selector.preselect_strategy(
                candidates.get(date, []), {strategy.name}, reject_extensions=reject_extensions
            )
            enriched = []
            for raw in shortlist:
                row = dict(raw)
                snapshot = {} if self.technical_only else research.get((date, row["ticker"]), {})
                row["earnings_check"] = snapshot.get("earnings_check", "DATA_UNAVAILABLE_VERIFY_IR")
                row["earnings_verified"] = row["earnings_check"] == "CLEAR_VERIFIED"
                score = snapshot.get("research_score", row["technical_score"])
                row["research_score"] = float(score) if pd.notna(score) else row["technical_score"]
                if not math.isfinite(row["research_score"]):
                    raise ValueError("Nonfinite research score")
                signal = StrategySignal(**{k: row[k] for k in StrategySignal.__dataclass_fields__})
                plan = self.planner.create_plan(signal, equity=budget.equity)
                if plan is not None:
                    enriched.append({**row, **plan})
            selected, _ = self.selector.select(
                enriched, set(positions), risk_on, False,
                held_sectors=budget.sectors, held_companies=budget.companies,
                allowed_strategies={strategy.name}, reject_extensions=reject_extensions,
            )
            allocated = self.planner.allocate(selected, budget)
            pending = []
            for row in allocated:
                row["status_at_signal"] = row["status"]
                row["order_status"] = "PENDING" if row["shares"] else row["allocation_status"]
                orders.append(row)
                if row["shares"]:
                    pending.append(row)
            return pending

        def sell(ticker, date, raw_price, reason):
            nonlocal cash
            position = positions.pop(ticker)
            price = raw_price * (1-cfg.slippage_fraction)
            proceeds = position["shares"] * price - cfg.commission_per_order
            cash += proceeds
            trades.append({
                "ticker": ticker, "strategy": position["strategy"],
                "entry_date": position["entry_date"], "exit_date": date,
                "entry_price": position["entry"], "exit_price": price,
                "shares": position["shares"], "pnl": proceeds-position["cost"],
                "return_pct": (proceeds-position["cost"])/position["cost"],
                "holding_sessions": position["sessions"], "exit_reason": reason,
            })

        pending = queue_orders(seed_date) if seed_date is not None else []
        for date in sessions:
            # Revalidate against observable opening marks before ANY daily exits.
            # Same-day sale proceeds and unfilled orders never fund extra orders.
            morning_budget = budget_at(date, "Open")
            for order in pending:
                order["execution_date"] = str(date.date())
                if morning_budget.equity <= 0:
                    allowed = 0
                else:
                    allowed = morning_budget.reserve(order, cfg, max_shares=order["shares"])
                order["submitted_shares"] = allowed
            for ticker in list(positions):
                position, bar = positions[ticker], features[ticker].loc[date]
                position["sessions"] += 1
                trigger = long_exit_trigger(position, bar)
                if trigger is not None:
                    sell(ticker, date, *trigger)
            for order in pending:
                ticker = order["ticker"]
                quantity = order["submitted_shares"]
                if not quantity:
                    order["order_status"] = "CANCELLED_OPENING_BUDGET"
                    continue
                if date not in features[ticker].index:
                    order["order_status"] = "CANCELLED_MISSING_BAR"
                    continue
                bar = features[ticker].loc[date]
                price = long_entry_fill(order, bar, cfg.slippage_fraction)
                if price is None:
                    order["order_status"] = "EXPIRED_UNFILLED"
                    continue
                cost = quantity * price + cfg.commission_per_order
                if cost > cash + 1e-8:
                    raise RuntimeError("Cash reservation invariant failed")
                cash -= cost
                risk = price - order["initial_stop"]
                positions[ticker] = {
                    "strategy": order["strategy"], "sector": order["sector"], "cik": order["cik"],
                    "shares": quantity, "entry": price, "cost": cost, "entry_date": date,
                    "stop": order["initial_stop"], "highest": price, "sessions": 1,
                    "target1": price+float(order.get("target_1_r", 1.5))*risk,
                    "target2": price+float(order.get("target_2_r", 2.5))*risk,
                    "pending_exit": None,
                }
                order.update(order_status="FILLED", fill_price=price, filled_shares=quantity)
                if bar["Low"] <= order["initial_stop"]:
                    sell(ticker, date, order["initial_stop"], "ENTRY_BAR_STOP_AMBIGUOUS")
            for ticker, position in positions.items():
                bar = features[ticker].loc[date]
                position["highest"] = max(position["highest"], float(bar["Close"]))
                atr = float(bar["atr14"])
                if math.isfinite(atr) and atr > 0:
                    position["stop"] = max(position["stop"], position["highest"] - cfg.trailing_stop_atr*atr)
                if position["sessions"] >= cfg.max_holding_sessions:
                    position["pending_exit"] = "TIME_EXIT_NEXT_OPEN"
                elif bar["Close"] <= position["stop"]:
                    position["pending_exit"] = "CLOSE_BELOW_TRAILING_STOP"
            if date == sessions[-1]:
                for ticker in list(positions):
                    sell(ticker, date, float(features[ticker].at[date, "Close"]), "END_OF_TEST")
            budget = budget_at(date, "Close")
            curves.append({"Date": date, "cash": cash, "equity": budget.equity,
                           "market_value": budget.equity-cash, "positions": len(positions),
                           "in_position": bool(positions),
                           "planned_stop_risk": budget.equity*cfg.max_portfolio_risk-budget.risk_available})
            pending = queue_orders(date) if date != sessions[-1] else []

        return PortfolioBacktestResult(
            pd.DataFrame(curves).set_index("Date"),
            pd.DataFrame(trades, columns=["ticker", "strategy", "entry_date", "exit_date",
                "entry_price", "exit_price", "shares", "pnl", "return_pct", "holding_sessions", "exit_reason"]),
            pd.DataFrame(orders),
            {"selection_mode": "technical_only" if self.technical_only else "dated_research_required",
             "account": "One shared long-only cash account; no short or options accounting",
             "initial_equity": cfg.account_equity, "max_portfolio_risk": cfg.max_portfolio_risk,
             "max_positions": cfg.max_positions, "max_per_sector": cfg.max_per_sector,
             "data_warning": "Supplied static universe/sectors; point-in-time membership is not inferred",
             "research_warning": "Earnings/analyst filters OMITTED" if self.technical_only
                else "Missing per-stock dated earnings verification blocks entries",
             "execution": "Prior-close reservations; next-session only; no intraday sale-proceeds reuse; stop-first ambiguity",
             "exit_policy": getattr(getattr(strategy, "experiment", None), "exit_policy",
                                    "ATR_TRAIL_2P5R_TIME_20"),
             "experiment_manifest": manifest_for(strategies, cfg)},
        )
