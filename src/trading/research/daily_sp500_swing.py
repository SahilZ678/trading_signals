"""Breakout-first S&P 500 swing scanner with independent downside watchlist.

Run: PYTHONPATH=src python -m trading.research.daily_sp500_swing
Positions CSV: exactly ticker,entry_price,shares.
Outputs are research candidates, not broker orders or guaranteed fills.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict

import numpy as np
import pandas as pd

from trading.research.legacy_scanner import SP500SwingScanner as LegacyScanner
from trading.research.config import ScannerConfig
from trading.research.experiments import manifest_for
from trading.research.sp500_universe import SP500Universe
from trading.research.market_data import MarketDataService
from trading.research.market_context import SECTOR_ETFS, align_market_context, technical_score
from trading.research.indicator_engine import IndicatorEngine
from trading.research.research_enricher import ResearchEnricher
from trading.research.trade_planner import TradePlanner
from trading.research.candidate_selector import (
    CandidateSelector, MAIN_STRATEGIES, extension_flags,
)
from trading.research.downside_analyzer import DownsideAnalyzer
from trading.research.position_manager import PositionManager
from trading.research.report_writer import ReportWriter
from trading.research.ledger import PaperLedger, PositionLedger
from trading.research.candidate_analysis import analyse_candidates
from trading.strategies.base import StrategySignal
from trading.strategies.breakout import BreakoutStrategy
from trading.strategies.breakout_ready import BreakoutReadyStrategy
from trading.strategies.pullback import PullbackStrategy
from trading.strategies.triple_rsi import TripleRSIStrategy
from trading.strategies.bollinger_breakout import BollingerBreakoutStrategy
from trading.strategies.macd_stochastic import MACDStochasticStrategy
from trading.strategies.ema20_reversion import Ema20ReversionStrategy
from trading.strategies.consolidation_breakout import ConsolidationBreakoutStrategy
from trading.strategies.inverse_head_shoulders import InverseHeadShouldersStrategy



class SP500SwingScanner(LegacyScanner):
    """Main list: breakouts. Separate list: pullback/downside/RSI context."""

    def __init__(self, config: ScannerConfig | None = None):
        super().__init__(config or ScannerConfig())
        self.universe_service = SP500Universe(self)
        self.market_data = MarketDataService(self)
        self.indicator_engine = IndicatorEngine(self.log)
        self.research_enricher = ResearchEnricher(self)
        self.trade_planner = TradePlanner(self.cfg)
        self.candidate_selector = CandidateSelector(self.cfg, self.log)
        self.downside_analyzer = DownsideAnalyzer(self.cfg)
        self.position_manager = PositionManager(self)
        self.report_writer = ReportWriter(self.cfg, self.log)
        self.position_ledger = PositionLedger(self.cfg)
        self.paper_ledger = PaperLedger(self.cfg)
        self.strategies = [
            BreakoutStrategy(self.cfg),
            BreakoutReadyStrategy(self.cfg),
            PullbackStrategy(self.cfg),
            TripleRSIStrategy(self.cfg),
            BollingerBreakoutStrategy(self.cfg),
            MACDStochasticStrategy(self.cfg),
            Ema20ReversionStrategy(self.cfg),
            ConsolidationBreakoutStrategy(self.cfg),
            InverseHeadShouldersStrategy(self.cfg),
        ]

    comparable_technical_score = staticmethod(technical_score)

    def _run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        self.log.info("[1/8] Loading S&P 500 and portfolio positions")
        universe = self.universe_service.load()
        positions = self.position_manager.load_positions()
        held = set(positions["ticker"].tolist())
        sector_etfs = {
            SECTOR_ETFS[sector]
            for sector in universe["sector"].unique()
            if sector in SECTOR_ETFS
        }
        symbols = list(dict.fromkeys(
            ["SPY"] + universe["ticker"].tolist() + list(held) + sorted(sector_etfs)
        ))

        self.log.info("[2/8] Downloading daily prices | tickers=%d", len(symbols))
        history = self.market_data.download(symbols)
        self.provisional_report = self.market_data.provisional
        self.log.info("[3/8] Calculating shared indicators")
        features = self.indicator_engine.calculate_all(history)
        if "SPY" not in features or features["SPY"].empty:
            raise RuntimeError("SPY benchmark unavailable")

        spy = features["SPY"]
        self.market_asof = str(spy.index[-1].date())
        if (self.now.date() - spy.index[-1].date()).days > self.cfg.max_data_age_calendar_days:
            raise RuntimeError("SPY market data is stale")
        benchmark = spy.iloc[-1]
        self.market_risk_on = bool(
            benchmark["Close"] > benchmark["sma50"]
            and benchmark["Close"] > benchmark["sma200"]
        )
        self.log.info(
            "Market close=%s | SPY regime=%s", self.market_asof,
            "RISK_ON" if self.market_risk_on else "RISK_OFF",
        )

        all_signals, technical_records = [], []
        breakout_ready_watchlist, trend_pullback_watchlist = [], []
        consolidation_near_misses = []
        downside_rows: dict[str, dict] = {}
        bullish_watch: dict[str, set[str]] = defaultdict(set)
        rejections = Counter()
        market_date = spy.index[-1].date()
        self.log.info("[4/8] Screening %d stocks: breakouts + independent downside", len(universe))
        for i, stock in enumerate(universe.itertuples(index=False), start=1):
            x = features.get(stock.ticker)
            if x is None or x.empty or x.index[-1].date() != market_date:
                rejections["missing_or_stale_bars"] += 1
                continue
            sector_etf = SECTOR_ETFS.get(stock.sector)
            x = align_market_context(x, spy, features.get(sector_etf))
            last = x.iloc[-1]
            needed = (
                "Close", "atr14", "atr_pct", "avg_dollar_volume", "rel_volume",
                "sma20", "sma50", "sma200", "ema20", "rsi14", "macd_hist",
                "return20", "spy_return20", "close_extension_atr",
                "close_extension_ema20_pct", "close_extension_sma20_pct",
            )
            if not all(np.isfinite(last[col]) for col in needed):
                rejections["invalid_indicators"] += 1
                continue
            eligible = bool(
                last["Close"] >= self.cfg.min_price
                and last["avg_dollar_volume"] >= self.cfg.min_avg_dollar_volume
                and self.cfg.min_atr_pct <= last["atr_pct"] <= self.cfg.max_atr_pct
            )
            context = self.downside_analyzer.evaluate(stock.ticker, x)
            common_score = self.comparable_technical_score(last)
            base = {
                "ticker": stock.ticker,
                "company": stock.company,
                "sector": stock.sector,
                "cik": str(stock.cik).zfill(10),
                "asof": self.market_asof,
                "close": float(last["Close"]),
                **self.market_data.price_details.get(stock.ticker, {}),
                "avg_dollar_volume": float(last["avg_dollar_volume"]),
                "atr14": float(last["atr14"]),
                "rsi14": float(last["rsi14"]),
                "relative_strength20": float(last["return20"] - last["spy_return20"]),
                "ema20": float(last["ema20"]),
                "sma20": float(last["sma20"]),
                "close_extension_atr": float(last["close_extension_atr"]),
                "close_extension_ema20_pct": float(last["close_extension_ema20_pct"]),
                "close_extension_sma20_pct": float(last["close_extension_sma20_pct"]),
                "prior_20d_high": (
                    float(last["prior_20d_high"])
                    if np.isfinite(last["prior_20d_high"]) else None
                ),
                "technical_score": common_score,
                "eligible": eligible,
                "held": stock.ticker in held,
                **{k: v for k, v in context.items() if k != "ticker"},
            }
            technical_records.append(base)
            if not eligible:
                rejections["common_liquidity_volatility_filter"] += 1
                continue

            # Downside is evaluated on the whole liquid universe even if a
            # ticker does not generate a long entry; held names are included.
            if context["caution"]:
                downside_rows[stock.ticker] = dict(base)

            if stock.ticker in held:
                continue  # Positions are managed by HOLD/EXIT independently.

            for strategy in self.strategies:
                try:
                    strategy_frame = strategy.generate_signals(x)
                    diagnostics = strategy_frame.iloc[-1]
                    if strategy.name == ConsolidationBreakoutStrategy.name:
                        diagnostics = strategy_frame.iloc[-1]
                    signal = strategy.latest_signal(stock.ticker, x)
                except Exception as exc:
                    rejections["strategy_error"] += 1
                    self.log.debug("%s %s: %s", stock.ticker, strategy.name, exc)
                    continue
                if signal is None:
                    if (strategy.name == BreakoutReadyStrategy.name
                            and bool(diagnostics.get("setup_observed", False))):
                        breakout_ready_watchlist.append({
                            **base, "strategy": strategy.name,
                            "strategy_id": diagnostics["strategy_id"],
                            "setup_state": diagnostics["setup_state"],
                            "signal_date": self.market_asof,
                            "resistance_level": float(diagnostics["resistance_level"]),
                            "distance_to_resistance_atr": float(diagnostics["distance_to_resistance_atr"]),
                            "entry_trigger": float(diagnostics["watch_entry_trigger"]),
                            "initial_stop": float(diagnostics["watch_initial_stop"]),
                            "max_entry_price": None,
                            "selection_score": float(diagnostics["selection_score"]),
                            "watchlist_status": "INVALID_RISK_OR_ENTRY_PLAN",
                        })
                    if (strategy.name == "PULLBACK"
                            and bool(diagnostics.get("setup_observed", False))):
                        trend_pullback_watchlist.append({
                            **base, "strategy": strategy.name,
                            "strategy_id": diagnostics["strategy_id"],
                            "setup_state": "TREND_PULLBACK_OBSERVED",
                            "signal_date": self.market_asof,
                            "recovery_ready": bool(diagnostics.get("recovery_ready", False)),
                            "entry_trigger": float(diagnostics["watch_entry_trigger"]),
                            "initial_stop": float(diagnostics["watch_initial_stop"]),
                            "selection_score": float(diagnostics["selection_score"]),
                            "watchlist_status": "AWAIT_RECOVERY_TRIGGER",
                        })
                    if (
                        strategy.name == ConsolidationBreakoutStrategy.name
                        and diagnostics is not None
                        and int(diagnostics["criteria_pass_count"])
                            >= self.cfg.consolidation_near_miss_min_passes
                    ):
                        near_miss_signal = StrategySignal(
                            ticker=stock.ticker,
                            strategy=strategy.name,
                            signal_date=self.market_asof,
                            order_type="BUY_LIMIT",
                            entry_trigger=float(diagnostics["range_high"]),
                            initial_stop=float(diagnostics["range_low"]),
                            max_entry_price=float(diagnostics["range_high"]),
                            signal_score=float(diagnostics["near_miss_score"]),
                            reason="Hypothetical pullback plan for an unqualified consolidation near miss",
                        )
                        near_miss_plan = self.trade_planner.create_plan(near_miss_signal)
                        failed_rules = [
                            label for key, label in (
                                ("pass_tight_range", "range_too_wide"),
                                ("pass_declining_volume", "volume_not_contracting"),
                                ("pass_breakout_close", "close_not_above_range"),
                                ("pass_expanded_volume", "breakout_volume_below_threshold"),
                                ("pass_sector_trend", "sector_etf_below_neutral"),
                            ) if not bool(diagnostics[key])
                        ]
                        consolidation_near_misses.append({
                            **base,
                            "strategy": strategy.name,
                            "criteria_pass_count": int(diagnostics["criteria_pass_count"]),
                            "near_miss_score": round(float(diagnostics["near_miss_score"]), 2),
                            "pass_tight_range": bool(diagnostics["pass_tight_range"]),
                            "pass_declining_volume": bool(diagnostics["pass_declining_volume"]),
                            "pass_breakout_close": bool(diagnostics["pass_breakout_close"]),
                            "pass_expanded_volume": bool(diagnostics["pass_expanded_volume"]),
                            "pass_sector_trend": bool(diagnostics["pass_sector_trend"]),
                            "range_pct": round(float(diagnostics["range_pct"]), 4),
                            "relative_volume": round(float(last["rel_volume"]), 2),
                            "sector_etf": sector_etf,
                            "failed_rules": "|".join(failed_rules),
                            "plan_status": "HYPOTHETICAL_NEAR_MISS_NOT_QUALIFIED",
                            **(near_miss_plan or {
                                "entry_order_type": "BUY_LIMIT",
                                "buy_above": None,
                                "buy_below": round(float(diagnostics["range_high"]), 2),
                                "entry_trigger": round(float(diagnostics["range_high"]), 2),
                                "initial_stop": round(float(diagnostics["range_low"]), 2),
                                "target_1": None,
                                "target_2": None,
                            }),
                        })
                    continue
                signal_row = {**base, **asdict(signal)}
                quality_columns = [
                    "selection_score", "close_location", "range_atr", "gap_atr",
                    "entry_extension_atr", "entry_extension_ema20_pct",
                    "entry_extension_sma20_pct", "known_overhead_reference",
                    "upside_room_r", "upside_room_class", "volume_class",
                    "close_location_class", "gap_class", "entry_extension_class",
                ] + [column for column in strategy_frame if column.startswith("selection_")]
                for column in quality_columns:
                    if column not in strategy_frame:
                        continue
                    value = strategy_frame[column].iloc[-1]
                    signal_row[column] = (
                        value.item() if hasattr(value, "item") else value
                    )
                if signal.strategy in MAIN_STRATEGIES:
                    signal_row["entry_extension_atr"] = (
                        signal.entry_trigger - signal_row["ema20"]
                    ) / signal_row["atr14"]
                    signal_row["extension_flags"] = extension_flags(
                        signal_row, self.cfg
                    )
                else:
                    signal_row["entry_extension_atr"] = None
                    signal_row["extension_flags"] = ""
                if signal.strategy == InverseHeadShouldersStrategy.name:
                    signal_row.update({
                        key: diagnostics[key]
                        for key in InverseHeadShouldersStrategy.diagnostic_columns
                    })
                if signal.strategy == Ema20ReversionStrategy.name:
                    prior_high = last["prior_20d_high"]
                    signal_row.update({
                        "target_recent_swing_high": (
                            float(prior_high) if np.isfinite(prior_high) else None
                        ),
                        "exit_if_wrong": "Close below the daily 20 EMA for two consecutive sessions",
                        "weekly_uptrend_definition": (
                            "weekly close above rising completed 20-week SMA and weekly RSI >= 50"
                        ),
                    })
                if signal.strategy == ConsolidationBreakoutStrategy.name:
                    sessions = self.cfg.consolidation_min_sessions
                    completed_range = x.iloc[-sessions - 1:-1]
                    range_high = float(completed_range["High"].max())
                    range_low = float(completed_range["Low"].min())
                    range_height = range_high - range_low
                    target = range_high + self.cfg.consolidation_target_r_multiple * range_height
                    risk = signal.entry_trigger - signal.initial_stop
                    signal_row.update({
                        "range_high": range_high,
                        "range_low": range_low,
                        "range_pct": round(range_height / range_low, 4),
                        "measured_move_target": round(target, 2),
                        "risk_reward_to_target": round(
                            (target - signal.entry_trigger) / risk, 2
                        ),
                        "sector_etf": sector_etf,
                        "exit_if_wrong": "Close back inside the consolidation range within three trading sessions",
                    })
                all_signals.append(signal_row)
                if strategy.name == BreakoutReadyStrategy.name:
                    breakout_ready_watchlist.append({
                        **signal_row, "resistance_level": float(diagnostics["resistance_level"]),
                        "distance_to_resistance_atr": float(diagnostics["distance_to_resistance_atr"]),
                        "watchlist_status": "CONDITIONAL_ENTRY_READY",
                    })
                elif strategy.name == "PULLBACK":
                    trend_pullback_watchlist.append({
                        **signal_row, "recovery_ready": bool(diagnostics.get("recovery_ready", False)),
                        "watchlist_status": "RECOVERY_TRIGGER_READY",
                    })
                if strategy.name in ("PULLBACK", "TRIPLE_RSI"):
                    bullish_watch[stock.ticker].add(strategy.name)
                    downside_rows.setdefault(stock.ticker, dict(base))
                self.log.debug(
                    "%s %s | rubric=%d | strategy_score=%.1f | caution=%s",
                    stock.ticker, strategy.name, common_score,
                    signal.signal_score, context["downside_flags"],
                )
            if i % self.cfg.log_progress_every == 0:
                self.log.info("Scan progress | %d/%d | signals=%d | downside=%d",
                              i, len(universe), len(all_signals), len(downside_rows))

        # Bullish recovery setups belong to the separate watchlist; they are
        # NOT bearish warnings and cannot displace the main breakout entries.
        downside_watchlist = []
        breakout_by_ticker = defaultdict(set)
        for signal in all_signals:
            if signal["strategy"] in MAIN_STRATEGIES:
                breakout_by_ticker[signal["ticker"]].add(signal["strategy"])
        for ticker, row in downside_rows.items():
            recovery = bullish_watch.get(ticker, set())
            extra = [
                name for name in ("PULLBACK", "TRIPLE_RSI") if name in recovery
            ]
            row = dict(row)
            row["bullish_recovery_setups"] = "|".join(extra)
            row["watchlist_flags"] = "|".join(filter(None, [
                row["downside_flags"],
                "|".join("BULLISH_" + name + "_SETUP" for name in extra),
            ]))
            row["breakout_confirmations"] = "|".join(sorted(breakout_by_ticker[ticker]))
            if row["caution"] and extra:
                row["watchlist_category"] = "DOWNSIDE_WITH_BULLISH_RECOVERY_SETUP"
            elif row["caution"]:
                row["watchlist_category"] = "PULLBACK_OR_DOWNSIDE"
            else:
                row["watchlist_category"] = "BULLISH_RECOVERY_WATCHLIST"
            downside_watchlist.append(row)
        downside_watchlist.sort(
            key=lambda r: (int(r["caution"]), r["caution_count"],
                           r["technical_score"], r["avg_dollar_volume"]),
            reverse=True,
        )

        self.log.info(
            "Scans complete | signals=%s | downside/recovery watchlist=%d | rejected=%s",
            dict(Counter(r["strategy"] for r in all_signals)),
            len(downside_watchlist), dict(rejections),
        )

        # Every signal retains its own full risk plan in the research export.
        all_plans = []
        plans_by_signal = {}
        for raw in all_signals:
            signal = StrategySignal(**{
                key: raw[key] for key in StrategySignal.__dataclass_fields__
            })
            plan = self.trade_planner.create_plan(signal)
            if plan is not None:
                all_plans.append({**raw, **plan})
                plans_by_signal[(
                    raw["ticker"], raw["strategy"], raw["signal_date"],
                )] = plan

        inverse_head_shoulders = sorted(
            [{**plan, "status": "WATCHLIST_VERIFY_QUOTES_AND_IR"}
             for plan in all_plans
             if plan["strategy"] == InverseHeadShouldersStrategy.name],
            key=lambda row: (row["signal_score"], row["technical_score"],
                             row["avg_dollar_volume"]),
            reverse=True,
        )[:self.cfg.ihs_top_n]

        ema20_reversions = []
        for raw in all_signals:
            if raw["strategy"] != Ema20ReversionStrategy.name:
                continue
            plan = self.trade_planner.create_plan(StrategySignal(**{
                key: raw[key] for key in StrategySignal.__dataclass_fields__
            }))
            if plan is None:
                rejections["ema20_reversion_invalid_plan"] += 1
                continue
            target = raw.get("target_recent_swing_high")
            if target is None or target <= plan["entry_trigger"]:
                rejections["ema20_reversion_target_not_above_entry"] += 1
                continue
            ema20_reversions.append({
                **raw,
                **plan,
                "status": "WATCHLIST_VERIFY_QUOTES_AND_IR",
            })
        ema20_reversions.sort(
            key=lambda row: (
                row["signal_score"], row["technical_score"],
                row["avg_dollar_volume"],
            ),
            reverse=True,
        )
        ema20_reversions = ema20_reversions[:self.cfg.ema20_reversion_top_n]

        consolidation_breakouts = []
        for raw in all_signals:
            if raw["strategy"] != ConsolidationBreakoutStrategy.name:
                continue
            plan = self.trade_planner.create_plan(StrategySignal(**{
                key: raw[key] for key in StrategySignal.__dataclass_fields__
            }))
            if plan is None:
                rejections["consolidation_breakout_invalid_plan"] += 1
                continue
            consolidation_breakouts.append({
                **raw,
                **plan,
                "status": "WATCHLIST_VERIFY_QUOTES_AND_IR",
            })
        consolidation_breakouts.sort(
            key=lambda row: (
                row["signal_score"], row["technical_score"],
                row["avg_dollar_volume"],
            ),
            reverse=True,
        )
        consolidation_breakouts = consolidation_breakouts[:self.cfg.consolidation_top_n]
        consolidation_near_misses.sort(
            key=lambda row: (
                row["criteria_pass_count"], row["near_miss_score"],
                row["avg_dollar_volume"],
            ),
            reverse=True,
        )
        consolidation_near_misses = consolidation_near_misses[
            :self.cfg.consolidation_near_miss_top_n
        ]

        self.log.info("[5/8] Reading optional earnings/research")
        earnings, earnings_available = self.research_enricher.earnings()
        main_signals = [r for r in all_signals if r["strategy"] in MAIN_STRATEGIES]
        # Extended breakouts remain research-visible but are not eligible for
        # enrichment or daily-candidate selection.
        extended_breakouts = []
        for row in main_signals:
            if not extension_flags(row, self.cfg):
                continue
            plan = plans_by_signal.get((
                row["ticker"], row["strategy"], row["signal_date"],
            ))
            extended_breakouts.append({
                **row,
                **(plan or {
                    "entry_order_type": row["order_type"],
                    "buy_above": (
                        row["entry_trigger"] if row["order_type"] == "BUY_STOP" else None
                    ),
                    "buy_below": (
                        row["entry_trigger"] if row["order_type"] == "BUY_LIMIT" else None
                    ),
                    "target_1": None,
                    "target_2": None,
                }),
            })
        rejections["extended_breakout_signals"] += len(extended_breakouts)
        # Back to highest-scored breakouts, not five-strategy round robin.
        shortlist = self.candidate_selector.preselect(main_signals)
        self.log.info(
            "[6/8] Enriching breakout shortlist | raw=%d | unique preselected=%d",
            len(main_signals), len(shortlist),
        )
        enriched, shortlisted_plans = [], []
        for i, row in enumerate(shortlist, start=1):
            rich = self.research_enricher.enrich(row, earnings, earnings_available)
            enriched.append(rich)
            signal = StrategySignal(**{
                key: row[key] for key in StrategySignal.__dataclass_fields__
            })
            plan = self.trade_planner.create_plan(signal)
            if plan is not None:
                shortlisted_plans.append({**rich, **plan})
            if i % 5 == 0 or i == len(shortlist):
                self.log.info("Breakout enrichment | %d/%d", i, len(shortlist))
        self.log.info("[7/8] Reconciling paper outcomes and reviewing holdings")
        position_ledger = self.position_ledger.sync(positions, self.market_asof)
        paper_outcomes = (self.paper_ledger.load() if self.provisional_report
                          else self.paper_ledger.reconcile(features, self.market_asof))
        reviews = self.position_manager.review(
            positions, history, earnings, earnings_available,
            self.position_ledger.open_facts(position_ledger),
        )
        if not reviews.empty:
            for column in ("price_source", "price_asof", "price_status", "provisional"):
                reviews[column] = reviews["ticker"].map(
                    lambda ticker: self.market_data.price_details.get(ticker, {}).get(column)
                )
        allocation_error = None
        try:
            budget = self.trade_planner.budget_from_holdings(
                positions, reviews, history, universe, self.market_asof
            )
        except ValueError as exc:
            budget = None
            allocation_error = str(exc)
            self.errors.append(f"New allocations blocked: {exc}")
            self.log.warning("New allocations blocked: %s", exc)
        chosen, excluded = self.candidate_selector.select(
            shortlisted_plans, held, self.market_risk_on, earnings_available,
            held_sectors=budget.sectors if budget else None,
            held_companies=budget.companies if budget else None,
        )
        if budget is not None:
            chosen = self.trade_planner.allocate(chosen, budget)
        else:
            chosen = [{**row, "hypothetical_shares": row["shares"], "shares": 0,
                       "reserved_cash": 0., "planned_risk_dollars": 0.,
                       "allocation_status": "ALLOCATION_DATA_UNAVAILABLE"} for row in chosen]
        if self.provisional_report:
            for row in chosen:
                row["status"] = "INTRADAY_PROVISIONAL_VERIFY_AT_CLOSE"
        else:
            paper_outcomes = self.paper_ledger.register(chosen)
        candidate_analysis = analyse_candidates(chosen)
        for row in chosen:
            self.log.info(
                "Candidate %s | %s | score=%s | caution=%s | entry=%.2f | status=%s",
                row["ticker"], row["strategy"], row["research_score"],
                row["downside_flags"] or "NONE", row["entry_trigger"], row["status"],
            )

        metadata = {
            "experiment_manifest": manifest_for(self.strategies, self.cfg),
            "allocation_error": allocation_error,
            "unreserved_cash": budget.cash if budget else None,
            "remaining_planned_risk": budget.risk_available if budget else None,
            "funded_candidates": sum(row["shares"] > 0 for row in chosen),
            "strategy_version": "3.2_confirmed_breakout_with_extension_filter",
            "main_candidate_strategies": ["BREAKOUT", "BOLLINGER_BREAKOUT"],
            "other_strategies_research_only": [
                "PULLBACK", "TRIPLE_RSI", "MACD_STOCHASTIC", "EMA20_REVERSION",
                "CONSOLIDATION_BREAKOUT",
                "INVERSE_HEAD_SHOULDERS",
            ],
            "market_data_asof": self.market_asof,
            "price_mode": self.cfg.price_mode,
            "provisional_report": self.provisional_report,
            "price_details": self.market_data.price_details,
            "paper_updates_deferred": self.provisional_report,
            "run_time_et": self.now.isoformat(),
            "market_risk_on": self.market_risk_on,
            "universe_cached": self.universe_cached,
            "universe_snapshot_date": self.universe_snapshot_date,
            "universe_symbols": len(universe),
            "series_loaded": len(history),
            "all_strategy_signals": len(all_signals),
            "main_breakout_signals": len(main_signals),
            "extended_breakout_signals": len(extended_breakouts),
            "extended_breakout_tickers": len({
                row["ticker"] for row in extended_breakouts
            }),
            "breakout_ready_watchlist_count": len(breakout_ready_watchlist),
            "trend_pullback_watchlist_count": len(trend_pullback_watchlist),
            "ema20_reversion_top10_count": len(ema20_reversions),
            "consolidation_breakout_top10_count": len(consolidation_breakouts),
            "inverse_head_shoulders_top10_count": len(inverse_head_shoulders),
            "consolidation_breakout_near_miss_count": len(consolidation_near_misses),
            "candidate_count": len(chosen),
            "candidate_cautions": sum(bool(r.get("caution")) for r in chosen),
            "downside_watchlist_count": len(downside_watchlist),
            "earnings_calendar_available": earnings_available,
            "position_csv_columns": ["ticker", "entry_price", "shares"],
            "fill_import_columns": [
                "ticker", "entry_date", "entry_price", "shares", "initial_stop",
                "target_1", "target_2", "strategy_id", "exit_policy", "entry_commission",
            ],
            "paper_ledger_rows": len(paper_outcomes),
            "common_rejections": dict(rejections),
            "candidate_exclusions": excluded,
            "warnings": self.errors,
            "config": {
                k: v for k, v in asdict(self.cfg).items()
                if k != "finnhub_api_key"
            },
        }
        self.log.info("[8/8] Saving candidate, downside and portfolio reports")
        folder = self.report_writer.save(
            self.now.date(), all_signals, all_plans, enriched, chosen,
            reviews, pd.DataFrame(technical_records), metadata,
            pullback_downside=downside_watchlist,
            extended_breakouts=extended_breakouts,
            breakout_ready=breakout_ready_watchlist,
            trend_pullbacks=trend_pullback_watchlist,
            ema20_reversions=ema20_reversions,
            consolidation_breakouts=consolidation_breakouts,
            consolidation_near_misses=consolidation_near_misses,
            paper_outcomes=paper_outcomes,
            position_ledger=position_ledger,
            candidate_analysis=candidate_analysis,
            inverse_head_shoulders=inverse_head_shoulders,
        )
        candidates = pd.DataFrame(chosen)
        print(f"\nMarket data as of: {self.market_asof}")
        print(
            f"Breakout candidates: {len(chosen)} | "
            f"Extended breakouts: {len(extended_breakouts)} | "
            f"20-EMA reversion watchlist: {len(ema20_reversions)} | "
            f"Consolidation breakout watchlist: {len(consolidation_breakouts)} | "
            f"Inverse head-and-shoulders watchlist: {len(inverse_head_shoulders)} | "
            f"Downside/recovery watchlist: {len(downside_watchlist)}"
        )
        columns = ["ticker", "strategy", "technical_score", "research_score",
                   "downside_flags", "entry_order_type", "entry_trigger", "initial_stop",
                   "target_1_1p5R", "target_2_2p5R", "shares", "status"]
        print("\nBreakout-first shortlist:\n", candidates[columns].to_string(index=False)
              if not candidates.empty else "No qualifying breakout candidates")
        print("\nPositions review:\n", reviews.to_string(index=False)
              if not reviews.empty else "No positions supplied")
        print(f"\nReports: {folder}")
        return candidates, reviews


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="S&P 500 swing research scanner")
    parser.add_argument("--price-mode", choices=("latest", "close"), default="latest")
    SP500SwingScanner(ScannerConfig(price_mode=parser.parse_args().price_mode)).run()
