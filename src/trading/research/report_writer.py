"""All signal/report exports. No source positions file is overwritten."""
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import pandas as pd

from trading.research.daily_brief import render_daily_brief
from trading.research.candidate_analysis import write_news_report


class ReportWriter:
    def __init__(self, cfg, logger=None):
        self.cfg, self.log = cfg, logger

    def save(self, date, all_signals: list[dict], all_plans: list[dict],
             enriched: list[dict], candidates: list[dict],
             positions_review: pd.DataFrame, technical: pd.DataFrame,
             metadata: dict, pullback_downside: list[dict] | None = None,
             extended_breakouts: list[dict] | None = None,
             breakout_ready: list[dict] | None = None,
             trend_pullbacks: list[dict] | None = None,
             ema20_reversions: list[dict] | None = None,
             consolidation_breakouts: list[dict] | None = None,
             consolidation_near_misses: list[dict] | None = None,
             paper_outcomes: pd.DataFrame | None = None,
             position_ledger: pd.DataFrame | None = None,
             candidate_analysis: pd.DataFrame | None = None,
             inverse_head_shoulders: list[dict] | None = None) -> Path:
        folder = Path(self.cfg.report_root) / str(date)
        folder.mkdir(parents=True, exist_ok=True)
        frames = {
            Path("research/all_strategy_signals.csv"): pd.DataFrame(all_signals),
            Path("research/all_setups.csv"): pd.DataFrame(all_plans),
            Path("research/full_technical_screen.csv"): technical,
            Path("candidates/enriched_shortlist.csv"): pd.DataFrame(enriched),
            Path("candidates/daily_candidates.csv"): pd.DataFrame(candidates),
            Path("candidates/structured_analysis.csv"): candidate_analysis if candidate_analysis is not None else pd.DataFrame(),
            Path("portfolio/hold_exit_review.csv"): positions_review,
            Path("portfolio/paper_outcomes.csv"): paper_outcomes if paper_outcomes is not None else pd.DataFrame(),
            Path("portfolio/position_ledger.csv"): position_ledger if position_ledger is not None else pd.DataFrame(),
            Path("watchlists/pullback_downside_watchlist.csv"): pd.DataFrame(pullback_downside or []),
            Path("watchlists/extended_breakouts_watchlist.csv"): pd.DataFrame(extended_breakouts or []),
            Path("watchlists/breakout_ready_watchlist.csv"): pd.DataFrame(breakout_ready or []),
            Path("watchlists/trend_pullback_watchlist.csv"): pd.DataFrame(trend_pullbacks or []),
            Path("watchlists/ema20_reversion_top10.csv"): pd.DataFrame(ema20_reversions or []),
            Path("watchlists/consolidation_breakout_top10.csv"): pd.DataFrame(consolidation_breakouts or []),
            Path("watchlists/inverse_head_shoulders_top10.csv"): pd.DataFrame(inverse_head_shoulders or []),
            Path("watchlists/consolidation_breakout_near_misses.csv"): pd.DataFrame(consolidation_near_misses or []),
        }
        # Keep every report machine-readable even when no rows qualify.
        empty_headers = {
            "daily_candidates.csv": [
                "ticker", "strategy", "signal_date", "technical_score",
                "research_score", "entry_trigger", "max_entry_price",
                "initial_stop", "extension_flags", "status",
            ],
            "extended_breakouts_watchlist.csv": [
                "ticker", "strategy", "signal_date", "close", "buy_above",
                "buy_below", "entry_trigger", "target_1", "target_2",
                "initial_stop", "extension_flags",
            ],
            "breakout_ready_watchlist.csv": [
                "ticker", "strategy_id", "setup_state", "signal_date", "close",
                "resistance_level", "distance_to_resistance_atr", "entry_trigger",
                "max_entry_price", "initial_stop", "selection_score",
            ],
            "trend_pullback_watchlist.csv": [
                "ticker", "strategy_id", "setup_state", "signal_date", "close",
                "ema20", "recovery_ready", "entry_trigger", "initial_stop",
                "selection_score",
            ],
            "ema20_reversion_top10.csv": [
                "ticker", "strategy", "signal_date", "signal_score", "close",
                "entry_trigger", "initial_stop", "target_recent_swing_high",
                "shares", "exit_if_wrong",
            ],
            "inverse_head_shoulders_top10.csv": [
                "ticker", "strategy", "strategy_id", "signal_date", "signal_score",
                "entry_trigger", "max_entry_price", "initial_stop", "target_1", "target_2",
                "left_shoulder_date", "head_date", "right_shoulder_date",
                "neckline_at_breakout", "neckline_at_head", "breakout_volume_multiple",
                "shares", "status",
            ],
            "consolidation_breakout_top10.csv": [
                "ticker", "strategy", "signal_date", "signal_score", "close",
                "entry_trigger", "initial_stop", "range_low", "range_high",
                "range_pct", "measured_move_target", "risk_reward_to_target",
                "shares", "exit_if_wrong",
            ],
            "consolidation_breakout_near_misses.csv": [
                "ticker", "sector", "criteria_pass_count", "near_miss_score",
                "pass_tight_range", "pass_declining_volume", "pass_breakout_close",
                "pass_expanded_volume", "pass_sector_trend", "range_pct",
                "relative_volume", "sector_etf", "close", "failed_rules",
                "plan_status", "buy_above", "buy_below", "entry_trigger",
                "target_1", "target_2", "initial_stop",
            ],
            "enriched_shortlist.csv": ["ticker", "strategy", "signal_date"],
            "all_strategy_signals.csv": ["ticker", "strategy", "signal_date"],
            "all_setups.csv": ["ticker", "strategy", "entry_trigger"],
            "pullback_downside_watchlist.csv": ["ticker", "watchlist_flags"],
        }
        for relative_path, frame in frames.items():
            filename = relative_path.name
            if frame.empty and len(frame.columns) == 0 and filename in empty_headers:
                frame = pd.DataFrame(columns=empty_headers[filename])
            output_path = folder / relative_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(output_path, index=False)
        write_news_report(candidates, folder / "candidates" / "news_analysis.md")
        metadata_path = folder / "metadata" / "run_metadata.json"
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, default=str), encoding="utf-8"
        )
        brief_path = render_daily_brief(folder)
        if self.log:
            self.log.info(
                "Saved %d reports and daily brief | folder=%s | brief=%s",
                len(frames) + 1, folder, brief_path,
            )
        return folder
