from __future__ import annotations

import pandas as pd

from trading.research.daily_brief import BriefPlan, load_brief_sections, plan_lines, render_daily_brief


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_daily_brief_keeps_unfunded_daily_candidates_and_renders(tmp_path):
    report = tmp_path / "2026-09-27"
    _write_csv(report / "candidates" / "daily_candidates.csv", [
        {"ticker": "TXN", "shares": 26, "entry_trigger": 279.52, "max_entry_price": 281.61,
         "initial_stop": 262.86, "target_1": 304.51, "target_2": 321.17},
        {"ticker": "DAL", "shares": 0, "entry_trigger": 85.71, "max_entry_price": 86.31,
         "initial_stop": 80.90, "target_1": 92.92, "target_2": 97.73},
    ])
    empty_consolidation = report / "watchlists" / "consolidation_breakout_top10.csv"
    empty_consolidation.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=[
        "ticker", "shares", "entry_trigger", "initial_stop", "measured_move_target"
    ]).to_csv(empty_consolidation, index=False)
    _write_csv(report / "watchlists" / "ema20_reversion_top10.csv", [
        {"ticker": "BBY", "shares": 134, "entry_trigger": 91.52, "max_entry_price": 92.31,
         "initial_stop": 88.63, "target_1": 95.85, "target_2": 98.75},
    ])

    sections = load_brief_sections(report)
    assert [plan.ticker for plan in sections["Daily Candidates"]] == ["TXN", "DAL"]
    assert sections["Daily Candidates"][1].shares is None
    assert plan_lines(sections["Daily Candidates"][1])[0] == "DAL (not allocated):"
    assert sections["Breakout"] == []
    assert plan_lines(sections["Daily Candidates"][0]) == (
        "TXN (26):",
        "IN: 279.52 - 281.61, tgt1: 304.51, tgt2: 321.17",
        "OUT: 262.86",
    )
    output = render_daily_brief(report)
    assert output.exists() and output.stat().st_size > 1_000


def test_daily_brief_shows_provisional_candidate_without_allocating_hypothetical_shares(tmp_path):
    report = tmp_path / "2026-10-01"
    _write_csv(report / "candidates" / "daily_candidates.csv", [
        {"ticker": "GEV", "shares": 0, "hypothetical_shares": 6,
         "status": "INTRADAY_PROVISIONAL_VERIFY_AT_CLOSE",
         "allocation_status": "WATCHLIST_NOT_ALLOCATED", "entry_trigger": 1003.14,
         "max_entry_price": 1005., "initial_stop": 938.48,
         "target_1": 1100.13, "target_2": 1164.79},
        {"ticker": "TXN", "shares": 26, "entry_trigger": 279.52,
         "initial_stop": 262.86, "status": "ENTRY_CANDIDATE_VERIFY_QUOTES_AND_IR"},
    ])
    for filename in ("consolidation_breakout_top10.csv", "ema20_reversion_top10.csv"):
        path = report / "watchlists" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=["ticker", "shares", "entry_trigger", "initial_stop"]).to_csv(path, index=False)
    plans = load_brief_sections(report)["Daily Candidates"]
    assert [plan.ticker for plan in plans] == ["GEV", "TXN"]
    assert plans[0].shares is None
    assert plan_lines(plans[0])[0] == "GEV (provisional; not allocated):"
    assert plan_lines(plans[1])[0] == "TXN (26):"


def test_plan_lines_supports_unfunded_breakout_without_target_two():
    assert plan_lines(BriefPlan("TEST", None, 10., 10., 9., 12., None)) == (
        "TEST:", "IN: 10.00 - 10.00, tgt1: 12.00", "OUT: 9.00"
    )
