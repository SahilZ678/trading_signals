"""Auditable candidate explanations built from structured scanner fields.

This is intentionally deterministic. It creates an AI-ready evidence packet
without allowing an LLM narrative to alter ranking, sizing, or order state.
"""
from __future__ import annotations

import math
import json
from pathlib import Path

import pandas as pd

from trading.research.news_context import analyse_news


def _number(row: dict, key: str) -> float | None:
    try:
        value = float(row.get(key))
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def analyse_candidate(row: dict) -> dict:
    favorable, cautions, invalidations = [], [], []
    news = analyse_news(row)
    if news["news_status"] == "DATA_UNAVAILABLE":
        cautions.append("News unavailable; headline risk unassessed")
    if row.get("breakout_confirmations"):
        favorable.append(f"Confirmation: {row['breakout_confirmations']}")
    if row.get("close_location_class") == "STRONG":
        favorable.append("Closed near the high of its signal day")
    if row.get("volume_class") == "STRONG":
        favorable.append("Relative volume expanded")
    elif row.get("volume_class") == "WEAK":
        cautions.append("Relative volume was weak")
    if row.get("upside_room_class") == "ADEQUATE":
        favorable.append(f"Known overhead reference leaves {_number(row, 'upside_room_r') or 0:.2f}R of room")
    elif row.get("upside_room_class") in {"INSUFFICIENT", "UNKNOWN"}:
        cautions.append(f"Upside room is {str(row.get('upside_room_class')).lower()}")
    if row.get("entry_extension_class") in {"CAUTION", "ELEVATED"}:
        cautions.append(f"Entry extension is {str(row.get('entry_extension_class')).lower()}")
    if row.get("earnings_check") != "CLEAR_VERIFIED":
        cautions.append(f"Earnings status: {row.get('earnings_check', 'unknown')}")
    if row.get("caution"):
        cautions.append(str(row.get("downside_flags") or "Downside context flag"))
    invalidations.extend([
        f"Do not enter above {(_number(row, 'max_entry_price') or 0):.2f}",
        f"Initial risk invalidates at {(_number(row, 'initial_stop') or 0):.2f}",
    ])
    return {
        **news,
        "ticker": row.get("ticker"), "strategy_id": row.get("strategy_id"),
        "setup_state": row.get("setup_state"), "status": row.get("status"),
        "favorable_evidence": " | ".join(favorable) or "No additional favorable quality flag",
        "cautions": " | ".join(cautions) or "None recorded",
        "entry_condition": f"Trigger {(_number(row, 'entry_trigger') or 0):.2f}; cap {(_number(row, 'max_entry_price') or 0):.2f}",
        "invalidation": " | ".join(invalidations),
        "llm_policy": "Explanation only. Any LLM summary cannot change probability, rank, size, or order status.",
    }


def analyse_candidates(candidates: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([analyse_candidate(row) for row in candidates])


def write_news_report(candidates: list[dict], path: Path) -> None:
    """Readable companion to the CSV evidence packet."""
    lines = ["# Daily candidate news", "",
             "Headline topic analysis for review; does not change ranking, sizing or orders.", ""]
    for candidate in candidates:
        news = analyse_news(candidate)
        lines.extend([f"## {candidate['ticker']}", "",
                      f"Status: {news['news_status']} | Source: {news['news_source']} | As of: {news['news_asof']}", "",
                      news["news_analysis"], ""])
        articles = json.loads(news["news_articles"])
        for article in articles:
            headline = article["headline"].replace("\n", " ")
            url = article.get("url", "")
            title = f"[{headline}](<{url}>)" if url.startswith(("https://", "http://")) else headline
            lines.extend([f"- {title} — {article.get('publisher', '')}, {article['published_at']}"])
            if article.get("summary"):
                lines.append(f"  {article['summary'].replace(chr(10), ' ')}")
        lines.append("")
    if not candidates:
        lines.append("No daily candidates in this report.")
    path.write_text("\n".join(lines), encoding="utf-8")
