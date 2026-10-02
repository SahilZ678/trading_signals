"""Render one concise Matplotlib brief from a completed scanner report.

Usage:
    PYTHONPATH=src python -m trading.research.daily_brief \
        data/reports/sp500_swing/2026-09-27

The renderer is presentation-only. It reads the scanner's CSV outputs and
does not alter orders, holdings, or portfolio state.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import math
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd


@dataclass(frozen=True)
class BriefPlan:
    ticker: str
    shares: int | None
    entry: float
    max_entry: float
    stop: float
    target_1: float | None
    target_2: float | None
    qualifier: str = ""


def _number(row: pd.Series, column: str, default: float | None = None) -> float | None:
    value = pd.to_numeric(row.get(column), errors="coerce")
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else default


def _plans(frame: pd.DataFrame, *, daily_candidates: bool = False, consolidation: bool = False,
           qualifier: str = "") -> list[BriefPlan]:
    plans = []
    for _, row in frame.iterrows():
        shares = _number(row, "shares", 0)
        entry = _number(row, "entry_trigger")
        stop = _number(row, "initial_stop")
        if entry is None or stop is None:
            continue
        target_1 = _number(row, "measured_move_target" if consolidation else "target_1")
        target_2 = None if consolidation else _number(row, "target_2")
        row_qualifier = qualifier
        if daily_candidates:
            labels = []
            if ("PROVISIONAL" in str(row.get("status", ""))
                    or str(row.get("provisional", "")).lower() == "true"):
                labels.append("provisional")
            if shares <= 0:
                labels.append("not allocated")
            row_qualifier = "; ".join(labels)
        plans.append(BriefPlan(
            ticker=str(row["ticker"]),
            shares=int(shares) if shares and shares > 0 else None,
            entry=entry,
            max_entry=_number(row, "max_entry_price", entry) or entry,
            stop=stop,
            target_1=target_1,
            target_2=target_2,
            qualifier=row_qualifier,
        ))
    return plans


def load_brief_sections(report_folder: str | Path) -> dict[str, list[BriefPlan]]:
    """Show every daily plan, labeling candidates without an allocation."""
    report_folder = Path(report_folder)
    daily = pd.read_csv(report_folder / "candidates" / "daily_candidates.csv")
    consolidation = pd.read_csv(
        report_folder / "watchlists" / "consolidation_breakout_top10.csv"
    )
    ema20 = pd.read_csv(report_folder / "watchlists" / "ema20_reversion_top10.csv")
    return {
        "Daily Candidates": _plans(daily, daily_candidates=True),
        "Breakout": _plans(consolidation, consolidation=True),
        "EMA20 Reversion": _plans(ema20, qualifier="hypothetical"),
    }


def _price(value: float | None) -> str:
    return "—" if value is None else f"{value:,.2f}"


def plan_lines(plan: BriefPlan) -> tuple[str, str, str]:
    """Return the text layout used for every plan card."""
    details = " ".join(filter(None, [
        f"{plan.shares:,}" if plan.shares else "", plan.qualifier,
    ]))
    suffix = f" ({details})" if details else ""
    title = f"{plan.ticker}{suffix}:"
    targets = f"tgt1: {_price(plan.target_1)}"
    if plan.target_2 is not None:
        targets += f", tgt2: {_price(plan.target_2)}"
    return (
        title,
        f"IN: {_price(plan.entry)} - {_price(plan.max_entry)}, {targets}",
        f"OUT: {_price(plan.stop)}",
    )


def _draw_card(fig, x: float, y: float, width: float, height: float,
               plan: BriefPlan) -> None:
    fig.patches.append(FancyBboxPatch(
        (x, y - height), width, height,
        boxstyle="round,pad=0.008,rounding_size=0.010",
        linewidth=0.8, edgecolor="#AAB8C6", facecolor="#FFFFFF",
        transform=fig.transFigure,
    ))
    title, entry, stop = plan_lines(plan)
    fig.text(x + .016, y - height * .17, title, fontsize=11, fontweight="bold",
             color="#17365D", va="top")
    fig.text(x + .030, y - height * .48, entry, fontsize=9.5, color="#263545", va="top")
    fig.text(x + .030, y - height * .78, stop, fontsize=9.5, fontweight="bold",
             color="#A23B24", va="top")


def _draw_section(fig, title: str, plans: list[BriefPlan], y: float,
                  scale: float, columns: int = 1) -> float:
    fig.text(.055, y, title, fontsize=13, fontweight="bold", color="#17365D", va="top")
    y -= .35 * scale
    if not plans:
        fig.text(.075, y, "No qualifying setups in this report.", fontsize=9.5,
                 color="#667085", style="italic", va="top")
        return y - .55 * scale
    card_height, gap = 1.30 * scale, .15 * scale
    rows = math.ceil(len(plans) / columns)
    card_width = (.89 - (columns - 1) * .018) / columns
    for idx, plan in enumerate(plans):
        row, col = divmod(idx, columns)
        x = .055 + col * (card_width + .018)
        card_y = y - row * (card_height + gap)
        _draw_card(fig, x, card_y, card_width, card_height, plan)
    return y - rows * (card_height + gap) - .35 * scale


def _section_units(plans: list[BriefPlan], columns: int) -> float:
    """Vertical layout units before scaling into the figure's content area."""
    if not plans:
        return .90
    rows = math.ceil(len(plans) / columns)
    return .35 + rows * 1.30 + max(rows - 1, 0) * .15 + .35


def render_daily_brief(report_folder: str | Path, output_path: str | Path | None = None) -> Path:
    """Render a PNG brief and return its path."""
    report_folder = Path(report_folder)
    output_path = Path(output_path or report_folder / "swing_daily_brief.png")
    sections = load_brief_sections(report_folder)
    total_units = (
        _section_units(sections["Daily Candidates"], 1)
        + _section_units(sections["Breakout"], 1)
        + _section_units(sections["EMA20 Reversion"], 2)
    )
    scale = .83 / total_units
    figure_height = max(8.0, 2.0 + total_units * .85)
    fig = plt.figure(figsize=(12, figure_height), facecolor="#F6F8FB")
    fig.text(.055, .965, "Swing Trading Daily Brief", fontsize=18, fontweight="bold",
             color="#17365D", va="top")
    metadata_path = report_folder / "metadata" / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    label = "PROVISIONAL intraday" if metadata.get("provisional_report") else "Daily prices"
    spy_details = metadata.get("price_details", {}).get("SPY", {})
    asof = spy_details.get("price_asof", metadata.get("market_data_asof", report_folder.name))
    fig.text(.055, .935, f"{label} | SPY as of: {asof} | Source report: {report_folder.name}", fontsize=9.5,
             color="#667085", va="top")
    fig.text(.055, .910,
             "Conditional research plans. Confirm current quotes and issuer event dates before execution.",
             fontsize=9, color="#667085", style="italic", va="top")
    y = .870
    y = _draw_section(fig, "Daily Candidates", sections["Daily Candidates"], y, scale)
    y = _draw_section(fig, "Breakout", sections["Breakout"], y, scale)
    _draw_section(fig, "EMA20 Reversion", sections["EMA20 Reversion"], y, scale, columns=2)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a daily swing-trading brief PNG")
    parser.add_argument("report_folder", type=Path, help="dated scanner report folder")
    parser.add_argument("--output", type=Path, help="PNG output path")
    args = parser.parse_args()
    print(render_daily_brief(args.report_folder, args.output))


if __name__ == "__main__":
    main()
