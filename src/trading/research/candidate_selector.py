"""Breakout-first candidate ranking with independent downside caution flags.

Main daily candidates: BREAKOUT or BOLLINGER_BREAKOUT only. Other strategies
can provide confirmation or appear in the separate pullback/downside watchlist.
A score is a screening score, never a probability or verified return forecast.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math


MAIN_STRATEGIES = frozenset({"BREAKOUT", "BOLLINGER_BREAKOUT"})


def extension_flags(row: dict, cfg) -> str:
    """Return explicit extension flags for a planned breakout entry.

    Missing or non-finite inputs are conservatively excluded from the candidate
    list, while remaining visible in the extended-breakouts report.
    """
    required = ("close", "ema20", "sma20", "atr14")
    # Preserve selector compatibility for callers that only provide scores.
    if not any(key in row for key in required):
        return ""
    if any(key not in row for key in required):
        return "EXTENSION_DATA_UNAVAILABLE"
    try:
        close, ema, sma, atr = (float(row[key]) for key in required)
        # The capped price is what determines whether a next-session order is
        # chaseable. Existing callers without it retain entry-trigger behavior.
        entry = float(row.get("max_entry_price", row.get("entry_trigger")))
    except (TypeError, ValueError, OverflowError):
        return "EXTENSION_DATA_UNAVAILABLE"
    if not all(math.isfinite(value) for value in (close, ema, sma, atr, entry)):
        return "EXTENSION_DATA_UNAVAILABLE"
    if min(close, ema, sma, atr, entry) <= 0:
        return "EXTENSION_DATA_UNAVAILABLE"

    flags = []
    if (close - ema) / atr > cfg.max_close_extension_atr:
        flags.append("CLOSE_EMA20_ATR_EXTENSION")
    if (entry - ema) / atr > cfg.max_entry_extension_atr:
        flags.append("ENTRY_EMA20_ATR_EXTENSION")
    if close / ema - 1 > cfg.max_close_extension_ema20_pct:
        flags.append("CLOSE_EMA20_PCT_EXTENSION")
    if close / sma - 1 > cfg.max_close_extension_sma20_pct:
        flags.append("CLOSE_SMA20_PCT_EXTENSION")
    return "|".join(flags)


class CandidateSelector:
    def __init__(self, cfg, logger=None):
        self.cfg, self.log = cfg, logger

    @staticmethod
    def _rank_key(row: dict) -> tuple:
        # Ordinal setup ordering. It is deliberately not a return probability.
        return (
            float(row.get("selection_score", row.get("technical_score", 0)) or 0),
            float(row.get("research_score", row.get("technical_score", 0)) or 0),
            float(row.get("technical_score", 0) or 0),
            float(row.get("signal_score", 0) or 0),
            float(row.get("avg_dollar_volume", 0) or 0),
        )

    def ordered(self, rows):
        # Alphabetical tie-breaks make results independent of input/dict order.
        return sorted(sorted(rows, key=lambda r: (r["ticker"], r["strategy"])),
                      key=self._rank_key, reverse=True)

    def rank_breakouts(self, rows: list[dict]) -> list[dict]:
        """Rank non-extended breakouts while retaining confluence labels."""
        relevant = [
            r for r in rows
            if r.get("strategy") in MAIN_STRATEGIES
            and not extension_flags(r, self.cfg)
        ]
        confirmations = defaultdict(set)
        for item in relevant:
            confirmations[item["ticker"]].add(item["strategy"])
        # If one ticker generates two signals, retain a single proposal.
        # The other strategy is visible in breakout_confirmations/all_setups.
        ordered = sorted(
            sorted(relevant, key=lambda r: (r["ticker"], r["strategy"])),
            key=lambda r: (
                *self._rank_key(r),
                1 if r["strategy"] == "BREAKOUT" else 0,
            ),
            reverse=True,
        )
        selected, seen_tickers, seen_companies = [], set(), set()
        for item in ordered:
            if item["ticker"] in seen_tickers or item["cik"] in seen_companies:
                continue
            row = dict(item)
            row["breakout_confirmations"] = "|".join(
                name for name in ("BREAKOUT", "BOLLINGER_BREAKOUT")
                if name in confirmations[item["ticker"]]
            )
            selected.append(row)
            seen_tickers.add(item["ticker"])
            seen_companies.add(item["cik"])
        return selected

    def preselect(self, rows: list[dict]) -> list[dict]:
        """Keep broader sector representation before optional API enrichment."""
        ordered = self.rank_breakouts(rows)
        shortlisted = []
        sector_counts = Counter()
        sector_limit = max(5, self.cfg.max_per_sector * 3)
        for row in ordered:
            if sector_counts[row["sector"]] >= sector_limit:
                continue
            shortlisted.append(row)
            sector_counts[row["sector"]] += 1
            if len(shortlisted) == self.cfg.preselect_n:
                break
        return shortlisted

    def preselect_strategy(self, rows: list[dict], strategies: set[str], *,
                           reject_extensions: bool) -> list[dict]:
        """Rank one experiment without comparing unlike strategy score scales."""
        relevant = [row for row in rows if row.get("strategy") in strategies]
        if reject_extensions:
            relevant = [row for row in relevant if not extension_flags(row, self.cfg)]
        shortlisted, sector_counts, companies = [], Counter(), set()
        for row in self.ordered(relevant):
            company = str(row["cik"]).zfill(10)
            if company in companies or sector_counts[row["sector"]] >= max(5, self.cfg.max_per_sector * 3):
                continue
            shortlisted.append(row)
            sector_counts[row["sector"]] += 1
            companies.add(company)
            if len(shortlisted) >= self.cfg.preselect_n:
                break
        return shortlisted

    def select(self, enriched: list[dict], held: set[str],
               risk_on: bool, earnings_available: bool, *,
               held_sectors=None, held_companies=None,
               allowed_strategies=MAIN_STRATEGIES,
               reject_extensions=True) -> tuple[list[dict], dict]:
        chosen, seen_ticker, seen_company = [], set(), set(held_companies or ())
        sector_counts = Counter(held_sectors or {})
        rejected = Counter()
        for row in self.ordered(enriched):
            if len(chosen) >= self.cfg.top_n:
                break
            ticker, sector, company_id = row["ticker"], row["sector"], str(row["cik"]).zfill(10)
            if row.get("strategy") not in allowed_strategies:
                rejected["non_breakout_strategy"] += 1
                continue
            if reject_extensions and extension_flags(row, self.cfg):
                rejected["extended_or_invalid_extension"] += 1
                continue
            if ticker in held:
                rejected["already_held"] += 1
                continue
            if ticker in seen_ticker or company_id in seen_company:
                rejected["duplicate_ticker_or_company"] += 1
                continue
            if sector_counts[sector] >= self.cfg.max_per_sector:
                rejected["sector_limit"] += 1
                continue
            if row.get("earnings_check") == "UPCOMING_WITHIN_7D":
                rejected["earnings_blackout"] += 1
                continue

            caution = bool(row.get("caution"))
            verified = bool(row.get("earnings_verified", earnings_available))
            if not risk_on:
                status = "MARKET_RISK_OFF_NO_NEW_LONG_ENTRY"
            elif caution and self.cfg.require_verified_earnings_for_actionable and not verified:
                status = "WATCHLIST_CAUTION_EARNINGS_UNVERIFIED"
            elif caution:
                status = "CAUTION_PULLBACK_OR_RSI_DOWNSIDE"
            elif self.cfg.require_verified_earnings_for_actionable and not verified:
                status = "WATCHLIST_EARNINGS_UNVERIFIED"
            else:
                status = "ENTRY_CANDIDATE_VERIFY_QUOTES_AND_IR"

            chosen.append({**row, "status": status})
            seen_ticker.add(ticker)
            seen_company.add(company_id)
            sector_counts[sector] += 1
        if self.log:
            self.log.info(
                "Breakout-first selection | chosen=%d | cautions=%d | exclusions=%s",
                len(chosen), sum(bool(row.get("caution")) for row in chosen), dict(rejected),
            )
        return chosen, dict(rejected)
