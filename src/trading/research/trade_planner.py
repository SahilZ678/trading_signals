"""Convert a setup into explicitly hypothetical price/risk/size levels."""
from dataclasses import asdict
import math
from trading.strategies.base import StrategySignal
from trading.risk import PortfolioBudget, long_order_size


class TradePlanner:
    def __init__(self, cfg):
        self.cfg = cfg

    def create_plan(self, signal: StrategySignal, equity=None) -> dict | None:
        if signal.order_type not in ("BUY_STOP", "BUY_LIMIT"):
            raise ValueError(f"Unsupported order type: {signal.order_type}")
        if not all(math.isfinite(v) for v in (
                signal.entry_trigger, signal.initial_stop, signal.max_entry_price)):
            return None
        entry, stop = round(signal.entry_trigger, 2), round(signal.initial_stop, 2)
        cap = round(signal.max_entry_price, 2)
        risk = entry - stop
        if (not math.isfinite(risk) or risk <= 0 or stop <= 0
                or entry <= 0 or cap < entry):
            return None
        sizing_price = entry if signal.order_type == "BUY_LIMIT" else cap
        equity = self.cfg.account_equity if equity is None else equity
        shares = long_order_size(
            equity=equity, cash=equity,
            risk_available=equity * self.cfg.max_portfolio_risk,
            price=sizing_price, stop=stop, risk_fraction=self.cfg.risk_per_trade,
            allocation_fraction=self.cfg.max_allocation,
            commission=self.cfg.commission_per_order, slippage=self.cfg.slippage_fraction,
        )
        if shares <= 0:
            return None
        base = asdict(signal)
        base.update({
            "setup_type": signal.strategy,
            "entry_order_type": signal.order_type,
            "buy_above": round(entry, 2) if signal.order_type == "BUY_STOP" else None,
            "buy_limit": round(entry, 2) if signal.order_type == "BUY_LIMIT" else None,
            "buy_below": round(entry, 2) if signal.order_type == "BUY_LIMIT" else None,
            "entry_trigger": round(entry, 2),
            "max_entry_price": cap,
            "initial_stop": round(stop, 2),
            "exit_policy": signal.exit_policy,
            "target_1_r": signal.target_1_r,
            "target_2_r": signal.target_2_r,
            "target_1_1p5R": round(entry + signal.target_1_r * risk, 2),
            "target_2_2p5R": round(entry + signal.target_2_r * risk, 2),
            "target_1": round(entry + signal.target_1_r * risk, 2),
            "target_2": round(entry + signal.target_2_r * risk, 2),
            "shares": shares,
            "sizing_price": sizing_price,
            "planned_risk_dollars": round(
                shares * (sizing_price - stop * (1 - self.cfg.slippage_fraction))
                + 2 * self.cfg.commission_per_order, 2),
            "allocation_status": "RESEARCH_ONLY_NOT_RESERVED",
            "max_holding_sessions": self.cfg.max_holding_sessions,
        })
        return base

    def allocate(self, candidates: list[dict], budget: PortfolioBudget) -> list[dict]:
        """Only actionable candidates reserve cash; watchlists remain unallocated."""
        allocated = []
        for candidate in candidates:
            row = dict(candidate)
            row["hypothetical_shares"] = row.get("shares", 0)
            actionable = row.get("status") == "ENTRY_CANDIDATE_VERIFY_QUOTES_AND_IR"
            quantity = budget.reserve(row, self.cfg) if actionable else 0
            row["shares"] = quantity
            row["allocation_status"] = (
                "RESERVED" if quantity else "INSUFFICIENT_PORTFOLIO_BUDGET"
                if actionable else "WATCHLIST_NOT_ALLOCATED"
            )
            price = row["sizing_price"]
            row["reserved_cash"] = (
                quantity * price + self.cfg.commission_per_order if quantity else 0.)
            row["planned_risk_dollars"] = (
                quantity * (price - row["initial_stop"] * (1 - self.cfg.slippage_fraction))
                + 2 * self.cfg.commission_per_order if quantity else 0.)
            allocated.append(row)
        return allocated

    def budget_from_holdings(self, positions, reviews, history, universe, asof):
        """Mark held shares and reserve their risk before any new proposal.

        Unknown/stale prices or stops fail closed. Explicit cash is capped by
        equity minus holdings because this allocator does not support leverage.
        """
        cfg = self.cfg
        sectors, companies, tickers = {}, set(), set()
        metadata = universe.set_index("ticker").to_dict("index")
        reviewed = reviews.set_index("ticker").to_dict("index") if not reviews.empty else {}
        market_value, open_risk = 0., 0.
        for holding in positions.itertuples(index=False):
            ticker = holding.ticker
            bars, review = history.get(ticker), reviewed.get(ticker, {})
            if bars is None or bars.empty or str(bars.index[-1].date()) != asof:
                raise ValueError(f"{ticker}: current holding price unavailable")
            mark = float(bars["Close"].iloc[-1])
            stop = float(review.get("trailing_stop", float("nan")))
            if (not all(math.isfinite(v) and v > 0 for v in (mark, stop))
                    or review.get("asof") != asof
                    or str(review.get("action", "")).startswith("DATA_UNAVAILABLE")):
                raise ValueError(f"{ticker}: current holding stop unavailable")
            info = metadata.get(ticker, {})
            sector = info.get("sector", "UNKNOWN")
            sectors[sector] = sectors.get(sector, 0) + 1
            companies.add(str(info.get("cik") or ticker).zfill(10))
            tickers.add(ticker)
            market_value += holding.shares * mark
            open_risk += (holding.shares * max(0., mark - stop * (1 - cfg.slippage_fraction))
                          + cfg.commission_per_order)
        cash = max(0., cfg.account_equity - market_value)
        if cfg.available_cash is not None:
            cash = min(cash, cfg.available_cash)
        return PortfolioBudget(
            equity=cfg.account_equity, cash=cash,
            risk_available=max(0., cfg.account_equity * cfg.max_portfolio_risk - open_risk),
            positions=len(positions), sectors=sectors, companies=companies, tickers=tickers,
        )
