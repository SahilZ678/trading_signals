"""Cash and planned stop-risk reservations for fully funded long positions."""
from dataclasses import dataclass, field
import math


def long_order_size(*, equity, cash, risk_available, price, stop,
                    risk_fraction, allocation_fraction, commission=0., slippage=0.):
    values = (equity, cash, risk_available, price, stop, risk_fraction,
              allocation_fraction, commission, slippage)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Sizing inputs must be finite")
    if (equity <= 0 or not 0 < stop < price or commission < 0
            or not 0 <= slippage < 1 or not 0 < risk_fraction <= 1
            or not 0 < allocation_fraction <= 1):
        raise ValueError("Invalid long-order sizing inputs")
    per_share_risk = price - stop * (1 - slippage)
    risk_budget = max(0., min(equity * risk_fraction, risk_available) - 2 * commission)
    return max(0, min(
        math.floor(risk_budget / per_share_risk),
        math.floor(equity * allocation_fraction / price),
        math.floor(max(0., cash - commission) / price),
    ))


@dataclass
class PortfolioBudget:
    equity: float
    cash: float
    risk_available: float
    positions: int = 0
    sectors: dict[str, int] = field(default_factory=dict)
    companies: set[str] = field(default_factory=set)
    tickers: set[str] = field(default_factory=set)

    def reserve(self, row, cfg, max_shares=None):
        """Reserve at the price cap, before observing any next-session bar."""
        ticker, sector = row["ticker"], row["sector"]
        company = str(row.get("cik") or ticker).zfill(10)
        if (ticker in self.tickers or company in self.companies
                or self.positions >= cfg.max_positions
                or self.sectors.get(sector, 0) >= cfg.max_per_sector):
            return 0
        price = (float(row["entry_trigger"]) if row["order_type"] == "BUY_LIMIT"
                 else float(row["max_entry_price"]))
        stop = float(row["initial_stop"])
        qty = long_order_size(
            equity=self.equity, cash=self.cash, risk_available=self.risk_available,
            price=price, stop=stop, risk_fraction=cfg.risk_per_trade,
            allocation_fraction=cfg.max_allocation,
            commission=cfg.commission_per_order, slippage=cfg.slippage_fraction,
        )
        if max_shares is not None:
            qty = min(qty, max_shares)
        if qty:
            self.cash -= qty * price + cfg.commission_per_order
            self.risk_available -= (qty * (price - stop * (1 - cfg.slippage_fraction))
                                    + 2 * cfg.commission_per_order)
            self.positions += 1
            self.sectors[sector] = self.sectors.get(sector, 0) + 1
            self.companies.add(company)
            self.tickers.add(ticker)
        return qty
