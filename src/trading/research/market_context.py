"""Dated market/sector joins shared by scanning and historical simulation."""
import numpy as np
import pandas as pd


SECTOR_ETFS = {
    "Communication Services": "XLC", "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP", "Energy": "XLE", "Financials": "XLF",
    "Health Care": "XLV", "Industrials": "XLI",
    "Information Technology": "XLK", "Materials": "XLB",
    "Real Estate": "XLRE", "Utilities": "XLU",
}


def align_market_context(frame, benchmark, sector=None):
    """Exact-date joins; missing sector bars stay unknown, never forward filled."""
    result = frame.copy()
    result["spy_return20"] = benchmark["return20"].reindex(result.index)
    # Exact-date broad-market regime for reversal strategies. Missing history
    # remains unknown so the strategy cannot assume a bullish benchmark.
    for source in ("Close", "sma200"):
        result[f"spy_{source.lower()}"] = benchmark.get(
            source, pd.Series(np.nan, index=benchmark.index)
        ).reindex(result.index)
    for destination, source in (("sector_etf_close", "Close"),
                                ("sector_etf_sma50", "sma50")):
        result[destination] = (sector[source].reindex(result.index)
                               if sector is not None else np.nan)
    return result


def contextualize(datasets, sectors=None, tickers=None):
    if "SPY" not in datasets:
        raise ValueError("SPY is required for market context")
    sectors = sectors or {}
    output = {}
    for ticker in (tickers if tickers is not None else datasets):
        if ticker not in datasets:
            raise ValueError(f"Missing history for {ticker}")
        sector = datasets.get(SECTOR_ETFS.get(sectors.get(ticker)))
        output[ticker] = align_market_context(datasets[ticker], datasets["SPY"], sector)
    return output


def technical_score(bar: pd.Series) -> int:
    close = float(bar["Close"])
    return int(
        20 * (close > bar["sma50"]) + 15 * (bar["sma20"] > bar["sma50"])
        + 15 * (close > bar["sma200"]) + 10 * (bar["macd_hist"] > 0)
        + 10 * (50 <= bar["rsi14"] <= 70)
        + 15 * (bar["return20"] > bar["spy_return20"])
        + 5 * (bar["rel_volume"] >= 1) + 10 * (bar["return20"] > 0)
    )
