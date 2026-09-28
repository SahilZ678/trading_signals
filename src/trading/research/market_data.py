"""Two intentionally separate OHLC representations.

Daily scanner: unadjusted, current quoted-price scale for proposed orders.
Historical backtest: adjusted OHLC to avoid false stock-split price gaps.
"""
import time
import yfinance as yf
import pandas as pd


class MarketDataService:
    def __init__(self, scanner):
        self.scanner = scanner

    def download(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        """Live research scanner uses the legacy quote-scale download."""
        return self.scanner.download_history(tickers)

    def download_adjusted(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        """Backtest-only adjusted bars; no intraday execution claims."""
        history = {}
        tickers = list(dict.fromkeys(tickers))
        batch_size = self.scanner.cfg.batch_size
        for start in range(0, len(tickers), batch_size):
            batch = tickers[start:start + batch_size]
            try:
                raw = yf.download(
                    tickers=batch, period=self.scanner.cfg.history_period,
                    interval="1d", group_by="ticker", auto_adjust=True,
                    threads=True, actions=False, progress=False,
                    multi_level_index=True, timeout=20,
                )
                for ticker in batch:
                    df = self.scanner._extract_ticker(raw, ticker)
                    if len(df) >= 220:
                        history[ticker] = df
                    else:
                        self.scanner.log.debug("Backtest %s skipped: <220 bars", ticker)
                self.scanner.log.info(
                    "Adjusted history progress | %d/%d | loaded=%d",
                    min(start + batch_size, len(tickers)), len(tickers), len(history),
                )
            except Exception as exc:
                self.scanner.log.warning("Adjusted-price batch failed: %s", exc)
        return history
