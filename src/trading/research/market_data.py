"""Two intentionally separate OHLC representations.

Daily scanner: unadjusted, current quoted-price scale for proposed orders.
Historical backtest: adjusted OHLC to avoid false stock-split price gaps.
"""
import time
import yfinance as yf
import pandas as pd
from datetime import time as wall_time
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")


class MarketDataService:
    def __init__(self, scanner):
        self.scanner = scanner
        self.price_details = {}
        self.provisional = False

    def download(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        """Refresh today's OHLCV from free Yahoo regular-session minute bars.

        Preserve historical daily candles. Never fabricate volume or a day's
        high/low from a single quote. Timestamps describe bar starts, not trades.
        """
        history = self.scanner.download_history(tickers)
        now = pd.Timestamp(self.scanner.now).tz_convert(NY)
        today = now.date()
        # A small publication buffer avoids treating a just-ended day as final.
        unfinished = now.time() < wall_time(16, 15)
        mode = self.scanner.cfg.price_mode
        self.price_details = {}
        for ticker, frame in list(history.items()):
            if mode == "close" and unfinished:
                frame = frame.loc[frame.index.date < today].copy()
                history[ticker] = frame
            if frame.empty:
                del history[ticker]
                continue
            partial = frame.index[-1].date() == today and unfinished
            self.price_details[ticker] = {
                "price_source": "yahoo_daily",
                "price_asof": str(frame.index[-1].date()),
                "price_status": "DAILY_PARTIAL" if partial else "DAILY_CLOSE",
                "provisional": partial,
            }
        if mode == "latest" and now.weekday() < 5 and wall_time(9, 30) <= now.time() < wall_time(16, 15):
            symbols = list(history)
            for start in range(0, len(symbols), self.scanner.cfg.batch_size):
                batch = symbols[start:start + self.scanner.cfg.batch_size]
                try:
                    raw = yf.download(
                        tickers=batch, period="1d", interval="1m", group_by="ticker",
                        auto_adjust=False, threads=True, actions=False, progress=False,
                        multi_level_index=True, timeout=20, prepost=False, ignore_tz=False,
                    )
                    for ticker in batch:
                        minutes = self._minutes(raw, ticker, now)
                        if minutes.empty or (now - minutes.index[-1]).total_seconds() > 20 * 60:
                            self.price_details[ticker]["price_status"] += "_INTRADAY_UNAVAILABLE"
                            continue
                        daily = history[ticker]
                        day = pd.Timestamp(today)
                        # A complete daily response can be newer/more complete
                        # than the minute response; do not downgrade that candle.
                        if day in daily.index and daily.loc[day, "Volume"] > minutes["Volume"].sum():
                            self.price_details[ticker]["price_status"] = "DAILY_PARTIAL_MINUTES_LAGGING"
                            continue
                        bar = pd.DataFrame({
                            "Open": [minutes["Open"].iloc[0]], "High": [minutes["High"].max()],
                            "Low": [minutes["Low"].min()], "Close": [minutes["Close"].iloc[-1]],
                            "Volume": [minutes["Volume"].sum()],
                        }, index=[day])
                        history[ticker] = pd.concat([daily.loc[daily.index < day], bar])
                        self.price_details[ticker] = {
                            "price_source": "yahoo_1m", "price_asof": minutes.index[-1].isoformat(),
                            "price_status": "INTRADAY_PROVISIONAL", "provisional": True,
                        }
                except Exception as exc:
                    self.scanner.errors.append(f"Intraday refresh failed for {batch[0]}: {exc}")
                    self.scanner.log.warning("Intraday batch failed: %s", exc)
                    for ticker in batch:
                        self.price_details[ticker]["price_status"] += "_INTRADAY_UNAVAILABLE"
        self.provisional = any(row["provisional"] for row in self.price_details.values())
        return history

    def _minutes(self, raw, ticker, now):
        # Convert to Eastern BEFORE the legacy normalizer removes timezone.
        if raw is None or raw.empty:
            return pd.DataFrame()
        raw = raw.copy()
        index = pd.DatetimeIndex(raw.index)
        if index.tz is None:
            return pd.DataFrame()  # Ambiguous timestamps cannot support a live claim.
        raw.index = index.tz_convert(NY)
        minutes = self.scanner._extract_ticker(raw, ticker)
        minutes.index = minutes.index.tz_localize(NY)
        minutes = minutes.loc[(minutes.index.date == now.date()) & (minutes.index <= now)]
        minutes = minutes.between_time("09:30", "15:59")
        if minutes.empty or minutes.index[0].time() != wall_time(9, 30):
            return pd.DataFrame()  # Need session open to build honest daily OHLCV.
        if len(minutes) != len(pd.date_range(minutes.index[0], minutes.index[-1], freq="min")):
            return pd.DataFrame()  # Missing minutes would understate volume/range.
        valid = ((minutes[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
                 & (minutes["Volume"] >= 0)
                 & (minutes["High"] >= minutes[["Open", "Close", "Low"]].max(axis=1))
                 & (minutes["Low"] <= minutes[["Open", "Close", "High"]].min(axis=1)))
        return minutes if valid.all() else pd.DataFrame()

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
