"""Shared infrastructure retained by the breakout-first daily scanner.

This module owns durable configuration, market/universe ingestion, common
indicators, optional research enrichment, and end-of-day position monitoring.
Strategy selection lives in :mod:`trading.research.daily_sp500_swing`.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from trading.research.news_context import news_context


NY = ZoneInfo("America/New_York")
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
FINNHUB_URL = "https://finnhub.io/api/v1"
OHLCV = ("Open", "High", "Low", "Close", "Volume")


class EasternFormatter(logging.Formatter):
    """Format scanner logs in the market's timezone."""

    def formatTime(self, record, datefmt=None):  # noqa: N802 - logging API
        timestamp = datetime.fromtimestamp(record.created, NY)
        return timestamp.strftime(datefmt or "%Y-%m-%d %H:%M:%S %Z")


@dataclass
class ScannerConfig:
    top_n: int = 5
    use_stage4_model: bool = False
    preselect_n: int = 30
    batch_size: int = 40
    history_period: str = "2y"
    min_price: float = 10.0
    min_avg_dollar_volume: float = 25_000_000.0
    min_relative_volume: float = 0.7
    min_atr_pct: float = 0.01
    max_atr_pct: float = 0.08
    min_technical_score: int = 65
    max_per_sector: int = 2
    earnings_blackout_days: int = 7
    account_equity: float = 20_000.0
    risk_per_trade: float = 0.01
    max_allocation: float = 0.30
    entry_buffer_atr: float = 0.10
    max_breakout_chase_atr: float = 0.25
    pullback_limit_buffer_atr: float = 0.10
    pullback_min_discount_atr: float = 0.10
    stop_atr: float = 2.0
    trailing_stop_atr: float = 2.0
    max_holding_sessions: int = 20
    enforce_max_sessions_since_first_tracking: bool = False
    min_pullback_score: int = 55
    max_data_age_calendar_days: int = 5
    finnhub_pause_seconds: float = 1.1
    finnhub_api_key: str = os.getenv("FINNHUB_API_KEY", "")
    report_root: str = "data/reports/sp500_swing"
    holdings_path: str = "data/portfolio/positions.csv"
    holdings_state_path: str = "data/portfolio/positions_state.json"
    fills_path: str = "data/portfolio/fills.csv"
    position_ledger_path: str = "data/portfolio/position_ledger.csv"
    paper_ledger_path: str = "data/portfolio/paper_ledger.csv"
    log_level: str = "INFO"
    log_file: str = "data/logs/sp500_swing.log"
    log_progress_every: int = 50


class SP500SwingScanner:
    """Legacy service layer used by the current daily scanner subclass."""

    def __init__(self, config: ScannerConfig | None = None):
        self.cfg = config or ScannerConfig()
        self.now = datetime.now(NY)
        self.errors: list[str] = []
        self.market_asof = ""
        self.market_risk_on = False
        self.universe_cached = False
        self.universe_snapshot_date: str | None = None
        self.log = self._configure_logging()

    def _configure_logging(self) -> logging.Logger:
        logger = logging.getLogger("sp500_swing")
        logger.setLevel(getattr(logging, self.cfg.log_level.upper(), logging.INFO))
        logger.propagate = False
        if logger.handlers:
            return logger
        formatter = EasternFormatter(
            "%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S %Z",
        )
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        logger.addHandler(stream)
        if self.cfg.log_file:
            path = Path(self.cfg.log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3)
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger

    def load_universe(self) -> pd.DataFrame:
        """Read cached S&P 500 membership, refreshing it only when necessary."""
        cache = Path("data/universe/sp500_current.csv")
        required = ["ticker", "company", "sector", "cik"]
        if cache.exists():
            frame = pd.read_csv(cache)
            if set(required).issubset(frame.columns) and not frame.empty:
                self.universe_cached = True
                self.universe_snapshot_date = datetime.fromtimestamp(
                    cache.stat().st_mtime, NY
                ).date().isoformat()
                return frame[required].copy()
        try:
            source = pd.read_html(SP500_URL)[0]
            frame = pd.DataFrame({
                "ticker": source["Symbol"].astype(str).str.replace(".", "-", regex=False),
                "company": source["Security"].astype(str),
                "sector": source["GICS Sector"].astype(str),
                "cik": source.get("CIK", pd.Series("", index=source.index)).astype(str).str.zfill(10),
            })
        except Exception as exc:
            raise RuntimeError("S&P 500 universe unavailable and no valid cache exists") from exc
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache, index=False)
        snapshot = cache.parent / "snapshots" / f"sp500_{self.now.date()}.csv"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(snapshot, index=False)
        self.universe_cached = False
        self.universe_snapshot_date = self.now.date().isoformat()
        return frame

    @staticmethod
    def _extract_ticker(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Normalize yfinance single- and multi-ticker responses into OHLCV bars."""
        if raw is None or raw.empty:
            return pd.DataFrame(columns=OHLCV)
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if ticker in raw.columns.get_level_values(0):
                    frame = raw[ticker].copy()
                elif ticker in raw.columns.get_level_values(-1):
                    frame = raw.xs(ticker, axis=1, level=-1).copy()
                else:
                    return pd.DataFrame(columns=OHLCV)
            else:
                frame = raw.copy()
            frame = frame.loc[:, [column for column in OHLCV if column in frame.columns]].copy()
            if set(OHLCV) - set(frame.columns):
                return pd.DataFrame(columns=OHLCV)
            frame.index = pd.to_datetime(frame.index).tz_localize(None)
            frame = frame.apply(pd.to_numeric, errors="coerce").dropna(subset=list(OHLCV))
            return frame.loc[~frame.index.duplicated(keep="last")].sort_index()
        except (KeyError, TypeError, ValueError):
            return pd.DataFrame(columns=OHLCV)

    def download_history(self, symbols: list[str]) -> dict[str, pd.DataFrame]:
        """Download unadjusted daily bars, preserving the broker quote scale."""
        history: dict[str, pd.DataFrame] = {}
        symbols = list(dict.fromkeys(symbols))
        for start in range(0, len(symbols), self.cfg.batch_size):
            batch = symbols[start:start + self.cfg.batch_size]
            try:
                raw = yf.download(
                    tickers=batch, period=self.cfg.history_period, interval="1d",
                    group_by="ticker", auto_adjust=False, threads=True, actions=False,
                    progress=False, multi_level_index=True, timeout=20,
                )
                for ticker in batch:
                    frame = self._extract_ticker(raw, ticker)
                    if len(frame) >= 220:
                        history[ticker] = frame
                    else:
                        self.log.debug("%s: skipped; fewer than 220 valid bars", ticker)
                self.log.info("Price download | %d/%d | loaded=%d", min(start + len(batch), len(symbols)), len(symbols), len(history))
            except Exception as exc:
                self.errors.append(f"price download failed for batch starting {batch[0]}: {exc}")
                self.log.warning("Price download batch failed: %s", exc)
        return history

    @staticmethod
    def indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Common daily features built entirely from current and prior bars."""
        x = df.loc[:, list(OHLCV)].copy().sort_index()
        close, high, low, volume = x["Close"], x["High"], x["Low"], x["Volume"]
        previous_close = close.shift(1)
        true_range = pd.concat([
            high - low, (high - previous_close).abs(), (low - previous_close).abs(),
        ], axis=1).max(axis=1)
        x["atr14"] = true_range.rolling(14, min_periods=14).mean()
        x["atr_pct"] = x["atr14"] / close.replace(0, np.nan)
        x["sma20"] = close.rolling(20, min_periods=20).mean()
        x["sma50"] = close.rolling(50, min_periods=50).mean()
        x["sma200"] = close.rolling(200, min_periods=200).mean()
        x["ema20"] = close.ewm(span=20, adjust=False).mean()
        x["recent_low5"] = low.rolling(5, min_periods=5).min()
        x["recent_high5"] = high.rolling(5, min_periods=5).max()
        x["return20"] = close.pct_change(20)
        x["avg_dollar_volume"] = (close * volume).rolling(20, min_periods=20).mean()
        x["rel_volume"] = volume / volume.shift(1).rolling(20, min_periods=20).mean().replace(0, np.nan)
        delta = close.diff()
        gains = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        losses = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        x["rsi14"] = (100 - 100 / (1 + gains / losses.replace(0, np.nan))).mask((losses == 0) & (gains > 0), 100.)
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        x["macd_hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()
        return x.replace([np.inf, -np.inf], np.nan)

    def technical_screen(self, universe: pd.DataFrame, history: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Legacy technical filter retained for callers outside the new scanner."""
        records = []
        spy = self.indicators(history["SPY"]) if "SPY" in history else None
        for stock in universe.itertuples(index=False):
            frame = history.get(stock.ticker)
            if frame is None or len(frame) < 220:
                continue
            x = self.indicators(frame)
            last = x.iloc[-1]
            if spy is not None and last.name in spy.index:
                last = last.copy()
                last["spy_return20"] = spy.at[last.name, "return20"]
            else:
                last["spy_return20"] = np.nan
            score = int(
                20 * (last["Close"] > last["sma50"]) + 15 * (last["sma20"] > last["sma50"])
                + 15 * (last["Close"] > last["sma200"]) + 10 * (last["macd_hist"] > 0)
                + 10 * (50 <= last["rsi14"] <= 70) + 15 * (last["return20"] > last["spy_return20"])
                + 5 * (last["rel_volume"] >= 1) + 10 * (last["return20"] > 0)
            )
            eligible = all(np.isfinite(last.get(name, np.nan)) for name in ("Close", "atr14", "avg_dollar_volume", "atr_pct")) and (
                last["Close"] >= self.cfg.min_price and last["avg_dollar_volume"] >= self.cfg.min_avg_dollar_volume
                and self.cfg.min_atr_pct <= last["atr_pct"] <= self.cfg.max_atr_pct and score >= self.cfg.min_technical_score
            )
            records.append({"ticker": stock.ticker, "company": stock.company, "sector": stock.sector,
                            "cik": str(stock.cik).zfill(10), **last.to_dict(), "technical_score": score, "eligible": eligible})
        return pd.DataFrame(records)

    def _finnhub(self, endpoint: str, params: dict) -> object | None:
        if not self.cfg.finnhub_api_key:
            return None
        try:
            response = requests.get(
                f"{FINNHUB_URL}{endpoint}", params={**params, "token": self.cfg.finnhub_api_key}, timeout=12,
            )
            response.raise_for_status()
            time.sleep(self.cfg.finnhub_pause_seconds)
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            self.errors.append(f"Finnhub {endpoint}: {exc}")
            self.log.debug("Finnhub request failed | endpoint=%s | error=%s", endpoint, exc)
            return None

    def upcoming_earnings(self) -> tuple[dict[str, str], bool]:
        start = self.now.date()
        end = start + timedelta(days=self.cfg.earnings_blackout_days)
        payload = self._finnhub("/calendar/earnings", {"from": str(start), "to": str(end)})
        if not isinstance(payload, dict) or not isinstance(payload.get("earningsCalendar"), list):
            return {}, False
        events = {}
        for item in payload["earningsCalendar"]:
            symbol, date = item.get("symbol"), item.get("date")
            if symbol and date:
                events[str(symbol).replace(".", "-").upper()] = str(date)
        return events, True

    @staticmethod
    def _analyst_net(record: dict) -> float | None:
        keys = ("strongBuy", "buy", "hold", "sell", "strongSell")
        try:
            values = [float(record.get(key, 0) or 0) for key in keys]
        except (TypeError, ValueError):
            return None
        total = sum(values)
        return None if total <= 0 else (values[0] + values[1] - values[3] - values[4]) / total

    def _stage4_prediction(self, ticker: str) -> dict:
        return {"ml_probability_10d": None, "ml_entry_signal": None,
                "ml_status": "DISABLED" if not self.cfg.use_stage4_model else "UNAVAILABLE"}

    def enrich(self, row: dict, earnings: dict[str, str], earnings_available: bool) -> dict:
        """Add bounded analyst context and news metadata to an already-valid setup."""
        result = {**row, **self._stage4_prediction(row["ticker"])}
        result.update({"analyst_net": None, "analyst_change": None, "analyst_period": None,
                       "analyst_tilt": 0.0, "news_headlines": "", "news_urls": "", "news_count_5d": None,
                       "earnings_date": earnings.get(row["ticker"]),
                       "earnings_check": "UPCOMING_WITHIN_7D" if row["ticker"] in earnings
                       else "NOT_LISTED_VERIFY_IR" if earnings_available else "DATA_UNAVAILABLE_VERIFY_IR"})
        trends = self._finnhub("/stock/recommendation", {"symbol": row["ticker"].replace("-", ".")})
        if isinstance(trends, list) and trends:
            trends = sorted(trends, key=lambda value: value.get("period", ""), reverse=True)
            current = self._analyst_net(trends[0])
            previous = self._analyst_net(trends[1]) if len(trends) > 1 else None
            if current is not None:
                result["analyst_net"], result["analyst_period"] = round(current, 3), trends[0].get("period")
                if previous is not None:
                    result["analyst_change"] = round(current - previous, 3)
                    result["analyst_tilt"] = round(float(np.clip((current - previous) * 10, -5, 5)), 2)
        result.update(self.company_news(row["ticker"]))
        result["research_score"] = round(float(row["technical_score"]) + float(result["analyst_tilt"]), 2)
        return result

    def company_news(self, ticker: str) -> dict:
        """Prefer Finnhub; fall back to the existing keyless Yahoo integration."""
        payload = self._finnhub("/company-news", {"symbol": ticker.replace("-", "."),
                              "from": str(self.now.date() - timedelta(days=5)), "to": str(self.now.date())})
        if isinstance(payload, list):
            return news_context(payload, "FINNHUB", self.now)
        try:
            payload = yf.Ticker(ticker).get_news(count=20)
            if isinstance(payload, list):
                return news_context(payload, "YAHOO", self.now)
        except Exception as exc:
            # News is optional; provider failure must not discard a technical setup.
            self.errors.append(f"Yahoo news {ticker}: {type(exc).__name__}")
            self.log.debug("Yahoo news failed | ticker=%s | error=%s", ticker, type(exc).__name__)
        return {"news_status": "DATA_UNAVAILABLE", "news_source": "",
                "news_asof": self.now.isoformat(), "news_count_5d": None,
                "news_headlines": "", "news_urls": "", "news_articles": "[]"}

    def proposed_trade(self, row: dict, setup_type: str = "BREAKOUT") -> dict | None:
        atr = float(row.get("atr14", np.nan))
        entry = float(row.get("prior_20d_high", np.nan)) + self.cfg.entry_buffer_atr * atr
        if not np.isfinite(atr) or atr <= 0 or not np.isfinite(entry):
            return None
        if setup_type == "PULLBACK":
            entry = float(row.get("ema20", np.nan)) + self.cfg.pullback_limit_buffer_atr * atr
        stop = entry - self.cfg.stop_atr * atr
        if not np.isfinite(stop) or stop <= 0:
            return None
        cap = entry + self.cfg.max_breakout_chase_atr * atr
        risk = entry - stop
        shares = int(min(
            self.cfg.account_equity * self.cfg.max_allocation / cap,
            self.cfg.account_equity * self.cfg.risk_per_trade / risk,
        ))
        return None if shares <= 0 else {"setup_type": setup_type, "entry_trigger": round(entry, 2),
            "max_entry_price": round(cap, 2), "initial_stop": round(stop, 2), "target_1_1p5R": round(entry + 1.5 * risk, 2),
            "target_2_2p5R": round(entry + 2.5 * risk, 2), "shares": shares,
            "planned_risk_dollars": round(shares * risk, 2), "max_holding_sessions": self.cfg.max_holding_sessions}

    def load_holdings(self) -> pd.DataFrame:
        path, columns = Path(self.cfg.holdings_path), ["ticker", "entry_price", "shares"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(columns=columns).to_csv(path, index=False)
            return pd.DataFrame(columns=columns)
        holdings = pd.read_csv(path)
        if set(holdings.columns) != set(columns):
            raise ValueError(f"{path} must have ONLY these columns: ticker,entry_price,shares")
        holdings = holdings[columns].copy()
        holdings["ticker"] = holdings["ticker"].astype("string").str.strip().str.upper().str.replace(".", "-", regex=False)
        holdings["entry_price"] = pd.to_numeric(holdings["entry_price"], errors="coerce")
        shares = pd.to_numeric(holdings["shares"], errors="coerce")
        valid = holdings["ticker"].str.fullmatch(r"[A-Z0-9][A-Z0-9.\-]*").fillna(False) & np.isfinite(holdings["entry_price"]) & (holdings["entry_price"] > 0) & np.isfinite(shares) & (shares > 0) & (shares == np.floor(shares))
        if not valid.all() or holdings["ticker"].duplicated().any():
            raise ValueError(f"{path}: invalid or duplicate ticker, entry_price, or shares")
        holdings["shares"] = shares.astype(int)
        return holdings

    def _load_positions_state(self) -> dict:
        path = Path(self.cfg.holdings_state_path)
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            positions = payload.get("positions")
            if not isinstance(positions, dict):
                raise ValueError("Invalid positions state format")
            return positions
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read {path}; review it rather than silently resetting stops") from exc

    def _save_positions_state(self, positions: dict) -> None:
        path = Path(self.cfg.holdings_state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"schema_version": 2, "updated_at_et": datetime.now(NY).isoformat(), "positions": positions}, indent=2), encoding="utf-8")
        temp.replace(path)

    def review_holdings(self, positions: pd.DataFrame, history: dict[str, pd.DataFrame],
                        earnings: dict[str, str] | None = None, earnings_available: bool = False,
                        position_facts: dict[str, dict] | None = None) -> pd.DataFrame:
        """Review existing long positions without changing the holdings CSV."""
        previous, next_states, reviews = self._load_positions_state(), {}, []
        earnings = earnings or {}
        position_facts = position_facts or {}
        for pos in positions.to_dict("records"):
            ticker, entry, shares = pos["ticker"], float(pos["entry_price"]), int(pos["shares"])
            df, old = history.get(ticker), previous.get(ticker)
            if df is None or df.empty or df.index[-1].date().isoformat() != self.market_asof:
                if old is not None: next_states[ticker] = old
                reviews.append({"ticker": ticker, "entry_price": entry, "shares": shares,
                                "action": "DATA_UNAVAILABLE_DO_NOT_INFER_HOLD_OR_SELL", "reason": "No current completed daily bars; verify broker quotes", "asof": self.market_asof})
                continue
            feat, last = self.indicators(df), self.indicators(df).iloc[-1]
            required = ("Close", "Low", "High", "atr14", "sma20", "sma50", "rsi14", "macd_hist")
            if not all(np.isfinite(last[name]) for name in required):
                if old is not None: next_states[ticker] = old
                reviews.append({"ticker": ticker, "entry_price": entry, "shares": shares,
                                "action": "DATA_UNAVAILABLE_DO_NOT_INFER_HOLD_OR_SELL", "reason": "Missing technical indicators", "asof": self.market_asof})
                continue
            atr, close = float(last["atr14"]), float(last["Close"])
            facts = position_facts.get(ticker, {})
            fact_stop = pd.to_numeric(facts.get("initial_stop"), errors="coerce")
            initial_stop = (float(fact_stop) if pd.notna(fact_stop) and float(fact_stop) > 0
                            else max(.01, entry - self.cfg.stop_atr * atr))
            compatible = old is not None and np.isclose(float(old.get("entry_price", -1)), entry) and shares <= int(old.get("shares", 0))
            fact_target_1 = pd.to_numeric(facts.get("target_1"), errors="coerce")
            fact_target_2 = pd.to_numeric(facts.get("target_2"), errors="coerce")
            fact_date = pd.to_datetime(facts.get("entry_date"), errors="coerce")
            known_entry_date = (fact_date.date().isoformat()
                                if pd.notna(fact_date) and fact_date.date().isoformat() <= self.market_asof
                                else self.market_asof)
            state = dict(old) if compatible else {"entry_price": entry, "shares": shares, "first_seen": known_entry_date, "last_bar_date": known_entry_date, "tracked_sessions": 1, "initial_stop": initial_stop, "trailing_stop": initial_stop, "highest_close_since_tracking": max(entry, close), "target_1": float(fact_target_1) if pd.notna(fact_target_1) and float(fact_target_1) > entry else entry + 1.5 * (entry - initial_stop), "target_2": float(fact_target_2) if pd.notna(fact_target_2) and float(fact_target_2) > entry else entry + 2.5 * (entry - initial_stop), "target_1_touched": False, "target_2_touched": False, "stop_breached_on": None}
            state["shares"] = shares
            for date, bar in feat.loc[feat.index > pd.Timestamp(state["last_bar_date"])].iterrows():
                prior_stop = float(state["trailing_stop"])
                if float(bar["Low"]) <= prior_stop and state.get("stop_breached_on") is None:
                    state["stop_breached_on"] = date.date().isoformat()
                state["target_1_touched"] |= float(bar["High"]) >= float(state["target_1"])
                state["target_2_touched"] |= float(bar["High"]) >= float(state["target_2"])
                state["highest_close_since_tracking"] = max(float(state["highest_close_since_tracking"]), float(bar["Close"]))
                if np.isfinite(float(bar["atr14"])) and float(bar["atr14"]) > 0:
                    state["trailing_stop"] = max(prior_stop, float(state["highest_close_since_tracking"]) - self.cfg.trailing_stop_atr * float(bar["atr14"]))
                state["tracked_sessions"] += 1
                state["last_bar_date"] = date.date().isoformat()
            if not compatible:
                state["trailing_stop"] = max(float(state["initial_stop"]), float(state["highest_close_since_tracking"]) - self.cfg.trailing_stop_atr * atr)
            stop, reasons = float(state["trailing_stop"]), []
            if state.get("stop_breached_on"):
                action, reasons = "STOP_TOUCHED_VERIFY_BROKER_FILL", [f"Prior published stop touched on {state['stop_breached_on']}"]
            elif close <= stop:
                action, reasons = "EXIT_AT_NEXT_EXECUTABLE_PRICE", ["Completed close at/below trailing or initial stop"]
            elif close < float(last["sma50"]):
                action, reasons = "EXIT_AT_NEXT_EXECUTABLE_PRICE", ["Completed close below SMA50"]
            elif float(last["rsi14"]) < 45:
                action, reasons = "EXIT_AT_NEXT_EXECUTABLE_PRICE", ["RSI fell below 45"]
            elif close < float(last["sma20"]) and float(last["macd_hist"]) < 0:
                action, reasons = "EXIT_AT_NEXT_EXECUTABLE_PRICE", ["Close below SMA20 with negative MACD histogram"]
            elif close >= float(state["target_2"]):
                action, reasons = "EXIT_AT_NEXT_EXECUTABLE_PRICE", ["Completed close reached 2.5R profit target"]
            elif state["target_2_touched"]:
                action, reasons = "TARGET2_TOUCHED_VERIFY_BROKER_FILL", ["Historical bar touched 2.5R; fill unknown"]
            elif self.cfg.enforce_max_sessions_since_first_tracking and state["tracked_sessions"] >= self.cfg.max_holding_sessions:
                action, reasons = "EXIT_AT_NEXT_EXECUTABLE_PRICE", ["Max observed monitoring sessions reached"]
            elif state["target_1_touched"] or close >= float(state["target_1"]):
                action, reasons = "TRIM_REVIEW_TARGET1", ["1.5R profit target reached; consider partial exit"]
            elif ticker in earnings:
                action, reasons = "EVENT_RISK_REVIEW", [f"Earnings calendar lists {earnings[ticker]}; decide exposure before event"]
            else:
                action, reasons = "HOLD", ["Trend and tracked stop remain intact"]
            next_states[ticker] = state
            reviews.append({"ticker": ticker, "asof": self.market_asof, "entry_price": round(entry, 4), "shares": shares,
                            "latest_close": round(close, 2), "unrealized_pnl_dollars": round((close - entry) * shares, 2), "unrealized_pnl_pct": round(100 * (close / entry - 1), 2), "initial_stop": round(float(state["initial_stop"]), 2), "trailing_stop": round(stop, 2), "target_1_1p5R": round(float(state["target_1"]), 2), "target_2_2p5R": round(float(state["target_2"]), 2), "tracked_sessions": state["tracked_sessions"], "holding_age": "ACTUAL_ENTRY_DATE" if facts.get("source") == "BROKER_FILL_IMPORT" else "UNKNOWN_FIRST_SEEN_ONLY", "position_id": facts.get("position_id"), "position_source": facts.get("source", "UNTRACKED"), "earnings_date": earnings.get(ticker), "earnings_check": "UPCOMING_WITHIN_BLACKOUT" if ticker in earnings else "NOT_LISTED_VERIFY_IR" if earnings_available else "DATA_UNAVAILABLE_VERIFY_IR", "stop_breached_on": state.get("stop_breached_on"), "action": action, "reason": "; ".join(reasons)})
        if not getattr(self, "provisional_report", False):
            self._save_positions_state(next_states)
        return pd.DataFrame(reviews)

    def _run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        raise NotImplementedError("Use trading.research.daily_sp500_swing.SP500SwingScanner")

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self._run()
