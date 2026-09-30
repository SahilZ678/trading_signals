"""Immutable trade facts and forward-paper outcome tracking.

The three-column positions import remains supported. Actual fill facts enter
through ``fills.csv``; unknown legacy imports are explicitly labeled instead
of inferring a historical fill time or initial stop from today's ATR.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
import hashlib
import json
import math
import uuid

import pandas as pd

from trading.research.outcomes import simulate_long_outcome


FILL_COLUMNS = [
    "ticker", "entry_date", "entry_price", "shares", "initial_stop", "target_1",
    "target_2", "strategy_id", "exit_policy", "entry_commission",
]
POSITION_COLUMNS = ["position_id", *FILL_COLUMNS, "source", "status", "created_at"]
PAPER_COLUMNS = [
    "proposal_id", "signal_date", "ticker", "strategy", "strategy_id", "setup_state",
    "order_type", "entry_trigger", "max_entry_price", "initial_stop", "target_1_r",
    "target_2_r", "shares", "allocation_status", "status", "outcome_status",
    "entry_date", "entry_price", "exit_date", "exit_price", "exit_reason",
    "holding_sessions", "target_1_touched", "target_2_touched", "mae_r", "mfe_r", "net_r",
]


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(columns=columns)
        frame.to_csv(path, index=False)
        return frame
    frame = pd.read_csv(path)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return frame[columns].copy()


class PositionLedger:
    def __init__(self, cfg):
        self.cfg = cfg
        self.path = Path(cfg.position_ledger_path)
        self.fills_path = Path(cfg.fills_path)

    def fills(self) -> pd.DataFrame:
        frame = _read(self.fills_path, FILL_COLUMNS)
        if frame.empty:
            return frame
        frame["ticker"] = frame["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False)
        frame["entry_date"] = pd.to_datetime(frame["entry_date"], errors="coerce").dt.date.astype("string")
        for col in ("entry_price", "shares", "initial_stop", "target_1", "target_2", "entry_commission"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        valid = frame["ticker"].ne("") & frame["entry_date"].notna() & frame["entry_price"].gt(0) & frame["shares"].gt(0) & frame["initial_stop"].gt(0)
        if not valid.all() or frame.duplicated(["ticker", "entry_date", "entry_price", "shares"]).any():
            raise ValueError(f"{self.fills_path}: invalid or duplicate actual fill facts")
        return frame

    def sync(self, positions: pd.DataFrame, asof: str) -> pd.DataFrame:
        ledger = _read(self.path, POSITION_COLUMNS)
        fills = self.fills()
        open_rows = ledger[ledger["status"].eq("OPEN")]
        additions = []
        for position in positions.to_dict("records"):
            ticker, entry, shares = str(position["ticker"]), float(position["entry_price"]), int(position["shares"])
            known = open_rows[(open_rows["ticker"] == ticker) & (pd.to_numeric(open_rows["entry_price"], errors="coerce").sub(entry).abs() < 1e-8) & (pd.to_numeric(open_rows["shares"], errors="coerce") == shares)]
            if not known.empty:
                continue
            same_entry = open_rows[(open_rows["ticker"] == ticker) & (pd.to_numeric(open_rows["entry_price"], errors="coerce").sub(entry).abs() < 1e-8)]
            if len(same_entry) == 1 and shares < int(same_entry.iloc[0]["shares"]):
                # A reduced import quantity is a partial exit. Keep the
                # original fill date, stop, targets, and strategy facts.
                ledger.loc[same_entry.index[0], "shares"] = shares
                open_rows.loc[same_entry.index[0], "shares"] = shares
                continue
            fill = fills[(fills["ticker"] == ticker) & (fills["entry_price"].sub(entry).abs() < 1e-8) & (fills["shares"] == shares)]
            if len(fill) > 1:
                raise ValueError(f"{self.fills_path}: more than one fill matches {ticker}")
            if len(fill) == 1:
                row = fill.iloc[0].to_dict()
                source = "BROKER_FILL_IMPORT"
            else:
                row = {"ticker": ticker, "entry_date": asof, "entry_price": entry, "shares": shares,
                       "initial_stop": None, "target_1": None, "target_2": None,
                       "strategy_id": "LEGACY_IMPORT", "exit_policy": "UNKNOWN", "entry_commission": 0.0}
                source = "UNVERIFIED_LEGACY_IMPORT"
            additions.append({"position_id": uuid.uuid4().hex, **row, "source": source,
                              "status": "OPEN", "created_at": asof})
        current = {(str(row["ticker"]), float(row["entry_price"]), int(row["shares"])) for row in positions.to_dict("records")}
        for index, row in ledger[ledger["status"].eq("OPEN")].iterrows():
            key = (str(row["ticker"]), float(row["entry_price"]), int(row["shares"]))
            if key not in current:
                ledger.loc[index, "status"] = "CLOSED_OR_REMOVED_FROM_IMPORT"
        if additions:
            ledger = pd.concat([ledger, pd.DataFrame(additions, columns=POSITION_COLUMNS)], ignore_index=True)
        ledger.to_csv(self.path, index=False)
        return ledger

    @staticmethod
    def open_facts(ledger: pd.DataFrame) -> dict[str, dict]:
        facts = {}
        for row in ledger[ledger["status"].eq("OPEN")].to_dict("records"):
            ticker = row["ticker"]
            if ticker in facts:
                raise ValueError(f"position ledger has multiple open lots for {ticker}")
            facts[ticker] = row
        return facts


class PaperLedger:
    def __init__(self, cfg):
        self.cfg = cfg
        self.path = Path(cfg.paper_ledger_path)

    def load(self) -> pd.DataFrame:
        return _read(self.path, PAPER_COLUMNS)

    @staticmethod
    def _proposal_id(row: dict) -> str:
        material = {key: row.get(key) for key in ("signal_date", "ticker", "strategy_id", "order_type", "entry_trigger", "max_entry_price", "initial_stop")}
        return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).hexdigest()[:24]

    def reconcile(self, history: dict[str, pd.DataFrame], asof: str) -> pd.DataFrame:
        ledger = self.load()
        if ledger.empty:
            return ledger
        changed = False
        for index, row in ledger.iterrows():
            if row["outcome_status"] not in ("PENDING_ENTRY", "OPEN", "AWAITING_NEXT_SESSION"):
                continue
            frame = history.get(row["ticker"])
            signal_date = pd.Timestamp(row["signal_date"])
            if frame is None or frame.empty or pd.Timestamp(frame.index[-1]).date().isoformat() != asof:
                continue
            future = frame[frame.index > signal_date]
            if future.empty:
                continue
            order = {key: row[key] for key in ("order_type", "entry_trigger", "initial_stop", "max_entry_price", "target_1_r", "target_2_r")}
            outcome = simulate_long_outcome(order, future, self.cfg).record()
            for key, value in outcome.items():
                if key in ledger.columns and key != "status":
                    ledger.loc[index, key] = value
            ledger.loc[index, "outcome_status"] = outcome["status"]
            changed = True
        if changed:
            ledger.to_csv(self.path, index=False)
        return ledger

    def register(self, candidates: list[dict]) -> pd.DataFrame:
        ledger = self.load()
        records = []
        existing = set(ledger["proposal_id"].dropna())
        for candidate in candidates:
            proposal_id = self._proposal_id(candidate)
            if proposal_id in existing:
                continue
            record = {column: None for column in PAPER_COLUMNS}
            record.update({key: candidate.get(key) for key in record if key in candidate})
            record.update({"proposal_id": proposal_id, "outcome_status": "PENDING_ENTRY",
                           "target_1_touched": False, "target_2_touched": False, "holding_sessions": 0})
            records.append(record)
        if records:
            ledger = pd.concat([ledger, pd.DataFrame(records, columns=PAPER_COLUMNS)], ignore_index=True)
            ledger.to_csv(self.path, index=False)
        return ledger
