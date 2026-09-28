
from datetime import datetime
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests


SP500_URL = (
    "https://en.wikipedia.org/wiki/"
    "List_of_S%26P_500_companies"
)


def load_sp500_universe() -> pd.DataFrame:
    """
    Fetch the current constituent table and save a dated
    snapshot. Historical backtests will need point-in-time
    membership instead of today's constituent list.
    """

    response = requests.get(
        SP500_URL,
        headers={
            "User-Agent": (
                "AITradingResearch/1.0 "
                "(educational stock screening project)"
            )
        },
        timeout=30,
    )

    response.raise_for_status()

    tables = pd.read_html(
        StringIO(response.text),
        attrs={"id": "constituents"},
    )

    if not tables:
        raise ValueError("S&P 500 table not found")

    df = tables[0].copy()

    df = df.rename(columns={
        "Symbol": "ticker",
        "Security": "company",
        "GICS Sector": "sector",
        "CIK": "cik",
    })

    df = df[
        ["ticker", "company", "sector", "cik"]
    ].copy()

    # Convert symbols to Yahoo Finance format.
    # Examples: BRK.B -> BRK-B, BF.B -> BF-B.
    df["ticker"] = (
        df["ticker"].str.replace(".", "-", regex=False)
    )

    df["cik"] = df["cik"].astype(str).str.zfill(10)

    df = df.drop_duplicates(
        subset=["ticker"]
    ).sort_values("ticker").reset_index(drop=True)

    snapshot_date = datetime.now(
        ZoneInfo("America/New_York")
    ).date()

    df["snapshot_date"] = str(snapshot_date)

    output_dir = Path("data/universe")
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_dir / f"sp500_{snapshot_date}.csv",
        index=False,
    )

    print(
        f"Loaded {len(df)} S&P 500 ticker symbols "
        f"from {df['cik'].nunique()} companies"
    )

    return df
