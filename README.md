# Daily swing research

| List | What it signals |
|---|---|
| Daily candidates / confirmed breakouts | Bullish setups with conditional entry plans |
| Breakout-ready / consolidation near misses | Setups awaiting confirmation |
| EMA20 reversion / trend pullbacks | Potential recoveries after a pullback |
| Extended breakouts | Bullish moves that may already be too stretched |
| Downside watchlist | Weakness or risk warnings |

Run the daily scanner from the repository root:

```bash
PYTHONPATH=src .venv/bin/python -m trading.research.daily_sp500_swing
```

Each completed run writes dated CSV reports, the `swing_daily_brief.png`, a
structured candidate-analysis export, and snapshots of the paper and position
ledgers under `data/reports/sp500_swing/<date>/`.

Daily candidates include recent news in their CSV and in
`candidates/structured_analysis.csv`, with a readable companion at
`candidates/news_analysis.md`: headlines, article summaries and links,
publication times, source, availability, and topic-based review prompts.
The scanner uses Finnhub when `FINNHUB_API_KEY` is set and falls back to Yahoo
Finance news if Finnhub is unavailable. Only dated articles from the last five
days, up to the scan time, are retained; the latest three appear in the evidence
packet. Counts describe the provider's returned sample, not exhaustive coverage.
News analysis flags earnings/guidance, legal/regulatory, deal, analyst and capital
action topics for review. It is deterministic headline analysis, not an LLM
summary or a sentiment score, and does not change ranking or allocation.
Provider failures are explicitly labeled `DATA_UNAVAILABLE`.

The default `--price-mode latest` refreshes regular-session prices using free
Yahoo Finance one-minute data through the existing `yfinance` integration; no
API key is required. It combines today's minute bars into daily OHLCV before
calculating indicators, signals, risk plans, and holding valuations. Historical
backtests keep their existing data path. This is the latest available bar price,
not a guaranteed real-time trade quote. Yahoo data can be delayed or unavailable.
Pre-market and after-hours quotes are excluded; outside the regular-session
refresh window the scanner uses available daily prices.

CSV rows include `price_source`, `price_asof` (minute bar start in Eastern time
when available), `price_status`, and `provisional`. The run metadata records
these details for every loaded ticker. Missing, stale (over 20 minutes), invalid,
or incomplete intraday responses fall back to daily data with an explicit status.
The brief shows the benchmark timestamp and whether the report is provisional.

Intraday signals are provisional: session volume is incomplete and close-based
rules are not confirmed until the session ends. Provisional runs do not register
paper candidates, reconcile paper outcomes, or save position-monitoring state.
Run after 4:15 p.m. Eastern for final daily-bar research. To request completed
daily closes explicitly:

```bash
PYTHONPATH=src .venv/bin/python -m trading.research.daily_sp500_swing --price-mode close
```

`data/portfolio/positions.csv` remains a broker-position import with exactly:

```text
ticker,entry_price,shares
```

For an actual fill, add one matching row to `data/portfolio/fills.csv` before
the next scan. The scanner creates its header automatically:

```text
ticker,entry_date,entry_price,shares,initial_stop,target_1,target_2,strategy_id,exit_policy,entry_commission
```

This records the original fill date, stop, targets, and strategy instead of
reconstructing them from a later ATR. A position without a matching fill row
is retained, but labeled `UNVERIFIED_LEGACY_IMPORT`; its holding age begins
when the scanner first observes it.

The forward-paper ledger records every daily candidate as filled, unfilled,
capped-out, stopped, targeted, or time-exited under the same next-session cap
and daily-bar stop assumptions used for research. It does not place broker
orders.

Probability research is offline and cannot alter daily selection:

```bash
PYTHONPATH=src .venv/bin/python -m trading.research.probability_model \
  labels.csv --target entry_executed \
  --features return20,rel_volume,atr_pct,close_extension_atr \
  --output-dir data/research/probability_run
```

Only a walk-forward model that passes its promotion gates and beats the frozen
strategy baseline on net portfolio outcomes can be considered for a later,
explicit execution-policy change.

## Inverse head-and-shoulders swing strategy

The scanner also runs `INVERSE_HEAD_SHOULDERS` as an independent research
strategy. Its ranked plans appear in
`watchlists/inverse_head_shoulders_top10.csv`, with all qualifying signals and
plans retained in the existing `research/all_strategy_signals.csv` and
`research/all_setups.csv` exports. Existing strategies and main candidate
selection remain unchanged. This watchlist does not reserve portfolio cash or
register entries in the main-candidate paper ledger.

The daily-bar rules use three consecutive local troughs, each confirmed by two
later sessions. The head must be at least 0.5 ATR below both shoulders. Two
intervening highs define a potentially sloping neckline. Defaults allow shoulder
low differences up to 25% of head-to-neckline height, a 2:1 timing ratio, and
12–60 sessions between shoulders. Height divided by ATR and pattern duration
must be at least 0.05, excluding shallow, wide formations.

A preceding 10-session decline must lead into the left shoulder, while SPY and
the stock must close above their respective 200-day averages on the breakout.
The stock must be within 15% of its preceding 252-session high. Missing market
context or incomplete yearly history does not qualify. Average volume around
each confirmed trough must decrease from left shoulder through head to right
shoulder, with right-shoulder volume at most 90% of left-shoulder volume. The
first close above the neckline must have at least 1.5 times the preceding
20-session average volume and arrive within 15 sessions of the right trough.

Orders use the existing next-session capped buy-stop above the breakout bar's
high. Stops default to 0.1 ATR below the right shoulder; `ihs_stop_location="head"`
uses the head instead. The shared 0.75–2.5 ATR risk limits still apply. Both
requested measured-move formulas are exported: neckline at breakout plus its
distance from the head low, and neckline at breakout plus the head's vertical
distance to the neckline. The lower objective becomes target 1; the higher
becomes target 2 (they coincide for a flat neckline). Entries whose price cap
reaches the first objective are rejected. Targets are passed through the
existing R-multiple contract; backtests adjust their prices to the actual fill
and retain the existing ATR trailing stop and time exit.

All thresholds are `ihs_*` fields in `ScannerConfig`. Because the source
description gives conflicting shoulder-height preferences,
`ihs_shoulder_preference` defaults to `"either"`; `"right_higher"` and
`"left_higher"` enforce the respective preference. This version requires a
confirmed breakout, permits gap breakouts, and does not require a retest. Early
entries and failed-pattern shorts are not implemented. A weak first breakout
or a subsequent break of the head low invalidates that setup; recrosses do not
generate another entry from the same three troughs.

The existing strategy-comparison command includes the new strategy in both
independent and portfolio research:

```bash
PYTHONPATH=src .venv/bin/python -m trading.backtesting.strategy_comparison \
  --tickers MSFT AAPL ORCL --mode both --technical-only
```

These thresholds translate the qualitative pattern into testable rules; they
are not calibrated performance claims.
