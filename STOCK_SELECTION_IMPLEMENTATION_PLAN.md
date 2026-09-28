# Stock-selection refinement plan

## Objective

Improve selection for 5–20-session, long-only equity swing trades without treating a technical score as a return probability. Keep the current confirmed-breakout process as the frozen baseline. Add distinct pre-breakout, confirmed-breakout, and trend-pullback research streams, evaluate them under the same shared-account execution assumptions, and then run them unchanged in parallel paper trading for 20–40 sessions.

The current $50,000 account configuration, five-position limit, 5% aggregate planned stop-risk limit, next-session orders, slippage, commissions, sector limits, and no-leverage cash constraint are the common baseline. This plan does not add short sales, calls, or puts; each needs its own accounting and execution model.

## Implementation status — September 27, 2026

Phases 0–3 are implemented as research infrastructure: versioned experiment
records/manifests, causal setup-quality features, breakout-ready/confirmed-
breakout/pullback/squeeze strategy separation, dedicated watchlist exports, and
per-experiment shared-account execution. Phase 4 remains the empirical study:
point-in-time universe/event data, walk-forward results, uncertainty analysis,
and a pre-registered promotion rule. Phase 5 remains the 20–40-session frozen
parallel paper ledger.

## Design principles

1. Separate a setup from an entry. A stock can be close to resistance without being called a breakout. A confirmed breakout can be valid but too extended to buy.
2. Keep strategies distinct. A trend pullback is not bearish deterioration, and should not silently compete with a breakout unless a later portfolio-allocation policy explicitly says so.
3. Use RSI, volume, market regime, candle structure, extension, and resistance room as measurements and ranking inputs. Do not require all of them to be bullish at once.
4. Preserve causality. At session *t*, features use only data through the completed close of *t*; orders become eligible on *t+1*. Historical outcomes cannot select a setup or determine its feature values.
5. Compare strategies fairly. Each strategy starts with the same capital, universe, dated membership, costs, order model, stops, targets, time exit, and period boundaries. Do not mix strategies in one portfolio until standalone evidence supports a mix.
6. Treat thresholds as research hypotheses, not facts. Record every value tested and leave the final test period untouched.

## Current foundation and gaps

| Existing component | Keep | Change |
|---|---|---|
| `BreakoutStrategy` | Prior-20-session resistance, trend/relative-strength context, next-session capped buy stop | Replace the many mandatory indicator conditions and redundant score threshold with a small eligibility set plus quality labels/ranking fields. |
| `PullbackStrategy` | Separate limit-order entry, trend context, support-based stop | Keep separate from downside watchlist and relax the all-conditions score construction into measurable pullback/recovery qualities. |
| `BollingerBreakoutStrategy` | Expansion entry type | Define a genuine compression measure before expansion; retain as a separate experiment. |
| Extension flags | Close and proposed-entry extension checks | Report the severity and use it in rankings/ablation first. Preserve a hard maximum entry price as an execution control. |
| Shared-account portfolio backtest | Cash/risk reservations, next-session fills, sector/position limits | Permit strategy-specific comparisons and report strategy-level fills, skipped orders, trade metrics, benchmark-relative return, and exposure. It currently tests only the main breakout strategies. |
| Daily reports | Separate extended and pullback/downside watchlists | Add a pre-breakout watchlist and a standardized setup-quality export. |

## Phase 0 — Freeze the baseline and research contract

Create `StrategyExperimentConfig` records rather than changing global scanner rules in place. Each record contains a versioned strategy name, feature parameters, ranking weights, entry/exit policy, and an `enabled_for_paper` flag.

Define four initial experiments:

| ID | Setup state | Entry | Role |
|---|---|---|---|
| `confirmed_breakout_v1` | Close has cleared prior 20-session resistance | Next-session capped buy stop above the signal high | Frozen current baseline, with current extension behavior documented. |
| `breakout_ready_v1` | Uptrend and consolidation near, but not through, prior resistance | Next-session capped buy stop above completed resistance | Pre-breakout discovery and conditional entry. |
| `trend_pullback_v1` | Established uptrend, retracement toward EMA20/support, recovery evidence | Next-session buy limit or buy stop, selected explicitly per experiment | Separate countertrend-within-trend entry. |
| `bollinger_squeeze_v1` | Compression followed by expansion | Next-session capped buy stop | Separate volatility-expansion experiment. |

Save a run manifest for every backtest and paper session: code revision, data source/version, universe snapshot, feature configuration, strategy configuration, execution assumptions, timestamps, and input/output file hashes. No parameter is changed after a test-period result is inspected.

Acceptance criteria:

- The existing scanner can still reproduce its baseline report with an explicit strategy version.
- Every output row contains `strategy_id`, `setup_state`, `signal_date`, and all entry/exit assumptions.
- The report says whether a candidate is a research watchlist, a paper order, an unfilled order, or a filled position.

## Phase 1 — Build a causal setup-quality feature layer

Extend the shared research indicator engine; do not create a second indicator convention. All rolling resistance/range features exclude the current bar with `shift(1)`.

Add these fields for every security and session:

| Feature group | Fields | Use |
|---|---|---|
| Resistance and consolidation | `prior_high_20/63/126/252`, `prior_low_20`, prior 10/20-session range as a percent of price/ATR, range contraction, and days since prior high | Distinguish close-to-resistance consolidation from a move that already cleared it. |
| Breakout quality | relative volume, close-location value `(close-low)/(high-low)`, range/ATR, gap from prior close in ATR, and breakout distance in ATR | Measure volume confirmation and large-day/gap risk. |
| Entry extension | signal close versus EMA20/SMA20 in ATR and percent; **maximum permitted entry** versus EMA20/SMA20 in ATR and percent | Assess the worst permitted next-session entry, not only the signal close. |
| Upside room | nearest known prior resistance above maximum entry within fixed 63/126/252-session windows, distance to that level, and `room_R = (resistance - max_entry)/(max_entry - stop)` | Label whether an observed historical reference leaves room for the planned risk. `unknown` is distinct from clear room. |
| Trend/context | existing market regime, stock/sector relative strength, RSI, ATR%, and downside flags | Rank or label a setup; not all are mandatory entry conditions. |

Use a safe resistance definition: a historical pivot high or a prior rolling high known at the signal close. The algorithm must never inspect a future pivot. The feature output must state the lookback and whether a level was absent because the available history was insufficient.

Initial hypothesis labels, deliberately not hard filters: `volume_weak/normal/strong`, `close_weak/neutral/strong`, `gap_normal/elevated`, `extension_normal/elevated`, and `room_insufficient/adequate/unknown`. Choose initial bin edges in configuration and test sensitivity; do not assume proposed values such as 1.2× volume or a high close location increase returns.

Acceptance criteria:

- Truncating a data set after any historical session gives exactly the same features and setup classification through that session.
- Zero-range candles, missing history, missing sector data, split-adjustment issues, and unavailable resistance are labeled rather than silently passed.
- One canonical feature schema is used by scanning, comparison, portfolio backtesting, and paper tracking.

## Phase 2 — Separate discovery, confirmation, and order construction

### 2.1 Breakout-ready watchlist

Create `BreakoutReadyStrategy`. Its minimum requirements should be deliberately small: liquid stock, defined ATR, broad market gate, established trend, and a completed resistance level. The close remains below or only marginally at resistance; the stock is within a configured ATR distance of that level; its recent range/consolidation measurements are recorded.

The strategy emits a one-session buy-stop plan above resistance with an explicit cap. A gap above the cap expires unfilled. If the condition remains true on a later session, create a new dated plan rather than silently carrying an old order. De-duplicate open plans by ticker and strategy.

The default daily report has three states:

- `BREAKOUT_READY`: before a confirmed move, no claimed breakout.
- `CONFIRMED_BREAKOUT`: closed above resistance and entry remains inside its configured cap.
- `EXTENDED_BREAKOUT`: technically confirmed but the signal close or max entry breaches an extension guardrail; visible for a retest/consolidation, not funded.

### 2.2 Confirmed breakout

Refactor `BreakoutStrategy` so a basic trend-and-resistance breakout determines eligibility. Attach quality measurements instead of requiring RSI, MACD, volume, and all moving-average relationships simultaneously.

Keep only deliberately justified hard guards: data validity, liquidity, price/volatility bounds, a completed resistance break, a sensible positive stop distance, and the maximum entry price. Make volume, close location, gap, RSI, sector strength, and extension ranking inputs. Run ablations where each candidate quality field is included/excluded while all other mechanics remain frozen.

### 2.3 Trend pullback

Keep `PullbackStrategy` independent from the downside watchlist. Define its own lifecycle:

`TREND_PULLBACK_OBSERVED` → `RECOVERY_TRIGGER_READY` → `ORDER_FILLED/EXPIRED`.

The testable choices are:

- support reference: EMA20 only, EMA20 plus prior swing low, or a fixed ATR band;
- recovery evidence: bullish close, close back above EMA20, or next-session break above the recovery candle;
- entry type: a below-market limit with a one-session lifetime, or a stop above the recovery candle;
- stop: structural swing low with an ATR floor, and the same max-holding/time-exit policy used by every comparison.

These are separate named experiments, not switches on one mutable pullback strategy.

### 2.4 Bollinger squeeze

Make the existing Bollinger strategy a real squeeze test: classify a band-width percentile using trailing, completed history, then require a subsequent expansion. The percentile window and minimum history belong in configuration. It is a direction-neutral compression measure; trend/context supplies the long-side direction condition.

Acceptance criteria:

- No strategy mutates the source DataFrame or depends on hidden scanner-only columns.
- One `StrategySignal` contract includes strategy-specific target/exit-policy metadata, avoiding the present generic 1.5R/2.5R target override.
- Unit tests cover pre-breakout versus confirmed versus extended classification, an entry gap through the cap, a valid/invalid pullback recovery, squeeze classification, and no duplicate daily order.

## Phase 3 — Ranking and selection without false probabilities

Replace the single `technical_score` ordering for experiments with a transparent, versioned `selection_score`. It is an ordinal ordering, never called a probability or confidence level.

For each strategy, rank candidates using a declared weighted combination of independent measurements: relative strength, consolidation quality, volume class, close-location class, entry extension penalty, gap penalty, upside-room class, and market/sector context. Include every input and contribution in the CSV output.

Initially run each strategy alone. Do not use cross-strategy scores to select a common top five because scales differ. A later portfolio-combination experiment can normalize ranks within strategy, assign a fixed per-strategy sleeve, and apply the existing sector/company/cash/risk controls.

Keep hard portfolio limits separate from ranking: $50,000 account equity, max five positions, max two per sector, 5% aggregate planned stop risk, no leverage, cash reservation at the price cap, and no reuse of intraday sale proceeds.

Acceptance criteria:

- Shuffling equal input rows produces the same selected candidates via an explicit ticker/strategy tie-break.
- The proposed maximum entry price, not just the prior close, drives extension and risk calculations.
- Report exports identify why every candidate was selected, excluded, or left as a watchlist.

## Phase 4 — Fair historical comparison

Extend `PortfolioBacktester` to accept a specific strategy experiment and produce one shared-account equity curve per experiment. Ensure the historical runner can evaluate `BreakoutReadyStrategy`, `BreakoutStrategy`, `PullbackStrategy`, and `BollingerSqueezeStrategy`; it currently restricts itself to the two main breakout names.

For each experiment, run the same training, validation, and untouched test windows. Use the same point-in-time universe, historical sector classifications, adjusted/raw corporate-action policy, dated earnings/event information, costs, bar-resolution assumptions, account size, and exit policy. If point-in-time universe or dated earnings data is unavailable, label the result as technical-only research and do not use it for deployment claims.

Report, at minimum:

- opportunities, submitted orders, fill rate, rejected gaps, and expired limits;
- completed trades, win rate, average win, average loss, payoff ratio, net expectancy, holding-session distribution, and turnover;
- total return, CAGR, volatility, Sharpe, Sortino, max drawdown, drawdown duration, Calmar, exposure, beta, and SPY-relative return;
- outcomes by market regime, sector, extension class, gap class, volume class, and upside-room class;
- per-period confidence intervals or block-bootstrap ranges, plus the full experiment registry for selection-bias accounting.

Pre-register a promotion rule before looking at final test results. A reasonable form is: adequate trade count; positive net expectancy after stress costs; positive or acceptable test-period and regime breakdown; drawdown no worse than the $10,000 tolerance under the chosen definition; and no fragile dependence on a single threshold. It should not be “highest historical win rate.”

Acceptance criteria:

- The same data/configuration yields byte-stable orders and trade records.
- The engine preserves cash, has no negative unlevered cash, respects risk/position/sector caps, and applies identical fill/exit rules to all strategies.
- A failure to supply dated universe, earnings, or research inputs is explicit in reports.

## Phase 5 — Parallel forward paper trading

For 20–40 trading sessions, run the frozen baseline and every candidate experiment daily in parallel. Do not replace the live baseline based on a single stock or session.

Persist an append-only paper ledger with: as-of timestamp, strategy/configuration version, input snapshot hash, setup classification, planned order, intended cap/stop/target, simulated order state, next-session fill or expiry, subsequent exits, realized P&L, and contemporaneous SPY return. Use actual broker-quality quotes where available; Yahoo daily bars remain research data.

Review once per week, not intraday. Compare intended versus simulated fill behavior, candidate counts, fill rates, and realized paper outcomes. At the end of the fixed period, decide whether any experiment merits a new out-of-sample period or limited deployment.

Acceptance criteria:

- Each daily output is immutable and reproducible from its saved inputs.
- No future outcome or post-close research is backfilled into a prior decision.
- Changes to a strategy create a new strategy version and a new paper sleeve rather than overwriting results.

## Delivery sequence

1. Add the experiment/configuration and report schemas; freeze and tag baseline behavior.
2. Add causal quality features and data-quality tests.
3. Implement `BreakoutReadyStrategy` and refactor confirmed-breakout/pullback/squeeze into distinct, versioned experiments.
4. Extend reports and the shared-account engine to evaluate each experiment separately.
5. Add metrics, walk-forward reports, and experiment manifests.
6. Backfill only after obtaining point-in-time universe and dated event data; otherwise run clearly labeled technical-only research.
7. Start the 20–40-session parallel paper ledger with parameters frozen.

## Non-goals for this implementation

- Claiming a universal highest-win-rate strategy.
- Treating RSI, volume, or Bollinger width as proof of a future return.
- Adding short equity or options without borrow, margin, option-chain, Greeks, assignment, expiration, and instrument-specific fill models.
- Retuning live rules after observing MSFT or any other individual outcome.
