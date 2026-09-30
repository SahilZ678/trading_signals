# Predictive research and strategy-improvement plan

## Implementation status — September 29, 2026

The Phase 0 foundation is implemented: a fill-import contract, immutable
position ledger, daily paper ledger, structured candidate analysis, and a
20-session holding-period default. Phase 1 labeling and Phase 2 walk-forward
probability modules are implemented as research infrastructure. They have no
point-in-time historical universe or approved production model yet, and they
cannot influence daily entries. Phase 3 currently produces deterministic,
AI-ready evidence packets; connecting an external LLM remains optional and
must not alter ranking or execution.

## Decision standard

The system should not claim to predict whether a stock will be up tomorrow.
It should estimate two explicit, tradable probabilities for each completed
daily setup:

1. **Executable breakout probability**

   `P(next-session entry triggers without opening above the maximum entry price | information through close t)`

2. **Trade-outcome probability**

   `P(target 1 is reached before the initial stop within 20 sessions | executable entry, information through close t)`

The quantity used for ranking is expected net R, rather than raw probability:

`expected_net_R = p_target_first * mean(win_R) - (1 - p_target_first) * mean(loss_R) - expected_cost_R`

Probability estimates must be calibrated on data that was not used to choose
features, model type, or thresholds. A high probability is not useful if the
average payoff is too small relative to the stop and execution costs.

## What a weaker EMA20 reversion list means

A reversion row is an observed pullback setup, not proof of a completed
reversal. Separate each row into one of the following outcomes:

| State | Meaning | Count as a trade? |
|---|---|---:|
| No trigger | Price never reached the next-session recovery entry | No |
| Capped-out gap | Opening price exceeded the maximum entry price | No |
| Filled then stopped | Entry filled and stop occurred before target | Yes, loss |
| Filled then target | Entry filled and target occurred before stop | Yes, win |
| Filled then time exit | Neither barrier occurred by session 20 | Yes, realized time-exit result |

One or a few declining names do not reject the reversion hypothesis. They do
identify the central question: does the recovery trigger filter falling knives
well enough after costs and under the intended market regime? The answer comes
from the outcome distribution above, segmented by SPY regime, sector regime,
and entry-extension bucket.

## Phase 0 — make live and research outcomes comparable

**Objective:** preserve the facts of every proposed and filled trade before
changing any strategy rule.

1. Add an immutable order/position ledger with signal date, strategy version,
   intended entry range, actual fill date/price/quantity, initial stop,
   targets, commissions, and exit facts.
2. Keep the existing three-column `positions.csv` as an optional broker import,
   but stop reconstructing the original stop and holding age from current ATR.
3. Enforce the intended 20-session time exit from the real fill date. The
   current implementation counts from when a position first appears in the
   file, and the enforcement switch is off by default.
4. Record every daily candidate, including zero-share candidates and unfilled
   triggers, in a paper ledger. Do not inspect only names that were bought.
5. For every filled trade, capture maximum adverse excursion (MAE), maximum
   favorable excursion (MFE), holding sessions, realized R, and exit reason.

**Promotion gate:** a daily paper report reconciles every proposed entry to
one outcome and every actual holding to a durable position ID.

## Phase 1 — build causal labels and a clean research data set

**Objective:** create labels that match the actual order and exit policy.

For each historical eligible setup at close `t`:

1. Generate the exact next-session order using only data available at `t`.
2. Apply the same maximum-entry rule, daily-bar fill logic, slippage, stop,
   targets, trailing rule, and 20-session time exit as the deployed strategy.
3. Label execution, target-first, stop-first, realized net R, MFE, MAE, and
   returns at 1, 5, 10, and 20 sessions.
4. Retain rejected setups and their rejection reason. A model trained only on
   later winners will be biased.
5. Use point-in-time universe membership, historical sector mappings, and
   dated event/earnings data. Current S&P 500 constituents alone are not a
   valid historical universe.

Feature candidates must be available by the close of `t`:

- Distance to completed resistance in ATR units; consolidation width and
  duration; volume contraction before the setup.
- Relative volume, close location in the day’s range, range ATR, gap risk, and
  maximum-entry extension from EMA20/SMA20.
- Trend, sector-relative strength, SPY trend, realized market volatility, and
  market breadth.
- Known overhead references and upside room in R.
- Earnings/event proximity, only when the event timestamp is known as of `t`.

Do not feed raw future revisions, post-close news timestamps, duplicate return
features, or the current technical/research score into a model without first
proving the component is causal and non-duplicative.

## Phase 2 — probability models before "AI"

**Objective:** determine whether a predictive model improves selection over a
simple rule-based ranking.

Use separate models for execution and outcome probability. Start with a
regularized logistic-regression baseline, then compare a constrained tree
model such as gradient boosting. The first model should be simpler than the
feature set, not a neural network by default.

For each walk-forward training window:

1. Fit preprocessing, imputation, and feature selection on training dates
   only.
2. Fit the probability model on training dates only.
3. Calibrate on a later validation block using isotonic or Platt calibration.
4. Freeze model and threshold, then score the next untouched test block.
5. Advance the windows and concatenate only out-of-sample predictions.

Required comparison rows:

| Comparator | Purpose |
|---|---|
| Current confirmed-breakout ranking | Frozen deployed baseline |
| Breakout-ready ranking | Pre-breakout discovery baseline |
| EMA20 recovery trigger | Pullback baseline |
| Logistic probability model | Interpretable predictive baseline |
| Tree probability model | Nonlinear candidate, subject to ablation |

Required diagnostics:

- Brier score, log loss, reliability plot, and calibration intercept/slope.
- Observed win rate, average net R, and trade count by predicted-probability
  decile.
- Portfolio CAGR, Sharpe, Sortino, maximum drawdown, Calmar, turnover,
  exposure, capacity, and SPY-relative return after costs.
- Bootstrap confidence intervals using date blocks, not individual trades.
- Feature ablations: remove market, volume, extension, and event features one
  group at a time. Retain only additions with stable out-of-sample benefit.

**Promotion gate:** a model must improve out-of-sample expected net R and
portfolio risk-adjusted return over the frozen baseline across multiple
walk-forward windows. A higher classification accuracy alone does not qualify.

## Phase 3 — controlled use of AI analysis

An LLM can improve analyst workflow, but it should not be a hidden signal or
the source of a numeric probability. Use it for an auditable candidate note:

- State the setup type, trigger, maximum entry, stop, targets, and position
  size directly from structured data.
- Explain which measurements are favorable and which are cautions: extension,
  relative volume, overhead room, market/sector regime, and event status.
- Summarize timestamped company news only with source URLs and a clear
  `unverified narrative` label when no primary source is available.
- Produce explicit invalidation conditions and what must happen before an
  order can be considered executable.

Any LLM-derived structured field proposed as a model input must have a stable
prompt version, source timestamps, deterministic storage, missing-data policy,
and the same walk-forward testing as every numeric feature. Otherwise it
remains explanation only.

## Phase 4 — strategy-specific changes to test

### Confirmed breakout

- Keep breakout through completed resistance as the eligibility event.
- Rank by consolidation quality, volume expansion, close location, entry
  extension, and expected upside room; do not require every indicator to be
  bullish simultaneously.
- Reject the order if the next opening price exceeds its cap. Measure the gap
  rejection rate rather than assuming capped orders fill.

### Breakout-ready

- Rank stocks near, but not through, completed resistance.
- Present an explicit next-session trigger and cap. This creates a watchlist
  before a large breakout candle, reducing the temptation to chase it.
- Evaluate whether its trigger-rate and post-trigger outcomes exceed the
  confirmed-breakout baseline.

### EMA20 reversion

- Keep the recovery trigger separate from an observed EMA touch.
- Split results by market regime and by depth below/above EMA20. A reversion
  strategy generally needs different filters in a weak SPY regime.
- Test a support-aware stop and a lower target based on prior swing high;
  compare it with the common ATR target rather than silently changing exits.

### Bollinger squeeze

- Require verified prior compression, then price/volatility expansion.
- Treat volume as a continuous quality input. Test whether a hard relative-
  volume filter helps after it reduces the number of opportunities.

## Phase 5 — forward paper validation and capital release

Run the frozen baseline and the best research challenger in parallel for at
least 40 trading sessions. Use identical account constraints and record
intended and actual fills. No threshold or feature change is allowed during
the run; changes start a new experiment version.

Release capital in stages only after reconciliation:

1. Paper portfolio only.
2. Small live allocation with the same stops, caps, and ledger reconciliation.
3. Increase only if realized slippage, fill rates, drawdown, and outcome bins
   remain consistent with research assumptions.

The $10,000 total drawdown tolerance is a portfolio loss limit, not a reason
to risk $10,000 on any one model. Retain the current per-position and
aggregate stop-risk budgets until the strategy has valid forward evidence.
