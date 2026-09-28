Quantitative development review — September 27, 2026

The current project generates daily equity research candidates and hypothetical trade plans. Its existing results do not establish a profitable, executable portfolio strategy. The most consequential missing component is a historical simulation of the actual ranked selections and position-management rules using one shared account.

User-specified mandate: **$50,000 account; $10,000 tolerable drawdown (20% of starting equity); approximately 20 trading sessions per position; prioritize winning picks; “call or short” instruments awaiting clarification.** The $20,000 examples below reproduce existing defaults rather than this updated account size. No configuration has been changed. Clarify whether the $10,000 limit means a fixed loss from starting capital or peak-to-trough drawdown as equity changes. A stop or drawdown rule cannot guarantee a loss ceiling through price gaps.

Translate “winning picks” into a measured hit rate with a profitability constraint: `net_expectancy = p_win * average_gross_win - (1-p_win) * average_gross_loss - average_round_trip_cost`. A system winning 70% of trades with $100 average wins and $300 average losses loses $20 per trade before costs. Evaluate net expectancy, drawdown, and benchmark-relative portfolio results alongside hit rate. The current engines do not implement short-stock accounting or options positions; instrument clarification is required before selecting a suitable execution and risk model.

Scope: source inspection of the daily swing scanner, seven entry strategies, both swing backtest engines, indicators, optimizer, ML training/inference, and existing tests. The intraday scalping modules were outside this review. No strategy code was changed, models retrained, market data downloaded, or orders submitted. Runtime performance and memory usage were not profiled. Existing model statistics below are saved artifacts, not independently retrained results.

Verification performed:

- `PYTHONPATH=src .venv/bin/python -m pytest -q`: **5 passed**. These tests cover EMA reversion/consolidation signals and report integration, not core execution/accounting.
- An offline synthetic comparison reproduced `KeyError('sector_etf_close')`.
- An offline synthetic $100 buy limit filled at **$100.05** with default slippage.
- Five synthetic plans using default scanner configuration allocated **$30,000** against **$20,000** account equity.
- Six truncated-history checks of RSI14, ATR14, prior resistance, and completed weekly features matched corresponding values calculated with the full synthetic history. This is limited evidence of causality for those features, not proof for the entire system.

1. **P1 — The standard comparison path cannot run every registered strategy.**

The [comparison runner](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/backtesting/strategy_comparison.py:70) supplies SPY relative strength, but never joins `sector_etf_close` or `sector_etf_sma50`. [ConsolidationBreakoutStrategy](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/strategies/consolidation_breakout.py:30) requires those columns. The default scanner registers this strategy, so the comparison reaches a missing-column exception before producing its final reports.

Fix: declare each strategy's required features and external series, load sector mappings and ETF history, and use the same context-building function in scanning and simulation. Validate dependencies before starting a run. Historical sector membership must be dated; today's classification should not silently stand in for historical classifications. Treat benchmarks separately from tradable securities.

2. **P1 — Independent accounts do not validate the deployed stock-picking process.**

The [comparison](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/backtesting/strategy_comparison.py:83) correctly labels its averages as independent-account statistics. However, it does not simulate the scanner's top-N ranking, extension rejection, analyst tilt, earnings blackout, market regime gate, held-name exclusion, or portfolio sector limits. A profitable standalone entry system would not demonstrate that the ranked daily shortlist is profitable.

Build one chronological portfolio loop: process corporate actions and existing orders; update cash and positions; mark equity; calculate completed-bar features; rank candidates; allocate remaining cash and risk; submit next-session orders. Resolve simultaneous signals with a deterministic priority. Use a common execution and exit policy across historical simulation and forward operation.

3. **P1 — Planned position sizes are not account-feasible as a group.**

[TradePlanner](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/research/trade_planner.py:17) sizes each proposal against full configured equity, without reserving cash for other proposals or existing holdings. At the default 30% allocation cap, five $6,000 proposals require $30,000. These are research suggestions rather than submitted orders, but their sizes must not be interpreted as a funded portfolio.

Sizing also uses the trigger rather than the permitted maximum entry. In the reproduction, 60 shares at a $100 trigger and $98 stop imply $120 planned risk; an allowed $100.50 fill raises that to $150 before exit costs or gaps.

For a long trade, use a sizing price P, stop S, available cash C, equity E, remaining aggregate risk H, risk fraction r, allocation cap a, estimated per-share exit costs c, and fixed round-trip fees F:

`q = floor(min((min(r*E, H)-F)/(P-S+c), (a*E)/P, (C-entry_fee)/P, participation_cap*lagged_ADV_shares))`

Reject nonpositive denominators/budgets and decrement cash/risk reservations after each approved order. Use the maximum permissible buy price for P when orders have a genuine price cap. A plain stop-market order does not guarantee that cap. Planned stop risk is not a bound on gap losses.

Add aggregate gross exposure, sector exposure including existing holdings, correlation concentration, liquidity participation, and stressed overnight-gap loss. ATR sizing does not by itself deliver equal portfolio risk contributions: those depend on covariance through `w_i * (Sigma @ w)_i / sqrt(w.T @ Sigma @ w)`.

4. **P2 — The limit-order fill model violates the limit.**

[MultiStrategyBacktester](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/backtesting/multi_strategy.py:124) applies positive slippage to the buy price and then bypasses the maximum-price check for `BUY_LIMIT`. The reproduced $100.05 fill against a $100 limit is impossible as an execution price; commissions may increase total cost but cannot change the order's price bound.

A minimal price-bound correction is:

```python
if kind == "BUY_LIMIT":
    if open_price <= limit_price:
        execution_price = min(limit_price, open_price * (1 + slippage))
    elif low_price < limit_price:
        execution_price = limit_price
    else:
        execution_price = None
```

This is only a daily-bar approximation, not a complete fill model. A touch does not guarantee a fill; queue priority, available volume, and price movement through the limit matter. Keep fees separate. Define stop-market versus stop-limit orders explicitly. Stress adverse fills and skipped fills as well as applying a constant slippage percentage. See [QuantConnect's live/backtest reconciliation documentation](https://www.quantconnect.com/docs/v2/writing-algorithms/live-trading/reconciliation) for why live limit fills can differ from simulated fills.

The engine's stop-first handling of ambiguous OHLC bars and refusal to credit entry-bar targets reduce some optimistic assumptions. They can also bias results downward; measure sensitivity with finer bars around entry/exit events rather than treating conservative rules as exact execution.

5. **P1 — Position management is not the strategy that was backtested.**

The [live research position review](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/research/legacy_scanner.py:893) reconstructs initial risk from the current ATR when a position is first observed. Its CSV has no entry timestamp, originating strategy, or original stop. The reviewer can exit on SMA50, RSI, and SMA20/MACD conditions absent from the multi-strategy engine. Actual entry age is unknown, so the default time-exit behavior also differs.

Persist immutable entry facts: position/order ID, strategy version, execution timestamp, fill quantity and price, initial stop, intended targets, and fees. Reconcile broker fills with this ledger. Preserve original trade risk when partial exits occur. Add the execution timestamp through an optional ledger if retaining the three-column import format is important.

The consolidation strategy emits a **1.6R** objective, but the generic [planner](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/research/trade_planner.py:32) and [engine](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/backtesting/multi_strategy.py:149) use **2.5R** for the final target. The shared signal object also omits the custom target. Carry an explicit exit policy with the setup; specify whether target 1 triggers a partial exit and how much is sold.

6. **P1 for performance claims — The historical universe is selected with hindsight.**

The current-constituent S&P 500 path and hand-selected large/liquid names do not establish performance on a historical investable universe. The comparison acknowledges survivorship bias, but acknowledging it does not remove it. Include delisted securities, dated membership and symbol mappings, IPO eligibility, and historical sectors. Track missing-data exclusions and their reasons instead of silently allowing data availability to select winners.

The scanner requests `auto_adjust=False`; historical comparison requests `auto_adjust=True`. A different price normalization can change indicator values and absolute price/liquidity filters. Do not infer split behavior solely from this flag: verify the vendor's delivered OHLC and volume against actual corporate actions. Document raw execution prices, split-adjusted signal prices, dividend treatment, and the dates when adjustments became known. Do not double-count dividends through both adjusted returns and cash credits. [QuantConnect's normalization documentation](https://www.quantconnect.com/docs/v2/writing-algorithms/securities/asset-classes/us-equity/requesting-data) illustrates these distinct representations and the use of full corporate-action history in adjusted series.

Add positive/finite price checks, OHLC consistency, nonnegative volume, expected exchange sessions, stale-bar rejection, and explicit duplicate handling. The current extraction drops invalid rows and retains the last duplicate; this needs an audit trail. An exchange calendar is preferable to a fixed 16:15 cutoff and calendar-day freshness tolerance. Preserve dated input snapshots and vendor/version metadata for reproducibility.

7. **P2 — Earnings availability is weaker than per-stock verification.**

[upcoming_earnings](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/research/legacy_scanner.py:567) treats a structurally valid calendar response, including an empty list, as available. [CandidateSelector](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/research/candidate_selector.py:137) uses that global availability flag when assigning entry-candidate status. Absence from a calendar response is not proof of a verified event-free window for an individual stock. The report does request manual verification, but `require_verified_earnings_for_actionable` promises a stronger condition than the code enforces.

Track per-symbol coverage, source, retrieval time, scheduled event time, and confirmation status. Decide whether to avoid events over the entire intended holding window or enforce a subsequent pre-event exit. Historical event filters require the schedule known at the time, not a retrospectively corrected calendar.

8. **P2 — Saved ML metrics do not demonstrate useful stock-selection skill.**

The [saved model metadata](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/models/stage4/metadata.json) reports:

| Model | Accuracy | Balanced accuracy | ROC AUC |
|---|---:|---:|---:|
| Always predict up, using the test positive rate | 55.82% | 50.00% | 0.500 |
| Logistic regression | 53.23% | 49.43% | 0.482 |
| Neural network | 55.39% | 49.70% | 0.517 |

Accuracy alone does not determine profitability, and an AUC of 0.517 is not automatically worthless. These artifacts do not demonstrate a reliable advantage, statistical significance, calibration at the trading threshold, or net trading returns. The saved entry threshold of 0.55 is fixed in code rather than justified by a documented decision-cost study.

The target is close-to-close positive return over ten sessions, whereas actual entries occur later at conditional stop/limit prices and exits depend on stop/target paths. That target does not directly estimate the return of the traded policy. Evaluate expected net returns conditional on an eligible setup and a feasible fill, or use target/stop/time-barrier labels that match the execution rules. Preserve the current target as a baseline rather than assuming the more complex label will improve performance.

The training-only preprocessing and chronological split boundary purge are implemented. Adjacent ten-session labels still overlap inside each split, and stocks share market shocks. Use date-block resampling and walk-forward evaluation; do not treat every row as an independent observation. Fit calibration and select trading thresholds on training/validation data, then freeze them before final evaluation. Record every trial and dataset hash.

9. **P2 — More indicators are unlikely to solve the ranking problem.**

In [BreakoutStrategy](/Users/sahilzmaharjan/Programming/AI/ai-trading-platform/src/trading/strategies/breakout.py:15), mandatory conditions already contribute 95 of the 100 score points. Qualified signals score 95 or 100, so the default 65-point cutoff is redundant. Much of the ranking discrimination comes from volume, analyst tilt, and later tie-breaks rather than a finely resolved technical score.

The ML feature list also contains exact mathematical duplicates: 5/10/20-day percentage returns and corresponding momentum features. RSI, MACD, moving-average position, and trend conditions are correlated descriptions of the same price history. Remove duplicate features and run ablations to measure each remaining component's incremental contribution.

Candidate research additions should be hypotheses with falsifiable tests: continuous market/sector-relative momentum; volatility-normalized breakout distance; signal age; opening-gap sensitivity; earnings proximity; and simple market breadth or volatility regimes. Compare each with a plain trend/relative-strength baseline under identical costs and exposure. Do not assume analyst revisions or additional indicators add alpha.

The implemented strategies are directional long equity setups. Multiple variants of trend and pullback entry rules do not constitute statistical arbitrage. A future relative-value strategy would require hedge estimation, stationarity/half-life analysis, hedge rebalancing, borrow availability, and both-leg execution costs.

10. **P2 — Evaluation needs portfolio metrics, uncertainty, and experiment accounting.**

Existing metrics include zero-risk-free Sharpe, CAGR, drawdown, exposure, win rate, and profit factor. Add Sortino, Calmar, drawdown duration/recovery, net expectancy, holding-time distributions, turnover, gross/net exposures, beta, sector contribution, benchmark-relative returns, and capacity. Report actual sample dates and effective trading opportunity counts.

For periodic excess returns x_t, annualization factor A, daily minimum acceptable return m, and portfolio equity E_t:

- `Sharpe = sqrt(A) * mean(x) / std(x)`; make the risk-free series and sampling assumptions explicit.
- `Sortino = sqrt(A) * mean(r-m) / sqrt(mean(min(r-m, 0)**2))`; downside deviation uses all observations.
- `MDD = min(E_t / max(E_0, ..., E_t) - 1)` and `Calmar = CAGR / abs(MDD)`; handle zero drawdown explicitly.
- Define turnover, for example `sum(abs(traded_notional)) / mean(equity)` over the reporting interval; state whether a half-turn convention is used.

Use the exchange/asset calendar to annualize. The square-root-of-time Sharpe scaling needs qualification when returns are serially dependent. Confidence intervals should preserve time and cross-sectional dependence. Existing close-only `in_position` exposure misses intraday round trips and does not describe average dollars invested.

The optimizer searches 48 parameter combinations with only 20 aggregate trades required. The code uses chronological training/validation/test periods, which is preferable to random splitting, but cannot protect a repeatedly inspected test period from human selection. Register all experiments; use walk-forward model selection and an untouched final period or forward paper record. A [Deflated Sharpe Ratio](https://doi.org/10.2139/ssrn.2460551) can adjust for selection and non-normality when the required trial history is retained; it does not repair execution or data leakage.

Compare the actual funded portfolio with total-return SPY, cash, and a simple exposure-matched baseline. Average per-stock Sharpe or CAGR is not the portfolio statistic. Liquidate/reset positions across evaluation boundaries only when that convention matches the intended experiment; otherwise carry the actual portfolio path.

11. **P2 — Trading costs and capacity require explicit assumptions.**

The engines apply constant 5-basis-point slippage per side and default zero fixed commission. They do not separately model spread, participation-dependent impact, partial fills, borrow, margin financing, funding, or cash interest. Avoid adding spread on top of slippage if slippage already estimates the full execution shortfall.

For the present long-only equity policy, prioritize observed spread/execution shortfall, commissions/regulatory fees where applicable, market impact, overnight gaps, and cash yield. Borrow and perpetual funding are not costs of an unlevered long cash-equity position; add them if shorting or derivatives are introduced. Futures also need point values, contract rolls, settlement, and margin; crypto perpetuals need exchange-specific funding timestamps and fee tiers.

A $25 million average-dollar-volume eligibility threshold is not a capacity model. Limit order quantity using lagged volume and executable-session participation, then test how net performance changes with account size. Calibrate costs from paper/live execution observations rather than choosing a favorable constant.

12. **P2 — Architecture and reproducibility need consolidation before optimization.**

The new services largely wrap a 1,230-line legacy scanner, and multiple indicator/strategy contracts coexist (`ATR_14` versus `atr14`, different RSI initialization and Bollinger standard-deviation conventions). Exit rules and defaults have drifted between scanner, planner, and engines. Extract provider interfaces, one validated feature schema, immutable signal/order objects, one execution policy, and a portfolio ledger. Separate reports from trading decisions.

Declare required input features and strategy-specific exit parameters rather than reading undocumented DataFrame columns. Validate finite numeric values and boolean signals: the older engine's missing-value check does not reject missing signals, and Python's `bool(np.nan)` is true. Add explicit schema errors instead of allowing invalid rows to become orders.

The root README and requirements file are empty, and this directory is not currently recognized as a Git repository. Add installation/run instructions, pinned dependencies or a lockfile, reproducible configs, source versioning, and run manifests with code/config/data identifiers. Store actual training/test coverage and model version alongside weights.

13. **P3 — Optimize measured bottlenecks; a C++ rewrite is premature.**

Repeated DataFrame copies, row-wise `iloc`/`iterrows`, and Python loops for Wilder smoothing add overhead. The comparison also regenerates full-history signals separately for each period. Cache immutable feature/signal frames per configuration, slice only after causal calculation, and use array-backed loops for stateful fills. Portfolio simulation is path-dependent and should not be force-vectorized at the expense of correct cash/order sequencing.

Load preprocessing/model artifacts once per batch rather than once per ticker. Precompute weekly slopes on the weekly index before daily alignment; a five-daily-row shift is an imperfect proxy for the previous completed week around holidays. Compare indicator seeds against a documented reference before replacing recurrences with EWM operations.

No memory leak was established by this static review. Measure wall time, peak resident memory, I/O time, and array sizes on the intended universe before introducing compiled kernels. Daily swing research usually places correctness and data quality ahead of microsecond latency.

Implementation order:

1. Repair missing comparison inputs, limit-price bounds, and exit-policy propagation. Add regression tests for these exact failures.
2. Implement shared cash/risk allocation and persist original trade facts. Test simultaneous signals, existing holdings, gaps, partial exits, and cash/P&L conservation.
3. Reconcile scanner and historical decisions from identical frozen inputs; test truncated-history invariance, exchange holidays, corporate actions, and missing data.
4. Establish the historical universe and realistic cost assumptions, then run a funded walk-forward portfolio study against simple benchmarks.
5. Evaluate ranking and ML additions through controlled ablations, followed by a forward paper-trading record with intended-versus-actual fills.

Decisions still needed from the strategy owner: whether “call or short” means shares, call options, put options, or a combination; benchmark; permitted leverage; exact drawdown convention and acceptable recovery time; event-holding policy; broker/order types; data budget; and whether the existing test period has influenced prior strategy changes. The $50,000 capital, $10,000 loss tolerance, and 20-session horizon are recorded above; current code defaults have not been updated.
