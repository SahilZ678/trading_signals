"""Configuration for the five-strategy scanner; legacy fields are preserved."""
from dataclasses import dataclass
from trading.research.legacy_scanner import ScannerConfig as PreviousScannerConfig


@dataclass
class ScannerConfig(PreviousScannerConfig):
    price_mode: str = "latest"  # latest regular-session snapshot or completed close
    account_equity: float = 50_000.0
    # If omitted, cash is equity minus current marked holdings (no leverage).
    available_cash: float | None = None
    max_positions: int = 5
    max_portfolio_risk: float = 0.05
    commission_per_order: float = 0.0
    slippage_fraction: float = 0.0005
    # A daily swing entry must resolve by the intended horizon. Positions
    # imported without an actual fill still begin tracking only when observed.
    enforce_max_sessions_since_first_tracking: bool = True
    # Research hypotheses, not validated win-rate claims.
    breakout_ready_max_distance_atr: float = 1.0
    squeeze_percentile_lookback: int = 126
    squeeze_max_width_percentile: float = 0.20

    def __post_init__(self):
        import math
        if self.price_mode not in {"latest", "close"}:
            raise ValueError("price_mode must be latest or close")
        values = (self.account_equity, self.risk_per_trade, self.max_allocation,
                  self.max_portfolio_risk, self.commission_per_order, self.slippage_fraction)
        if (not all(math.isfinite(v) for v in values) or self.account_equity <= 0
                or not 0 < self.risk_per_trade <= 1 or not 0 < self.max_allocation <= 1
                or not 0 < self.max_portfolio_risk <= 1 or self.commission_per_order < 0
                or not 0 <= self.slippage_fraction < 1 or self.max_positions < 1
                or self.max_per_sector < 1 or self.top_n < 1):
            raise ValueError("Invalid portfolio configuration")
        if self.available_cash is not None and (
                not math.isfinite(self.available_cash) or self.available_cash < 0):
            raise ValueError("available_cash must be finite and nonnegative")
        if (not 0 < self.breakout_ready_max_distance_atr <= 5
                or self.squeeze_percentile_lookback < 20
                or not 0 < self.squeeze_max_width_percentile < 1):
            raise ValueError("Invalid research experiment configuration")

    # All five strategies see every stock that passes common liquidity filters.
    # News/API enrichment remains limited to a balanced subset of signals.
    max_signals_per_strategy_for_enrichment: int = 12
    per_strategy_shortlist: int = 6
    comparison_history_period: str = "10y"
    # Only past/complete daily candles; no orders are submitted by this program.
    require_verified_earnings_for_actionable: bool = True

    # Confirm breakouts against completed resistance, then exclude entries
    # already too extended from their short-term trend anchors.
    breakout_lookback_sessions: int = 20
    max_close_extension_atr: float = 2.0
    max_entry_extension_atr: float = 2.5
    max_close_extension_ema20_pct: float = 0.08
    max_close_extension_sma20_pct: float = 0.10

    # Separate research-only 20-EMA mean-reversion shortlist.
    ema20_reversion_top_n: int = 10
    ema20_reversion_pullback_pct: float = 0.02
    ema20_reversion_stop_below_ema_pct: float = 0.015

    # Separate research-only multi-week consolidation breakout shortlist.
    consolidation_top_n: int = 10
    consolidation_min_sessions: int = 15
    consolidation_max_range_pct: float = 0.10
    consolidation_breakout_volume_multiple: float = 1.50
    consolidation_sector_neutral_sma50_pct: float = 0.02
    consolidation_target_r_multiple: float = 1.60
    consolidation_near_miss_top_n: int = 25
    consolidation_near_miss_min_passes: int = 3

    # Independent inverse head-and-shoulders research strategy (daily bars).
    ihs_top_n: int = 10
    ihs_pivot_sessions: int = 2
    ihs_min_pattern_sessions: int = 12
    ihs_max_pattern_sessions: int = 60
    ihs_max_breakout_wait_sessions: int = 15
    ihs_shoulder_price_tolerance: float = 0.25  # fraction of head-to-neck height
    ihs_shoulder_time_ratio: float = 2.0
    ihs_min_head_depth_atr: float = 0.5
    ihs_min_height_atr_per_session: float = 0.05
    ihs_prior_decline_sessions: int = 10
    ihs_min_prior_decline_atr: float = 1.0
    ihs_right_volume_ratio: float = 0.90
    ihs_breakout_volume_multiple: float = 1.50
    ihs_max_distance_from_year_high: float = 0.15
    ihs_shoulder_preference: str = "either"  # either, right_higher, left_higher
    ihs_stop_location: str = "right_shoulder"  # right_shoulder or head
    ihs_stop_buffer_atr: float = 0.10
