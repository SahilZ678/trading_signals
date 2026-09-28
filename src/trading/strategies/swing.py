
from dataclasses import dataclass

import pandas as pd


@dataclass
class SwingStrategyConfig:

    # Trend filters
    fast_sma: int = 20
    slow_sma: int = 50

    # Momentum filters
    rsi_min: float = 50
    rsi_max: float = 65

    # Volume and trend strength
    min_relative_volume: float = 1.0
    min_adx: float = 20

    # Exit parameters
    rsi_exit: float = 45
    atr_multiplier: float = 2.0
    max_holding_days: int = 20


class SwingStrategy:

    def __init__(
        self,
        config: SwingStrategyConfig | None = None
    ):
        self.config = config or SwingStrategyConfig()

    def generate_signals(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        df = df.copy()

        c = self.config

        # ====================================================
        # 1. TREND FILTER
        # ====================================================

        trend_condition = (
            (df["Close"] > df[f"SMA_{c.slow_sma}"])
            &
            (
                df[f"SMA_{c.fast_sma}"]
                > df[f"SMA_{c.slow_sma}"]
            )
        )

        # ====================================================
        # 2. MOMENTUM FILTER
        # ====================================================

        momentum_condition = (
            df["RSI_14"].between(
                c.rsi_min,
                c.rsi_max
            )
            &
            (df["MACD_histogram"] > 0)
        )

        # ====================================================
        # 3. VOLUME FILTER
        # ====================================================

        volume_condition = (
            df["relative_volume"]
            > c.min_relative_volume
        )

        # ====================================================
        # 4. TREND STRENGTH
        # ====================================================

        strength_condition = (
            df["ADX"] > c.min_adx
        )

        # ====================================================
        # 5. COMBINE ENTRY CONDITIONS
        # ====================================================

        df["entry_signal"] = (
            trend_condition
            & momentum_condition
            & volume_condition
            & strength_condition
        ).fillna(False)

        # ====================================================
        # 6. MOMENTUM EXIT
        # ====================================================

        df["exit_signal"] = (
            df["RSI_14"] < c.rsi_exit
        ).fillna(False)

        return df
