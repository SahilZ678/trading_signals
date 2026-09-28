import numpy as np
import pandas as pd
import pytest

from trading.backtesting.portfolio import PortfolioBacktester
from trading.research.candidate_selector import CandidateSelector, extension_flags
from trading.research.config import ScannerConfig
from trading.research.experiments import manifest_for
from trading.research.indicator_engine import IndicatorEngine
from trading.strategies.bollinger_breakout import BollingerBreakoutStrategy
from trading.strategies.breakout import BreakoutStrategy
from trading.strategies.breakout_ready import BreakoutReadyStrategy
from trading.strategies.pullback import PullbackStrategy


def _features(rows=30):
    index = pd.bdate_range("2024-01-02", periods=rows)
    frame = pd.DataFrame(index=index)
    frame["Open"] = 99.8
    frame["High"] = 101.0
    frame["Low"] = 98.8
    frame["Close"] = 100.0
    frame["Volume"] = 1_000_000.
    frame["atr14"] = 2.
    frame["ema20"] = 100.
    frame["sma20"] = 99.
    frame["sma50"] = 95.
    frame["sma200"] = 90.
    frame["rsi14"] = 60.
    frame["macd_hist"] = 1.
    frame["return20"] = .03
    frame["spy_return20"] = .01
    frame["rel_volume"] = 1.1
    frame["recent_low5"] = 99.
    frame["prior_20d_high"] = 100.
    frame["prior_high_63"] = np.nan
    frame["prior_high_126"] = np.nan
    frame["prior_high_252"] = np.nan
    frame["prior_range_20_atr"] = 5.
    frame["bb_upper"] = 100.5
    frame["bb_width"] = .10
    frame["bb_width_percentile_126"] = .10
    return frame


def test_indicator_quality_features_are_causal_on_prefixes():
    index = pd.bdate_range("2022-01-03", periods=300)
    close = 100 + np.cumsum(np.sin(np.arange(300) / 9) + .15)
    raw = pd.DataFrame({
        "Open": close - .3, "High": close + 1, "Low": close - 1,
        "Close": close, "Volume": 1_000_000 + np.arange(300) * 100,
    }, index=index)
    full = IndicatorEngine().calculate(raw)
    columns = ["prior_high_20", "prior_high_63", "prior_high_126", "prior_high_252",
               "prior_low_20", "prior_range_5_atr", "prior_range_20_atr",
               "prior_range_20_pct", "range_contraction_ratio", "bb_width_percentile_126"]
    for cutoff in (252, 275, 300):
        partial = IndicatorEngine().calculate(raw.iloc[:cutoff])
        pd.testing.assert_frame_equal(partial[columns], full.iloc[:cutoff][columns])


def test_breakout_ready_and_confirmed_breakout_are_distinct_states():
    cfg = ScannerConfig()
    ready = _features()
    ready["recent_low5"] = 98.5
    ready.loc[ready.index[-1], ["Open", "High", "Low", "Close"]] = [99.4, 100., 98.8, 99.5]
    ready_signal = BreakoutReadyStrategy(cfg).latest_signal("TEST", ready)
    assert ready_signal is not None
    assert ready_signal.strategy_id == "breakout_ready_v1"
    assert ready_signal.setup_state == "BREAKOUT_READY"
    assert ready_signal.entry_trigger > ready["prior_20d_high"].iloc[-1]

    confirmed = ready.copy()
    confirmed.loc[confirmed.index[-1], ["Open", "High", "Low", "Close"]] = [100., 101.2, 99.8, 101.]
    confirmed_signal = BreakoutStrategy(cfg).latest_signal("TEST", confirmed)
    assert confirmed_signal is not None
    assert confirmed_signal.strategy_id == "confirmed_breakout_v1"
    assert confirmed_signal.setup_state == "CONFIRMED_BREAKOUT"
    assert BreakoutReadyStrategy(cfg).latest_signal("TEST", confirmed) is None


def test_pullback_observation_requires_recovery_before_it_becomes_an_order():
    cfg = ScannerConfig()
    observed = _features()
    observed.loc[observed.index[-1], ["Open", "High", "Low", "Close"]] = [100., 100.2, 99.5, 99.8]
    output = PullbackStrategy(cfg).generate_signals(observed)
    assert bool(output["setup_observed"].iloc[-1])
    assert not bool(output["signal"].iloc[-1])

    recovered = observed.copy()
    recovered.loc[recovered.index[-1], ["Open", "High", "Low", "Close"]] = [100., 100.8, 99.5, 100.5]
    signal = PullbackStrategy(cfg).latest_signal("TEST", recovered)
    assert signal is not None
    assert signal.setup_state == "RECOVERY_TRIGGER_READY"
    assert signal.order_type == "BUY_LIMIT"


def test_squeeze_requires_prior_compression_and_current_expansion():
    cfg = ScannerConfig()
    frame = _features()
    previous, current = frame.index[-2:]
    frame.loc[previous, ["Close", "bb_upper", "bb_width_percentile_126", "bb_width"]] = [100., 100.5, .15, .1]
    frame.loc[current, ["Close", "High", "Low", "bb_upper", "bb_width"]] = [101., 101.2, 99.6, 100.5, .2]
    signal = BollingerBreakoutStrategy(cfg).latest_signal("TEST", frame)
    assert signal is not None
    assert signal.strategy_id == "bollinger_squeeze_v1"
    assert signal.setup_state == "SQUEEZE_EXPANSION"

    unsqueezed = frame.copy()
    unsqueezed.loc[previous, "bb_width_percentile_126"] = .5
    assert BollingerBreakoutStrategy(cfg).latest_signal("TEST", unsqueezed) is None


def test_extension_uses_maximum_entry_price_not_signal_trigger():
    cfg = ScannerConfig(max_entry_extension_atr=2.)
    row = {
        "close": 101., "ema20": 100., "sma20": 100., "atr14": 2.,
        "entry_trigger": 101., "max_entry_price": 105.,
    }
    flags = extension_flags(row, cfg)
    assert "ENTRY_EMA20_ATR_EXTENSION" in flags


def test_selection_score_is_primary_ordinal_rank_and_is_explained():
    cfg = ScannerConfig()
    selector = CandidateSelector(cfg)
    rows = [
        {"ticker": "LOW", "strategy": "BREAKOUT", "selection_score": 20.,
         "technical_score": 100., "signal_score": 100., "avg_dollar_volume": 1e9},
        {"ticker": "HIGH", "strategy": "BREAKOUT", "selection_score": 80.,
         "technical_score": 65., "signal_score": 65., "avg_dollar_volume": 1e6},
    ]
    assert [row["ticker"] for row in selector.ordered(rows)] == ["HIGH", "LOW"]
    output = BreakoutStrategy(cfg).generate_signals(_features())
    assert {"selection_score", "selection_volume", "selection_gap_penalty",
            "upside_room_class", "entry_extension_class"}.issubset(output.columns)


def test_manifest_versions_selected_experiments_and_source():
    cfg = ScannerConfig()
    strategies = [BreakoutStrategy(cfg), BreakoutReadyStrategy(cfg), PullbackStrategy(cfg)]
    manifest = manifest_for(strategies, cfg)
    assert [item["strategy_id"] for item in manifest["strategy_experiments"]] == [
        "confirmed_breakout_v1", "breakout_ready_v1", "trend_pullback_v1"
    ]
    assert len(manifest["source_digest_sha256"]) == 64


def test_shared_account_requires_one_experiment_at_a_time():
    cfg = ScannerConfig()
    with pytest.raises(ValueError, match="one strategy experiment"):
        PortfolioBacktester(cfg, technical_only=True).run(
            {}, pd.DataFrame(columns=["ticker", "sector", "cik"]),
            [BreakoutStrategy(cfg), PullbackStrategy(cfg)], "2024-01-01", "2024-01-02"
        )
