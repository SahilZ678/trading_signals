"""Versioned research experiments; scores remain ordinal selection heuristics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class StrategyExperimentConfig:
    strategy_id: str
    strategy_name: str
    setup_state: str
    entry_policy: str
    exit_policy: str
    enabled_for_paper: bool = False
    ranking_weights: tuple[tuple[str, float], ...] = ()

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["ranking_weights"] = dict(self.ranking_weights)
        return payload


CONFIRMED_BREAKOUT_V1 = StrategyExperimentConfig(
    "confirmed_breakout_v1", "BREAKOUT", "CONFIRMED_BREAKOUT",
    "NEXT_SESSION_CAPPED_BUY_STOP", "ATR_TRAIL_2P5R_TIME_20",
    ranking_weights=(("relative_strength", .20), ("consolidation", .20),
                     ("volume", .15), ("close_location", .15),
                     ("upside_room", .15), ("entry_extension_penalty", -.10),
                     ("gap_penalty", -.05)),
)
BREAKOUT_READY_V1 = StrategyExperimentConfig(
    "breakout_ready_v1", "BREAKOUT_READY", "BREAKOUT_READY",
    "NEXT_SESSION_CAPPED_BUY_STOP", "ATR_TRAIL_2P5R_TIME_20",
    ranking_weights=CONFIRMED_BREAKOUT_V1.ranking_weights,
)
TREND_PULLBACK_V1 = StrategyExperimentConfig(
    "trend_pullback_v1", "PULLBACK", "RECOVERY_TRIGGER_READY",
    "NEXT_SESSION_BUY_LIMIT", "ATR_TRAIL_2P5R_TIME_20",
    ranking_weights=(("relative_strength", .25), ("consolidation", .15),
                     ("volume", .10), ("close_location", .15),
                     ("upside_room", .20), ("entry_extension_penalty", -.10),
                     ("gap_penalty", -.05)),
)
BOLLINGER_SQUEEZE_V1 = StrategyExperimentConfig(
    "bollinger_squeeze_v1", "BOLLINGER_BREAKOUT", "SQUEEZE_EXPANSION",
    "NEXT_SESSION_CAPPED_BUY_STOP", "ATR_TRAIL_2P5R_TIME_20",
    ranking_weights=CONFIRMED_BREAKOUT_V1.ranking_weights,
)

INVERSE_HEAD_SHOULDERS_V1 = StrategyExperimentConfig(
    "inverse_head_shoulders_v1", "INVERSE_HEAD_SHOULDERS", "CONFIRMED_NECKLINE_BREAKOUT",
    "NEXT_SESSION_CAPPED_BUY_STOP", "ATR_TRAIL_MEASURED_MOVE_TIME_20",
    ranking_weights=CONFIRMED_BREAKOUT_V1.ranking_weights,
)

EXPERIMENTS = {
    item.strategy_id: item for item in (
        CONFIRMED_BREAKOUT_V1, BREAKOUT_READY_V1, TREND_PULLBACK_V1,
        BOLLINGER_SQUEEZE_V1, INVERSE_HEAD_SHOULDERS_V1,
    )
}


def source_digest(paths: Iterable[str | Path]) -> str:
    digest = sha256()
    for path in sorted(Path(path) for path in paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def manifest_for(strategies, cfg) -> dict:
    """A reproducible replacement for a Git revision in this non-Git workspace."""
    selected = []
    sources = []
    for strategy in strategies:
        experiment = getattr(strategy, "experiment", None)
        if experiment is not None:
            selected.append(experiment.as_dict())
        source = Path(__import__(strategy.__class__.__module__, fromlist=["__file__"]).__file__)
        sources.append(source)
    sources.extend([Path(__file__), Path(__file__).with_name("setup_quality.py")])
    config = {key: value for key, value in vars(cfg).items() if key != "finnhub_api_key"}
    return {
        "strategy_experiments": selected,
        "config": config,
        "source_digest_sha256": source_digest(sources),
    }
