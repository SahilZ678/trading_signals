"""Preserves exact positions CSV contract and the persistent monitoring state."""
import pandas as pd


class PositionManager:
    def __init__(self, scanner):
        self.scanner = scanner

    def load_positions(self) -> pd.DataFrame:
        return self.scanner.load_holdings()

    def review(self, positions: pd.DataFrame, history: dict,
               earnings: dict, earnings_available: bool,
               position_facts: dict | None = None) -> pd.DataFrame:
        return self.scanner.review_holdings(
            positions, history, earnings, earnings_available, position_facts
        )
