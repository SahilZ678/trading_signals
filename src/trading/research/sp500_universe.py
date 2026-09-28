"""Universe service: delegates to the tested cache/snapshot implementation."""
import pandas as pd


class SP500Universe:
    def __init__(self, scanner):
        self.scanner = scanner

    def load(self) -> pd.DataFrame:
        return self.scanner.load_universe()
