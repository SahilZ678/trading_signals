"""Keep optional analyst/news/earnings support and explicit missing-data states."""


class ResearchEnricher:
    def __init__(self, scanner):
        self.scanner = scanner

    def earnings(self):
        return self.scanner.upcoming_earnings()

    def enrich(self, signal_record: dict, earnings: dict, available: bool) -> dict:
        return self.scanner.enrich(signal_record, earnings, available)
