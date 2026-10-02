from datetime import datetime, timedelta, timezone
import json

import pytest

from trading.research.legacy_scanner import SP500SwingScanner, ScannerConfig
from trading.research.news_context import news_context
from trading.research.candidate_analysis import analyse_candidate, write_news_report


NOW = datetime(2026, 10, 2, 15, tzinfo=timezone.utc)


def article(title="Company updates earnings guidance", age=1, **extra):
    return {"headline": title, "datetime": (NOW - timedelta(days=age)).timestamp(),
            "url": "https://example.com/news", "summary": "Issuer updates its outlook.", **extra}


def scanner(monkeypatch, payload=None):
    service = SP500SwingScanner(ScannerConfig(log_file="", finnhub_api_key=""))
    service.now = NOW
    monkeypatch.setattr(service, "_finnhub", lambda *args: payload)
    return service


def test_news_filters_future_stale_malformed_and_duplicate_articles():
    payload = [article(), article(), article(age=6), article(age=-1),
               article(datetime="broken"), None, {"content": None}]
    result = news_context(payload, "FINNHUB", NOW)
    assert result["news_count_5d"] == 1
    assert result["news_status"] == "AVAILABLE"
    assert json.loads(result["news_articles"])[0]["summary"] == "Issuer updates its outlook."


def test_yahoo_fallback_preserves_evidence_and_does_not_change_scores(monkeypatch, tmp_path):
    service = scanner(monkeypatch)
    class Ticker:
        def __init__(self, symbol):
            assert symbol == "BRK-B"
        def get_news(self, count):
            return [{"content": {"title": "Company faces regulatory investigation",
                     "pubDate": "2026-10-01T14:00:00Z", "summary": "A provider summary.",
                     "canonicalUrl": {"url": "https://example.com/probe"},
                     "provider": {"displayName": "Publisher"}}}]
    monkeypatch.setattr("trading.research.legacy_scanner.yf.Ticker", Ticker)
    enriched = service.enrich({"ticker": "BRK-B", "technical_score": 80}, {}, False)
    assert enriched["research_score"] == 80
    assert enriched["news_source"] == "YAHOO"
    analysis = analyse_candidate(enriched)
    assert analysis["news_topics"] == "LEGAL_REGULATORY"
    assert "exposure" in analysis["news_analysis"]
    path = tmp_path / "news.md"
    write_news_report([enriched], path)
    assert "https://example.com/probe" in path.read_text()
    assert "A provider summary." in path.read_text()


def test_finnhub_success_does_not_call_yahoo(monkeypatch):
    service = scanner(monkeypatch, [article()])
    def unexpected(*args):
        pytest.fail("Yahoo should not be called")
    monkeypatch.setattr("trading.research.legacy_scanner.yf.Ticker", unexpected)
    assert service.company_news("TEST")["news_source"] == "FINNHUB"


def test_empty_feed_and_provider_failure_are_distinct(monkeypatch):
    service = scanner(monkeypatch, [])
    empty = service.company_news("TEST")
    assert empty["news_status"] == "NO_RECENT_NEWS"
    assert empty["news_count_5d"] == 0
    monkeypatch.setattr(service, "_finnhub", lambda *args: None)
    def failed(*args):
        raise RuntimeError("offline")
    monkeypatch.setattr("trading.research.legacy_scanner.yf.Ticker", failed)
    missing = service.company_news("TEST")
    assert missing["news_status"] == "DATA_UNAVAILABLE"
    assert missing["news_count_5d"] is None
    assert "unassessed" in analyse_candidate(missing)["cautions"]


def test_legacy_csv_nan_news_is_unavailable():
    analysis = analyse_candidate({"news_headlines": float("nan")})
    assert analysis["news_status"] == "DATA_UNAVAILABLE"


def test_only_latest_three_articles_are_exported():
    result = news_context([article(age=i, url=f"https://example.com/{i}") for i in range(5)], "FINNHUB", NOW)
    assert result["news_count_5d"] == 5
    assert len(json.loads(result["news_articles"])) == 3
