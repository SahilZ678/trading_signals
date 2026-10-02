"""Normalize dated news evidence and flag topics for review, without scoring trades."""
from datetime import datetime, timedelta, timezone
import json
import re


def news_context(payload: list, source: str, now: datetime) -> dict:
    articles, seen = [], set()
    start = now - timedelta(days=5)
    for item in payload:
        if not isinstance(item, dict):
            continue
        content = item.get("content", item)
        if not isinstance(content, dict):
            continue
        try:
            stamp = content.get("datetime", content.get("providerPublishTime"))
            published = (datetime.fromtimestamp(float(stamp), timezone.utc) if stamp is not None
                         else datetime.fromisoformat(content.get("pubDate", "").replace("Z", "+00:00")))
            if published.tzinfo is None or not start <= published <= now:
                continue
        except (TypeError, ValueError, OverflowError, OSError):
            continue
        headline = str(content.get("headline", content.get("title", "")) or "").strip()
        link = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
        url = str(content.get("url", content.get("link", link.get("url", "") if isinstance(link, dict) else "")) or "")
        identity = url or headline.casefold()
        if not headline or identity in seen:
            continue
        seen.add(identity)
        provider = content.get("provider") or {}
        articles.append({"headline": headline, "url": url,
                         "summary": str(content.get("summary", "") or ""),
                         "published_at": published.astimezone(timezone.utc).isoformat(),
                         "publisher": content.get("source", provider.get("displayName", "") if isinstance(provider, dict) else "")})
    articles.sort(key=lambda article: article["published_at"], reverse=True)
    latest = articles[:3]
    return {"news_status": "AVAILABLE" if articles else "NO_RECENT_NEWS",
            "news_source": source, "news_asof": now.isoformat(),
            "news_count_5d": len(articles), "news_headlines": " | ".join(a["headline"] for a in latest),
            "news_urls": " | ".join(a["url"] for a in latest),
            "news_articles": json.dumps(latest)}


def analyse_news(row: dict) -> dict:
    status = row.get("news_status")
    headlines = row.get("news_headlines")
    headlines = headlines if isinstance(headlines, str) else ""
    if not isinstance(status, str):
        status = "AVAILABLE" if headlines else "DATA_UNAVAILABLE"
    topics = []
    # These are topic flags, not sentiment labels or verified event claims.
    rules = [
        (r"earnings|guidance|revenue|profit", "EARNINGS_GUIDANCE", "Check reported results, guidance and the issuer's event date"),
        (r"lawsuit|litigation|probe|investigation|recall|regulator", "LEGAL_REGULATORY", "Review legal or regulatory exposure before entry"),
        (r"merger|acquisition|takeover|buyout", "M_AND_A", "Check deal terms and potential gap risk"),
        (r"downgrade|upgrade|price target|analyst", "ANALYST_ACTION", "Review the analyst rationale; an opinion is not confirmation of the setup"),
        (r"dividend|buyback|repurchase|offering|dilution", "CAPITAL_ACTION", "Check capital-action terms and relevant dates"),
    ]
    for pattern, topic, implication in rules:
        if re.search(pattern, headlines, re.IGNORECASE):
            topics.append((topic, implication))
    if status == "AVAILABLE":
        analysis = "; ".join(implication for _, implication in topics) or "Review the linked coverage for a company-specific catalyst"
        analysis += ". Headline topic flags only; relevance and market impact require article review."
    elif status == "NO_RECENT_NEWS":
        analysis = "No dated articles found in the provider's returned five-day sample; this does not verify absence of catalysts."
    else:
        analysis = "News unavailable; catalyst and headline risk have not been assessed."
    return {"news_status": status, "news_source": row.get("news_source", ""),
            "news_asof": row.get("news_asof", ""), "news_count_5d": row.get("news_count_5d"),
            "news_headlines": headlines, "news_urls": row.get("news_urls", ""),
            "news_articles": row.get("news_articles", "[]"),
            "news_topics": " | ".join(topic for topic, _ in topics), "news_analysis": analysis}
