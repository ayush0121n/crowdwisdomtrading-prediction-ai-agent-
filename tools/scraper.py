"""
Apify Scraper — Integration with Apify for web scraping.
Used to enrich RAG data with news, articles, and market information.
"""

import json
import uuid
import hashlib
from typing import Optional
from loguru import logger
from config import APIFY_TOKEN

try:
    from apify_client import ApifyClient
    HAS_APIFY = True
except ImportError:
    HAS_APIFY = False
    logger.warning("apify-client not installed — using mock scraping")


# ─────────────────────────────────────────────
# Apify Client Setup
# ─────────────────────────────────────────────

def get_apify_client() -> Optional[object]:
    """Get an Apify client instance."""
    if not HAS_APIFY or not APIFY_TOKEN:
        logger.warning("Apify not configured — using mock data")
        return None
    return ApifyClient(APIFY_TOKEN)


def scrape_google_search(query: str, max_results: int = 10) -> list[dict]:
    """
    Scrape Google search results for a query using Apify.
    
    Args:
        query: Search query string
        max_results: Maximum number of results
    
    Returns:
        List of dicts with 'title', 'url', 'snippet' keys
    """
    client = get_apify_client()
    
    if client is None:
        return _mock_search_results(query)
    
    try:
        logger.info(f"Scraping Google for: {query}")
        
        # Use Apify's Google Search scraper
        run_input = {
            "queries": query,
            "maxPagesPerQuery": 1,
            "resultsPerPage": max_results,
            "languageCode": "en",
            "mobileResults": False,
        }
        
        run = client.actor("apify/google-search-scraper").call(run_input=run_input)
        
        results = []
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            organic = item.get("organicResults", [])
            for r in organic[:max_results]:
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("description", ""),
                    "source": "google_search",
                })
        
        logger.info(f"Found {len(results)} search results for: {query}")
        return results
        
    except Exception as e:
        logger.error(f"Apify Google search failed: {e}")
        return _mock_search_results(query)


def scrape_web_page(url: str) -> dict:
    """
    Scrape content from a web page using Apify.
    
    Args:
        url: URL to scrape
    
    Returns:
        Dict with 'title', 'content', 'url' keys
    """
    client = get_apify_client()
    
    if client is None:
        return _mock_page_content(url)
    
    try:
        logger.info(f"Scraping page: {url}")
        
        run_input = {
            "startUrls": [{"url": url}],
            "maxCrawlDepth": 0,
            "maxCrawlPages": 1,
        }
        
        run = client.actor("apify/web-scraper").call(run_input=run_input)
        
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            return {
                "title": item.get("title", ""),
                "content": item.get("text", item.get("body", "")),
                "url": url,
                "source": "web_scrape",
            }
        
        return _mock_page_content(url)
        
    except Exception as e:
        logger.error(f"Apify page scrape failed: {e}")
        return _mock_page_content(url)


def scrape_news(topic: str, max_articles: int = 10) -> list[dict]:
    """
    Scrape news articles related to a topic using Apify.
    
    Args:
        topic: News topic to search for
        max_articles: Maximum number of articles
    
    Returns:
        List of article dicts
    """
    client = get_apify_client()
    
    if client is None:
        return _mock_news_results(topic)
    
    try:
        logger.info(f"Scraping news for topic: {topic}")
        
        # Use Google News scraper
        run_input = {
            "query": topic,
            "maxItems": max_articles,
            "language": "en",
        }
        
        run = client.actor("apify/google-news-scraper").call(run_input=run_input)
        
        results = []
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            results.append({
                "title": item.get("title", ""),
                "content": item.get("description", item.get("snippet", "")),
                "url": item.get("link", item.get("url", "")),
                "source": "news",
                "published_at": item.get("publishedAt", ""),
                "category": topic,
            })
        
        logger.info(f"Found {len(results)} news articles for: {topic}")
        return results
        
    except Exception as e:
        logger.error(f"Apify news scrape failed: {e}")
        return _mock_news_results(topic)


def scrape_prediction_market_data(platform: str, category: Optional[str] = None) -> list[dict]:
    """
    Scrape prediction market data from Polymarket or Kalshi.
    
    Args:
        platform: 'polymarket' or 'kalshi'
        category: Optional category filter
    
    Returns:
        List of market event dicts
    """
    client = get_apify_client()
    
    if client is None:
        return _mock_market_data(platform, category)
    
    try:
        if platform == "polymarket":
            query = f"site:polymarket.com {category or 'markets'}"
        else:
            query = f"site:kalshi.com {category or 'markets'}"
        
        results = scrape_google_search(query, max_results=15)
        
        # Enrich with page content for top results
        enriched = []
        for r in results[:5]:
            try:
                page = scrape_web_page(r["url"])
                r["full_content"] = page.get("content", "")
                enriched.append(r)
            except Exception:
                enriched.append(r)
        
        return enriched if enriched else results
        
    except Exception as e:
        logger.error(f"Market data scrape failed: {e}")
        return _mock_market_data(platform, category)


# ─────────────────────────────────────────────
# Mock Data (used when Apify is not configured)
# ─────────────────────────────────────────────

def _mock_search_results(query: str) -> list[dict]:
    """Generate mock search results."""
    logger.info(f"Generating mock search results for: {query}")
    
    base_results = [
        {
            "title": f"Analysis: {query} — Latest Market Trends",
            "url": f"https://example.com/analysis/{hashlib.md5(query.encode()).hexdigest()[:8]}",
            "snippet": f"Comprehensive analysis of {query} showing key trends and opportunities in prediction markets. Expert insights on market movements and trader behavior patterns.",
            "source": "mock_search",
        },
        {
            "title": f"Top Traders in {query} Prediction Markets",
            "url": f"https://example.com/traders/{hashlib.md5(query.encode()).hexdigest()[:8]}",
            "snippet": f"A review of the most successful traders in {query} markets, with performance metrics and strategies analysis. Win rates, ROI, and consistency scores.",
            "source": "mock_search",
        },
        {
            "title": f"{query}: What the Data Says About Market Predictions",
            "url": f"https://example.com/data/{hashlib.md5(query.encode()).hexdigest()[:8]}",
            "snippet": f"Data-driven analysis of prediction accuracy in {query} markets. Historical performance review and future outlook. Understanding market dynamics.",
            "source": "mock_search",
        },
    ]
    
    return base_results


def _mock_page_content(url: str) -> dict:
    """Generate mock page content."""
    return {
        "title": f"Article from {url}",
        "content": (
            f"This is enriched content scraped from {url}. "
            "In a production environment, this would contain the actual page content "
            "extracted via Apify. The content provides detailed analysis of prediction markets, "
            "trader performance metrics, and market event outcomes. Key factors include "
            "historical accuracy, market volume, and trader consistency."
        ),
        "url": url,
        "source": "mock_scrape",
    }


def _mock_news_results(topic: str) -> list[dict]:
    """Generate mock news results."""
    logger.info(f"Generating mock news for: {topic}")
    
    return [
        {
            "title": f"Breaking: Major Development in {topic} Markets",
            "content": f"Significant changes in {topic} prediction markets as new data emerges. Traders are adjusting positions based on latest developments. Market volume has increased 25% in the past week.",
            "url": f"https://example.com/news/{topic.lower().replace(' ', '-')}-1",
            "source": "mock_news",
            "published_at": "2024-01-15T10:00:00Z",
            "category": topic,
        },
        {
            "title": f"{topic}: Expert Analysis and Predictions",
            "content": f"Leading analysts weigh in on {topic} prediction markets. Consensus points to interesting opportunities. Historical data suggests patterns that savvy traders are exploiting.",
            "url": f"https://example.com/news/{topic.lower().replace(' ', '-')}-2",
            "source": "mock_news",
            "published_at": "2024-01-14T15:00:00Z",
            "category": topic,
        },
        {
            "title": f"Prediction Market Trends: {topic} Overview",
            "content": f"A comprehensive look at how {topic} markets have evolved. Key metrics show improving accuracy among top traders. New market dynamics are creating opportunities for informed participants.",
            "url": f"https://example.com/news/{topic.lower().replace(' ', '-')}-3",
            "source": "mock_news",
            "published_at": "2024-01-13T08:00:00Z",
            "category": topic,
        },
    ]


def _mock_market_data(platform: str, category: Optional[str] = None) -> list[dict]:
    """Generate mock prediction market data."""
    logger.info(f"Generating mock market data for {platform} ({category})")
    
    cat = category or "General"
    
    if platform == "polymarket":
        markets = [
            {
                "event_id": f"poly_{uuid.uuid4().hex[:12]}",
                "platform": "polymarket",
                "title": f"Will {cat} event X happen by March 2025?",
                "description": f"Market for predicting {cat.lower()} outcomes on Polymarket",
                "category": cat,
                "current_price": 0.65,
                "volume": 150000,
                "status": "active",
            },
            {
                "event_id": f"poly_{uuid.uuid4().hex[:12]}",
                "platform": "polymarket",
                "title": f"{cat} Championship 2025 Winner Prediction",
                "description": f"Predict the winner of the {cat.lower()} championship",
                "category": cat,
                "current_price": 0.42,
                "volume": 89000,
                "status": "active",
            },
        ]
    else:
        markets = [
            {
                "event_id": f"kalshi_{uuid.uuid4().hex[:12]}",
                "platform": "kalshi",
                "title": f"{cat} Event Outcome Prediction on Kalshi",
                "description": f"Binary prediction market for {cat.lower()} event",
                "category": cat,
                "current_price": 0.55,
                "volume": 75000,
                "status": "active",
            },
            {
                "event_id": f"kalshi_{uuid.uuid4().hex[:12]}",
                "platform": "kalshi",
                "title": f"Will {cat} Benchmark Exceed Target?",
                "description": f"Market tracking {cat.lower()} benchmark performance",
                "category": cat,
                "current_price": 0.38,
                "volume": 42000,
                "status": "active",
            },
        ]
    
    return markets
