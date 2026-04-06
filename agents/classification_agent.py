"""
Classification Agent — Categorizes traders into market niches.

Features:
- LLM-powered classification into niches (NBA, Politics, Weather, etc.)
- Rule-based fallback classification
- Confidence scoring
- Bulk classification support
"""

from typing import Optional
from loguru import logger

from agents.base_agent import BaseAgent
from tools.llm_client import classify_text, chat_completion_json
from data.database import upsert_trader, get_traders, get_trades_by_trader
from config import NICHE_CATEGORIES


class ClassificationAgent(BaseAgent):
    """
    Agent that classifies traders into market niches based on their
    trading history and market categories.
    """
    
    # Rule-based keyword mapping for fallback classification
    KEYWORD_MAP = {
        "NBA": ["nba", "basketball", "lakers", "celtics", "playoffs", "mvp", "finals", "warriors", "nets"],
        "NFL": ["nfl", "football", "super bowl", "quarterback", "touchdown", "chiefs", "eagles"],
        "Politics": ["election", "president", "senate", "congress", "vote", "democrat", "republican", "governor", "political", "policy"],
        "Weather": ["weather", "hurricane", "temperature", "storm", "flood", "drought", "climate", "snow", "rain"],
        "Crypto": ["bitcoin", "ethereum", "crypto", "blockchain", "defi", "nft", "token", "btc", "eth", "solana"],
        "Finance": ["stock", "market", "fed", "interest rate", "gdp", "inflation", "s&p", "nasdaq", "treasury", "economic"],
        "Entertainment": ["movie", "oscar", "grammy", "streaming", "box office", "celebrity", "music", "tv show"],
        "Technology": ["ai", "tech", "apple", "google", "startup", "silicon valley", "robotics", "openai"],
        "Science": ["science", "space", "nasa", "research", "discovery", "medical", "vaccine"],
        "World Events": ["war", "peace", "treaty", "un", "global", "international", "conflict"],
        "Sports (Other)": ["soccer", "tennis", "golf", "olympics", "mma", "boxing", "f1", "racing"],
        "Elections": ["primary", "midterm", "ballot", "runoff", "swing state", "electoral", "polling"],
    }
    
    def __init__(self):
        super().__init__(
            name="Trader Classification Agent",
            description="Classifies traders into market niches using LLM and rule-based approaches"
        )
    
    def get_system_prompt(self) -> str:
        return (
            "You are a trader classification specialist. Your job is to analyze "
            "a trader's trading history and classify them into one or more "
            f"market niches. Available niches: {', '.join(NICHE_CATEGORIES)}.\n\n"
            "Classification criteria:\n"
            "- Primary niche: Where they trade most frequently\n"
            "- Consider market titles and categories\n"
            "- Assess confidence based on concentration of trades\n"
            "Respond with JSON: {\"niche\": \"...\", \"confidence\": 0.X, \"reasoning\": \"...\"}"
        )
    
    def execute(self, task: dict) -> dict:
        """
        Execute trader classification.
        
        Task params:
            - action: 'classify_one', 'classify_all', 'reclassify'
            - trader_id: For single classification
            - platform: Optional platform filter
        """
        action = task.get("action", "classify_all")
        
        try:
            if action == "classify_one":
                result = self._classify_single(task.get("trader_id", ""))
            elif action == "classify_all":
                result = self._classify_all(task.get("platform"))
            elif action == "reclassify":
                result = self._reclassify(task.get("platform"))
            else:
                result = {"error": f"Unknown action: {action}"}
            
            self.log_task(True, f"Classification {action}")
            return result
            
        except Exception as e:
            logger.error(f"Classification error: {e}")
            self.log_task(False, str(e))
            return {"error": str(e)}
    
    def _classify_single(self, trader_id: str) -> dict:
        """Classify a single trader into a niche."""
        if not trader_id:
            return {"error": "trader_id is required"}
        
        # Get trader's trades
        trades = get_trades_by_trader(trader_id)
        
        if not trades:
            # Use rule-based on trader ID/name
            result = self._rule_based_classify("")
            return {
                "trader_id": trader_id,
                "niche": result["niche"],
                "confidence": result["confidence"],
                "method": "rule_based_default",
            }
        
        # Build context from trades
        trade_context = self._build_trade_context(trades)
        
        # Try LLM classification first
        try:
            llm_result = classify_text(trade_context, NICHE_CATEGORIES)
            niche = llm_result["category"]
            confidence = llm_result["confidence"]
            method = "llm"
        except Exception as e:
            logger.warning(f"LLM classification failed, using rules: {e}")
            rule_result = self._rule_based_classify(trade_context)
            niche = rule_result["niche"]
            confidence = rule_result["confidence"]
            method = "rule_based"
        
        # Update trader in database
        upsert_trader({
            "trader_id": trader_id,
            "platform": trades[0].get("platform", "polymarket"),
            "niche": niche,
            "niche_confidence": confidence,
        })
        
        return {
            "trader_id": trader_id,
            "niche": niche,
            "confidence": confidence,
            "method": method,
            "trade_count_analyzed": len(trades),
        }
    
    def _classify_all(self, platform: Optional[str] = None) -> dict:
        """Classify all unclassified traders."""
        traders = get_traders(platform=platform)
        
        # Filter unclassified
        unclassified = [t for t in traders if not t.get("niche")]
        
        if not unclassified:
            # Classify all traders anyway (useful for first run)
            unclassified = traders
        
        results = []
        for trader in unclassified:
            result = self._classify_single(trader["trader_id"])
            results.append(result)
        
        # Summary stats
        niche_counts = {}
        for r in results:
            n = r.get("niche", "Unknown")
            niche_counts[n] = niche_counts.get(n, 0) + 1
        
        return {
            "total_classified": len(results),
            "niche_distribution": niche_counts,
            "classifications": results,
        }
    
    def _reclassify(self, platform: Optional[str] = None) -> dict:
        """Reclassify all traders (force refresh)."""
        return self._classify_all(platform)
    
    def _build_trade_context(self, trades: list[dict]) -> str:
        """Build a text context from a trader's trade history for classification."""
        parts = []
        for trade in trades[:20]:  # Limit to recent 20 trades
            title = trade.get("market_title", "")
            category = trade.get("market_category", "")
            if title:
                parts.append(f"Market: {title} (Category: {category})")
        
        return "\n".join(parts) if parts else "No trade details available"
    
    def _rule_based_classify(self, text: str) -> dict:
        """
        Rule-based classification using keyword matching.
        Fallback when LLM is unavailable.
        """
        text_lower = text.lower()
        scores = {}
        
        for niche, keywords in self.KEYWORD_MAP.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scores[niche] = score
        
        if scores:
            best_niche = max(scores, key=scores.get)
            total_keywords = sum(scores.values())
            confidence = min(0.95, scores[best_niche] / max(total_keywords, 1))
            return {"niche": best_niche, "confidence": round(confidence, 2)}
        
        return {"niche": "General", "confidence": 0.3}
