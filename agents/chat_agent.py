"""
Chat Agent — Conversational interface for prediction market intelligence.

Features:
- Natural language chat interface
- Integrates trader data, RAG context, and analytics
- Multi-turn conversation support
- Smart routing to appropriate data sources
"""

import json
from typing import Optional
from loguru import logger

from agents.base_agent import BaseAgent
from tools.llm_client import chat_completion
from data.database import get_traders, get_trades_by_trader, get_learning_stats
from rag.pipeline import rag_query, retrieve


class ChatAgent(BaseAgent):
    """
    Conversational agent that answers user questions about traders,
    markets, and predictions using all available data sources.
    """
    
    def __init__(self):
        super().__init__(
            name="Chat Agent",
            description="Conversational interface for prediction market intelligence"
        )
        self.conversation_history: list[dict] = []
    
    def get_system_prompt(self) -> str:
        return (
            "You are CrowdWisdom AI — a prediction market intelligence assistant. "
            "You help users find profitable traders to copy, understand market trends, "
            "and make informed decisions in prediction markets like Polymarket and Kalshi.\n\n"
            "Your knowledge includes:\n"
            "- Trader performance data (win rates, ROI, consistency)\n"
            "- Market event analysis and research\n"
            "- Niche specialization mapping (NBA, Politics, Weather, Crypto, etc.)\n"
            "- Historical prediction accuracy\n\n"
            "Guidelines:\n"
            "- Always cite specific data when available (win rate, ROI, etc.)\n"
            "- Recommend traders based on objective metrics\n"
            "- Warn about risks and limitations\n"
            "- Be concise but thorough\n"
            "- If you don't have data, say so honestly"
        )
    
    def execute(self, task: dict) -> dict:
        """
        Process a chat message.
        
        Task params:
            - message: User message
            - session_id: Optional session ID for multi-turn
        """
        message = task.get("message", "")
        
        if not message:
            return {"error": "message is required", "response": "Please provide a message."}
        
        try:
            response = self._process_message(message)
            self.log_task(True, f"Chat: {message[:50]}...")
            return response
        except Exception as e:
            logger.error(f"Chat agent error: {e}")
            self.log_task(False, str(e))
            return {"error": str(e), "response": "Sorry, I encountered an error. Please try again."}
    
    def _process_message(self, message: str) -> dict:
        """Process a user message and generate response."""
        logger.info(f"Processing chat: {message[:100]}")
        
        # Detect intent
        intent = self._detect_intent(message)
        
        # Gather context based on intent
        context = self._gather_context(message, intent)
        
        # Build conversation messages
        messages = self._build_messages(message, context, intent)
        
        # Generate response
        response = chat_completion(messages, temperature=0.6)
        
        # Update conversation history
        self.conversation_history.append({"role": "user", "content": message})
        self.conversation_history.append({"role": "assistant", "content": response})
        
        # Keep history manageable
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
        
        return {
            "response": response,
            "intent": intent,
            "context_used": bool(context),
            "conversation_length": len(self.conversation_history),
        }
    
    def _detect_intent(self, message: str) -> str:
        """Detect the user's intent from their message."""
        msg_lower = message.lower()
        
        # Trader-related queries
        if any(kw in msg_lower for kw in ["trader", "copy", "follow", "who should", "best trader", "top trader"]):
            return "trader_recommendation"
        
        # Niche/category queries
        if any(kw in msg_lower for kw in ["nba", "politics", "weather", "crypto", "finance", "sports"]):
            return "niche_query"
        
        # Performance queries
        if any(kw in msg_lower for kw in ["win rate", "roi", "performance", "profit", "accurate"]):
            return "performance_query"
        
        # Market/event queries
        if any(kw in msg_lower for kw in ["market", "event", "prediction", "outcome"]):
            return "market_query"
        
        # Learning/system queries
        if any(kw in msg_lower for kw in ["accuracy", "learning", "system", "how does"]):
            return "system_query"
        
        return "general"
    
    def _gather_context(self, message: str, intent: str) -> str:
        """Gather relevant context based on intent."""
        context_parts = []
        
        if intent in ("trader_recommendation", "niche_query"):
            # Extract niche from message
            niche = self._extract_niche(message)
            
            # Get top traders
            traders = get_traders(
                niche=niche,
                profitable_only=True,
                limit=10,
            )
            
            if traders:
                context_parts.append("=== TOP TRADERS ===")
                for t in traders[:5]:
                    context_parts.append(
                        f"• {t.get('display_name', t['trader_id'][:12])} "
                        f"({t['platform']}) — "
                        f"Win Rate: {t['win_rate']:.1f}%, "
                        f"ROI: {t.get('roi', 0):.1f}%, "
                        f"Trades: {t['total_trades']}, "
                        f"Niche: {t.get('niche', 'N/A')}, "
                        f"Consistency: {t.get('consistency_score', 0):.2f}"
                    )
            else:
                # Try without niche filter
                traders = get_traders(profitable_only=True, limit=5)
                if traders:
                    context_parts.append("=== TOP TRADERS (all categories) ===")
                    for t in traders[:5]:
                        context_parts.append(
                            f"• {t.get('display_name', t['trader_id'][:12])} "
                            f"({t['platform']}) — "
                            f"Win Rate: {t['win_rate']:.1f}%, "
                            f"Niche: {t.get('niche', 'N/A')}"
                        )
        
        if intent in ("performance_query", "trader_recommendation"):
            # Get overall stats
            stats = get_learning_stats()
            if stats["total_predictions"] > 0:
                context_parts.append(
                    f"\n=== SYSTEM PERFORMANCE ===\n"
                    f"Total Predictions: {stats['total_predictions']}\n"
                    f"Accuracy: {stats['accuracy_percent']:.1f}%\n"
                    f"Learning Entries: {stats['total_feedback_entries']}"
                )
        
        if intent == "system_query":
            stats = get_learning_stats()
            context_parts.append(
                f"\n=== SYSTEM STATUS ===\n"
                f"Predictions tracked: {stats['total_predictions']}\n"
                f"Resolved: {stats['resolved_predictions']}\n"
                f"Accuracy: {stats['accuracy_percent']:.1f}%\n"
                f"Learning feedback entries: {stats['total_feedback_entries']}"
            )
        
        # Always try RAG retrieval for additional context
        try:
            rag_results = retrieve(message, top_k=3)
            if rag_results:
                context_parts.append("\n=== RESEARCH CONTEXT ===")
                for doc in rag_results[:3]:
                    context_parts.append(
                        f"[{doc.get('title', 'Source')}]: {doc.get('content', '')[:300]}"
                    )
        except Exception as e:
            logger.debug(f"RAG retrieval skipped: {e}")
        
        return "\n".join(context_parts) if context_parts else ""
    
    def _build_messages(self, message: str, context: str, intent: str) -> list[dict]:
        """Build the full message list for the LLM."""
        messages = [{"role": "system", "content": self.get_system_prompt()}]
        
        # Add recent conversation history
        for entry in self.conversation_history[-6:]:
            messages.append(entry)
        
        # Add context-enriched user message
        if context:
            user_content = (
                f"[Data Context]\n{context}\n\n"
                f"[User Question]\n{message}\n\n"
                "Use the data context above to provide a specific, data-driven answer."
            )
        else:
            user_content = message
        
        messages.append({"role": "user", "content": user_content})
        
        return messages
    
    def _extract_niche(self, message: str) -> Optional[str]:
        """Extract niche/category from user message."""
        msg_lower = message.lower()
        
        niche_map = {
            "nba": "NBA",
            "basketball": "NBA",
            "nfl": "NFL",
            "football": "NFL",
            "politic": "Politics",
            "election": "Politics",
            "president": "Politics",
            "weather": "Weather",
            "climate": "Weather",
            "crypto": "Crypto",
            "bitcoin": "Crypto",
            "ethereum": "Crypto",
            "finance": "Finance",
            "stock": "Finance",
            "sport": "Sports (Other)",
            "entertainment": "Entertainment",
            "tech": "Technology",
        }
        
        for keyword, niche in niche_map.items():
            if keyword in msg_lower:
                return niche
        
        return None
    
    def chat(self, message: str) -> str:
        """Simple chat interface — returns just the response text."""
        result = self.execute({"message": message})
        return result.get("response", "I couldn't generate a response. Please try again.")
    
    def reset_conversation(self):
        """Reset conversation history."""
        self.conversation_history = []
        logger.info("Chat conversation reset")
