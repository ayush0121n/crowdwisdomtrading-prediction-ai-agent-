"""
Research Agent — RAG-powered research for prediction market events.

Features:
- Apify-powered web scraping for event data
- RAG pipeline integration for contextual research
- News and market data enrichment
- Context-aware responses
"""

from typing import Optional
from loguru import logger

from agents.base_agent import BaseAgent
from tools.llm_client import chat_completion
from tools.scraper import scrape_news, scrape_google_search, scrape_prediction_market_data
from rag.pipeline import enrich_with_scraping, rag_query, ingest_document


class ResearchAgent(BaseAgent):
    """
    Agent that enriches the RAG knowledge base using Apify scraping
    and provides research-backed answers about prediction market events.
    """
    
    def __init__(self):
        super().__init__(
            name="Event Research Agent",
            description="Researches prediction market events using web scraping and RAG"
        )
    
    def get_system_prompt(self) -> str:
        return (
            "You are a prediction market research analyst. Your job is to:\n"
            "1. Research specific events and markets using web data\n"
            "2. Analyze news and information relevant to prediction markets\n"
            "3. Provide context-rich analysis for better trading decisions\n"
            "4. Identify key factors that could influence market outcomes\n\n"
            "Always cite your sources and provide confidence levels for your analysis."
        )
    
    def execute(self, task: dict) -> dict:
        """
        Execute research tasks.
        
        Task params:
            - action: 'research', 'enrich', 'query'
            - topic: Research topic
            - category: Market category
            - question: Question for RAG query
        """
        action = task.get("action", "research")
        
        try:
            if action == "research":
                result = self._research_topic(task)
            elif action == "enrich":
                result = self._enrich_knowledge_base(task)
            elif action == "query":
                result = self._rag_query(task)
            else:
                result = {"error": f"Unknown action: {action}"}
            
            self.log_task(True, f"Research {action}")
            return result
            
        except Exception as e:
            logger.error(f"Research agent error: {e}")
            self.log_task(False, str(e))
            return {"error": str(e)}
    
    def _research_topic(self, task: dict) -> dict:
        """Research a specific topic and ingest findings into RAG."""
        topic = task.get("topic", "prediction markets")
        category = task.get("category", "")
        
        logger.info(f"Researching topic: {topic}")
        
        # Step 1: Scrape news
        news_articles = scrape_news(topic)
        
        # Step 2: Scrape search results
        search_results = scrape_google_search(f"{topic} prediction market")
        
        # Step 3: Get market data
        market_data = scrape_prediction_market_data("polymarket", category or topic)
        market_data.extend(scrape_prediction_market_data("kalshi", category or topic))
        
        # Step 4: Ingest all into RAG
        ingested = []
        
        for article in news_articles:
            docs = ingest_document(
                content=article.get("content", ""),
                source="news",
                title=article.get("title", ""),
                url=article.get("url", ""),
                category=category or topic,
            )
            ingested.extend(docs)
        
        for result in search_results:
            docs = ingest_document(
                content=result.get("snippet", ""),
                source="search",
                title=result.get("title", ""),
                url=result.get("url", ""),
                category=category or topic,
            )
            ingested.extend(docs)
        
        for market in market_data:
            docs = ingest_document(
                content=f"{market.get('title', '')} — {market.get('description', '')}",
                source="market_data",
                title=market.get("title", ""),
                url="",
                category=category or topic,
            )
            ingested.extend(docs)
        
        # Step 5: Generate research summary using LLM
        context = "\n".join([f"- {d.get('title', '')}: {d.get('content', '')[:200]}" for d in ingested[:10]])
        
        summary_prompt = [
            {"role": "system", "content": self.get_system_prompt()},
            {
                "role": "user",
                "content": (
                    f"Summarize the research findings for topic: {topic}\n\n"
                    f"Data collected:\n{context}\n\n"
                    "Provide a concise research summary with key findings, "
                    "market outlook, and relevant factors."
                ),
            },
        ]
        
        summary = chat_completion(summary_prompt, temperature=0.5)
        
        # Remember research (Hermes memory)
        self.remember(f"research_{topic}", {
            "topic": topic,
            "documents_ingested": len(ingested),
            "summary": summary[:500],
        })
        
        return {
            "topic": topic,
            "category": category,
            "news_articles": len(news_articles),
            "search_results": len(search_results),
            "market_events": len(market_data),
            "documents_ingested": len(ingested),
            "summary": summary,
        }
    
    def _enrich_knowledge_base(self, task: dict) -> dict:
        """Enrich the RAG knowledge base for a specific topic."""
        topic = task.get("topic", "prediction markets")
        category = task.get("category", "")
        
        logger.info(f"Enriching knowledge base for: {topic}")
        
        docs = enrich_with_scraping(
            topic=topic,
            category=category,
            scrape_news_flag=True,
            scrape_search_flag=True,
        )
        
        return {
            "topic": topic,
            "documents_added": len(docs),
            "status": "success",
        }
    
    def _rag_query(self, task: dict) -> dict:
        """Answer a question using RAG pipeline."""
        question = task.get("question", task.get("topic", ""))
        category = task.get("category")
        
        if not question:
            return {"error": "question is required"}
        
        result = rag_query(question, category=category)
        
        return {
            "question": question,
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "context_docs_used": result.get("num_context_docs", 0),
        }
