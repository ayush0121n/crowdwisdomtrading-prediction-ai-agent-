"""
FastAPI Routes — REST API endpoints for the prediction AI agent system.

Endpoints:
- /api/traders — Trader discovery and management
- /api/classify — Trader classification
- /api/research — Research and RAG
- /api/chat — Conversational interface
- /api/learning — Learning loop operations
- /api/health — System health check
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from loguru import logger

from agents.polymarket_agent import PolymarketAgent
from agents.kalshi_agent import KalshiAgent
from agents.classification_agent import ClassificationAgent
from agents.research_agent import ResearchAgent
from agents.chat_agent import ChatAgent
from agents.learning_loop import LearningLoopAgent
from data.database import get_traders, get_learning_stats


# ─────────────────────────────────────────────
# Pydantic Models
# ─────────────────────────────────────────────

class DiscoverRequest(BaseModel):
    platform: str = Field("polymarket", description="Platform: 'polymarket' or 'kalshi'")
    category: Optional[str] = Field(None, description="Market category/niche filter")
    limit: int = Field(20, ge=1, le=100, description="Max traders to return")
    min_win_rate: float = Field(55.0, ge=0, le=100, description="Minimum win rate")

class ClassifyRequest(BaseModel):
    trader_id: Optional[str] = Field(None, description="Specific trader ID to classify")
    platform: Optional[str] = Field(None, description="Platform filter")
    action: str = Field("classify_all", description="'classify_one' or 'classify_all'")

class ResearchRequest(BaseModel):
    topic: str = Field(..., description="Research topic")
    category: Optional[str] = Field(None, description="Category filter")
    action: str = Field("research", description="'research', 'enrich', or 'query'")

class ChatRequest(BaseModel):
    message: str = Field(..., description="User message")
    session_id: Optional[str] = Field(None, description="Session ID for multi-turn")

class PredictionRequest(BaseModel):
    trader_id: str = Field(..., description="Trader ID")
    market_title: Optional[str] = Field("General Market", description="Market title")

class ResolveRequest(BaseModel):
    prediction_id: str = Field(..., description="Prediction ID to resolve")
    actual_outcome: str = Field(..., description="Actual outcome: 'win' or 'loss'")

class LearningRequest(BaseModel):
    action: str = Field("get_stats", description="Learning action")
    trader_id: Optional[str] = None
    prediction_id: Optional[str] = None
    actual_outcome: Optional[str] = None


# ─────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────

app = FastAPI(
    title="CrowdWisdom Prediction AI Agent",
    description=(
        "Multi-agent system for prediction market intelligence. "
        "Discover profitable traders, classify niches, research events, "
        "and get AI-powered trading recommendations."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agents (singleton instances)
polymarket_agent = PolymarketAgent()
kalshi_agent = KalshiAgent()
classification_agent = ClassificationAgent()
research_agent = ResearchAgent()
chat_agent = ChatAgent()
learning_agent = LearningLoopAgent()


# ─────────────────────────────────────────────
# Health & Status
# ─────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    """Root endpoint with system overview."""
    return {
        "name": "CrowdWisdom Prediction AI Agent",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "docs": "/docs",
            "traders": "/api/traders",
            "discover": "/api/traders/discover",
            "classify": "/api/classify",
            "research": "/api/research",
            "chat": "/api/chat",
            "learning": "/api/learning",
        },
    }


@app.get("/api/health", tags=["Health"])
def health_check():
    """System health check with component status."""
    stats = get_learning_stats()
    return {
        "status": "healthy",
        "components": {
            "database": "connected",
            "polymarket_agent": "ready",
            "kalshi_agent": "ready",
            "classification_agent": "ready",
            "research_agent": "ready",
            "chat_agent": "ready",
            "learning_loop": "ready",
        },
        "stats": stats,
    }


# ─────────────────────────────────────────────
# Trader Discovery
# ─────────────────────────────────────────────

@app.post("/api/traders/discover", tags=["Traders"])
def discover_traders(request: DiscoverRequest):
    """Discover profitable traders on a prediction market platform."""
    logger.info(f"API: Discover traders on {request.platform}")
    
    agent = polymarket_agent if request.platform == "polymarket" else kalshi_agent
    
    result = agent.execute({
        "action": "discover",
        "category": request.category,
        "limit": request.limit,
        "min_win_rate": request.min_win_rate,
    })
    
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])
    
    return result


@app.get("/api/traders", tags=["Traders"])
def list_traders(
    platform: Optional[str] = Query(None, description="Filter by platform"),
    niche: Optional[str] = Query(None, description="Filter by niche"),
    profitable_only: bool = Query(False, description="Only profitable traders"),
    limit: int = Query(50, ge=1, le=200, description="Max results"),
):
    """List traders with optional filters."""
    traders = get_traders(
        platform=platform,
        niche=niche,
        profitable_only=profitable_only,
        limit=limit,
    )
    return {"traders": traders, "count": len(traders)}


@app.get("/api/traders/top", tags=["Traders"])
def get_top_traders(
    niche: Optional[str] = Query(None, description="Niche filter"),
    limit: int = Query(10, ge=1, le=50),
):
    """Get top performing traders across all platforms."""
    poly_result = polymarket_agent.execute({
        "action": "get_top",
        "category": niche,
        "limit": limit,
    })
    
    kalshi_result = kalshi_agent.execute({
        "action": "get_top",
        "category": niche,
        "limit": limit,
    })
    
    all_traders = poly_result.get("top_traders", []) + kalshi_result.get("top_traders", [])
    all_traders.sort(key=lambda x: x.get("win_rate", 0), reverse=True)
    
    return {
        "niche": niche,
        "top_traders": all_traders[:limit],
        "count": len(all_traders[:limit]),
    }


# ─────────────────────────────────────────────
# Classification
# ─────────────────────────────────────────────

@app.post("/api/classify", tags=["Classification"])
def classify_traders(request: ClassifyRequest):
    """Classify traders into market niches."""
    logger.info(f"API: Classify traders (action={request.action})")
    
    result = classification_agent.execute({
        "action": request.action,
        "trader_id": request.trader_id,
        "platform": request.platform,
    })
    
    return result


# ─────────────────────────────────────────────
# Research
# ─────────────────────────────────────────────

@app.post("/api/research", tags=["Research"])
def research_topic(request: ResearchRequest):
    """Research a topic using Apify scraping and RAG pipeline."""
    logger.info(f"API: Research '{request.topic}'")
    
    task = {
        "action": request.action,
        "topic": request.topic,
        "category": request.category,
    }
    
    if request.action == "query":
        task["question"] = request.topic
    
    result = research_agent.execute(task)
    return result


# ─────────────────────────────────────────────
# Chat
# ─────────────────────────────────────────────

@app.post("/api/chat", tags=["Chat"])
def chat(request: ChatRequest):
    """Send a message to the AI chat agent."""
    logger.info(f"API: Chat message: {request.message[:50]}...")
    
    result = chat_agent.execute({
        "message": request.message,
        "session_id": request.session_id,
    })
    
    return result


@app.post("/api/chat/reset", tags=["Chat"])
def reset_chat():
    """Reset chat conversation history."""
    chat_agent.reset_conversation()
    return {"status": "conversation_reset"}


# ─────────────────────────────────────────────
# Learning Loop
# ─────────────────────────────────────────────

@app.post("/api/learning/predict", tags=["Learning"])
def make_prediction(request: PredictionRequest):
    """Create a prediction about a trader's performance."""
    result = learning_agent.execute({
        "action": "predict",
        "trader_id": request.trader_id,
        "market_title": request.market_title,
    })
    return result


@app.post("/api/learning/resolve", tags=["Learning"])
def resolve_pred(request: ResolveRequest):
    """Resolve a prediction with actual outcome."""
    result = learning_agent.execute({
        "action": "resolve",
        "prediction_id": request.prediction_id,
        "actual_outcome": request.actual_outcome,
    })
    return result


@app.get("/api/learning/stats", tags=["Learning"])
def learning_stats():
    """Get learning loop statistics."""
    return learning_agent.execute({"action": "get_stats"})


@app.post("/api/learning/loop", tags=["Learning"])
def run_learning_loop():
    """Run a full learning loop iteration (predict → resolve → update)."""
    return learning_agent.execute({"action": "full_loop"})


@app.post("/api/learning/analyze", tags=["Learning"])
def analyze_learning():
    """Analyze learning loop performance and get insights."""
    return learning_agent.execute({"action": "analyze"})
