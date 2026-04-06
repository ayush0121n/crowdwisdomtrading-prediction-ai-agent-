"""
Configuration module for the Prediction AI Agent system.
Loads environment variables and provides centralized config.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger

# Project root directory
PROJECT_ROOT = Path(__file__).parent

# Load .env file
env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()  # Try default locations

# ─────────────────────────────────────────────
# OpenRouter Configuration
# ─────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct:free")

# ─────────────────────────────────────────────
# Apify Configuration
# ─────────────────────────────────────────────
APIFY_TOKEN = os.getenv("APIFY_TOKEN", "")

# ─────────────────────────────────────────────
# Database Configuration
# ─────────────────────────────────────────────
DATABASE_DIR = PROJECT_ROOT / "data"
DATABASE_DIR.mkdir(exist_ok=True)
DATABASE_PATH = DATABASE_DIR / "prediction_agent.db"

# ─────────────────────────────────────────────
# API Configuration
# ─────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# ─────────────────────────────────────────────
# Logging Configuration
# ─────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Configure loguru
logger.add(
    LOG_DIR / "agent_{time}.log",
    rotation="10 MB",
    retention="7 days",
    level=LOG_LEVEL,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
)

# ─────────────────────────────────────────────
# RAG Configuration
# ─────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", OPENROUTER_MODEL)
RAG_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "500"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))

# ─────────────────────────────────────────────
# Niche Categories
# ─────────────────────────────────────────────
NICHE_CATEGORIES = [
    "NBA",
    "NFL",
    "Politics",
    "Weather",
    "Crypto",
    "Finance",
    "Entertainment",
    "Technology",
    "Science",
    "World Events",
    "Sports (Other)",
    "Elections",
]

# ─────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────
def validate_config():
    """Validate that required configuration is present."""
    warnings = []
    if not OPENROUTER_API_KEY:
        warnings.append("OPENROUTER_API_KEY is not set — LLM features will use mock responses")
    if not APIFY_TOKEN:
        warnings.append("APIFY_TOKEN is not set — scraping features will use mock data")
    
    for w in warnings:
        logger.warning(w)
    
    return len(warnings) == 0


# Run validation on import
config_valid = validate_config()
