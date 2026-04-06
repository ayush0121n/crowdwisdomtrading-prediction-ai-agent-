# 🧠 CrowdWisdom Prediction AI Agent

> Multi-Agent System for Prediction Market Intelligence — Discover profitable traders, classify niches, research events, and get AI-powered copy-trading recommendations.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com)
[![OpenRouter](https://img.shields.io/badge/LLM-OpenRouter-purple.svg)](https://openrouter.ai)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Setup & Installation](#-setup--installation)
- [How to Run](#-how-to-run)
- [API Reference](#-api-reference)
- [Example Outputs](#-example-outputs)
- [Project Structure](#-project-structure)
- [Learning Loop](#-learning-loop)
- [License](#-license)

---

## 🎯 Overview

CrowdWisdom Prediction AI Agent is a **multi-agent backend system** that:

1. **Discovers** profitable traders on **Polymarket** and **Kalshi** prediction markets
2. **Classifies** traders into niches (NBA, Politics, Crypto, Weather, etc.)
3. **Researches** events using **Apify web scraping** + **RAG pipeline**
4. **Enables chat** to discuss which traders to copy
5. **Learns continuously** via a closed learning loop (Hermes-inspired)

Built as an internship assessment for **CrowdWisdomTrading**, showcasing production-ready agent architecture.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    FastAPI REST Layer                         │
│     /traders  /classify  /research  /chat  /learning         │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────────┐ ┌─────────────┐ ┌──────────────────────┐   │
│  │ Polymarket   │ │ Kalshi      │ │ Classification       │   │
│  │ Discovery    │ │ Discovery   │ │ Agent (LLM + Rules)  │   │
│  │ Agent        │ │ Agent       │ │                      │   │
│  └──────┬──────┘ └──────┬──────┘ └──────────┬───────────┘   │
│         │               │                    │               │
│  ┌──────▼───────────────▼────────────────────▼───────────┐   │
│  │              Shared Data Layer (SQLite)                │   │
│  │   traders │ trades │ predictions │ feedback │ rag_docs │   │
│  └──────┬───────────────┬────────────────────┬───────────┘   │
│         │               │                    │               │
│  ┌──────▼──────┐ ┌──────▼──────┐ ┌──────────▼───────────┐   │
│  │ Research    │ │ Chat Agent  │ │ Learning Loop Agent   │   │
│  │ Agent (RAG) │ │ (NLP chat)  │ │ (Closed feedback)     │   │
│  └──────┬──────┘ └─────────────┘ └──────────────────────┘   │
│         │                                                    │
│  ┌──────▼──────────────────────────────────────────────┐     │
│  │              RAG Pipeline                           │     │
│  │  Apify Scraping → Chunking → Embedding → Retrieval  │     │
│  └─────────────────────────────────────────────────────┘     │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐     │
│  │         OpenRouter LLM (Mistral / Llama / etc.)     │     │
│  └──────────────────────────────────────────────────────┘     │
└──────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

### 🔍 Trader Discovery Agents
- **Polymarket Agent** — Discovers profitable wallets on Polymarket
- **Kalshi Agent** — Discovers profitable accounts on Kalshi
- Calculates: win rate, ROI, consistency score, risk score
- Filters for consistently profitable traders

### 🏷️ Trader Classification
- **LLM-powered** classification (via OpenRouter)
- **Rule-based fallback** with keyword matching
- Categories: NBA, NFL, Politics, Weather, Crypto, Finance, Entertainment, etc.
- Confidence scoring for classification quality

### 🔬 Event Research (RAG)
- **Apify integration** for web scraping (news, search results, market data)
- **RAG pipeline**: chunk → embed → retrieve → generate
- Lightweight hash-based embeddings (no external API needed)
- Context-enriched LLM responses

### 💬 Chat Agent
- Natural language interface: _"Which trader should I copy for NBA?"_
- Intent detection and smart context gathering
- Multi-turn conversation with history
- Data-driven responses with specific metrics

### 🔄 Closed Learning Loop (Hermes-Inspired)
- **Predictions**: Bayesian probability estimation for trader outcomes
- **Resolution**: Track predictions vs actual outcomes
- **Score Updates**: EMA-based dynamic trader score adjustments
- **Analytics**: Per-niche accuracy tracking and system insights
- **Self-improvement**: System accuracy improves over time

### 🌐 REST API (FastAPI)
- Full Swagger documentation at `/docs`
- All features accessible via HTTP endpoints
- CORS enabled for frontend integration

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Agent Framework | Hermes-inspired architecture (BaseAgent + memory + learning) |
| LLM Provider | OpenRouter (free models: Mistral, Llama, etc.) |
| Web Scraping | Apify |
| API Framework | FastAPI + Uvicorn |
| Database | SQLite (lightweight, no setup needed) |
| RAG | Custom pipeline (chunking + hash embeddings + cosine similarity) |
| Logging | Loguru + structured file logging |
| CLI | Rich (pretty tables and panels) |

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10 or higher
- pip (Python package manager)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/prediction-ai-agent.git
cd prediction-ai-agent
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
# Copy the example env file
cp .env.example .env

# Edit .env with your keys
# OPENROUTER_API_KEY — Get free at https://openrouter.ai
# APIFY_TOKEN — Get free at https://apify.com
```

> **Note**: The system works **without API keys** using mock data — perfect for testing!

---

## ▶️ How to Run

### Interactive Menu
```bash
python main.py
```

### Full Demo Pipeline
```bash
python main.py --demo
```
Runs all 6 steps: discover → classify → research → learn → chat

### API Server
```bash
python main.py --api
```
Starts FastAPI at `http://localhost:8000` with Swagger docs at `/docs`

### Interactive Chat
```bash
python main.py --chat
```
Chat directly: _"Which trader should I copy for NBA?"_

### Discover Traders Only
```bash
python main.py --discover
```

### Python Import
```python
from main import get_top_traders, chat

# Get top NBA traders
traders = get_top_traders("NBA")

# Chat with the agent
response = chat("Best trader for US elections?")
```

---

## 📡 API Reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | System health check |
| `POST` | `/api/traders/discover` | Discover profitable traders |
| `GET` | `/api/traders` | List traders (with filters) |
| `GET` | `/api/traders/top` | Get top performers |
| `POST` | `/api/classify` | Classify traders into niches |
| `POST` | `/api/research` | Research a topic (RAG) |
| `POST` | `/api/chat` | Send chat message |
| `POST` | `/api/chat/reset` | Reset chat history |
| `POST` | `/api/learning/predict` | Make a prediction |
| `POST` | `/api/learning/resolve` | Resolve a prediction |
| `GET` | `/api/learning/stats` | Learning loop statistics |
| `POST` | `/api/learning/loop` | Run full learning iteration |
| `POST` | `/api/learning/analyze` | Analyze learning performance |

### Example API Calls

```bash
# Discover NBA traders on Polymarket
curl -X POST http://localhost:8000/api/traders/discover \
  -H "Content-Type: application/json" \
  -d '{"platform": "polymarket", "category": "NBA", "limit": 10}'

# Chat with the AI
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Which trader should I copy for NBA?"}'

# Get top traders
curl "http://localhost:8000/api/traders/top?niche=NBA&limit=5"

# Run learning loop
curl -X POST http://localhost:8000/api/learning/loop
```

---

## 📊 Example Outputs

### Query: Best NBA trader
```
Response: PolyTrader_003 has a 78.4% win rate across 85 NBA trades with 
ROI of 42.1% and consistency score of 0.810. Recommended for NBA copy-trading.
```

### Query: Best trader for US elections
```
Response: KalshiTrader_005 on Kalshi stands out with 81.2% win rate and 
48.3% ROI in political markets. Their consistency score of 0.856 is among 
the highest tracked. Being on the CFTC-regulated Kalshi exchange adds reliability.
```

### Learning Loop Output
```json
{
  "predictions_made": 5,
  "predictions_resolved": 5,
  "correct": 3,
  "incorrect": 2,
  "current_accuracy": 60.0,
  "status": "full_loop_complete"
}
```

> See `sample_output.txt` for comprehensive output examples.

---

## 📁 Project Structure

```
prediction-ai-agent/
├── agents/                     # AI Agent modules
│   ├── __init__.py
│   ├── base_agent.py          # Abstract base with Hermes-inspired patterns
│   ├── polymarket_agent.py    # Polymarket trader discovery
│   ├── kalshi_agent.py        # Kalshi trader discovery
│   ├── classification_agent.py # Niche classification (LLM + rules)
│   ├── research_agent.py      # RAG-powered event research
│   ├── chat_agent.py          # Conversational interface
│   └── learning_loop.py       # Closed learning loop
│
├── tools/                     # Shared tools and utilities
│   ├── __init__.py
│   ├── llm_client.py         # OpenRouter LLM integration
│   └── scraper.py            # Apify web scraping
│
├── data/                      # Data layer
│   ├── __init__.py
│   └── database.py           # SQLite database + CRUD
│
├── rag/                       # RAG pipeline
│   ├── __init__.py
│   └── pipeline.py           # Chunk → Embed → Retrieve → Generate
│
├── api/                       # REST API layer
│   ├── __init__.py
│   └── routes.py             # FastAPI endpoints
│
├── logs/                      # Application logs (auto-created)
│
├── main.py                    # Entry point (CLI + demo + API)
├── config.py                  # Centralized configuration
├── requirements.txt           # Python dependencies
├── .env.example              # Environment variable template
├── sample_output.txt         # Example outputs
└── README.md                 # This file
```

---

## 🔄 Learning Loop

The **closed learning loop** is the system's self-improvement mechanism, inspired by [Hermes Agent](https://github.com/NousResearch/hermes-agent)'s built-in learning capabilities.

### How It Works

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  1. PREDICT  │────▶│  2. OBSERVE  │────▶│  3. RESOLVE │
│  (Bayesian)  │     │  (Track)     │     │  (Compare)  │
└─────────────┘     └──────────────┘     └──────┬──────┘
       ▲                                         │
       │            ┌──────────────┐              │
       └────────────│  4. UPDATE   │◀─────────────┘
                    │  (EMA Scores) │
                    └──────────────┘
```

1. **Predict**: Uses Bayesian probability (with Laplace smoothing) to estimate trader outcomes
2. **Observe**: Tracks predictions with timestamps and confidence scores
3. **Resolve**: Compares predictions against actual outcomes
4. **Update**: Adjusts trader consistency/risk scores using Exponential Moving Average

### Key Metrics
- **Consistency Score**: EMA-updated measure of prediction reliability
- **Risk Score**: Dynamic risk assessment, adjusted per feedback
- **Per-Niche Accuracy**: Tracks which categories are most predictable

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) — Agent architecture inspiration
- [OpenRouter](https://openrouter.ai) — LLM provider
- [Apify](https://apify.com) — Web scraping platform
- [Polymarket](https://polymarket.com) & [Kalshi](https://kalshi.com) — Prediction market platforms

---

Built with ❤️ by **Ayush Narkhede** for CrowdWisdomTrading Internship Assessment
