"""
Main Entry Point — CrowdWisdom Prediction AI Agent System

Run modes:
  python main.py              — Interactive CLI mode
  python main.py --api        — Start FastAPI server
  python main.py --demo       — Run full demo pipeline
  python main.py --discover   — Discover traders only
  python main.py --chat       — Interactive chat mode
"""

import sys
import os
import json
import argparse
from datetime import datetime
from loguru import logger

# Fix Windows console encoding for Unicode output
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import API_HOST, API_PORT, LOG_LEVEL
from data.database import init_database, get_traders, get_learning_stats
from agents.polymarket_agent import PolymarketAgent
from agents.kalshi_agent import KalshiAgent
from agents.classification_agent import ClassificationAgent
from agents.research_agent import ResearchAgent
from agents.chat_agent import ChatAgent
from agents.learning_loop import LearningLoopAgent


# ─────────────────────────────────────────────
# Rich console for pretty output
# ─────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.markdown import Markdown
    from rich import print as rprint
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

console = Console() if HAS_RICH else None


def print_banner():
    """Print the application banner."""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║          🧠 CrowdWisdom Prediction AI Agent v1.0            ║
║          ─────────────────────────────────────               ║
║     Multi-Agent System for Prediction Market Intelligence    ║
║                                                              ║
║  Platforms: Polymarket · Kalshi                              ║
║  Powered by: OpenRouter LLM · Apify Scraping · RAG Pipeline ║
╚══════════════════════════════════════════════════════════════╝
    """
    if console:
        console.print(Panel(banner.strip(), style="bold cyan"))
    else:
        print(banner)


def print_table(title: str, headers: list, rows: list):
    """Print a formatted table."""
    if console and HAS_RICH:
        table = Table(title=title, show_lines=True)
        for h in headers:
            table.add_column(h, style="cyan")
        for row in rows:
            table.add_row(*[str(v) for v in row])
        console.print(table)
    else:
        print(f"\n=== {title} ===")
        print(" | ".join(headers))
        print("-" * 80)
        for row in rows:
            print(" | ".join(str(v) for v in row))


# ─────────────────────────────────────────────
# Demo Pipeline
# ─────────────────────────────────────────────

def run_demo():
    """Run the full demo pipeline showcasing all agents."""
    print_banner()
    print("\n🚀 Starting full demo pipeline...\n")
    
    # Step 1: Discover traders on Polymarket
    print("=" * 60)
    print("📊 STEP 1: Discovering traders on Polymarket...")
    print("=" * 60)
    
    poly_agent = PolymarketAgent()
    poly_result = poly_agent.execute({
        "action": "discover",
        "category": "NBA",
        "limit": 10,
        "min_win_rate": 55,
    })
    
    print(f"  ✅ Found {poly_result.get('total_discovered', 0)} traders")
    print(f"  ✅ Profitable traders: {poly_result.get('profitable_traders', 0)}")
    
    # Display top traders
    traders = poly_result.get("traders", [])[:5]
    if traders:
        print_table(
            "Top Polymarket Traders (NBA)",
            ["Name", "Win Rate", "ROI", "Trades", "Consistency"],
            [
                [
                    t.get("display_name", "N/A"),
                    f"{t.get('win_rate', 0):.1f}%",
                    f"{t.get('roi', 0):.1f}%",
                    str(t.get("total_trades", 0)),
                    f"{t.get('consistency_score', 0):.3f}",
                ]
                for t in traders
            ],
        )
    
    # Step 2: Discover traders on Kalshi
    print("\n" + "=" * 60)
    print("📊 STEP 2: Discovering traders on Kalshi...")
    print("=" * 60)
    
    kalshi_agent = KalshiAgent()
    kalshi_result = kalshi_agent.execute({
        "action": "discover",
        "category": "Politics",
        "limit": 10,
        "min_win_rate": 55,
    })
    
    print(f"  ✅ Found {kalshi_result.get('total_discovered', 0)} traders")
    print(f"  ✅ Profitable traders: {kalshi_result.get('profitable_traders', 0)}")
    
    k_traders = kalshi_result.get("traders", [])[:5]
    if k_traders:
        print_table(
            "Top Kalshi Traders (Politics)",
            ["Name", "Win Rate", "ROI", "Trades", "Consistency"],
            [
                [
                    t.get("display_name", "N/A"),
                    f"{t.get('win_rate', 0):.1f}%",
                    f"{t.get('roi', 0):.1f}%",
                    str(t.get("total_trades", 0)),
                    f"{t.get('consistency_score', 0):.3f}",
                ]
                for t in k_traders
            ],
        )
    
    # Step 3: Classify traders
    print("\n" + "=" * 60)
    print("🏷️  STEP 3: Classifying traders into niches...")
    print("=" * 60)
    
    classifier = ClassificationAgent()
    classify_result = classifier.execute({"action": "classify_all"})
    
    print(f"  ✅ Classified {classify_result.get('total_classified', 0)} traders")
    if classify_result.get("niche_distribution"):
        print("  📊 Niche distribution:")
        for niche, count in classify_result["niche_distribution"].items():
            print(f"     • {niche}: {count} traders")
    
    # Step 4: Research
    print("\n" + "=" * 60)
    print("🔍 STEP 4: Researching events (RAG enrichment)...")
    print("=" * 60)
    
    researcher = ResearchAgent()
    research_result = researcher.execute({
        "action": "research",
        "topic": "NBA prediction markets 2025",
        "category": "NBA",
    })
    
    print(f"  ✅ News articles: {research_result.get('news_articles', 0)}")
    print(f"  ✅ Search results: {research_result.get('search_results', 0)}")
    print(f"  ✅ Documents ingested: {research_result.get('documents_ingested', 0)}")
    print(f"\n  📝 Research Summary:")
    summary = research_result.get("summary", "N/A")
    print(f"  {summary[:500]}...")
    
    # Step 5: Learning Loop
    print("\n" + "=" * 60)
    print("🔄 STEP 5: Running learning loop...")
    print("=" * 60)
    
    learner = LearningLoopAgent()
    loop_result = learner.execute({"action": "full_loop"})
    
    print(f"  ✅ Predictions made: {loop_result.get('predictions_made', 0)}")
    print(f"  ✅ Predictions resolved: {loop_result.get('predictions_resolved', 0)}")
    print(f"  ✅ Correct: {loop_result.get('correct', 0)}")
    print(f"  ✅ Incorrect: {loop_result.get('incorrect', 0)}")
    print(f"  📊 Current accuracy: {loop_result.get('current_accuracy', 0):.1f}%")
    
    # Step 6: Chat demo
    print("\n" + "=" * 60)
    print("💬 STEP 6: Chat agent demo...")
    print("=" * 60)
    
    chat = ChatAgent()
    
    demo_questions = [
        "Which trader should I copy for NBA?",
        "What's the best trader for US elections?",
        "Show me top performers across all markets",
    ]
    
    for q in demo_questions:
        print(f"\n  🗣️  User: {q}")
        response = chat.chat(q)
        print(f"  🤖 Agent: {response[:300]}...")
    
    # Final stats
    print("\n" + "=" * 60)
    print("📊 FINAL SYSTEM STATS")
    print("=" * 60)
    
    stats = get_learning_stats()
    all_traders = get_traders()
    profitable = [t for t in all_traders if t.get("is_profitable")]
    
    print(f"  Total traders discovered: {len(all_traders)}")
    print(f"  Profitable traders: {len(profitable)}")
    print(f"  Total predictions: {stats['total_predictions']}")
    print(f"  System accuracy: {stats['accuracy_percent']:.1f}%")
    print(f"  Feedback entries: {stats['total_feedback_entries']}")
    
    print("\n✅ Demo pipeline complete!")
    print("💡 Run 'python main.py --api' to start the REST API server")
    print("💡 Run 'python main.py --chat' for interactive chat mode\n")


# ─────────────────────────────────────────────
# Interactive Chat Mode
# ─────────────────────────────────────────────

def run_chat():
    """Run interactive chat mode."""
    print_banner()
    print("\n💬 Interactive Chat Mode")
    print("Type your questions about prediction market traders.")
    print("Commands: 'quit' to exit, 'reset' to clear history\n")
    
    chat = ChatAgent()
    
    # Run discovery first to populate data
    print("⏳ Loading trader data...")
    poly = PolymarketAgent()
    poly.execute({"action": "discover", "limit": 15})
    kalshi = KalshiAgent()
    kalshi.execute({"action": "discover", "limit": 15})
    
    classifier = ClassificationAgent()
    classifier.execute({"action": "classify_all"})
    print("✅ Data loaded!\n")
    
    while True:
        try:
            user_input = input("🗣️  You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ("quit", "exit", "q"):
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == "reset":
                chat.reset_conversation()
                print("🔄 Conversation reset.\n")
                continue
            
            print("⏳ Thinking...")
            response = chat.chat(user_input)
            print(f"\n🤖 CrowdWisdom AI: {response}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


# ─────────────────────────────────────────────
# API Server
# ─────────────────────────────────────────────

def run_api():
    """Start the FastAPI server."""
    import uvicorn
    from api.routes import app
    
    print_banner()
    print(f"\n🚀 Starting API server at http://{API_HOST}:{API_PORT}")
    print(f"📖 Swagger docs at http://localhost:{API_PORT}/docs")
    print(f"📖 ReDoc at http://localhost:{API_PORT}/redoc\n")
    
    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT,
        log_level=LOG_LEVEL.lower(),
        reload=False,
    )


# ─────────────────────────────────────────────
# Discover Only
# ─────────────────────────────────────────────

def run_discover():
    """Run trader discovery only."""
    print_banner()
    print("\n📊 Running trader discovery...\n")
    
    categories = ["NBA", "Politics", "Crypto", "Weather"]
    
    for cat in categories:
        print(f"\n--- Discovering {cat} traders ---")
        
        poly = PolymarketAgent()
        result = poly.execute({"action": "discover", "category": cat, "limit": 5})
        
        traders = result.get("traders", [])[:3]
        for t in traders:
            print(
                f"  [{t.get('platform')}] {t.get('display_name')} — "
                f"Win: {t.get('win_rate', 0):.1f}%, "
                f"ROI: {t.get('roi', 0):.1f}%, "
                f"Consistency: {t.get('consistency_score', 0):.3f}"
            )
        
        kalshi = KalshiAgent()
        result = kalshi.execute({"action": "discover", "category": cat, "limit": 5})
        
        traders = result.get("traders", [])[:3]
        for t in traders:
            print(
                f"  [{t.get('platform')}] {t.get('display_name')} — "
                f"Win: {t.get('win_rate', 0):.1f}%, "
                f"ROI: {t.get('roi', 0):.1f}%, "
                f"Consistency: {t.get('consistency_score', 0):.3f}"
            )
    
    print("\n✅ Discovery complete!")


# ─────────────────────────────────────────────
# Helper Functions (importable)
# ─────────────────────────────────────────────

def get_top_traders(niche: str = None, limit: int = 10) -> list:
    """
    Get top traders — convenient function for direct use.
    
    Example:
        from main import get_top_traders
        traders = get_top_traders("NBA")
    """
    traders = get_traders(niche=niche, profitable_only=True, limit=limit)
    
    if not traders:
        # Auto-discover
        poly = PolymarketAgent()
        poly.execute({"action": "discover", "category": niche, "limit": limit})
        kalshi = KalshiAgent()
        kalshi.execute({"action": "discover", "category": niche, "limit": limit})
        
        classifier = ClassificationAgent()
        classifier.execute({"action": "classify_all"})
        
        traders = get_traders(niche=niche, profitable_only=True, limit=limit)
    
    return traders


def chat(message: str) -> str:
    """
    Quick chat function — convenient for direct use.
    
    Example:
        from main import chat
        response = chat("Which trader should I follow?")
    """
    agent = ChatAgent()
    return agent.chat(message)


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CrowdWisdom Prediction AI Agent System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py              Interactive CLI menu
  python main.py --demo       Run full demo pipeline
  python main.py --api        Start FastAPI server
  python main.py --chat       Interactive chat mode
  python main.py --discover   Discover traders only
        """,
    )
    
    parser.add_argument("--api", action="store_true", help="Start FastAPI server")
    parser.add_argument("--demo", action="store_true", help="Run full demo pipeline")
    parser.add_argument("--chat", action="store_true", help="Interactive chat mode")
    parser.add_argument("--discover", action="store_true", help="Run trader discovery")
    
    args = parser.parse_args()
    
    if args.api:
        run_api()
    elif args.demo:
        run_demo()
    elif args.chat:
        run_chat()
    elif args.discover:
        run_discover()
    else:
        # Interactive menu
        print_banner()
        print("\nChoose a mode:")
        print("  1. 🚀 Run Full Demo")
        print("  2. 🌐 Start API Server")
        print("  3. 💬 Interactive Chat")
        print("  4. 📊 Discover Traders")
        print("  5. 🚪 Exit")
        
        try:
            choice = input("\nEnter choice (1-5): ").strip()
            
            if choice == "1":
                run_demo()
            elif choice == "2":
                run_api()
            elif choice == "3":
                run_chat()
            elif choice == "4":
                run_discover()
            elif choice == "5":
                print("👋 Goodbye!")
            else:
                print("Invalid choice. Run 'python main.py --help' for options.")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")


if __name__ == "__main__":
    main()
