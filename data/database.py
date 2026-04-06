"""
Database module — SQLite storage for traders, trades, predictions, and feedback.
Implements async operations for non-blocking I/O.
"""

import sqlite3
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional
from loguru import logger
from config import DATABASE_PATH


def get_connection() -> sqlite3.Connection:
    """Get a SQLite database connection."""
    conn = sqlite3.connect(str(DATABASE_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    # FK enforcement disabled — trades may be inserted before traders during discovery
    conn.execute("PRAGMA foreign_keys=OFF")
    return conn


def init_database():
    """Initialize the database schema."""
    logger.info(f"Initializing database at {DATABASE_PATH}")
    conn = get_connection()
    cursor = conn.cursor()

    # ── Traders Table ──
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS traders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trader_id TEXT UNIQUE NOT NULL,
            platform TEXT NOT NULL CHECK(platform IN ('polymarket', 'kalshi')),
            wallet_address TEXT,
            display_name TEXT,
            total_trades INTEGER DEFAULT 0,
            winning_trades INTEGER DEFAULT 0,
            losing_trades INTEGER DEFAULT 0,
            win_rate REAL DEFAULT 0.0,
            total_profit REAL DEFAULT 0.0,
            roi REAL DEFAULT 0.0,
            niche TEXT,
            niche_confidence REAL DEFAULT 0.0,
            risk_score REAL DEFAULT 0.5,
            consistency_score REAL DEFAULT 0.0,
            is_profitable INTEGER DEFAULT 0,
            last_active TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
            metadata TEXT DEFAULT '{}'
        )
    """)

    # ── Trades Table ──
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id TEXT UNIQUE NOT NULL,
            trader_id TEXT NOT NULL,
            platform TEXT NOT NULL,
            market_id TEXT,
            market_title TEXT,
            market_category TEXT,
            position TEXT CHECK(position IN ('yes', 'no', 'long', 'short')),
            entry_price REAL,
            exit_price REAL,
            quantity REAL,
            profit_loss REAL DEFAULT 0.0,
            outcome TEXT CHECK(outcome IN ('win', 'loss', 'pending', 'push')),
            trade_timestamp TEXT,
            resolved_at TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (trader_id) REFERENCES traders(trader_id)
        )
    """)

    # ── Predictions Table (for learning loop) ──
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id TEXT UNIQUE NOT NULL,
            trader_id TEXT,
            market_id TEXT,
            market_title TEXT,
            predicted_outcome TEXT NOT NULL,
            predicted_probability REAL,
            actual_outcome TEXT,
            is_correct INTEGER,
            confidence REAL DEFAULT 0.5,
            niche TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            resolved_at TEXT,
            feedback_applied INTEGER DEFAULT 0,
            FOREIGN KEY (trader_id) REFERENCES traders(trader_id)
        )
    """)

    # ── Feedback / Learning Loop Table ──
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS learning_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trader_id TEXT NOT NULL,
            metric_name TEXT NOT NULL,
            old_value REAL,
            new_value REAL,
            reason TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (trader_id) REFERENCES traders(trader_id)
        )
    """)

    # ── RAG Documents Table ──
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS rag_documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT UNIQUE NOT NULL,
            source TEXT NOT NULL,
            title TEXT,
            content TEXT NOT NULL,
            url TEXT,
            category TEXT,
            embedding TEXT,
            chunk_index INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ── Market Events Table ──
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS market_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT UNIQUE NOT NULL,
            platform TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            category TEXT,
            start_date TEXT,
            end_date TEXT,
            status TEXT DEFAULT 'active',
            current_price REAL,
            volume REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
            metadata TEXT DEFAULT '{}'
        )
    """)

    # ── Indexes ──
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_traders_platform ON traders(platform)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_traders_niche ON traders(niche)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_traders_profitable ON traders(is_profitable)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_trader ON trades(trader_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_category ON trades(market_category)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_predictions_trader ON predictions(trader_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_rag_category ON rag_documents(category)")

    conn.commit()
    conn.close()
    logger.info("Database initialized successfully")


# ──────────────────────────────────────────────────
# CRUD Operations
# ──────────────────────────────────────────────────

def upsert_trader(trader_data: dict) -> dict:
    """Insert or update a trader record."""
    conn = get_connection()
    cursor = conn.cursor()
    
    trader_id = trader_data.get("trader_id")
    now = datetime.utcnow().isoformat()
    
    # Calculate derived fields
    total = trader_data.get("total_trades", 0)
    wins = trader_data.get("winning_trades", 0)
    win_rate = (wins / total * 100) if total > 0 else 0.0
    is_profitable = 1 if trader_data.get("total_profit", 0) > 0 and win_rate > 50 else 0
    
    cursor.execute("""
        INSERT INTO traders (
            trader_id, platform, wallet_address, display_name,
            total_trades, winning_trades, losing_trades, win_rate,
            total_profit, roi, niche, niche_confidence,
            risk_score, consistency_score, is_profitable,
            last_active, updated_at, metadata
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(trader_id) DO UPDATE SET
            total_trades = excluded.total_trades,
            winning_trades = excluded.winning_trades,
            losing_trades = excluded.losing_trades,
            win_rate = excluded.win_rate,
            total_profit = excluded.total_profit,
            roi = excluded.roi,
            niche = excluded.niche,
            niche_confidence = excluded.niche_confidence,
            risk_score = excluded.risk_score,
            consistency_score = excluded.consistency_score,
            is_profitable = excluded.is_profitable,
            last_active = excluded.last_active,
            updated_at = excluded.updated_at,
            metadata = excluded.metadata
    """, (
        trader_id,
        trader_data.get("platform", "polymarket"),
        trader_data.get("wallet_address", ""),
        trader_data.get("display_name", f"Trader_{trader_id[:8]}"),
        total,
        wins,
        trader_data.get("losing_trades", 0),
        win_rate,
        trader_data.get("total_profit", 0.0),
        trader_data.get("roi", 0.0),
        trader_data.get("niche"),
        trader_data.get("niche_confidence", 0.0),
        trader_data.get("risk_score", 0.5),
        trader_data.get("consistency_score", 0.0),
        is_profitable,
        trader_data.get("last_active", now),
        now,
        json.dumps(trader_data.get("metadata", {})),
    ))
    
    conn.commit()
    conn.close()
    logger.debug(f"Upserted trader: {trader_id}")
    return trader_data


def get_traders(
    platform: Optional[str] = None,
    niche: Optional[str] = None,
    profitable_only: bool = False,
    limit: int = 50
) -> list[dict]:
    """Retrieve traders with optional filters."""
    conn = get_connection()
    cursor = conn.cursor()
    
    query = "SELECT * FROM traders WHERE 1=1"
    params = []
    
    if platform:
        query += " AND platform = ?"
        params.append(platform)
    if niche:
        query += " AND niche = ?"
        params.append(niche)
    if profitable_only:
        query += " AND is_profitable = 1"
    
    query += " ORDER BY win_rate DESC, consistency_score DESC LIMIT ?"
    params.append(limit)
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]


def get_trader_by_id(trader_id: str) -> Optional[dict]:
    """Get a single trader by ID."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM traders WHERE trader_id = ?", (trader_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def insert_trade(trade_data: dict) -> dict:
    """Insert a new trade record."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT OR IGNORE INTO trades (
            trade_id, trader_id, platform, market_id, market_title,
            market_category, position, entry_price, exit_price,
            quantity, profit_loss, outcome, trade_timestamp, resolved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        trade_data.get("trade_id"),
        trade_data.get("trader_id"),
        trade_data.get("platform"),
        trade_data.get("market_id"),
        trade_data.get("market_title"),
        trade_data.get("market_category"),
        trade_data.get("position"),
        trade_data.get("entry_price"),
        trade_data.get("exit_price"),
        trade_data.get("quantity"),
        trade_data.get("profit_loss", 0.0),
        trade_data.get("outcome", "pending"),
        trade_data.get("trade_timestamp"),
        trade_data.get("resolved_at"),
    ))
    
    conn.commit()
    conn.close()
    return trade_data


def get_trades_by_trader(trader_id: str, limit: int = 100) -> list[dict]:
    """Get all trades for a specific trader."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM trades WHERE trader_id = ? ORDER BY trade_timestamp DESC LIMIT ?",
        (trader_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def insert_prediction(prediction_data: dict) -> dict:
    """Insert a prediction for the learning loop."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT OR IGNORE INTO predictions (
            prediction_id, trader_id, market_id, market_title,
            predicted_outcome, predicted_probability,
            confidence, niche
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        prediction_data.get("prediction_id"),
        prediction_data.get("trader_id"),
        prediction_data.get("market_id"),
        prediction_data.get("market_title"),
        prediction_data.get("predicted_outcome"),
        prediction_data.get("predicted_probability"),
        prediction_data.get("confidence", 0.5),
        prediction_data.get("niche"),
    ))
    
    conn.commit()
    conn.close()
    return prediction_data


def resolve_prediction(prediction_id: str, actual_outcome: str) -> dict:
    """Resolve a prediction and check if correct."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,))
    pred = cursor.fetchone()
    
    if pred:
        is_correct = 1 if pred["predicted_outcome"] == actual_outcome else 0
        now = datetime.utcnow().isoformat()
        
        cursor.execute("""
            UPDATE predictions SET
                actual_outcome = ?,
                is_correct = ?,
                resolved_at = ?
            WHERE prediction_id = ?
        """, (actual_outcome, is_correct, now, prediction_id))
        
        conn.commit()
        result = dict(pred)
        result["actual_outcome"] = actual_outcome
        result["is_correct"] = is_correct
    else:
        result = {}
    
    conn.close()
    return result


def insert_feedback(trader_id: str, metric: str, old_val: float, new_val: float, reason: str):
    """Record a learning feedback entry."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO learning_feedback (trader_id, metric_name, old_value, new_value, reason)
        VALUES (?, ?, ?, ?, ?)
    """, (trader_id, metric, old_val, new_val, reason))
    
    conn.commit()
    conn.close()
    logger.info(f"Feedback recorded: {trader_id} {metric} {old_val} -> {new_val}")


def insert_rag_document(doc_data: dict) -> dict:
    """Insert a RAG document."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT OR IGNORE INTO rag_documents (
            doc_id, source, title, content, url, category, embedding, chunk_index
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        doc_data.get("doc_id"),
        doc_data.get("source"),
        doc_data.get("title"),
        doc_data.get("content"),
        doc_data.get("url"),
        doc_data.get("category"),
        json.dumps(doc_data.get("embedding", [])),
        doc_data.get("chunk_index", 0),
    ))
    
    conn.commit()
    conn.close()
    return doc_data


def get_rag_documents(category: Optional[str] = None, limit: int = 100) -> list[dict]:
    """Get RAG documents, optionally filtered by category."""
    conn = get_connection()
    cursor = conn.cursor()
    
    if category:
        cursor.execute(
            "SELECT * FROM rag_documents WHERE category = ? ORDER BY created_at DESC LIMIT ?",
            (category, limit)
        )
    else:
        cursor.execute(
            "SELECT * FROM rag_documents ORDER BY created_at DESC LIMIT ?",
            (limit,)
        )
    
    rows = cursor.fetchall()
    conn.close()
    
    result = []
    for row in rows:
        d = dict(row)
        if d.get("embedding"):
            try:
                d["embedding"] = json.loads(d["embedding"])
            except (json.JSONDecodeError, TypeError):
                d["embedding"] = []
        result.append(d)
    
    return result


def get_learning_stats() -> dict:
    """Get statistics about the learning loop."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Total predictions
    cursor.execute("SELECT COUNT(*) as total FROM predictions")
    total = cursor.fetchone()["total"]
    
    # Resolved predictions
    cursor.execute("SELECT COUNT(*) as resolved FROM predictions WHERE actual_outcome IS NOT NULL")
    resolved = cursor.fetchone()["resolved"]
    
    # Correct predictions
    cursor.execute("SELECT COUNT(*) as correct FROM predictions WHERE is_correct = 1")
    correct = cursor.fetchone()["correct"]
    
    # Feedback entries
    cursor.execute("SELECT COUNT(*) as feedback_count FROM learning_feedback")
    feedback_count = cursor.fetchone()["feedback_count"]
    
    accuracy = (correct / resolved * 100) if resolved > 0 else 0.0
    
    conn.close()
    
    return {
        "total_predictions": total,
        "resolved_predictions": resolved,
        "correct_predictions": correct,
        "accuracy_percent": round(accuracy, 2),
        "total_feedback_entries": feedback_count,
    }


# Initialize on first import
init_database()
