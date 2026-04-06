"""
Learning Loop Agent — Implements the closed learning loop (Hermes-inspired).

Features:
- Tracks predictions vs actual outcomes
- Dynamically updates trader scores
- Adjusts confidence based on historical accuracy
- Provides learning analytics
- Self-improving agent behavior
"""

import uuid
import math
from datetime import datetime
from typing import Optional
from loguru import logger

from agents.base_agent import BaseAgent
from tools.llm_client import chat_completion_json
from data.database import (
    get_traders,
    upsert_trader,
    insert_prediction,
    resolve_prediction,
    insert_feedback,
    get_learning_stats,
    get_connection,
)


class LearningLoopAgent(BaseAgent):
    """
    Agent implementing the closed learning loop — the core Hermes-inspired pattern.
    
    This agent:
    1. Tracks predictions about trader performance
    2. Compares predictions against actual outcomes
    3. Updates trader reliability scores dynamically
    4. Learns which traders/niches are most predictable
    5. Improves recommendation quality over time
    """
    
    def __init__(self):
        super().__init__(
            name="Learning Loop Agent",
            description="Closed learning loop for self-improving trader intelligence"
        )
        
        # Hyperparameters for learning
        self.learning_rate = 0.1  # How much to adjust scores per feedback
        self.decay_factor = 0.95  # Decay old data importance
        self.min_trades_for_confidence = 5  # Minimum trades before high confidence
    
    def get_system_prompt(self) -> str:
        return (
            "You are a machine learning feedback agent. Your job is to:\n"
            "1. Create predictions about trader performance\n"
            "2. Evaluate predictions against actual outcomes\n"
            "3. Update trader reliability scores\n"
            "4. Identify patterns in prediction accuracy\n"
            "5. Suggest improvements to the system\n\n"
            "Always use quantitative metrics and provide clear reasoning."
        )
    
    def execute(self, task: dict) -> dict:
        """
        Execute learning loop operations.
        
        Task params:
            - action: 'predict', 'resolve', 'update_scores', 'analyze', 'get_stats'
            - trader_id: For trader-specific operations
            - prediction_id: For resolution
            - actual_outcome: For resolution
        """
        action = task.get("action", "get_stats")
        
        try:
            if action == "predict":
                result = self._make_prediction(task)
            elif action == "resolve":
                result = self._resolve_prediction(task)
            elif action == "update_scores":
                result = self._update_trader_scores(task)
            elif action == "analyze":
                result = self._analyze_learning(task)
            elif action == "get_stats":
                result = self._get_learning_stats()
            elif action == "full_loop":
                result = self._run_full_loop(task)
            else:
                result = {"error": f"Unknown action: {action}"}
            
            self.log_task(True, f"Learning {action}")
            return result
            
        except Exception as e:
            logger.error(f"Learning loop error: {e}")
            self.log_task(False, str(e))
            return {"error": str(e)}
    
    def _make_prediction(self, task: dict) -> dict:
        """
        Create a prediction about a trader's future performance.
        Uses historical data + LLM analysis.
        """
        trader_id = task.get("trader_id")
        market_title = task.get("market_title", "General Market")
        
        if not trader_id:
            return {"error": "trader_id is required"}
        
        # Get trader data
        traders = get_traders()
        trader = next((t for t in traders if t["trader_id"] == trader_id), None)
        
        if not trader:
            return {"error": f"Trader {trader_id} not found"}
        
        # Calculate predicted outcome based on historical data
        win_rate = trader.get("win_rate", 50)
        consistency = trader.get("consistency_score", 0.5)
        
        # Bayesian-style probability estimation
        alpha = trader.get("winning_trades", 1) + 1  # Laplace smoothing
        beta = trader.get("losing_trades", 1) + 1
        predicted_prob = alpha / (alpha + beta)
        
        # Adjust by consistency
        adjusted_prob = predicted_prob * (0.5 + 0.5 * consistency)
        
        predicted_outcome = "win" if adjusted_prob > 0.5 else "loss"
        
        # Create prediction record
        prediction_id = f"pred_{uuid.uuid4().hex[:16]}"
        
        prediction = {
            "prediction_id": prediction_id,
            "trader_id": trader_id,
            "market_id": task.get("market_id", ""),
            "market_title": market_title,
            "predicted_outcome": predicted_outcome,
            "predicted_probability": round(adjusted_prob, 4),
            "confidence": round(consistency, 4),
            "niche": trader.get("niche", ""),
        }
        
        insert_prediction(prediction)
        
        # Also record in agent's learning state
        self.record_prediction({
            "id": prediction_id,
            "predicted": predicted_outcome,
            "probability": adjusted_prob,
            "trader_id": trader_id,
        })
        
        logger.info(
            f"Prediction created: {prediction_id} — "
            f"{predicted_outcome} ({adjusted_prob:.1%}) for {trader_id[:12]}"
        )
        
        return prediction
    
    def _resolve_prediction(self, task: dict) -> dict:
        """
        Resolve a prediction with actual outcome and trigger learning update.
        """
        prediction_id = task.get("prediction_id")
        actual_outcome = task.get("actual_outcome")
        
        if not prediction_id or not actual_outcome:
            return {"error": "prediction_id and actual_outcome are required"}
        
        # Resolve in database
        result = resolve_prediction(prediction_id, actual_outcome)
        
        if not result:
            return {"error": f"Prediction {prediction_id} not found"}
        
        # Apply feedback to agent learning state
        self.apply_feedback(prediction_id, actual_outcome)
        
        # Update trader score based on outcome
        trader_id = result.get("trader_id")
        if trader_id:
            self._update_single_trader_score(
                trader_id,
                was_correct=result.get("is_correct", 0) == 1,
            )
        
        return {
            "prediction_id": prediction_id,
            "predicted": result.get("predicted_outcome"),
            "actual": actual_outcome,
            "correct": result.get("is_correct", 0) == 1,
            "trader_updated": bool(trader_id),
        }
    
    def _update_single_trader_score(self, trader_id: str, was_correct: bool):
        """Update a single trader's scores based on prediction feedback."""
        traders = get_traders()
        trader = next((t for t in traders if t["trader_id"] == trader_id), None)
        
        if not trader:
            return
        
        old_consistency = trader.get("consistency_score", 0.5)
        old_risk = trader.get("risk_score", 0.5)
        
        # Update consistency score (EMA-style)
        if was_correct:
            new_consistency = old_consistency + self.learning_rate * (1.0 - old_consistency)
            new_risk = old_risk - self.learning_rate * 0.5 * old_risk
        else:
            new_consistency = old_consistency - self.learning_rate * old_consistency
            new_risk = old_risk + self.learning_rate * 0.5 * (1.0 - old_risk)
        
        new_consistency = max(0.0, min(1.0, new_consistency))
        new_risk = max(0.0, min(1.0, new_risk))
        
        # Record feedback
        insert_feedback(trader_id, "consistency_score", old_consistency, new_consistency,
                       f"Prediction {'correct' if was_correct else 'incorrect'}")
        insert_feedback(trader_id, "risk_score", old_risk, new_risk,
                       f"Risk adjustment after {'correct' if was_correct else 'incorrect'} prediction")
        
        # Update trader
        upsert_trader({
            "trader_id": trader_id,
            "platform": trader["platform"],
            "consistency_score": round(new_consistency, 4),
            "risk_score": round(new_risk, 4),
            "total_trades": trader["total_trades"],
            "winning_trades": trader["winning_trades"],
            "losing_trades": trader["losing_trades"],
            "total_profit": trader.get("total_profit", 0),
            "roi": trader.get("roi", 0),
            "niche": trader.get("niche"),
        })
        
        logger.info(
            f"Trader {trader_id[:12]} scores updated: "
            f"consistency {old_consistency:.3f} → {new_consistency:.3f}, "
            f"risk {old_risk:.3f} → {new_risk:.3f}"
        )
    
    def _update_trader_scores(self, task: dict) -> dict:
        """Batch update trader scores based on accumulated feedback."""
        platform = task.get("platform")
        traders = get_traders(platform=platform)
        
        updated = 0
        for trader in traders:
            # Apply decay to smooth out old data
            old_consistency = trader.get("consistency_score", 0.5)
            decayed = old_consistency * self.decay_factor + (1 - self.decay_factor) * 0.5
            
            if abs(decayed - old_consistency) > 0.001:
                upsert_trader({
                    **trader,
                    "consistency_score": round(decayed, 4),
                })
                updated += 1
        
        return {
            "traders_updated": updated,
            "total_traders": len(traders),
            "decay_factor": self.decay_factor,
        }
    
    def _analyze_learning(self, task: dict) -> dict:
        """Analyze learning loop performance and provide insights."""
        stats = get_learning_stats()
        
        # Get accuracy breakdown by niche
        conn = get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT niche,
                   COUNT(*) as total,
                   SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) as correct
            FROM predictions
            WHERE actual_outcome IS NOT NULL
            GROUP BY niche
        """)
        
        niche_accuracy = {}
        for row in cursor.fetchall():
            niche = row["niche"] or "Unknown"
            total = row["total"]
            correct = row["correct"]
            niche_accuracy[niche] = {
                "total": total,
                "correct": correct,
                "accuracy": round(correct / total * 100, 2) if total > 0 else 0,
            }
        
        conn.close()
        
        # Generate analysis using LLM
        analysis_prompt = [
            {"role": "system", "content": self.get_system_prompt()},
            {
                "role": "user",
                "content": (
                    f"Analyze the learning loop performance:\n"
                    f"- Total predictions: {stats['total_predictions']}\n"
                    f"- Resolved: {stats['resolved_predictions']}\n"
                    f"- Accuracy: {stats['accuracy_percent']:.1f}%\n"
                    f"- Feedback entries: {stats['total_feedback_entries']}\n"
                    f"- Niche breakdown: {niche_accuracy}\n\n"
                    "Provide insights on:\n"
                    "1. Which niches are most predictable?\n"
                    "2. How is the system improving over time?\n"
                    "3. What adjustments should be made?"
                ),
            },
        ]
        
        analysis = chat_completion_json(analysis_prompt, temperature=0.5)
        
        return {
            "stats": stats,
            "niche_accuracy": niche_accuracy,
            "analysis": analysis,
            "agent_performance": self.get_performance(),
        }
    
    def _get_learning_stats(self) -> dict:
        """Get current learning loop statistics."""
        stats = get_learning_stats()
        agent_perf = self.get_performance()
        
        return {
            "database_stats": stats,
            "agent_performance": agent_perf,
            "learning_config": {
                "learning_rate": self.learning_rate,
                "decay_factor": self.decay_factor,
                "min_trades_for_confidence": self.min_trades_for_confidence,
            },
        }
    
    def _run_full_loop(self, task: dict) -> dict:
        """
        Run a full learning loop iteration:
        1. Make predictions for active traders
        2. Simulate outcomes (for demo)
        3. Resolve predictions
        4. Update scores
        """
        import random
        
        logger.info("Running full learning loop iteration...")
        
        traders = get_traders(profitable_only=True, limit=10)
        
        if not traders:
            return {"error": "No traders found — run discovery first"}
        
        predictions_made = []
        resolutions = []
        
        # Step 1: Make predictions
        for trader in traders[:5]:
            pred = self._make_prediction({
                "trader_id": trader["trader_id"],
                "market_title": f"Loop test — {trader.get('niche', 'General')}",
            })
            predictions_made.append(pred)
        
        # Step 2: Simulate outcomes (demo mode)
        for pred in predictions_made:
            if isinstance(pred, dict) and "prediction_id" in pred:
                # Simulate with bias toward win for good traders
                trader = next(
                    (t for t in traders if t["trader_id"] == pred.get("trader_id")),
                    None
                )
                win_prob = (trader.get("win_rate", 50) / 100) if trader else 0.5
                actual = "win" if random.random() < win_prob else "loss"
                
                resolution = self._resolve_prediction({
                    "prediction_id": pred["prediction_id"],
                    "actual_outcome": actual,
                })
                resolutions.append(resolution)
        
        # Step 3: Update scores
        score_update = self._update_trader_scores({})
        
        # Step 4: Get updated stats
        final_stats = get_learning_stats()
        
        return {
            "predictions_made": len(predictions_made),
            "predictions_resolved": len(resolutions),
            "correct": sum(1 for r in resolutions if r.get("correct", False)),
            "incorrect": sum(1 for r in resolutions if not r.get("correct", True)),
            "scores_updated": score_update.get("traders_updated", 0),
            "current_accuracy": final_stats["accuracy_percent"],
            "status": "full_loop_complete",
        }
