"""
Base Agent — Abstract base class implementing the Hermes-inspired agent pattern.

Features:
- Unified agent interface with memory/state
- Built-in learning loop support
- Logging and error handling
- State persistence for closed learning loop
"""

import json
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Optional
from loguru import logger


class BaseAgent(ABC):
    """
    Abstract base agent implementing Hermes-inspired patterns.
    
    All agents inherit from this class and implement:
    - execute(): Main agent logic
    - get_system_prompt(): Agent-specific system prompt
    
    Built-in features:
    - Memory: Persistent state across executions
    - Learning loop: Track predictions and outcomes  
    - Logging: Structured logging for all actions
    """
    
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.agent_id = f"agent_{name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:8]}"
        self.created_at = datetime.utcnow().isoformat()
        
        # Agent memory (Hermes-inspired state system)
        self.memory: dict[str, Any] = {
            "conversations": [],
            "skills_learned": [],
            "performance_metrics": {
                "total_tasks": 0,
                "successful_tasks": 0,
                "failed_tasks": 0,
            },
            "context": {},
        }
        
        # Learning state
        self.learning_state: dict[str, Any] = {
            "predictions": [],
            "feedback_history": [],
            "accuracy_over_time": [],
            "last_updated": None,
        }
        
        logger.info(f"Agent initialized: {self.name} ({self.agent_id})")
    
    @abstractmethod
    def execute(self, task: dict) -> dict:
        """
        Execute the agent's primary task.
        
        Args:
            task: Dict containing task parameters
        
        Returns:
            Dict with results
        """
        pass
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return the agent's system prompt for LLM interactions."""
        pass
    
    def remember(self, key: str, value: Any):
        """Store information in agent memory (Hermes memory pattern)."""
        self.memory["context"][key] = {
            "value": value,
            "timestamp": datetime.utcnow().isoformat(),
        }
        logger.debug(f"[{self.name}] Remembered: {key}")
    
    def recall(self, key: str) -> Optional[Any]:
        """Retrieve information from agent memory."""
        entry = self.memory["context"].get(key)
        return entry["value"] if entry else None
    
    def add_conversation(self, role: str, content: str):
        """Add a conversation entry to memory."""
        self.memory["conversations"].append({
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
        })
    
    def learn_skill(self, skill_name: str, skill_data: dict):
        """
        Record a learned skill (Hermes skill creation pattern).
        Skills are patterns discovered during execution.
        """
        skill = {
            "name": skill_name,
            "data": skill_data,
            "learned_at": datetime.utcnow().isoformat(),
        }
        self.memory["skills_learned"].append(skill)
        logger.info(f"[{self.name}] Learned skill: {skill_name}")
    
    def record_prediction(self, prediction: dict):
        """Record a prediction for the learning loop."""
        prediction["timestamp"] = datetime.utcnow().isoformat()
        prediction["agent_id"] = self.agent_id
        self.learning_state["predictions"].append(prediction)
    
    def apply_feedback(self, prediction_id: str, actual_outcome: str):
        """
        Apply feedback for a prediction (closed learning loop).
        Updates internal accuracy metrics.
        """
        for pred in self.learning_state["predictions"]:
            if pred.get("id") == prediction_id:
                was_correct = pred.get("predicted") == actual_outcome
                
                feedback = {
                    "prediction_id": prediction_id,
                    "predicted": pred.get("predicted"),
                    "actual": actual_outcome,
                    "correct": was_correct,
                    "timestamp": datetime.utcnow().isoformat(),
                }
                
                self.learning_state["feedback_history"].append(feedback)
                
                # Update accuracy
                total = len(self.learning_state["feedback_history"])
                correct = sum(1 for f in self.learning_state["feedback_history"] if f["correct"])
                accuracy = correct / total if total > 0 else 0
                
                self.learning_state["accuracy_over_time"].append({
                    "accuracy": accuracy,
                    "total": total,
                    "timestamp": datetime.utcnow().isoformat(),
                })
                
                self.learning_state["last_updated"] = datetime.utcnow().isoformat()
                
                logger.info(
                    f"[{self.name}] Feedback applied: "
                    f"{'✓' if was_correct else '✗'} "
                    f"(accuracy: {accuracy:.1%}, n={total})"
                )
                
                return feedback
        
        logger.warning(f"[{self.name}] Prediction {prediction_id} not found")
        return None
    
    def get_performance(self) -> dict:
        """Get agent performance metrics."""
        metrics = self.memory["performance_metrics"].copy()
        
        # Add learning metrics
        fb = self.learning_state["feedback_history"]
        if fb:
            total = len(fb)
            correct = sum(1 for f in fb if f["correct"])
            metrics["learning"] = {
                "total_predictions": len(self.learning_state["predictions"]),
                "resolved_predictions": total,
                "correct_predictions": correct,
                "accuracy": correct / total if total > 0 else 0,
            }
        
        return metrics
    
    def log_task(self, success: bool, details: str = ""):
        """Record task execution result."""
        self.memory["performance_metrics"]["total_tasks"] += 1
        if success:
            self.memory["performance_metrics"]["successful_tasks"] += 1
        else:
            self.memory["performance_metrics"]["failed_tasks"] += 1
        
        logger.info(
            f"[{self.name}] Task {'succeeded' if success else 'failed'}: {details}"
        )
    
    def get_state(self) -> dict:
        """Get full agent state for serialization."""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at,
            "memory": self.memory,
            "learning_state": self.learning_state,
        }
    
    def __repr__(self):
        return f"<{self.__class__.__name__} name='{self.name}' id='{self.agent_id}'>"
