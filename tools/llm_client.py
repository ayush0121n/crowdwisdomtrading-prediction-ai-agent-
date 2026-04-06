"""
LLM Client — OpenRouter integration for all LLM calls.
Supports any model available on OpenRouter (free tier included).
Includes retry logic, error handling, and structured output parsing.
"""

import json
import time
from typing import Optional
from openai import OpenAI
from loguru import logger
from config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_MODEL


# ─────────────────────────────────────────────
# Initialize OpenRouter Client
# ─────────────────────────────────────────────
_client = None

def get_client() -> OpenAI:
    """Get or create the OpenAI client configured for OpenRouter."""
    global _client
    if _client is None:
        if not OPENROUTER_API_KEY:
            logger.warning("No OPENROUTER_API_KEY set — LLM calls will return mock responses")
            return None
        _client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
        )
        logger.info(f"OpenRouter client initialized (model: {OPENROUTER_MODEL})")
    return _client


def chat_completion(
    messages: list[dict],
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    json_mode: bool = False,
    retries: int = 3,
) -> str:
    """
    Send a chat completion request to OpenRouter.
    
    Args:
        messages: List of message dicts with 'role' and 'content'
        model: Override default model
        temperature: Sampling temperature
        max_tokens: Maximum response tokens
        json_mode: If True, request JSON response format
        retries: Number of retry attempts
    
    Returns:
        The assistant's response text
    """
    client = get_client()
    use_model = model or OPENROUTER_MODEL
    
    if client is None:
        # Return mock response when no API key
        return _mock_response(messages)
    
    for attempt in range(retries):
        try:
            kwargs = {
                "model": use_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            
            response = client.chat.completions.create(**kwargs)
            
            result = response.choices[0].message.content
            logger.debug(f"LLM response ({use_model}): {result[:100]}...")
            return result
            
        except Exception as e:
            logger.error(f"LLM call failed (attempt {attempt + 1}/{retries}): {e}")
            if attempt < retries - 1:
                wait = 2 ** attempt
                logger.info(f"Retrying in {wait}s...")
                time.sleep(wait)
            else:
                logger.error("All LLM retries exhausted")
                return _mock_response(messages)


def chat_completion_json(
    messages: list[dict],
    model: Optional[str] = None,
    temperature: float = 0.3,
) -> dict:
    """
    Get a JSON-structured response from the LLM.
    
    Returns:
        Parsed JSON dict
    """
    response = chat_completion(
        messages=messages,
        model=model,
        temperature=temperature,
        json_mode=True,
    )
    
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        # Try to extract JSON from the response
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
        except (json.JSONDecodeError, ValueError):
            pass
        
        logger.warning("Failed to parse JSON response, returning raw text")
        return {"raw_response": response}


def classify_text(text: str, categories: list[str]) -> dict:
    """
    Classify text into one of the given categories using LLM.
    
    Returns:
        Dict with 'category' and 'confidence' keys
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a classification agent. Classify the given text into exactly one "
                "of the provided categories. Respond ONLY with a JSON object containing "
                "'category' (string) and 'confidence' (float 0-1)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Categories: {', '.join(categories)}\n\n"
                f"Text to classify:\n{text}\n\n"
                "Respond with JSON: {\"category\": \"...\", \"confidence\": 0.X}"
            ),
        },
    ]
    
    result = chat_completion_json(messages, temperature=0.1)
    
    # Validate category
    category = result.get("category", categories[0])
    if category not in categories:
        # Find closest match
        category_lower = category.lower()
        for cat in categories:
            if cat.lower() in category_lower or category_lower in cat.lower():
                category = cat
                break
        else:
            category = categories[0]
    
    return {
        "category": category,
        "confidence": float(result.get("confidence", 0.5)),
    }


def generate_embedding(text: str) -> list[float]:
    """
    Generate a simple text embedding using TF-IDF style hashing.
    Uses a lightweight local approach to avoid extra API calls.
    
    Returns:
        List of floats representing the embedding vector
    """
    import hashlib
    import math
    
    # Simple but effective: character n-gram hashing to fixed dims
    dim = 128
    embedding = [0.0] * dim
    
    # Tokenize
    words = text.lower().split()
    
    for i, word in enumerate(words):
        # Hash each word to a dimension
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        idx = h % dim
        # TF-IDF-like weighting
        tf = 1.0 / (1.0 + math.log(1 + i))
        embedding[idx] += tf
    
    # Also add bigram features
    for i in range(len(words) - 1):
        bigram = f"{words[i]}_{words[i+1]}"
        h = int(hashlib.md5(bigram.encode()).hexdigest(), 16)
        idx = h % dim
        embedding[idx] += 0.5
    
    # Normalize
    norm = math.sqrt(sum(x * x for x in embedding))
    if norm > 0:
        embedding = [x / norm for x in embedding]
    
    return embedding


def _mock_response(messages: list[dict]) -> str:
    """Generate a mock response when no API key is available."""
    last_msg = messages[-1].get("content", "") if messages else ""
    
    if "classify" in last_msg.lower() or "category" in last_msg.lower():
        return json.dumps({"category": "Politics", "confidence": 0.75})
    elif "trader" in last_msg.lower():
        return json.dumps({
            "analysis": "Based on the trader's history, they show strong performance in political markets.",
            "recommendation": "Consider following this trader for political prediction markets.",
            "confidence": 0.7,
        })
    elif "json" in last_msg.lower():
        return json.dumps({"response": "Mock response — set OPENROUTER_API_KEY for real LLM calls"})
    else:
        return (
            "This is a mock response. To get real AI-powered responses, "
            "please set your OPENROUTER_API_KEY in the .env file. "
            "You can get a free API key at https://openrouter.ai"
        )
