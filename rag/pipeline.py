"""
RAG Pipeline — Retrieval-Augmented Generation for prediction market research.

Implements:
- Document ingestion & chunking
- Lightweight embedding generation (hash-based + TF-IDF)
- Cosine similarity retrieval
- Context-enriched LLM responses
"""

import uuid
import math
import json
from typing import Optional
from loguru import logger

from tools.llm_client import generate_embedding, chat_completion
from tools.scraper import scrape_google_search, scrape_news, scrape_web_page
from data.database import insert_rag_document, get_rag_documents
from config import RAG_CHUNK_SIZE, RAG_TOP_K


# ─────────────────────────────────────────────
# Document Processing
# ─────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = None, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks for embedding.
    
    Args:
        text: Full text to chunk
        chunk_size: Characters per chunk (default from config)
        overlap: Number of overlapping characters between chunks
    
    Returns:
        List of text chunks
    """
    if not text:
        return []
    
    size = chunk_size or RAG_CHUNK_SIZE
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + size
        chunk = text[start:end]
        
        # Try to break at sentence boundary
        if end < len(text):
            last_period = chunk.rfind(".")
            last_newline = chunk.rfind("\n")
            break_point = max(last_period, last_newline)
            if break_point > size * 0.5:
                chunk = chunk[:break_point + 1]
                end = start + break_point + 1
        
        chunks.append(chunk.strip())
        start = end - overlap
    
    return [c for c in chunks if len(c) > 20]  # Filter tiny chunks


def ingest_document(
    content: str,
    source: str,
    title: str = "",
    url: str = "",
    category: str = "",
) -> list[dict]:
    """
    Ingest a document into the RAG store.
    
    Args:
        content: Document text content
        source: Source identifier (e.g., 'apify', 'manual')
        title: Document title
        url: Source URL
        category: Category/niche
    
    Returns:
        List of stored document chunks
    """
    logger.info(f"Ingesting document: {title or source} ({len(content)} chars)")
    
    chunks = chunk_text(content)
    stored = []
    
    for i, chunk in enumerate(chunks):
        embedding = generate_embedding(chunk)
        
        doc = {
            "doc_id": f"doc_{uuid.uuid4().hex[:16]}",
            "source": source,
            "title": f"{title} [chunk {i+1}/{len(chunks)}]" if len(chunks) > 1 else title,
            "content": chunk,
            "url": url,
            "category": category,
            "embedding": embedding,
            "chunk_index": i,
        }
        
        insert_rag_document(doc)
        stored.append(doc)
    
    logger.info(f"Ingested {len(stored)} chunks from: {title or source}")
    return stored


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    return dot / (norm_a * norm_b)


def retrieve(
    query: str,
    category: Optional[str] = None,
    top_k: int = None,
) -> list[dict]:
    """
    Retrieve the most relevant documents for a query.
    
    Args:
        query: Search query
        category: Optional category filter
        top_k: Number of results to return
    
    Returns:
        List of relevant document chunks with similarity scores
    """
    k = top_k or RAG_TOP_K
    
    # Generate query embedding
    query_embedding = generate_embedding(query)
    
    # Get all documents (filtered by category if specified)
    documents = get_rag_documents(category=category, limit=500)
    
    if not documents:
        logger.info("No documents in RAG store — returning empty results")
        return []
    
    # Compute similarities
    scored = []
    for doc in documents:
        embedding = doc.get("embedding", [])
        if isinstance(embedding, str):
            try:
                embedding = json.loads(embedding)
            except (json.JSONDecodeError, TypeError):
                embedding = []
        
        if embedding:
            sim = cosine_similarity(query_embedding, embedding)
            scored.append({**doc, "similarity": sim})
    
    # Sort by similarity (descending)
    scored.sort(key=lambda x: x.get("similarity", 0), reverse=True)
    
    results = scored[:k]
    logger.info(f"Retrieved {len(results)} documents for query: {query[:50]}...")
    
    return results


def enrich_with_scraping(
    topic: str,
    category: str = "",
    scrape_news_flag: bool = True,
    scrape_search_flag: bool = True,
) -> list[dict]:
    """
    Scrape web data and ingest into RAG store.
    
    Args:
        topic: Topic to research
        category: Category for organization
        scrape_news_flag: Whether to scrape news
        scrape_search_flag: Whether to scrape Google search
    
    Returns:
        List of all ingested documents
    """
    all_docs = []
    
    # Scrape news articles
    if scrape_news_flag:
        logger.info(f"Scraping news for: {topic}")
        news = scrape_news(topic)
        for article in news:
            docs = ingest_document(
                content=article.get("content", ""),
                source=article.get("source", "news"),
                title=article.get("title", ""),
                url=article.get("url", ""),
                category=category or topic,
            )
            all_docs.extend(docs)
    
    # Scrape Google search results
    if scrape_search_flag:
        logger.info(f"Scraping search for: {topic}")
        results = scrape_google_search(f"{topic} prediction market analysis")
        for result in results:
            docs = ingest_document(
                content=result.get("snippet", ""),
                source=result.get("source", "search"),
                title=result.get("title", ""),
                url=result.get("url", ""),
                category=category or topic,
            )
            all_docs.extend(docs)
    
    logger.info(f"Enrichment complete: {len(all_docs)} documents ingested for {topic}")
    return all_docs


def rag_query(
    question: str,
    category: Optional[str] = None,
    include_context: bool = True,
) -> dict:
    """
    Full RAG pipeline: retrieve context and generate answer.
    
    Args:
        question: User's question
        category: Optional category filter for retrieval
        include_context: Whether to include retrieved context in response
    
    Returns:
        Dict with 'answer', 'context', and 'sources'
    """
    logger.info(f"RAG query: {question}")
    
    # Retrieve relevant documents
    context_docs = retrieve(question, category=category)
    
    # Build context string
    context_parts = []
    sources = []
    for doc in context_docs:
        context_parts.append(f"[Source: {doc.get('title', 'Unknown')}]\n{doc.get('content', '')}")
        if doc.get("url"):
            sources.append({"title": doc.get("title"), "url": doc.get("url")})
    
    context_str = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant context found."
    
    # Generate answer with LLM
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert prediction market analyst. Answer questions using "
                "the provided context about traders, markets, and predictions. "
                "Be specific and data-driven. If the context doesn't contain "
                "relevant information, say so honestly."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{context_str}\n\n"
                f"Question: {question}\n\n"
                "Provide a detailed, helpful answer based on the context above."
            ),
        },
    ]
    
    answer = chat_completion(messages, temperature=0.5)
    
    result = {
        "answer": answer,
        "sources": sources,
        "num_context_docs": len(context_docs),
    }
    
    if include_context:
        result["context"] = context_str
    
    return result
