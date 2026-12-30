"""Small, dependency-free demonstrations of common advanced RAG retrieval patterns.

These strategies reuse the app's BM25 index. They demonstrate query expansion,
rank fusion, contextual retrieval and a lightweight reranker; vector and graph
databases are intentionally not simulated here.
"""
from __future__ import annotations

import re
from typing import Any


def expand_query(query: str) -> list[str]:
    """Create a few lexical search variants from the user's question."""
    variants = [query]
    cleaned = re.sub(r"[^\w\s'-]", " ", query)
    terms = [word for word in cleaned.split() if len(word) > 2]
    if terms:
        variants.append(" ".join(terms))
    # Asking as a short phrase often helps BM25 avoid conversational filler.
    if len(terms) > 3:
        variants.append(" ".join(terms[:4]))
    return list(dict.fromkeys(variants))


def compare_strategies(engine: Any, query: str, top_k: int = 5) -> dict[str, Any]:
    """Run four explainable retrieval variants and return their ranked evidence."""
    baseline = engine.search(query, top_k)

    # Query transformation: search with a concise variant, then de-duplicate.
    transformed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for variant in expand_query(query):
        for item in engine.search(variant, top_k):
            if item["id"] not in seen:
                transformed.append({**item, "matched_query": variant})
                seen.add(item["id"])
    transformed = transformed[:top_k]

    # Reciprocal Rank Fusion (RRF): combine rankings from the original and
    # transformed queries without assuming their BM25 score scales match.
    fused_scores: dict[str, float] = {}
    chunk_by_id: dict[str, dict[str, Any]] = {}
    for variant in expand_query(query):
        for rank, item in enumerate(engine.search(variant, top_k * 2), 1):
            fused_scores[item["id"]] = fused_scores.get(item["id"], 0.0) + 1 / (60 + rank)
            chunk_by_id[item["id"]] = item
    fused = [
        {**chunk_by_id[chunk_id], "score": round(score, 6), "rrf_score": round(score, 6)}
        for chunk_id, score in sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
    ]

    # Lightweight reranking: favor retrieved passages that cover more distinct
    # query terms. Production rerankers typically use a cross-encoder model.
    query_terms = {word.lower() for word in re.findall(r"[\w'-]+", query) if len(word) > 2}
    candidates = engine.search(query, max(top_k * 3, top_k))
    reranked = []
    for item in candidates:
        passage_terms = {word.lower() for word in re.findall(r"[\w'-]+", item["text"]) }
        coverage = len(query_terms & passage_terms) / max(1, len(query_terms))
        reranked.append({**item, "rerank_score": round(0.65 * coverage + 0.35 * (item["score"] / max(1, candidates[0]["score"])), 6)})
    reranked.sort(key=lambda row: row["rerank_score"], reverse=True)

    # Contextual retrieval: expand each matched chunk with its neighboring
    # chunks from the same source document to restore surrounding context.
    by_doc_index = {(chunk.document, chunk.index): chunk for chunk in engine.chunks}
    contextual = []
    for item in baseline:
        chunk = next((c for c in engine.chunks if c.id == item["id"]), None)
        if not chunk:
            continue
        neighbor = by_doc_index.get((chunk.document, chunk.index + 1))
        context = item["text"] + ((" … " + neighbor.text) if neighbor else "")
        contextual.append({**item, "context_text": context})

    return {
        "query": query,
        "strategies": [
            {"id": "bm25", "name": "BM25 baseline", "description": "Keyword ranking; fastest and easiest to inspect.", "results": baseline},
            {"id": "query_transform", "name": "Query expansion", "description": "Search concise query variants, then de-duplicate evidence.", "results": transformed},
            {"id": "rrf", "name": "Rank fusion (RRF)", "description": "Combine several ranked lists using reciprocal-rank fusion.", "results": fused},
            {"id": "rerank", "name": "Retrieve + rerank", "description": "Fetch extra candidates, then rerank by lexical coverage (demo scorer).", "results": reranked[:top_k]},
            {"id": "context", "name": "Context expansion", "description": "Retrieve a chunk and attach the next neighboring chunk.", "results": contextual},
        ],
        "note": "This teaching demo uses BM25 throughout. Vector/hybrid search, neural reranking, graph RAG, and agentic workflows need additional components and are not simulated.",
    }
