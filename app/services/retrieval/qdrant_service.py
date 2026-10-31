import os
import re
import socket
import urllib.parse
from typing import List, Dict, Any, Optional
import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embedding import embed_query, get_embedding_dim

_client: Optional[QdrantClient] = None


def _is_host_reachable(url_str: str, timeout: float = 1.0) -> bool:
    """Quick socket check to verify if the remote Qdrant endpoint is reachable."""
    try:
        parsed = urllib.parse.urlparse(url_str)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 6333)
        if not host:
            return False
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def get_qdrant_client() -> QdrantClient:
    """
    Returns an active QdrantClient instance.
    Prioritizes Qdrant Cloud when reachable; seamlessly falls back
    to local disk storage (./data/qdrant_db) if cloud is unreachable or unconfigured.
    """
    global _client
    if _client is not None:
        return _client

    # 1. Local preference or missing cloud credentials
    if settings.QDRANT_PREFER_LOCAL or not settings.QDRANT_URL or not settings.QDRANT_API_KEY:
        logfire.info(f"Using local persistent Qdrant at {settings.QDRANT_LOCAL_PATH}")
        os.makedirs(settings.QDRANT_LOCAL_PATH, exist_ok=True)
        _client = QdrantClient(path=settings.QDRANT_LOCAL_PATH)
        return _client

    # 2. Fast connectivity check before attempting cloud connection
    if _is_host_reachable(settings.QDRANT_URL, timeout=1.0):
        try:
            cloud_client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY,
                timeout=5.0,
                check_compatibility=False
            )
            cloud_client.get_collections()
            logfire.info("Connected to Qdrant Cloud.")
            _client = cloud_client
            return _client
        except Exception as e:
            logfire.warning(f"Qdrant Cloud handshake failed ({e}). Falling back to local storage.")

    # 3. Fallback to local
    logfire.info(f"Using local persistent Qdrant storage at {settings.QDRANT_LOCAL_PATH}")
    os.makedirs(settings.QDRANT_LOCAL_PATH, exist_ok=True)
    _client = QdrantClient(path=settings.QDRANT_LOCAL_PATH)
    return _client


def ensure_collection(collection_name: Optional[str] = None) -> bool:
    """
    Ensures that the collection exists with the exact vector dimension
    matching `settings.EMBEDDING_DIM`. Rejects mismatched collections to prevent
    vector dimension corruption.
    """
    name = collection_name or settings.QDRANT_COLLECTION
    client = get_qdrant_client()
    dim = get_embedding_dim()

    try:
        if not client.collection_exists(name):
            client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE
                )
            )
            logfire.info(f"Created Qdrant collection '{name}' ({dim}-dim, Cosine).")
        else:
            col_info = client.get_collection(name)
            v_cfg = col_info.config.params.vectors
            col_dim = getattr(v_cfg, "size", None)
            if col_dim is None and isinstance(v_cfg, dict):
                col_dim = v_cfg.get("size")
            if col_dim is not None and col_dim != dim:
                raise ValueError(
                    f"Collection '{name}' dimension mismatch: existing collection has {col_dim}-dim vectors, "
                    f"but active embedding configuration expects {dim}-dim ({settings.EMBEDDING_PROVIDER} - {settings.EMBEDDING_MODEL}). "
                    f"Re-indexing required!"
                )
        return True
    except Exception as e:
        logfire.error(f"Failed to verify/create Qdrant collection '{name}': {e}")
        return False


def search_enterprise_knowledge(
    query: str,
    limit: Optional[int] = None,
    metadata_filter: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """
    Performs hybrid retrieval (Dense Vector + Lexical Keyword Matching)
    fused with Reciprocal Rank Fusion (RRF) against the enterprise knowledge base.

    Args:
        query: User search query string.
        limit: Number of candidate documents to retrieve (defaults to settings.RETRIEVAL_LIMIT).
        metadata_filter: Optional dictionary of payload key-values to filter by.

    Returns:
        List of dictionaries containing 'content', 'source', 'source_type', and 'score'.
    """
    lim = limit if limit is not None else settings.RETRIEVAL_LIMIT
    client = get_qdrant_client()
    collection_name = settings.QDRANT_COLLECTION

    try:
        ensure_collection(collection_name)
        query_vector = embed_query(query)

        query_filter = None
        if metadata_filter:
            conditions = [
                models.FieldCondition(
                    key=k,
                    match=models.MatchValue(value=v)
                )
                for k, v in metadata_filter.items()
            ]
            query_filter = models.Filter(must=conditions)

        # 1. Dense Vector Retrieval
        vector_res = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=lim * 2,
            query_filter=query_filter,
            with_payload=True
        )
        vector_points = list(vector_res.points)

        # 2. Sparse / Keyword Matching over Payload Text
        q_tokens = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 1]
        scrolled_records, _ = client.scroll(
            collection_name=collection_name,
            limit=250,
            scroll_filter=query_filter,
            with_payload=True
        )

        scored_keywords = []
        for point in scrolled_records:
            payload = point.payload or {}
            text = payload.get("text", "").lower()
            if not text:
                continue

            score = 0.0
            if query.lower() in text:
                score += 15.0

            text_tokens = re.findall(r"\w+", text)
            if not text_tokens:
                continue

            matches = sum(1 for tok in set(q_tokens) if tok in text_tokens)
            if matches > 0:
                tf_sum = sum(text_tokens.count(tok) for tok in set(q_tokens))
                coverage = matches / max(1, len(set(q_tokens)))
                score += (coverage * 5.0) + (tf_sum * 0.5)

            if score > 0.0:
                scored_keywords.append((score, point))

        scored_keywords.sort(key=lambda x: x[0], reverse=True)
        keyword_points = [p for _, p in scored_keywords[:lim * 2]]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_constant = 60.0
        rrf_scores: Dict[str, float] = {}
        point_map: Dict[str, Any] = {}

        for rank, p in enumerate(vector_points):
            pid = str(p.id)
            point_map[pid] = p
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (1.0 / (rrf_constant + rank + 1))

        for rank, p in enumerate(keyword_points):
            pid = str(p.id)
            point_map[pid] = p
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (1.0 / (rrf_constant + rank + 1))

        # Sort combined candidates by fused RRF score
        sorted_pids = sorted(rrf_scores.keys(), key=lambda pid: rrf_scores[pid], reverse=True)

        results: List[Dict[str, Any]] = []
        for pid in sorted_pids[:lim]:
            point = point_map[pid]
            payload = point.payload or {}
            results.append({
                "content": payload.get("text", ""),
                "source": payload.get("source", "Unknown"),
                "source_type": payload.get("source_type", "general"),
                "score": float(rrf_scores[pid]),
                "point_id": pid
            })

        return results

    except Exception as e:
        logfire.error(f"Qdrant hybrid search failed: {e}")
        return []


def wipe_collection(collection_name: Optional[str] = None) -> bool:
    """Deletes and recreates the collection."""
    name = collection_name or settings.QDRANT_COLLECTION
    client = get_qdrant_client()
    try:
        if client.collection_exists(name):
            client.delete_collection(name)
            logfire.info(f"Deleted collection '{name}'.")
        ensure_collection(name)
        return True
    except Exception as e:
        logfire.error(f"Failed to wipe collection '{name}': {e}")
        return False
