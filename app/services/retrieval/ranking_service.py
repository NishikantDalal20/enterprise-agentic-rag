import os
import re
import time
from typing import List, Dict, Any, Union, Optional
import logfire
from app.config import settings

_ranker = None
_ranker_init_attempted = False


def _get_ranker():
    """
    Initializes FlashRank engine lazily.
    If the model is not cached and offline, falls back immediately
    to the lexical-semantic scorer without waiting on network timeouts.
    """
    global _ranker, _ranker_init_attempted
    if _ranker is not None:
        return _ranker

    if _ranker_init_attempted:
        return None

    _ranker_init_attempted = True
    cache_dir = os.path.abspath(settings.FLASHRANK_CACHE_DIR)
    os.makedirs(cache_dir, exist_ok=True)
    
    # Check if local model directory already has the model files
    model_name = "ms-marco-TinyBERT-L-2-v2"
    model_path = os.path.join(cache_dir, model_name)
    has_local_model = os.path.isdir(model_path) and any(os.scandir(model_path))

    try:
        from flashrank import Ranker
        if has_local_model:
            logfire.info(f"Loading cached FlashRank Model from {model_path}...")
            _ranker = Ranker(model_name=model_name, cache_dir=cache_dir)
            return _ranker
        else:
            # Only attempt download if we have internet connectivity
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1.0)
            result = sock.connect_ex(("huggingface.co", 443))
            sock.close()
            if result == 0:
                logfire.info(f"Downloading & Initializing FlashRank Model in {cache_dir}...")
                _ranker = Ranker(model_name=model_name, cache_dir=cache_dir)
                return _ranker
            else:
                logfire.info("Offline mode: FlashRank model not cached locally. Using lexical-semantic cross-encoder.")
                return None
    except Exception as e:
        logfire.info(f"FlashRank fallback activated: {e}")
        return None


def _fallback_lexical_rerank(
    query: str,
    passages: List[Dict[str, Any]],
    top_n: int = 5
) -> List[Dict[str, Any]]:
    """
    Deterministic cross-scoring fallback when neural ranker is unavailable.
    Uses BM25-style term frequency with phrase matching and query term coverage.
    """
    query_tokens = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 1]
    if not query_tokens:
        return passages[:top_n]

    scored = []
    for p in passages:
        text = p.get("text", "") if isinstance(p, dict) else str(p)
        text_lower = text.lower()
        score = 0.0

        # Exact query match boost
        if query.lower() in text_lower:
            score += 10.0

        doc_tokens = re.findall(r"\w+", text_lower)
        doc_len = max(len(doc_tokens), 1)

        matched_tokens = 0
        for q_token in set(query_tokens):
            tf = doc_tokens.count(q_token)
            if tf > 0:
                matched_tokens += 1
                # BM25-like saturation curve
                score += (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * (doc_len / 300.0)))

        # Coverage factor: higher proportion of matched query words gets non-linear reward
        coverage = matched_tokens / len(set(query_tokens))
        score *= (1.0 + coverage * 2.0)

        scored.append((score, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:top_n]]


def rerank_documents(
    query: str,
    documents: List[Union[Dict[str, Any], str]],
    top_n: Optional[int] = None
) -> List[Union[Dict[str, Any], str]]:
    """
    Refines retrieval results by re-scoring candidates against the query semantically.
    Preserves document dictionaries and metadata (source, scores).

    Args:
        query: User search query.
        documents: List of document dictionaries or strings.
        top_n: Number of reranked results to return (defaults to settings.RERANK_TOP_N).

    Returns:
        Top-N reranked documents.
    """
    n = top_n if top_n is not None else settings.RERANK_TOP_N
    if not documents:
        return []

    start_time = time.time()

    # Format into passages expected by FlashRank
    passages = []
    for i, doc in enumerate(documents):
        if isinstance(doc, dict):
            text = doc.get("content") or doc.get("text", "")
            passages.append({"id": i, "text": text, "_raw": doc})
        else:
            passages.append({"id": i, "text": str(doc), "_raw": doc})

    ranker = _get_ranker()

    if ranker is not None:
        try:
            from flashrank import RerankRequest
            flash_passages = [{"id": p["id"], "text": p["text"]} for p in passages]
            request = RerankRequest(query=query, passages=flash_passages)
            results = ranker.rerank(request)

            reranked = []
            for res in results[:n]:
                original_doc = passages[res["id"]]["_raw"]
                if isinstance(original_doc, dict):
                    doc_copy = dict(original_doc)
                    doc_copy["rerank_score"] = float(res.get("score", 0.0))
                    reranked.append(doc_copy)
                else:
                    reranked.append(original_doc)

            duration = time.time() - start_time
            logfire.info(f"FlashRank rerank complete in {duration:.3f}s. Kept top {len(reranked)}.")
            return reranked
        except Exception as e:
            logfire.warning(f"FlashRank rerank error: {e}. Using lexical-semantic scorer.")

    # Fast fallback path
    fallback_results = _fallback_lexical_rerank(query, passages, top_n=n)
    duration = time.time() - start_time
    logfire.info(f"Semantic scoring complete in {duration:.3f}s. Kept top {len(fallback_results)}.")

    final_results = []
    for item in fallback_results:
        final_results.append(item["_raw"])

    return final_results
