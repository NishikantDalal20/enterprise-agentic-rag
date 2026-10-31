import hashlib
import math
import re
import time
from typing import List
import numpy as np
import logfire
from app.config import settings

_active_model = None
_active_provider: str = settings.EMBEDDING_PROVIDER
_initialization_attempted = False


def _create_deterministic_embedding(text: str, dim: int = 768) -> List[float]:
    """
    Deterministic sub-word and token projection embedding generator.
    Produces unit-normalized dense vectors of exact dimension `dim` (768).
    Used when offline or as a zero-dependency local fallback.
    Preserves semantic similarity across overlapping vocabulary and phrases.
    """
    words = re.findall(r"\w+", text.lower())
    vec = np.zeros(dim, dtype=np.float32)

    if not words:
        vec[0] = 1.0
        return vec.tolist()

    for word in words:
        # Generate stable hash buckets for token and char n-grams
        h = int(hashlib.sha256(word.encode("utf-8")).hexdigest(), 16)
        idx1 = h % dim
        idx2 = (h >> 32) % dim
        idx3 = (h >> 64) % dim
        sign1 = 1.0 if (h & 1) else -1.0
        sign2 = 1.0 if (h & 2) else -1.0
        sign3 = 1.0 if (h & 4) else -1.0

        weight = 1.0 / math.sqrt(len(words))
        vec[idx1] += sign1 * weight
        vec[idx2] += sign2 * weight * 0.5
        vec[idx3] += sign3 * weight * 0.25

        # Subword bi-grams
        for i in range(len(word) - 2):
            sub = word[i : i + 3]
            sh = int(hashlib.md5(sub.encode("utf-8")).hexdigest(), 16)
            s_idx = sh % dim
            s_sign = 1.0 if (sh & 1) else -1.0
            vec[s_idx] += s_sign * weight * 0.2

    # L2 normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    else:
        vec[0] = 1.0

    return vec.tolist()


def _init_gemini_client():
    """Attempts to initialize and probe the Google Gemini Embeddings client."""
    if not settings.GEMINI_API_KEY:
        logfire.warning("GEMINI_API_KEY not configured. Falling back to local embeddings.")
        return None

    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        model = GoogleGenerativeAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
        )
        # Probe call to verify API key and network
        test_vec = model.embed_query("probe")
        if len(test_vec) != settings.EMBEDDING_DIM:
            logfire.warning(
                f"Gemini returned {len(test_vec)}-dim vector, but collection expects {settings.EMBEDDING_DIM}-dim. "
                f"Check settings.EMBEDDING_DIM."
            )
        logfire.info(f"Gemini embeddings active ({settings.EMBEDDING_MODEL}, {len(test_vec)}-dim).")
        return model
    except Exception as e:
        logfire.warning(f"Gemini embeddings probe failed: {e}. Falling back to deterministic local embeddings.")
        return None


def _init():
    """Initializes the active embedding model once per process."""
    global _active_model, _active_provider, _initialization_attempted
    if _initialization_attempted:
        return

    _initialization_attempted = True

    if settings.EMBEDDING_PROVIDER == "gemini":
        gemini = _init_gemini_client()
        if gemini is not None:
            _active_model = gemini
            _active_provider = "gemini"
            return

    # Fallback to local
    _active_model = None
    _active_provider = "local_deterministic"
    logfire.info(f"Local deterministic embeddings active (dimension: {settings.EMBEDDING_DIM}).")


def get_embedding_dim() -> int:
    """Returns the vector dimension for the active embedding configuration."""
    return settings.EMBEDDING_DIM


def get_active_provider() -> str:
    """Returns the active embedding provider name."""
    _init()
    return _active_provider


def _embed_batch(batch: List[str]) -> List[List[float]]:
    """Embeds a single batch with exponential backoff for rate limits."""
    _init()
    dim = settings.EMBEDDING_DIM

    if _active_provider == "gemini" and _active_model is not None:
        for attempt in range(settings.GROQ_MAX_RETRIES + 1):
            try:
                embeddings = _active_model.embed_documents(batch)
                # Verify dimensions
                for v in embeddings:
                    if len(v) != dim:
                        raise ValueError(f"Dimension mismatch from Gemini: got {len(v)}, expected {dim}")
                return embeddings
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
                if is_rate_limit and attempt < settings.GROQ_MAX_RETRIES:
                    wait = 2 ** attempt
                    logfire.warning(f"Gemini rate limit hit. Retrying in {wait}s (attempt {attempt + 1})...")
                    time.sleep(wait)
                else:
                    logfire.warning(f"Gemini batch embedding failed: {e}. Using deterministic local embeddings.")
                    break

    # Fallback path
    return [_create_deterministic_embedding(text, dim=dim) for text in batch]


def embed_query(query: str) -> List[float]:
    """
    Embeds a single query string.
    Guarantees returning a vector of exact dimension `settings.EMBEDDING_DIM`.
    """
    _init()
    dim = settings.EMBEDDING_DIM

    if _active_provider == "gemini" and _active_model is not None:
        try:
            vec = _active_model.embed_query(query)
            if len(vec) == dim:
                return vec
            logfire.warning(f"Gemini dimension {len(vec)} != {dim}. Falling back to local embedding.")
        except Exception as e:
            logfire.warning(f"Gemini query embedding failed: {e}. Falling back.")

    return _create_deterministic_embedding(query, dim=dim)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embeds a list of texts in configurable batch sizes.
    Guarantees returning vectors of exact dimension `settings.EMBEDDING_DIM`.
    """
    if not texts:
        return []

    _init()
    batch_size = settings.EMBEDDING_BATCH_SIZE
    all_embeddings: List[List[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        all_embeddings.extend(_embed_batch(batch))

    return all_embeddings
