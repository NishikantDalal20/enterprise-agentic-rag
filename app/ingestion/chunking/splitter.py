from typing import List, Optional
import logfire
from app.config import settings


def chunk_text(
    text: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    separators: Optional[List[str]] = None,
) -> List[str]:
    """
    Intelligent recursive text splitter with configurable chunk size and overlap.
    Preserves semantic boundaries (paragraphs, sentences, words) before falling back
    to character splits.

    Args:
        text: Source text to split.
        chunk_size: Maximum characters per chunk (defaults to settings.CHUNK_SIZE).
        chunk_overlap: Overlap characters between consecutive chunks (defaults to settings.CHUNK_OVERLAP).
        separators: Priority list of delimiters to split on.

    Returns:
        List of trimmed text chunks.
    """
    size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

    if overlap >= size:
        raise ValueError(f"chunk_overlap ({overlap}) must be strictly less than chunk_size ({size})")

    if not text or not text.strip():
        return []

    if separators is None:
        separators = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]

    def _split_text(content: str, seps: List[str]) -> List[str]:
        if not content.strip():
            return []

        if len(content) <= size:
            return [content.strip()]

        separator = seps[-1]
        for sep in seps:
            if sep == "":
                separator = ""
                break
            if sep in content:
                separator = sep
                break

        if separator:
            splits = content.split(separator)
        else:
            splits = list(content)

        # Merge splits into chunks respecting size and overlap
        chunks: List[str] = []
        current_doc: List[str] = []
        total_len = 0

        for s in splits:
            s_len = len(s) + (len(separator) if current_doc else 0)
            if total_len + s_len > size and current_doc:
                merged = separator.join(current_doc).strip()
                if merged:
                    chunks.append(merged)

                # Keep trailing pieces for overlap
                while current_doc and total_len > overlap:
                    popped = current_doc.pop(0)
                    total_len -= len(popped) + (len(separator) if current_doc else 0)

            current_doc.append(s)
            total_len += len(s) + (len(separator) if len(current_doc) > 1 else 0)

        if current_doc:
            merged = separator.join(current_doc).strip()
            if merged:
                chunks.append(merged)

        # Recurse on any chunk that is still oversized
        final_chunks: List[str] = []
        remaining_seps = seps[seps.index(separator) + 1 :] if separator in seps and separator != "" else []

        for ch in chunks:
            if len(ch) > size and remaining_seps:
                final_chunks.extend(_split_text(ch, remaining_seps))
            else:
                final_chunks.append(ch)

        return [c for c in final_chunks if c.strip()]

    result = _split_text(text, separators)
    return result
