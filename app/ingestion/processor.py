import os
import sys
import uuid
import json
from typing import Dict, Any, List, Optional
import logfire

from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embedding import embed_texts, get_embedding_dim
from app.services.retrieval.qdrant_service import get_qdrant_client, ensure_collection, wipe_collection
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.office import parse_office
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitter import chunk_text

PROCESSED_DATA_DIR = "processed_data"


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def process_file(file_path: str, filename: str, source_type: str) -> int:
    """
    Parses a single file, chunks it, saves processed metadata locally,
    generates embeddings, and indexes chunks into Qdrant.
    Returns the number of chunks indexed.
    """
    logfire.info(f"Processing file: {filename} (source={source_type})")
    ext = filename.lower().rsplit(".", 1)[-1]

    try:
        if ext == "pdf":
            full_text = parse_pdf(file_path)
        elif ext in ("html", "htm"):
            full_text = parse_html(file_path)
        elif ext == "txt":
            full_text = parse_text(file_path)
        elif ext in ("docx", "pptx"):
            full_text = parse_office(file_path)
        else:
            logfire.warning(f"Unsupported file format: {filename}")
            return 0

        if not full_text or not full_text.strip():
            logfire.warning(f"No text extracted from {filename}")
            return 0

        # Chunk the text with configured size and overlap
        chunks = chunk_text(
            full_text,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )
        if not chunks:
            return 0

        # Save metadata locally
        processed_data = {
            "filename": filename,
            "source_type": source_type,
            "char_count": len(full_text),
            "chunk_count": len(chunks),
            "chunks": chunks,
        }
        save_processed_locally(processed_data, source_type, filename)

        # Embed and upsert to Qdrant
        client = get_qdrant_client()
        ensure_collection(settings.QDRANT_COLLECTION)
        embeddings = embed_texts(chunks)

        points = [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "text": chunk,
                    "source": filename,
                    "source_type": source_type,
                    "chunk_index": idx,
                    "total_chunks": len(chunks)
                },
            )
            for idx, (chunk, vector) in enumerate(zip(chunks, embeddings))
        ]

        client.upsert(
            collection_name=settings.QDRANT_COLLECTION,
            points=points,
        )
        logfire.info(f"Successfully indexed {len(points)} chunks from {filename}.")
        return len(points)

    except Exception as e:
        logfire.error(f"Error processing {filename}: {e}")
        return 0


def run_universal_ingestion(
    base_dir: str = "DATA",
    explicit_source_type: Optional[str] = None,
    wipe: bool = False
) -> Dict[str, Any]:
    """
    Recursively scans base_dir and ingests documents into Qdrant.
    """
    if wipe:
        wipe_collection(settings.QDRANT_COLLECTION)

    client = get_qdrant_client()
    ensure_collection(settings.QDRANT_COLLECTION)

    total_files = 0
    total_chunks = 0
    processed_sources = []

    if not os.path.exists(base_dir):
        logfire.error(f"Directory {base_dir} does not exist.")
        return {"files": 0, "chunks": 0, "sources": []}

    # Discover files
    for root, dirs, files in os.walk(base_dir):
        rel_path = os.path.relpath(root, base_dir)
        source_type = explicit_source_type or (
            "true" if "true" in rel_path.lower()
            else "noisy" if "noisy" in rel_path.lower()
            else "general"
        )

        for f in files:
            ext = f.lower().rsplit(".", 1)[-1]
            if ext in ("pdf", "docx", "pptx", "html", "htm", "txt"):
                file_path = os.path.join(root, f)
                chunks_indexed = process_file(file_path, f, source_type)
                if chunks_indexed > 0:
                    total_files += 1
                    total_chunks += chunks_indexed
                    processed_sources.append(f)

    logfire.info(f"Ingestion finished: {total_files} files, {total_chunks} chunks.")
    return {
        "files_processed": total_files,
        "chunks_indexed": total_chunks,
        "sources": processed_sources
    }


if __name__ == "__main__":
    wipe_arg = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]
    target = clean_args[1] if len(clean_args) > 1 else "DATA/true_data"
    source = clean_args[2] if len(clean_args) > 2 else None

    result = run_universal_ingestion(base_dir=target, explicit_source_type=source, wipe=wipe_arg)
    print(f"Ingestion complete: {result['files_processed']} files, {result['chunks_indexed']} chunks.")
