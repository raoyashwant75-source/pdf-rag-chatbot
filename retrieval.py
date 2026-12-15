"""Retrieval pipeline: loading the FAISS index and performing semantic similarity search."""

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import DATA_DIR, TOP_K, VECTORSTORE_DIR
from utils.helpers import RetrievedChunk, TextChunk


def load_vector_store(
    vectorstore_dir: Path = VECTORSTORE_DIR,
) -> tuple[faiss.Index, list[TextChunk]] | None:
    """Load the persisted FAISS index and chunk metadata from disk if available."""
    index_path = vectorstore_dir / "index.faiss"
    metadata_path = vectorstore_dir / "metadata.json"

    if not index_path.exists() or not metadata_path.exists():
        return None

    index = faiss.read_index(str(index_path))
    raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    chunks = [TextChunk.from_dict(item) for item in raw_metadata]
    return index, chunks


def clear_vector_store(
    vectorstore_dir: Path = VECTORSTORE_DIR,
    data_dir: Path = DATA_DIR,
) -> None:
    """Remove saved FAISS index files and uploaded PDFs while preserving .gitkeep files."""
    for folder in (vectorstore_dir, data_dir):
        if not folder.exists():
            continue
        for item in folder.iterdir():
            if item.is_file() and item.name != ".gitkeep":
                item.unlink(missing_ok=True)


def embed_query(query: str, embedding_model: SentenceTransformer) -> np.ndarray:
    """Encode a user question into an L2-normalized float32 vector for FAISS search."""
    vector = embedding_model.encode(
        [query.strip()],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vector, dtype="float32")


def retrieve_relevant_chunks(
    query: str,
    index: faiss.Index,
    chunks: list[TextChunk],
    embedding_model: SentenceTransformer,
    top_k: int = TOP_K,
) -> list[RetrievedChunk]:
    """Retrieve the top-k most semantically similar chunks for the user query."""
    if not query or not query.strip():
        return []
    if index is None or not chunks or index.ntotal == 0:
        return []

    k = min(max(top_k, 1), len(chunks))
    query_vector = embed_query(query=query, embedding_model=embedding_model)
    scores, indices = index.search(query_vector, k)

    retrieved: list[RetrievedChunk] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        matched_chunk = chunks[idx]
        retrieved.append(
            RetrievedChunk(
                text=matched_chunk.text,
                source=matched_chunk.source,
                page=matched_chunk.page,
                score=float(score),
            )
        )

    return retrieved


def build_context_string(retrieved_chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with PDF name and page metadata for the LLM prompt."""
    formatted_parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        formatted_parts.append(
            f"[Excerpt {i} | Source: {chunk.source} | Page: {chunk.page}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(formatted_parts)
