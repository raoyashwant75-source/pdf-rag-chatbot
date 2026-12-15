"""Document ingestion pipeline: PDF extraction, chunking, embeddings, and FAISS indexing."""

import io
import json
from pathlib import Path

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_MODEL_NAME,
    VECTORSTORE_DIR,
    ensure_directories,
)
from utils.helpers import TextChunk, sanitize_filename, validate_pdf_file


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract text page-by-page from a PDF while preserving 1-based page numbers.

    Args:
        file_bytes: Raw bytes of the uploaded PDF file.
        filename: Original name of the PDF file.

    Returns:
        A list of dicts, each containing 'text', 'source', and 'page'.

    Raises:
        PDFExtractionError: If the file is invalid, encrypted, unreadable, or has no text.
    """
    safe_name = sanitize_filename(filename)

    try:
        validate_pdf_file(safe_name, file_bytes)
    except ValueError as exc:
        raise PDFExtractionError(str(exc)) from exc

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError as exc:
        raise PDFExtractionError(f"Could not parse '{safe_name}': {exc}") from exc
    except Exception as exc:
        raise PDFExtractionError(f"Unexpected error reading '{safe_name}': {exc}") from exc

    if reader.is_encrypted:
        raise PDFExtractionError(
            f"'{safe_name}' is password-protected/encrypted and cannot be read."
        )

    if len(reader.pages) == 0:
        raise PDFExtractionError(f"'{safe_name}' contains 0 pages.")

    pages_with_text: list[dict] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""

        cleaned_text = raw_text.strip()
        if cleaned_text:
            pages_with_text.append(
                {
                    "text": cleaned_text,
                    "source": safe_name,
                    "page": page_number,
                }
            )

    if not pages_with_text:
        raise PDFExtractionError(
            f"No readable text found in '{safe_name}'. "
            "It may be empty or a scanned image-only PDF."
        )

    return pages_with_text


def split_pages_into_chunks(
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split extracted PDF pages into overlapping chunks while preserving page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[TextChunk] = []
    chunk_id = 0

    for page_item in pages:
        split_texts = splitter.split_text(page_item["text"])
        for text_piece in split_texts:
            cleaned_piece = text_piece.strip()
            if not cleaned_piece:
                continue
            chunks.append(
                TextChunk(
                    text=cleaned_piece,
                    source=page_item["source"],
                    page=int(page_item["page"]),
                    chunk_id=chunk_id,
                )
            )
            chunk_id += 1

    return chunks


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and return the HuggingFace SentenceTransformer embedding model."""
    return SentenceTransformer(model_name)


def generate_embeddings(
    chunks: list[TextChunk],
    embedding_model: SentenceTransformer,
) -> np.ndarray:
    """Generate L2-normalized float32 embeddings for a list of TextChunk objects."""
    if not chunks:
        raise ValueError("Cannot generate embeddings for an empty chunk list.")

    texts = [chunk.text for chunk in chunks]
    vectors = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Create a FAISS Inner Product index from normalized embeddings (cosine similarity)."""
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D numpy array.")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def save_vector_store(
    index: faiss.Index,
    chunks: list[TextChunk],
    vectorstore_dir: Path = VECTORSTORE_DIR,
) -> None:
    """Persist the FAISS index and chunk metadata to disk."""
    vectorstore_dir.mkdir(parents=True, exist_ok=True)
    index_path = vectorstore_dir / "index.faiss"
    metadata_path = vectorstore_dir / "metadata.json"

    faiss.write_index(index, str(index_path))
    metadata = [chunk.to_dict() for chunk in chunks]
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def ingest_pdfs(
    uploaded_files: list[tuple[str, bytes]],
    embedding_model: SentenceTransformer | None = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    save_to_disk: bool = True,
    data_dir: Path = DATA_DIR,
    vectorstore_dir: Path = VECTORSTORE_DIR,
) -> tuple[faiss.IndexFlatIP, list[TextChunk], dict]:
    """Run the complete ingestion pipeline on one or more uploaded PDF files.

    Args:
        uploaded_files: List of (filename, file_bytes) tuples.
        embedding_model: Optional pre-loaded SentenceTransformer instance.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap characters between consecutive chunks.
        save_to_disk: Whether to save uploaded PDFs and the FAISS store on disk.
        data_dir: Directory to save uploaded PDFs.
        vectorstore_dir: Directory to save FAISS index and metadata.

    Returns:
        Tuple of (faiss_index, chunks, summary_dict).

    Raises:
        PDFExtractionError: If no valid PDF content could be extracted from any file.
    """
    if not uploaded_files:
        raise PDFExtractionError("No PDF files were provided for ingestion.")

    if save_to_disk:
        ensure_directories(data_dir=data_dir, vectorstore_dir=vectorstore_dir)

    all_pages: list[dict] = []
    processed_files: list[dict] = []
    failed_files: list[dict] = []

    for filename, file_bytes in uploaded_files:
        safe_name = sanitize_filename(filename)
        try:
            pages = extract_text_from_pdf(file_bytes=file_bytes, filename=safe_name)
            all_pages.extend(pages)
            processed_files.append({"filename": safe_name, "pages": len(pages)})

            if save_to_disk:
                (data_dir / safe_name).write_bytes(file_bytes)
        except PDFExtractionError as exc:
            failed_files.append({"filename": safe_name, "error": str(exc)})

    if not all_pages:
        error_details = "; ".join(item["error"] for item in failed_files)
        raise PDFExtractionError(
            f"Could not extract text from any uploaded PDF. Details: {error_details}"
        )

    chunks = split_pages_into_chunks(
        pages=all_pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise PDFExtractionError("No text chunks were produced from the uploaded PDFs.")

    model = embedding_model or get_embedding_model()
    embeddings = generate_embeddings(chunks=chunks, embedding_model=model)
    index = build_faiss_index(embeddings=embeddings)

    if save_to_disk:
        save_vector_store(index=index, chunks=chunks, vectorstore_dir=vectorstore_dir)

    summary = {
        "processed_files": processed_files,
        "failed_files": failed_files,
        "total_pages": len(all_pages),
        "total_chunks": len(chunks),
    }
    return index, chunks, summary
