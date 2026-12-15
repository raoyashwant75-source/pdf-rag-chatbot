"""Shared data models, file validation, and source formatting utilities."""

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class TextChunk:
    """Represents a single chunk of text extracted from a PDF page."""

    text: str
    source: str
    page: int
    chunk_id: int

    def to_dict(self) -> dict:
        """Convert the chunk to a JSON-serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TextChunk":
        """Create a TextChunk instance from a dictionary."""
        return cls(
            text=data["text"],
            source=data["source"],
            page=int(data["page"]),
            chunk_id=int(data["chunk_id"]),
        )


@dataclass
class RetrievedChunk:
    """Represents a chunk retrieved from FAISS with its similarity score."""

    text: str
    source: str
    page: int
    score: float


def validate_pdf_file(filename: str, file_bytes: bytes) -> None:
    """Validate that an uploaded file has a .pdf extension and valid PDF header."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValueError(f"'{filename}' is not a PDF file. Please upload .pdf files only.")

    if not file_bytes or len(file_bytes.strip()) == 0:
        raise ValueError(f"'{filename}' is empty (0 bytes).")

    # Valid PDF files begin with the '%PDF-' magic header (possibly after leading whitespace).
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise ValueError(
            f"'{filename}' does not appear to be a valid PDF file (missing %PDF header)."
        )


def sanitize_filename(filename: str) -> str:
    """Return a safe base filename without directory traversal components."""
    return Path(filename).name


def summarize_sources(retrieved_chunks: list[RetrievedChunk]) -> list[dict]:
    """Group retrieved chunks into a deduplicated summary by PDF name and page numbers."""
    grouped: dict[str, set[int]] = {}
    for chunk in retrieved_chunks:
        grouped.setdefault(chunk.source, set()).add(chunk.page)

    return [
        {"source": source, "pages": sorted(pages)}
        for source, pages in grouped.items()
    ]
