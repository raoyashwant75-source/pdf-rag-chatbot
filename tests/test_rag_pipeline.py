"""Automated tests covering ingestion, retrieval, metadata, error handling, and LLM logic."""

from types import SimpleNamespace
import pytest

from config import get_gemini_api_key
from ingestion import (
    PDFExtractionError,
    extract_text_from_pdf,
    ingest_pdfs,
    split_pages_into_chunks,
)
from llm import LLMError, NOT_FOUND_MESSAGE, generate_answer
from retrieval import (
    build_context_string,
    clear_vector_store,
    load_vector_store,
    retrieve_relevant_chunks,
)
from utils.helpers import RetrievedChunk, summarize_sources


def build_pdf_bytes(pages_text: list[str]) -> bytes:
    """Build a valid multi-page PDF byte string containing the given page texts."""
    objects: list[bytes] = []

    # Object 1: Catalog
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    # Object 2: Pages (kids filled after knowing page object numbers)
    page_count = len(pages_text)
    # Page objects start at 4; font is object 3
    page_obj_nums = [4 + i * 2 for i in range(page_count)]
    kids_str = " ".join(f"{num} 0 R" for num in page_obj_nums)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {page_count} >>\nendobj\n".encode(
            "latin-1"
        )
    )

    # Object 3: Helvetica Font
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    # Page + Content objects
    for i, text in enumerate(pages_text):
        page_num = 4 + i * 2
        content_num = page_num + 1
        escaped = (
            text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        )
        stream = (
            f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
            if escaped
            else b""
        )
        objects.append(
            f"{page_num} 0 obj\n<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {content_num} 0 R >>\nendobj\n".encode("latin-1")
        )
        objects.append(
            f"{content_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode(
                "latin-1"
            )
            + stream
            + b"\nendstream\nendobj\n"
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(pdf)


class FakeEmbeddingModel:
    """Lightweight deterministic embedding model for fast unit tests."""

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        import numpy as np

        keywords = [
            "python",
            "faiss",
            "gemini",
            "refund",
            "warranty",
            "solar",
            "mars",
            "database",
        ]
        vectors = []
        for text in texts:
            lowered = text.lower()
            vec = [float(lowered.count(kw)) for kw in keywords]
            norm = sum(x * x for x in vec) ** 0.5
            if norm > 0:
                vec = [x / norm for x in vec]
            else:
                vec = [1.0 / (len(keywords) ** 0.5)] * len(keywords)
            vectors.append(vec)
        return np.array(vectors, dtype="float32")


class FakeGeminiClient:
    """Stub Gemini client that records prompts and simulates API responses or failures."""

    def __init__(self, response_text: str = "", error: Exception | None = None):
        self.response_text = response_text
        self.error = error
        self.last_call = None
        self.models = self

    def generate_content(self, model, contents, config):
        self.last_call = {"model": model, "contents": contents, "config": config}
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.response_text)


def test_single_valid_pdf_extraction_and_page_metadata():
    pdf_bytes = build_pdf_bytes(
        [
            "Page one covers Python basics and installation.",
            "Page two explains FAISS vector search and cosine similarity.",
        ]
    )
    pages = extract_text_from_pdf(pdf_bytes, "guide.pdf")

    assert len(pages) == 2
    assert pages[0]["source"] == "guide.pdf"
    assert pages[0]["page"] == 1
    assert "Python basics" in pages[0]["text"]
    assert pages[1]["page"] == 2
    assert "FAISS vector search" in pages[1]["text"]

    chunks = split_pages_into_chunks(pages, chunk_size=100, chunk_overlap=20)
    assert all(chunk.source == "guide.pdf" for chunk in chunks)
    assert any(chunk.page == 1 for chunk in chunks)
    assert any(chunk.page == 2 for chunk in chunks)


def test_multiple_pdfs_ingestion_and_retrieval_sources(tmp_path):
    pdf1 = build_pdf_bytes(
        [
            "Refund policy: customers receive a full refund within 30 days.",
            "Warranty policy: hardware carries a 2 year warranty.",
        ]
    )
    pdf2 = build_pdf_bytes(
        [
            "Solar panels convert sunlight into electricity cleanly.",
            "Gemini API generates grounded answers from retrieved context.",
        ]
    )

    data_dir = tmp_path / "data"
    vector_dir = tmp_path / "vectorstore"
    model = FakeEmbeddingModel()

    index, chunks, summary = ingest_pdfs(
        uploaded_files=[("policy.pdf", pdf1), ("tech.pdf", pdf2)],
        embedding_model=model,
        save_to_disk=True,
        data_dir=data_dir,
        vectorstore_dir=vector_dir,
    )

    assert len(summary["processed_files"]) == 2
    assert summary["total_pages"] == 4
    assert index.ntotal == len(chunks)

    # Retrieve answer for a question present on page 2 of policy.pdf
    results = retrieve_relevant_chunks(
        query="What is the warranty period?",
        index=index,
        chunks=chunks,
        embedding_model=model,
        top_k=2,
    )
    assert len(results) >= 1
    assert results[0].source == "policy.pdf"
    assert results[0].page == 2
    assert "warranty" in results[0].text.lower()

    # Check persistence and reset
    loaded = load_vector_store(vectorstore_dir=vector_dir)
    assert loaded is not None
    loaded_index, loaded_chunks = loaded
    assert loaded_index.ntotal == index.ntotal
    assert len(loaded_chunks) == len(chunks)

    (data_dir / ".gitkeep").write_text("", encoding="utf-8")
    clear_vector_store(vectorstore_dir=vector_dir, data_dir=data_dir)
    assert load_vector_store(vectorstore_dir=vector_dir) is None
    assert (data_dir / ".gitkeep").exists()


def test_invalid_and_empty_pdfs():
    # Empty byte payload
    with pytest.raises(PDFExtractionError, match="empty"):
        extract_text_from_pdf(b"", "empty.pdf")

    # Wrong file extension
    with pytest.raises(PDFExtractionError, match="not a PDF"):
        extract_text_from_pdf(b"%PDF-1.4 fake", "notes.txt")

    # Corrupted / missing %PDF header
    with pytest.raises(PDFExtractionError, match="valid PDF"):
        extract_text_from_pdf(b"not actually a pdf", "broken.pdf")

    # Valid PDF structure but blank pages (no extractable text)
    blank_pdf = build_pdf_bytes(["", "   "])
    with pytest.raises(PDFExtractionError, match="No readable text"):
        extract_text_from_pdf(blank_pdf, "blank.pdf")


def test_mixed_valid_and_invalid_pdfs_in_batch(tmp_path):
    valid_pdf = build_pdf_bytes(["Python and FAISS power semantic retrieval."])
    model = FakeEmbeddingModel()

    index, chunks, summary = ingest_pdfs(
        uploaded_files=[
            ("valid.pdf", valid_pdf),
            ("corrupt.pdf", b"corrupted bytes"),
        ],
        embedding_model=model,
        save_to_disk=False,
        data_dir=tmp_path / "data",
        vectorstore_dir=tmp_path / "vectorstore",
    )

    assert len(summary["processed_files"]) == 1
    assert len(summary["failed_files"]) == 1
    assert summary["failed_files"][0]["filename"] == "corrupt.pdf"
    assert index.ntotal == len(chunks)


def test_llm_grounded_answer_with_sources():
    chunks = [
        RetrievedChunk(
            text="The project deadline is October 15, 2026.",
            source="roadmap.pdf",
            page=3,
            score=0.91,
        )
    ]
    fake_client = FakeGeminiClient(
        response_text="The project deadline is October 15, 2026 (roadmap.pdf, Page 3)."
    )

    answer = generate_answer(
        question="When is the project deadline?",
        retrieved_chunks=chunks,
        api_key="test-key",
        client=fake_client,
    )

    assert "October 15, 2026" in answer
    assert "roadmap.pdf" in fake_client.last_call["contents"]
    assert "Page: 3" in fake_client.last_call["contents"]
    assert summarize_sources(chunks) == [{"source": "roadmap.pdf", "pages": [3]}]
    assert "Source: roadmap.pdf | Page: 3" in build_context_string(chunks)


def test_llm_missing_info_returns_not_found():
    assert generate_answer(
        question="What is the capital of Mars?",
        retrieved_chunks=[],
        api_key="test-key",
    ) == NOT_FOUND_MESSAGE

    fake_client = FakeGeminiClient(response_text=NOT_FOUND_MESSAGE)
    chunks = [
        RetrievedChunk(
            text="This document only discusses Python virtual environments.",
            source="setup.pdf",
            page=1,
            score=0.12,
        )
    ]
    answer = generate_answer(
        question="What is the secret password?",
        retrieved_chunks=chunks,
        api_key="test-key",
        client=fake_client,
    )
    assert answer == NOT_FOUND_MESSAGE


def test_missing_api_key_and_api_failure(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert get_gemini_api_key() is None

    chunks = [
        RetrievedChunk(
            text="Sample chunk text.",
            source="doc.pdf",
            page=1,
            score=0.8,
        )
    ]

    with pytest.raises(LLMError, match="API key is missing"):
        generate_answer(
            question="What does the doc say?",
            retrieved_chunks=chunks,
            api_key=None,
        )

    failing_client = FakeGeminiClient(error=RuntimeError("503 Service Unavailable"))
    with pytest.raises(LLMError, match="Failed to get a response from Gemini API"):
        generate_answer(
            question="What does the doc say?",
            retrieved_chunks=chunks,
            api_key="test-key",
            client=failing_client,
        )
