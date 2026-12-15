"""Streamlit web interface for PDF Chatbot - Ask Your Documents."""

import streamlit as st

from config import TOP_K, get_gemini_api_key
from ingestion import PDFExtractionError, get_embedding_model, ingest_pdfs
from llm import LLMError, generate_answer
from retrieval import (
    clear_vector_store,
    load_vector_store,
    retrieve_relevant_chunks,
)
from utils.helpers import summarize_sources


@st.cache_resource(show_spinner="Loading embedding model...")
def load_cached_embedding_model():
    """Load and cache the HuggingFace SentenceTransformer model once per server session."""
    return get_embedding_model()


def init_session_state() -> None:
    """Initialize Streamlit session state variables and load persisted index if present."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "faiss_index" not in st.session_state or "chunks" not in st.session_state:
        persisted = load_vector_store()
        if persisted is not None:
            index, chunks = persisted
            st.session_state.faiss_index = index
            st.session_state.chunks = chunks
            sources = sorted({chunk.source for chunk in chunks})
            st.session_state.indexed_files = sources
        else:
            st.session_state.faiss_index = None
            st.session_state.chunks = []
            st.session_state.indexed_files = []


def render_source_references(sources: list[dict], chunks_info: list[dict]) -> None:
    """Render source PDF names, page numbers, and retrieved snippets in an expander."""
    if not sources:
        return

    summary_parts = [
        f"{item['source']} (Pages {', '.join(str(p) for p in item['pages'])})"
        for item in sources
    ]
    st.caption("Sources: " + " | ".join(summary_parts))

    with st.expander("View retrieved source excerpts"):
        for idx, chunk in enumerate(chunks_info, start=1):
            st.markdown(
                f"**Excerpt {idx} — {chunk['source']} (Page {chunk['page']})** "
                f"`similarity: {chunk['score']:.3f}`"
            )
            st.write(chunk["text"])
            if idx < len(chunks_info):
                st.divider()


def main() -> None:
    """Main entry point for the Streamlit application."""
    st.set_page_config(
        page_title="PDF Chatbot – Ask Your Documents",
        page_icon="📄",
        layout="wide",
    )

    init_session_state()

    st.title("PDF Chatbot – Ask Your Documents")
    st.markdown(
        "Upload one or more PDF files, index their content with FAISS, "
        "and ask questions grounded strictly in your documents."
    )

    # Sidebar: Document upload, status, and controls
    with st.sidebar:
        st.header("Document Upload")

        api_key = get_gemini_api_key()
        if api_key:
            st.success("Gemini API key detected.")
        else:
            st.warning(
                "Gemini API key not found. Add `GEMINI_API_KEY` to your `.env` file."
            )

        uploaded_files = st.file_uploader(
            "Upload PDF file(s)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Select one or more text-based PDF documents.",
        )

        if st.button("Process Documents", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one PDF file first.")
            else:
                file_payloads = [
                    (uploaded_file.name, uploaded_file.getvalue())
                    for uploaded_file in uploaded_files
                ]
                try:
                    with st.spinner("Extracting text, generating embeddings, and indexing..."):
                        embedding_model = load_cached_embedding_model()
                        index, chunks, summary = ingest_pdfs(
                            uploaded_files=file_payloads,
                            embedding_model=embedding_model,
                            save_to_disk=True,
                        )
                    st.session_state.faiss_index = index
                    st.session_state.chunks = chunks
                    st.session_state.indexed_files = [
                        item["filename"] for item in summary["processed_files"]
                    ]
                    st.success(
                        f"Indexed {len(summary['processed_files'])} PDF(s) "
                        f"({summary['total_pages']} pages, {summary['total_chunks']} chunks)."
                    )
                    for failed in summary["failed_files"]:
                        st.warning(f"Skipped {failed['filename']}: {failed['error']}")
                except PDFExtractionError as exc:
                    st.error(f"PDF processing error: {exc}")
                except Exception as exc:
                    st.error(f"Unexpected error during document processing: {exc}")

        st.divider()
        st.subheader("Index Status")
        if st.session_state.faiss_index is not None and st.session_state.chunks:
            st.info(
                f"Ready: {len(st.session_state.chunks)} chunks from "
                f"{len(st.session_state.indexed_files)} file(s)"
            )
            for fname in st.session_state.indexed_files:
                st.markdown(f"- `{fname}`")
        else:
            st.caption("No documents indexed yet.")

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        with col2:
            if st.button("Reset Index", use_container_width=True):
                clear_vector_store()
                st.session_state.faiss_index = None
                st.session_state.chunks = []
                st.session_state.indexed_files = []
                st.session_state.messages = []
                st.rerun()

    # Render existing conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_source_references(
                    sources=message["sources"],
                    chunks_info=message.get("chunks_info", []),
                )

    # Chat input
    user_question = st.chat_input("Ask a question about your uploaded PDFs...")
    if user_question:
        if st.session_state.faiss_index is None or not st.session_state.chunks:
            st.warning("Please upload and process at least one PDF document first.")
            return

        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching documents and generating answer..."):
                    embedding_model = load_cached_embedding_model()
                    retrieved_chunks = retrieve_relevant_chunks(
                        query=user_question,
                        index=st.session_state.faiss_index,
                        chunks=st.session_state.chunks,
                        embedding_model=embedding_model,
                        top_k=TOP_K,
                    )
                    answer = generate_answer(
                        question=user_question,
                        retrieved_chunks=retrieved_chunks,
                    )

                sources = summarize_sources(retrieved_chunks)
                chunks_info = [
                    {
                        "source": c.source,
                        "page": c.page,
                        "score": c.score,
                        "text": c.text,
                    }
                    for c in retrieved_chunks
                ]

                st.markdown(answer)
                render_source_references(sources=sources, chunks_info=chunks_info)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "chunks_info": chunks_info,
                    }
                )
            except LLMError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"An unexpected error occurred: {exc}")


if __name__ == "__main__":
    main()
