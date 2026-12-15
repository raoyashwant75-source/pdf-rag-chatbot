# PDF Chatbot – Ask Your Documents

A beginner-friendly **Retrieval-Augmented Generation (RAG)** web application built with **Python**, **Streamlit**, **PyPDF**, **LangChain Text Splitters**, **HuggingFace Sentence Transformers**, **FAISS**, and the **Google Gemini API**.

Upload one or more PDF documents, index their text locally with semantic embeddings, and ask natural-language questions that are answered **strictly from your uploaded documents** with exact source PDF names and page numbers.

---

## 1. Project Overview

**PDF Chatbot – Ask Your Documents** lets users chat directly with the contents of their PDF files. Instead of sending entire documents to an LLM (which is slow, expensive, and hits context-window limits), the app splits documents into smaller chunks, embeds them into vectors using a local HuggingFace model, stores them in a local FAISS vector database, retrieves only the most relevant chunks per question, and asks Google Gemini to answer strictly based on that retrieved context.

---

## 2. Problem Statement

Large Language Models (LLMs) are trained on general public data and have key limitations when working with personal or private PDFs:
- They do not have access to your local reports, manuals, invoices, or study notes.
- Without grounding, LLMs can **hallucinate** plausible-sounding but incorrect answers.
- Pasting huge multi-page PDFs into a chat prompt is impractical and loses structured page tracking.

**Solution:** Use a clean, transparent RAG pipeline that extracts text with page metadata, retrieves the top matching excerpts via semantic search, and constrains Gemini to answer only from those excerpts—or clearly report when the information is not found.

---

## 3. Features

### Core Features
- **Multi-PDF Upload:** Upload one or multiple PDF files in the sidebar.
- **Page-Preserving Extraction:** Extracts text page by page using PyPDF while tracking the source filename and 1-based page number.
- **Smart Chunking:** Splits long pages into overlapping text chunks using LangChain's `RecursiveCharacterTextSplitter`.
- **Local Semantic Embeddings:** Generates normalized vector embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- **FAISS Vector Store:** Stores and searches chunk vectors locally using `faiss.IndexFlatIP` (cosine similarity) and persists metadata to disk.
- **Grounded Gemini Answers:** Sends only the top retrieved chunks to Google Gemini with strict grounding instructions.
- **Source Citations:** Displays source PDF names, page numbers, similarity scores, and expandable retrieved excerpts under every answer.

### Additional Safeguards & UX
- Interactive Streamlit chat UI with conversation history.
- Graceful handling of empty, encrypted, scanned/image-only, or invalid PDF files.
- Graceful handling of missing `GEMINI_API_KEY` and Gemini API errors.
- Loading spinners during indexing and answer generation.
- One-click **Clear Chat** and **Reset Index** buttons.

---

## 4. Technology Stack

| Component | Technology |
| :--- | :--- |
| Programming Language | Python 3.11 |
| Web Frontend | Streamlit |
| PDF Text Extraction | PyPDF (`pypdf`) |
| Text Splitting | LangChain Text Splitters (`langchain-text-splitters`) |
| Embeddings | HuggingFace Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) |
| Vector Database | FAISS (`faiss-cpu`) |
| Large Language Model | Google Gemini API (`google-genai`) |
| Environment Management | `python-dotenv` |
| Testing | `pytest` |

---

## 5. RAG Architecture Diagram

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion Pipeline (ingestion.py)"]
        A["Upload PDF(s) via Streamlit"] --> B["Validate & Extract Text (PyPDF)"]
        B --> C["Preserve Filename & Page Numbers"]
        C --> D["Split into Overlapping Chunks (LangChain)"]
        D --> E["Generate Embeddings (SentenceTransformers)"]
        E --> F["Store Vectors & Metadata (FAISS + JSON)"]
    end

    subgraph Retrieval["Retrieval & Generation Pipeline (retrieval.py + llm.py)"]
        G["User Question"] --> H["Embed Query (SentenceTransformers)"]
        H --> I["Similarity Search (FAISS Top-K)"]
        F --> I
        I --> J["Retrieved Chunks + Page Metadata"]
        J --> K["Build Grounded Prompt"]
        K --> L["Google Gemini API"]
        L --> M["Answer + Source PDF & Page Numbers"]
    end
```

---

## 6. Explanation of the Complete RAG Pipeline

The codebase keeps **ingestion** (`ingestion.py`) and **retrieval** (`retrieval.py`) strictly separated:

1. **PDF Upload & Validation (`ingestion.py`, `utils/helpers.py`):**
   Uploaded files are checked for the `.pdf` extension, non-empty content, and the `%PDF-` header. Encrypted or unreadable files raise clear errors.
2. **Text Extraction with Metadata (`ingestion.py`):**
   `pypdf.PdfReader` extracts text page by page (`enumerate(reader.pages, start=1)`), attaching `source` (filename) and `page` (page number) to every extracted page.
3. **Text Chunking (`ingestion.py`):**
   `RecursiveCharacterTextSplitter` splits each page into overlapping chunks (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`) so context across boundaries isn't lost and every chunk keeps its exact source page number.
4. **Embedding Generation & FAISS Indexing (`ingestion.py`):**
   `SentenceTransformer` converts each chunk into an L2-normalized 384-dimensional vector. Vectors are added to `faiss.IndexFlatIP` and persisted to `vectorstore/index.faiss` alongside `vectorstore/metadata.json`.
5. **Query Embedding & Similarity Search (`retrieval.py`):**
   When the user asks a question, the query is embedded with the exact same SentenceTransformer model. FAISS returns the `TOP_K` (default `4`) most similar chunks along with cosine similarity scores.
6. **Grounded Answer Generation (`llm.py`):**
   Retrieved chunks are formatted with `[Source: <filename> | Page: <page>]` labels and sent to Gemini (`gemini-2.5-flash` by default) with a strict system instruction: answer **only** from the excerpts, cite sources/pages, and reply `"I could not find this information in the uploaded documents."` if the answer is absent.

---

## 7. Project Folder Structure

```text
pdf-rag-chatbot/
│
├── app.py                  # Streamlit frontend UI & chat loop
├── config.py               # Environment variables & configuration settings
├── ingestion.py            # PDF extraction, chunking, embeddings & FAISS indexing
├── retrieval.py            # FAISS loading, query embedding & similarity search
├── llm.py                  # Google Gemini API prompt & error handling
├── requirements.txt        # Python dependencies
├── .env.example            # Template for environment variables
├── .gitignore              # Excludes .env, venv, uploaded PDFs, and FAISS files
├── README.md               # Project documentation
│
├── data/                   # Temporary storage for uploaded PDFs (gitignored)
│   └── .gitkeep
├── vectorstore/            # Persisted FAISS index and metadata (gitignored)
│   └── .gitkeep
├── utils/                  # Shared dataclasses, PDF validation & source formatting
│   ├── __init__.py
│   └── helpers.py
└── tests/                  # Automated pytest suite
    ├── __init__.py
    └── test_rag_pipeline.py
```

---

## 8. Installation Instructions

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 9. Gemini API Key Setup

1. Visit [Google AI Studio](https://aistudio.google.com/) and create a Gemini API key.
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
   *(On Windows PowerShell: `Copy-Item .env.example .env`)*
3. Open `.env` and replace `your_gemini_api_key_here` with your actual key:
   ```env
   GEMINI_API_KEY=your_actual_api_key
   ```

> **Security Note:** `.env` is listed in `.gitignore` so your API key is never committed to Git.

---

## 10. How to Run the Project Locally

Start the Streamlit application from the project root:

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`, upload one or more PDF files in the sidebar, click **Process Documents**, and start asking questions.

### Running Tests
```bash
pytest -v
```

---

## 11. Example Questions and Answers

Assuming you uploaded `employee_handbook.pdf` and `product_guide.pdf`:

- **Question (Answer Present):**
  > *"How many days do customers have to request a refund?"*
  - **Answer:** Customers can request a full refund within 30 days of purchase (`employee_handbook.pdf`, Page 1).
  - **Sources Shown:** `employee_handbook.pdf (Pages 1)` + expandable excerpt with similarity score.

- **Question (Answer Not Present):**
  > *"What is the Wi-Fi password for the Berlin office?"*
  - **Answer:** *"I could not find this information in the uploaded documents."*

---

## 12. Limitations and Future Improvements

### Current Limitations
- **Text-Based PDFs Only:** Scanned image-only PDFs without embedded text require OCR before extraction.
- **Single-User Local Store:** The FAISS index in `vectorstore/` is shared locally rather than isolated per authenticated user.
- **Basic Chunking:** Fixed character-window splitting may occasionally split dense tables across chunks.

### Future Improvements
- Add OCR support (e.g., Tesseract / `pypdfium2`) for scanned PDFs.
- Support additional file types such as `.docx`, `.txt`, and `.md`.
- Add document-level filtering so users can query specific uploaded PDFs.
- Stream Gemini responses token-by-token in the Streamlit chat UI.
