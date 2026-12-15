"""LLM response generation using the Google Gemini API."""

from google import genai
from google.genai import types

from config import GEMINI_MODEL_NAME, get_gemini_api_key
from retrieval import build_context_string
from utils.helpers import RetrievedChunk

NOT_FOUND_MESSAGE = (
    "I could not find this information in the uploaded documents."
)

SYSTEM_INSTRUCTION = """You are a helpful document assistant for a PDF Q&A chatbot.
Follow these strict rules:
1. Answer the user's question ONLY using the provided document excerpts.
2. Do NOT use outside knowledge, assumptions, or information not present in the excerpts.
3. If the answer cannot be found in the provided excerpts, reply clearly with:
   "I could not find this information in the uploaded documents."
4. Cite the exact source file name(s) and page number(s) from the excerpts when answering.
5. Keep your answer clear, accurate, and concise."""


class LLMError(Exception):
    """Raised when the Gemini API key is missing or the API request fails."""


def generate_answer(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    api_key: str | None = None,
    model_name: str = GEMINI_MODEL_NAME,
    client: genai.Client | None = None,
) -> str:
    """Generate a grounded answer from Gemini using only the retrieved PDF chunks.

    Args:
        question: User's natural language question.
        retrieved_chunks: Chunks retrieved from the FAISS vector store.
        api_key: Optional explicit Gemini API key. Falls back to environment variable.
        model_name: Gemini model identifier to invoke.
        client: Optional pre-configured genai.Client (useful for testing).

    Returns:
        The generated answer string.

    Raises:
        LLMError: If the API key is missing or Gemini returns an error.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks:
        return NOT_FOUND_MESSAGE

    resolved_key = api_key if api_key is not None else get_gemini_api_key()
    if client is None and not resolved_key:
        raise LLMError(
            "Gemini API key is missing. Add GEMINI_API_KEY to your .env file and restart the app."
        )

    context_text = build_context_string(retrieved_chunks)
    user_prompt = (
        f"Document Excerpts:\n{context_text}\n\n"
        f"User Question: {question.strip()}\n\n"
        "Answer strictly based on the excerpts above, and mention the source PDF and page number(s)."
    )

    try:
        genai_client = client or genai.Client(api_key=resolved_key)
        response = genai_client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
    except Exception as exc:
        raise LLMError(
            f"Failed to get a response from Gemini API: {exc}"
        ) from exc

    answer_text = getattr(response, "text", None)
    if not answer_text or not answer_text.strip():
        raise LLMError("Gemini API returned an empty response. Please try again.")

    return answer_text.strip()
