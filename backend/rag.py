# backend/rag.py

import os
import json
import re
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

ACTIVE_CHUNKS_FILE = "active_chunks.json"
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))


SYSTEM_PROMPT = """
You are a document-grounded assistant.

Rules:
- Answer only from the provided context.
- If context is insufficient, reply exactly: Not found in document.
- Keep the answer concise and clear.
- Do not invent details.
""".strip()


def _offline_fallback_answer(question: str, context: str) -> str:
    # Basic extractive fallback when Groq is unreachable.
    lines = [line.strip() for line in context.split("\n") if line.strip()]
    preview = " ".join(lines)[:600]
    return (
        "LLM connection is unavailable right now, but based on your uploaded document: "
        f"{preview}"
    )


def _extractive_summary(chunks: list[str]) -> str:
    if not chunks:
        return "No content available to summarize."

    joined = " ".join(chunks)
    compact = re.sub(r"\s+", " ", joined).strip()
    if len(compact) <= 700:
        return f"Summary: {compact}"
    return f"Summary: {compact[:700]}..."


def ask(question: str) -> str:
    if not os.path.exists(ACTIVE_CHUNKS_FILE):
        return "No document index found. Please upload a file first."

    try:
        with open(ACTIVE_CHUNKS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        chunks = data.get("chunks", [])
    except Exception as e:
        return f"Failed to read local chunk index: {e}"

    def tokenize(text: str):
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    q_tokens = tokenize(question)
    if not q_tokens:
        return "Please ask a clearer question."

    lowered_question = question.lower()
    is_summary_query = any(
        kw in lowered_question for kw in ["summary", "summarize", "overview", "brief"]
    )

    scored = []
    for chunk in chunks:
        c_tokens = tokenize(chunk)
        overlap = len(q_tokens.intersection(c_tokens))
        if overlap > 0:
            scored.append((overlap, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    if scored:
        top_chunks = [chunk for _, chunk in scored[:5]]
    elif is_summary_query:
        # For summary asks, use head chunks even when lexical overlap is low.
        top_chunks = chunks[:8]
    else:
        top_chunks = []

    context = "\n\n".join(top_chunks)
    if not context.strip():
        return "No relevant data found in the uploaded file. Try a more specific question."

    if is_summary_query:
        # Deterministic summary path so summary prompts never bounce to generic chat.
        return _extractive_summary(top_chunks)

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "GROQ_API_KEY is not configured in backend environment."

    try:
        llm = ChatGroq(model="llama-3.1-8b-instant", api_key=api_key)
        response = llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        "Context:\n"
                        f"{context}\n\n"
                        "Question:\n"
                        f"{question}"
                    )
                ),
            ]
        )
    except Exception as e:
        return _offline_fallback_answer(question, context)

    content = response.content
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        joined = " ".join(
            [item.get("text", "") for item in content if isinstance(item, dict)]
        ).strip()
        if joined:
            return joined

    return "Answer generation returned empty content. Please try again."
