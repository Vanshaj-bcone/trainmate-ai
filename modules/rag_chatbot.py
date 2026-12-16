"""Retrieval-augmented question answering over the stored training documents."""

import os

from langchain_chroma import Chroma

from modules.llm_service import chat, get_provider

NOT_FOUND = "I couldn't find this information in the uploaded documents."

SYSTEM_PROMPT = f"""You are TrainMate AI, an assistant that answers employee questions \
using ONLY the provided excerpts from internal training documents.

Rules:
- Base your answer strictly on the context. Never use outside knowledge or guess.
- Be concise and easy to understand. For procedures, use numbered steps.
- Context may contain Markdown tables. Read values by matching each row with its column \
header. Use a small Markdown table in your answer when comparing several rows.
- Text marked [Image content] was extracted from images in the document; treat it as document content.
- If the context does not contain the answer, reply with exactly: "{NOT_FOUND}"
- Do not include a sources list; sources are shown to the user separately."""


def _label(meta: dict) -> str:
    page = meta.get("page")
    return f"{meta.get('source', 'Unknown')} – page {page}" if page else meta.get("source", "Unknown")


def answer_question(store: Chroma, question: str, k: int = 4) -> dict:
    """Return {"answer": str, "sources": list[str]}."""
    # The local demo embedding model gives lower similarity scores than OpenAI's.
    default = "0.3" if get_provider() == "openai" else "0.2"
    threshold = float(os.getenv("RELEVANCE_THRESHOLD", default))
    results = store.similarity_search_with_relevance_scores(question, k=k)
    docs = [doc for doc, score in results if score >= threshold]
    if not docs:
        return {"answer": NOT_FOUND, "sources": []}

    context = "\n\n---\n\n".join(f"[{_label(d.metadata)}]\n{d.page_content}" for d in docs)
    answer = chat(SYSTEM_PROMPT, f"Context:\n{context}\n\nQuestion: {question}")
    if NOT_FOUND.rstrip(".").lower() in answer.replace("’", "'").lower():
        return {"answer": NOT_FOUND, "sources": []}

    sources = list(dict.fromkeys(_label(d.metadata) for d in docs))
    return {"answer": answer, "sources": sources}
