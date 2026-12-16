"""Embedding model used to vectorise document chunks and questions.

OpenAI embeddings in normal mode; a small local model (all-MiniLM-L6-v2, bundled
with ChromaDB, ~80 MB downloaded once) in Claude Code demo mode.
"""

import os

from langchain_core.embeddings import Embeddings

from modules.llm_service import get_provider


class LocalEmbeddings(Embeddings):
    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embeddings() -> Embeddings:
    if get_provider() == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    return LocalEmbeddings()
