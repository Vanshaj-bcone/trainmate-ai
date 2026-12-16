"""ChromaDB knowledge base: store, list and clear document chunks."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from modules.embedding_service import get_embeddings
from modules.llm_service import get_provider

PERSIST_DIR = Path(__file__).resolve().parent.parent / "database" / "chroma_db"


def get_vector_store() -> Chroma:
    # Separate collections: OpenAI and local embeddings have different dimensions.
    name = "trainmate_docs" if get_provider() == "openai" else "trainmate_docs_local"
    return Chroma(
        collection_name=name,
        embedding_function=get_embeddings(),
        persist_directory=str(PERSIST_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def add_documents(store: Chroma, chunks: list[Document], source: str) -> int:
    """Replace any existing chunks for `source` with the new ones."""
    existing = store.get(where={"source": source}, include=[])
    if existing["ids"]:
        store.delete(ids=existing["ids"])
    ids = [f"{source}::{c.metadata['chunk_index']}" for c in chunks]
    store.add_documents(chunks, ids=ids)
    return len(chunks)


def list_sources(store: Chroma) -> list[str]:
    metas = store.get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metas if m and "source" in m})


def clear_all(store: Chroma) -> None:
    store.reset_collection()
