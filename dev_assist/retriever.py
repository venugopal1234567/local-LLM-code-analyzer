"""ChromaDB collection factory and query helpers."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import chromadb
from chromadb.utils import embedding_functions

from .config import Config


def get_collection(cfg: Config, collection_name: str = "repo"):
    """Return (client, collection) for the given config."""
    db_path = Path(cfg.db_path)
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))
    ef = embedding_functions.OllamaEmbeddingFunction(model_name=cfg.embed_model)
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection


def query(
    collection,
    question: str,
    top_k: int,
) -> Tuple[List[str], List[dict]]:
    """Return (documents, metadatas) for the top-k most relevant chunks."""
    res = collection.query(query_texts=[question], n_results=top_k)
    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    return docs, metas


def get_all_files(collection) -> dict[str, str]:
    """
    Return {rel_path: stitched_content} for every file in the collection.
    Chunks are joined in order so the LLM sees each file as a whole.
    """
    result = collection.get(include=["documents", "metadatas"])
    docs = result.get("documents") or []
    metas = result.get("metadatas") or []

    # Group chunks by file, preserving chunk order
    from collections import defaultdict
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for doc, meta in zip(docs, metas):
        fp = meta.get("file", "")
        chunk_idx = meta.get("chunk", 0)
        if fp:
            grouped[fp].append((chunk_idx, doc))

    return {
        fp: "\n".join(chunk for _, chunk in sorted(chunks))
        for fp, chunks in grouped.items()
    }


def build_context(docs: List[str], metas: List[dict]) -> str:
    """Format retrieved chunks into a single context string for the LLM."""
    blocks = [
        f"### {m.get('file', '?')} (chunk {m.get('chunk', '?')})\n{doc}"
        for doc, m in zip(docs, metas)
    ]
    return "\n\n---\n\n".join(blocks)
