"""Interfaces for indexing and retrieving document chunks."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import faiss
import numpy as np

from .pdf_processing import Chunk


@dataclass
class Index:
    """A chunk index backed by a FAISS index."""

    faiss_index: Any
    chunks: list[Chunk]


@lru_cache(maxsize=1)
def _get_embedding_model():
    """Load and cache the sentence embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def build_index(chunks: list[Chunk]) -> Index:
    """Build a FAISS index and retain the chunks in index order."""
    if not chunks:
        raise ValueError("Cannot build an index without chunks.")

    model = _get_embedding_model()
    vectors = np.asarray(
        model.encode(
            [chunk.text for chunk in chunks],
            batch_size=64,
            normalize_embeddings=True,
        ),
        dtype=np.float32,
    )
    faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)
    return Index(faiss_index=faiss_index, chunks=chunks)


def search(index: Index, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
    """Return the ``k`` chunks most similar to ``query`` and their scores."""
    if not query.strip():
        raise ValueError("Search query cannot be blank.")
    if not index.chunks:
        return []

    model = _get_embedding_model()
    vector = np.asarray(
        model.encode(
            [query],
            batch_size=64,
            normalize_embeddings=True,
        ),
        dtype=np.float32,
    )
    result_count = min(k, len(index.chunks))
    if result_count <= 0:
        return []

    scores, ids = index.faiss_index.search(vector, result_count)
    hits: list[tuple[Chunk, float]] = []
    for chunk_id, score in zip(ids[0], scores[0]):
        if chunk_id >= 0:
            hits.append((index.chunks[int(chunk_id)], float(score)))

    return sorted(hits, key=lambda hit: hit[1], reverse=True)


def expand_hits(
    index: Index,
    hits: list[tuple[Chunk, float]],
    window: int = 1,
    max_chunks: int = 8,
) -> list[tuple[Chunk, float]]:
    """Expand search hits with neighboring chunks in document order."""
    if window < 0:
        raise ValueError("Window cannot be negative.")
    if max_chunks <= 0:
        return []

    positions_by_id = {chunk.id: position for position, chunk in enumerate(index.chunks)}
    neighborhoods: list[tuple[Chunk, float, int]] = []

    for hit_chunk, hit_score in sorted(hits, key=lambda hit: hit[1], reverse=True):
        hit_position = positions_by_id.get(hit_chunk.id)
        if hit_position is None:
            continue

        start = max(0, hit_position - window)
        end = min(len(index.chunks), hit_position + window + 1)
        for position in range(start, end):
            chunk = index.chunks[position]
            neighborhoods.append((chunk, hit_score, position))

    selected_by_id: dict[int, tuple[Chunk, float, int]] = {}
    for chunk, score, position in neighborhoods:
        existing = selected_by_id.get(chunk.id)
        if existing is None or score > existing[1]:
            selected_by_id[chunk.id] = (chunk, score, position)
        if len(selected_by_id) >= max_chunks:
            break

    selected = sorted(selected_by_id.values(), key=lambda item: item[2])
    return [(chunk, score) for chunk, score, _position in selected]
