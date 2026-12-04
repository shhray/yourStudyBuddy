"""Interfaces for indexing and retrieving document chunks."""

from dataclasses import dataclass
from typing import Any

from .pdf_processing import Chunk


@dataclass
class Index:
    """A chunk index backed by a FAISS index."""

    faiss_index: Any
    chunks: list[Chunk]


def build_index(chunks: list[Chunk]) -> Index:
    """Build a FAISS index and retain the chunks in index order."""
    raise NotImplementedError


def search(index: Index, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
    """Return the ``k`` chunks most similar to ``query`` and their scores."""
    raise NotImplementedError
