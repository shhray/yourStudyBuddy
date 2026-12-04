"""Interfaces for grounded answer and summary generation."""

from .pdf_processing import Chunk


def answer(question: str, hits: list[tuple[Chunk, float]]) -> str:
    """Generate an answer to ``question`` using retrieved chunk hits."""
    raise NotImplementedError


def summarize(chunks: list[Chunk]) -> str:
    """Generate a study summary from the supplied chunks."""
    raise NotImplementedError
