"""Interfaces for extracting and chunking text from PDF documents."""

from dataclasses import dataclass


@dataclass
class Page:
    """Text extracted from a numbered PDF page."""

    num: int
    text: str


@dataclass
class Chunk:
    """A text chunk associated with a PDF page."""

    id: int
    page: int
    text: str


def extract_pages(data: bytes, max_pages: int = 300) -> list[Page]:
    """Extract up to ``max_pages`` pages of text from PDF bytes."""
    raise NotImplementedError


def chunk_pages(pages: list[Page], size: int = 250, overlap: int = 40) -> list[Chunk]:
    """Split pages into overlapping text chunks."""
    raise NotImplementedError
